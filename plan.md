Automated Frame Extraction & Aesthetic Ranking Plan
===================================================

## 1. Goals
- Extract frames from long-form videos at a configurable cadence (every *X* seconds) using `ffmpeg`.
- Group visually similar frames so that only unique content survives.
- Rank each group with an aesthetic model (Charm) and keep the best-looking frame for dataset creation.

## 2. System Overview
1. **Frame Extraction (ffmpeg)** – sample frames, record timestamps, and save standardized image files.
2. **Metadata Store** – track frame attributes, timestamps, and processing state in Parquet/SQLite so runs are restartable.
3. **Visual Embeddings (DINOv2 ViT-B/14)** – batch frames through the encoder on MPS, cache normalized vectors to disk.
4. **Similarity Grouping** – use FAISS + graph clustering to detect near-duplicates without building a full pairwise matrix.
5. **Aesthetic Scoring (Charm)** – load the Charm checkpoint, batch-score frames, and log confidence metrics.
6. **Selection & Export** – pick the top frame per cluster, copy it to an export directory, and emit a manifest for downstream jobs.

## 3. Requirements
- **Hardware**: Apple Silicon MacBook (M3 Max, 96 GB RAM recommended) and fast SSD storage.
- **OS**: macOS 14.4 or newer.
- **Video tooling**: `ffmpeg` (Homebrew build).
- **Python**: 3.10+ (Conda env).
- **Disk budget**: ~1 MB per 1080p JPEG frame; plan for tens of thousands of frames per hour of footage.

## 4. Environment Setup
1. Install Homebrew (if missing) and `brew install ffmpeg`.
2. Install Miniconda (arm64) and create an environment:
   ```bash
   conda create -n dataset_builder python=3.10
   conda activate dataset_builder
   ```
3. Install PyTorch nightly with Metal backend (fixes float16 on MPS):
   ```bash
   pip install --pre --extra-index-url https://download.pytorch.org/whl/nightly/cpu \
       torch torchvision torchaudio
   python - <<'PY'
   import torch
   assert torch.backends.mps.is_available(), "Enable Metal backend"
   PY
   ```
4. Install dependencies:
   ```bash
   pip install transformers pillow numpy scipy scikit-learn faiss-cpu tqdm rich hydra-core typer tabulate
   ```
   If `faiss-cpu` wheel fails on arm64, use `conda install -c conda-forge faiss`.
5. (Optional, for Charm scoring) Install the Charm tokenizer utilities in your user site:
   ```bash
   pip install --user Charm-tokenizer
   ```
   This package downloads tokenizer assets on demand and expects Charm checkpoints (`*.pth`) to reside locally.
6. Clone model repos if local modifications are needed:
   - `git clone https://github.com/FBehrad/Charm`
   - `git clone https://github.com/facebookresearch/dinov2`

## 5. Detailed Workflow

### 5.1 Frame Extraction with ffmpeg
- Constant-interval sampling command (saves timestamped filenames):
  ```bash
  ffmpeg -i input.mp4 -vf "fps=1/${X},scale=1920:-1" \
         -qscale:v 2 -frame_pts true -vsync vfr frames/frame_%06d.jpg
  ```
- Capture timestamps via `ffprobe`:
  ```bash
  ffprobe -select_streams v -show_frames -show_entries frame=pkt_pts_time -of csv input.mp4
  ```
  Map `frame_%06d.jpg` back to `pkt_pts_time` for metadata.
- Optional adaptive sampling:
  - Use `ffprobe` to detect shot boundaries (`lavfi=shotdetect`) and increase density around cuts.
  - Enforce minimum interval (e.g., `min(X, shot_length/3)`).
- Store metadata per frame: `{video_id, frame_path, timestamp, width, height, shot_id}` in `manifests/frames.parquet`.

### 5.2 Data Management
- Directory layout:
  ```
  data/
    raw_videos/
    frames/<video_id>/frame_<timestamp>.jpg
    embeddings/<video_id>.npy
    manifests/frames.parquet
    manifests/selected.parquet
  ```
- Use SQLite/DuckDB to track processing state (`extracted`, `embedded`, `clustered`, `scored`). This allows interrupt/resume.

### 5.3 Embedding Generation (DINOv2)
- Load `facebook/dinov2-base` via `AutoModel` / `AutoImageProcessor`.
- Batch frames (e.g., 256 images) to balance throughput and 96 GB RAM usage.
- Normalize embeddings (`torch.nn.functional.normalize`).
- Persist to disk (NumPy `.npy` or Arrow) with row order matching manifest IDs.

```python
def compute_embeddings(frame_paths, batch_size=256):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained("facebook/dinov2-base").to(device)
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    all_vecs = []
    for chunk in batched(frame_paths, batch_size):
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        inputs = processor(images=imgs, return_tensors="pt").to(device, dtype=torch.float16)
        with torch.no_grad():
            feats = model(**inputs).last_hidden_state.mean(dim=1)
        feats = torch.nn.functional.normalize(feats, dim=1)
        all_vecs.append(feats.cpu())
    return torch.cat(all_vecs).numpy()
```

### 5.4 Similarity Grouping
- Build a FAISS `IndexHNSWFlat` (cosine similarity) for scalability.
- Query top-*k* neighbors (k≈50). Keep edges where similarity ≥ 0.85 (configurable).
- Build a sparse adjacency list and run Union-Find or HDBSCAN to assign cluster IDs without materializing an `N×N` matrix.
- For multi-video batches, cluster per video first, then handle cross-video deduping by sampling representative embeddings and re-running the neighbor search.

### 5.5 Aesthetic Scoring (Charm)
- Install Charm dependencies and download the latest checkpoint (e.g., `weights/charm_v1.pth`).
- Preprocess frames to 512×512; keep aspect ratio with padding if needed.
- Batch 128–256 frames per forward pass on MPS to keep throughput high.
- Persist scores as floats and record percentile stats for QA.

```python
from charm.model import load_charm, preprocess

device = "mps" if torch.backends.mps.is_available() else "cpu"
charm = load_charm("weights/charm_v1.pth").to(device)

def score_frames(paths, batch_size=256):
    scores = []
    for chunk in batched(paths, batch_size):
        imgs = torch.stack([preprocess(Image.open(p)) for p in chunk]).to(device)
        with torch.no_grad():
            scores.extend(charm(imgs).squeeze().cpu().tolist())
    return scores
```

### 5.6 Selection & Export
- For each cluster:
  - Gather member frame IDs and their Charm scores.
  - Choose the max score; break ties by earliest timestamp to maximize temporal coverage.
  - Copy or hard-link winning frames into `exports/<video_id>/`.
  - Append a row to `manifests/selected.parquet` with `{video_id, frame_path, timestamp, cluster_id, aesthetic_score}`.
- Optionally generate contact sheets or HTML reports per video for manual QA.

### 5.7 Automation & CLI
- Implement modular commands with `typer`:
  - `pipeline extract --video <path> --interval 2`
  - `pipeline embed --video-id <id> --batch-size 256`
  - `pipeline cluster --video-id <id> --threshold 0.85`
  - `pipeline rank --video-id <id>`
  - `pipeline select --video-id <id>`
- Configuration via YAML + Hydra (global defaults: interval, similarity threshold, batch sizes, output dirs).
- Use `rich` for progress bars/logging; persist run metadata (start/end time, frame counts, GPU utilization).

## 6. Validation Strategy
- **Frame sampling**: verify `frames.count ≈ duration / X` and that timestamps map back to the source video via `ffplay -ss <timestamp>`.
- **Embedding sanity**: inspect cosine similarity histogram; expect sharp drop beyond 0.8 on diverse content.
- **Cluster QA**: randomly sample clusters, tile thumbnails, and ensure all members are near-duplicates.
- **Aesthetic QA**: compare Charm scores with LAION Aesthetics v2 on a labeled subset to validate distribution.
- **Performance**: log throughput (frames/min) per stage; target ≥1,000 frames/min extraction, ≥500 frames/min embedding + scoring.

## 7. Future Enhancements
- Adaptive interval based on scene motion or audio energy.
- Multi-modal filtering (e.g., CLIP text prompts) to ensure shots match desired content.
- Incremental updating: ingest new video chunks without reprocessing the entire corpus.
- UI layer (SwiftUI or web) for drag-and-drop videos and live progress visualization.

