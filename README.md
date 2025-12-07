# Film‑to‑Dataset

**Film‑to‑Dataset** is an end‑to‑end CLI pipeline for turning feature-length films into high-quality, deduplicated image datasets. It automates everything from frame extraction, visual embedding, and similarity clustering to aesthetic ranking (via both open-source models and the latest [Charm](https://huggingface.co/FatemehBehrad/Charm) ViT scorer), then exports the best-looking frame from each scene. A guided “wizard” walks you through the process interactively, while modular commands let you script or customize each step.

## ✨ Features

| Stage | Description |
| ----- | ----------- |
| 🎬 **Smart Extraction** | Standard frame sampling *or* a burst mode that grabs _N_ consecutive frames, scores them for sharpness, and keeps only the best. |
| 🧼 **Frame Filtering** | Optional low-variance / blur filtering to drop black frames, title cards, and motion-blurred shots before they reach the rest of the pipeline. |
| 🧠 **Embedding** | DINOv2 (base by default, configurable) encodes frames into dense vectors for downstream similarity search. |
| 🔍 **Clustering** | FAISS IndexFlat/IP + union-find grouping with configurable cosine thresholds and `top-k` fan-out to deduplicate adjacent frames. |
| 💅 **Aesthetic Ranking** | Pick between a lightweight Hugging Face model (`cafeai/cafe_aesthetic`) or local [Charm](https://huggingface.co/FatemehBehrad/Charm) checkpoints (`ava`, `koniq10k`, etc.). |
| 🖼️ **Export & Cleanup** | Automatically copy one (or many) top-ranked frames per cluster and prune unselected frame files + embeddings when you’re done. |

All intermediate data lives under `data/` (frames, embeddings, manifests, exports) so you can resume or inspect any stage.

## 🚀 Quick Start

```bash
git clone https://github.com/XWAVEart/Film-to-Dataset.git
cd Film-to-Dataset
conda env create -f environment.yml
conda activate dataset_builder

# Install Charm tokenizer (needed if you plan to use Charm)
pip install --user Charm-tokenizer

# Download the Charm checkpoint you need (e.g., AVA) into ./models
mkdir -p models
curl -L -o models/Ava_large_charm.pth https://huggingface.co/FatemehBehrad/Charm/resolve/main/Ava_large_charm.pth
```

### One-command pipeline

```bash
python -m pipeline.cli run-wizard
```

The wizard will prompt you for:

1. **Video path** and a `video_id` (used to name output folders).
2. Whether to reuse existing frames/embeddings or start fresh.
3. Extraction mode (`standard` vs `burst`, plus burst size).
4. Optional frame filtering.
5. Clustering threshold / top-k / exports per cluster.
6. Aesthetic scorer (`hf` or `charm`) and related settings.
7. Destination for exported frames.

At the end you’ll get a summary of generated manifests (e.g., `data/manifests/<video_id>-*.parquet`) and an export folder under `data/exports/<video_id>/`.

## 🧩 CLI Building Blocks

You can run each stage manually or script it in CI. All commands live under `python -m pipeline.cli …`.

| Command | Purpose |
| ------- | ------- |
| `extract` | Sample one frame every *N* seconds (`--interval`, `--scale-width`, `--overwrite`). |
| `extract-burst` | Capture `--burst-size` frames per interval and keep the sharpest one (requires `av`). |
| `filter` | Drop low-variance or blurred frames before embedding (`--max/--min` thresholds). |
| `embed` | Encode frames with DINOv2 (choose `--model-name`, `--batch-size`, `--precision`, `--device`). |
| `cluster` | Build a FAISS index, search `--top-k` neighbors, and group by cosine similarity threshold. |
| `rank` | Score frames with either `--scorer hf` (default) or `--scorer charm` + checkpoint options. |
| `select` | Copy the top `--per-cluster` frames into `data/exports/...` and write a `selected` manifest. |
| `cleanup` | Remove every unselected frame (and optionally embeddings) for a specific `--video-id`. |

Example manual flow:

```bash
# 1. Extract (standard)
python -m pipeline.cli extract /path/to/movie.mkv \
  --video-id my_movie --interval 3 --scale-width 1920 \
  --manifest data/manifests/my_movie-frames.parquet

# (Optional) Or burst extraction
python -m pipeline.cli extract-burst /path/to/movie.mkv \
  --video-id my_movie --interval 3 --burst-size 6 \
  --manifest data/manifests/my_movie-frames.parquet

# 2. Filter
python -m pipeline.cli filter data/manifests/my_movie-frames.parquet \
  --output data/manifests/my_movie-frames-filtered.parquet

# 3. Embed
python -m pipeline.cli embed data/manifests/my_movie-frames-filtered.parquet \
  --output data/manifests/my_movie-embeddings.parquet \
  --embeddings-path data/embeddings/my_movie-dinov2-base.npy \
  --device mps --batch-size 128 --precision float16

# 4. Cluster
python -m pipeline.cli cluster data/manifests/my_movie-embeddings.parquet \
  --output data/manifests/my_movie-clusters.parquet \
  --threshold 0.85 --top-k 50

# 5. Rank (Charm)
python -m pipeline.cli rank data/manifests/my_movie-clusters.parquet \
  --scorer charm \
  --charm-checkpoint models/Ava_large_charm.pth \
  --charm-dataset ava \
  --output data/manifests/my_movie-scores-charm.parquet

# 6. Select & export
python -m pipeline.cli select data/manifests/my_movie-scores-charm.parquet \
  --per-cluster 1 \
  --export-dir data/exports/my_movie \
  --output data/manifests/my_movie-selected.parquet

# 7. Cleanup (optional)
python -m pipeline.cli.cleanup my_movie --keep-embeddings
```

## 📁 Project Structure

```
Film-to-Dataset/
├── pipeline/                # Core modules (extraction, embeddings, clustering, scoring, etc.)
├── data/
│   ├── frames/              # Extracted frames (organized by video_id)
│   ├── embeddings/          # DINO .npy files
│   ├── manifests/           # Parquet files for each stage (frames, embeddings, clusters, scores, …)
│   └── exports/             # Final per-scene images
├── models/                  # Local copies of Charm checkpoints
├── third_party/charm/       # Charm model code & mixout helpers (pulled from upstream)
├── environment.yml          # Conda environment spec
├── README.md
└── plan.md                  # Original design document
```

## ⚙️ Configuration Highlights

Most knobs are exposed as CLI flags. Key parameters:

- `--interval`: seconds between samples.
- `--burst-size`: number of frames to evaluate per interval in burst mode.
- `--threshold` & `--top-k`: control cluster granularity.
- `--scorer`: `hf` or `charm`.
- `--charm-*`: dataset (`ava`, `koniq10k`, `tad66k`, etc.), backbone, and tokenizer options.
- `--per-cluster`: how many exports per cluster.
- `--dry-run` on `cleanup` to preview deletions safely.

See `python -m pipeline.cli --help` for the full set of options.

## 🛣️ Roadmap

- Additional burst heuristics (expose JPEG quality / per-frame logging).
- More robust credit detection (saliency-based or OCR-assisted).
- Support for multi-GPU embedding + distributed processing.
- Optional WebUI for visual QA / tagging.

## 🤝 Contributing

Issues and pull requests are welcome! If you’d like to propose a new feature or fix a bug:

1. Fork the repository.
2. Create a feature branch (`git checkout -b feat/your-feature`).
3. Commit changes with clear messages.
4. Open a PR describing the motivation and testing steps.

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

Happy frame scraping! 🎞️ If you use Film‑to‑Dataset in your work, feel free to share your builds or tag [@XWAVEart](https://github.com/XWAVEart). We'd love to see what you create.

