"""High-level orchestration helpers for running the full pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rich.console import Console

from .config import (
    BurstExtractionConfig,
    ClusterConfig,
    EmbeddingConfig,
    FilterConfig,
    FrameExtractionConfig,
    RankingConfig,
    SelectionConfig,
)
from .stages import (
    cluster_frames,
    embed_frames,
    extract_burst,
    extract_frames,
    filter_frames,
    rank_frames,
    select_frames,
)

console = Console()


@dataclass
class PipelineParams:
    """User-facing inputs for the one-click pipeline run."""

    video_path: Path
    video_id: str
    reuse_existing: bool = False
    overwrite_frames: bool = False
    use_burst: bool = False
    burst_size: int = 6
    interval_seconds: float = 3.0
    scale_width: int = 1920
    similarity_threshold: float = 0.85
    top_k: int = 50
    per_cluster: int = 1
    scorer: str = "hf"  # "hf" or "charm"
    # Hugging Face scorer options
    model_name: str = "cafeai/cafe_aesthetic"
    batch_size: int = 128
    precision: str = "float16"
    device: Optional[str] = None
    # Charm scorer options
    charm_checkpoint: Optional[Path] = None
    charm_dataset: str = "ava"
    charm_patch_selection: str = "frequency"
    charm_backbone: str = "facebook/dinov2-large"
    charm_factor: float = 0.5
    charm_scales: int = 2
    charm_without_pad: bool = True
    charm_seed: Optional[int] = 0
    # Embedding stage options
    embed_batch_size: int = 128
    # Filtering options
    filter_enabled: bool = False
    filter_blank_std: float = 6.0
    filter_dark_mean: float = 12.0
    filter_bright_mean: float = 243.0
    filter_blur_threshold: float = 15.0
    filter_analysis_width: int = 256


def run_pipeline(params: PipelineParams) -> dict[str, Path]:
    """Execute extract → embed → cluster → rank → select with consistent paths."""

    video_path = params.video_path.expanduser().resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    data_root = Path("data")
    frames_root = data_root / "frames"
    manifests_dir = data_root / "manifests"
    embeddings_dir = data_root / "embeddings"
    exports_root = data_root / "exports"

    frames_manifest = manifests_dir / f"{params.video_id}-frames.parquet"
    embeddings_manifest = manifests_dir / f"{params.video_id}-embeddings.parquet"
    clusters_manifest = manifests_dir / f"{params.video_id}-clusters.parquet"
    scores_manifest = manifests_dir / f"{params.video_id}-scores-{params.scorer}.parquet"
    selected_manifest = manifests_dir / f"{params.video_id}-selected-{params.scorer}.parquet"
    embeddings_path = embeddings_dir / f"{params.video_id}-dinov2-base.npy"
    export_dir = exports_root / params.video_id

    for path in (frames_root, manifests_dir, embeddings_dir, exports_root):
        path.mkdir(parents=True, exist_ok=True)

    console.rule(f"🚀 Running pipeline for '{params.video_id}'")

    frames_exist = frames_manifest.exists()
    if params.reuse_existing and frames_exist and not params.overwrite_frames:
        console.log("Reusing existing extracted frames.")
    else:
        if params.reuse_existing and not frames_exist:
            console.log("Existing frames not found; extracting instead.")
        if params.use_burst:
            console.log("Extracting bursts and selecting sharpest frames…")
            burst_config = BurstExtractionConfig(
                video_path=video_path,
                interval_seconds=params.interval_seconds,
                burst_size=params.burst_size,
                output_dir=frames_root,
                manifest_path=frames_manifest,
                video_id=params.video_id,
                scale_width=params.scale_width,
            )
            extract_burst(burst_config)
        else:
            console.log("Extracting frames…")
            extract_config = FrameExtractionConfig(
                video_path=video_path,
                interval_seconds=params.interval_seconds,
                scale_width=params.scale_width,
                output_dir=frames_root,
                manifest_path=frames_manifest,
                video_id=params.video_id,
                overwrite=params.overwrite_frames,
            )
            extract_frames(extract_config)
        frames_exist = True

    frames_for_embedding = frames_manifest
    filtered_manifest = manifests_dir / f"{params.video_id}-frames-filtered.parquet"
    filtered_manifest_path: Optional[Path] = None
    if params.filter_enabled:
        console.log("Filtering frames for low-contrast or blurry content…")
        filter_config = FilterConfig(
            input_manifest=frames_manifest,
            output_manifest=filtered_manifest,
            blank_std_threshold=params.filter_blank_std,
            dark_mean_threshold=params.filter_dark_mean,
            bright_mean_threshold=params.filter_bright_mean,
            blur_laplacian_threshold=params.filter_blur_threshold,
            analysis_width=params.filter_analysis_width,
        )
        filter_frames(filter_config)
        frames_for_embedding = filtered_manifest
        filtered_manifest_path = filtered_manifest

    embeddings_exist = embeddings_manifest.exists() and embeddings_path.exists()
    can_reuse_embeddings = (
        params.reuse_existing
        and embeddings_exist
        and not params.overwrite_frames
        and not params.filter_enabled
    )
    if can_reuse_embeddings:
        console.log("Embeddings already exist; reusing cached embeddings.")
    else:
        console.log("Generating embeddings…")
        embed_config = EmbeddingConfig(
            input_manifest=frames_for_embedding,
            output_manifest=embeddings_manifest,
            embeddings_path=embeddings_path,
            batch_size=params.embed_batch_size,
            device=params.device,
        )
        embed_frames(embed_config)

    console.log("Clustering similar frames…")
    cluster_config = ClusterConfig(
        input_manifest=embeddings_manifest,
        output_manifest=clusters_manifest,
        embeddings_path=embeddings_path,
        similarity_threshold=params.similarity_threshold,
        top_k=params.top_k,
    )
    cluster_frames(cluster_config)

    console.log(f"Scoring aesthetics via '{params.scorer}'…")
    ranking_config = RankingConfig(
        input_manifest=clusters_manifest,
        output_manifest=scores_manifest,
        model_name=params.model_name,
        batch_size=params.batch_size,
        precision=params.precision,
        device=params.device,
        scorer=params.scorer,
        charm_checkpoint=params.charm_checkpoint,
        charm_dataset=params.charm_dataset,
        charm_patch_selection=params.charm_patch_selection,
        charm_backbone=params.charm_backbone,
        charm_factor=params.charm_factor,
        charm_scales=params.charm_scales,
        charm_without_pad=params.charm_without_pad,
        charm_seed=params.charm_seed,
    )
    rank_frames(ranking_config)

    console.log("Selecting representatives and exporting…")
    selection_config = SelectionConfig(
        input_manifest=scores_manifest,
        output_manifest=selected_manifest,
        export_dir=export_dir,
        per_cluster=params.per_cluster,
    )
    select_frames(selection_config)

    console.rule("✅ Pipeline complete")
    console.log(f"Frames exported to [bold]{export_dir}[/bold].")

    summary = {
        "frames_manifest": frames_manifest,
        "embeddings_manifest": embeddings_manifest,
        "clusters_manifest": clusters_manifest,
        "scores_manifest": scores_manifest,
        "selected_manifest": selected_manifest,
        "export_dir": export_dir,
        "embeddings_path": embeddings_path,
    }
    if filtered_manifest_path is not None:
        summary["filtered_manifest"] = filtered_manifest_path
    return summary

