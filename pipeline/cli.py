"""Command-line interface for the dataset builder pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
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
from . import stages
from .maintenance import cleanup_video
from .workflow import PipelineParams, run_pipeline

app = typer.Typer(help="Automated frame extraction and ranking toolkit.")
console = Console()


@app.command()
def extract(
    video: Path = typer.Argument(..., exists=True, help="Input video file."),
    interval: float = typer.Option(
        2.0, "--interval", "-i", help="Sampling interval in seconds."
    ),
    scale_width: int = typer.Option(
        1920, "--scale-width", help="Scaler width passed to ffmpeg."
    ),
    output_dir: Path = typer.Option(
        Path("data/frames"),
        "--output-dir",
        "-o",
        help="Directory where extracted frames will be written.",
    ),
    manifest: Path = typer.Option(
        Path("data/manifests/frames.parquet"),
        "--manifest",
        help="Metadata manifest path to write frame records.",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Overwrite frames if they already exist."
    ),
    video_id: str = typer.Option(
        None,
        "--video-id",
        help="Optional custom identifier for the source video.",
    ),
    image_format: str = typer.Option(
        "jpg",
        "--image-format",
        help="Image format extension for extracted frames.",
    ),
    quality: int = typer.Option(
        2,
        "--quality",
        min=2,
        max=31,
        help="JPEG quality (2=best, 31=worst). Passed to ffmpeg -qscale:v.",
    ),
    ffmpeg_binary: str = typer.Option(
        "ffmpeg", "--ffmpeg-binary", help="Path to the ffmpeg executable."
    ),
    ffmpeg_loglevel: str = typer.Option(
        "error",
        "--ffmpeg-loglevel",
        help="ffmpeg log level (e.g., quiet, error, info).",
    ),
) -> None:
    """Extract frames from a video using ffmpeg (placeholder)."""
    config = FrameExtractionConfig(
        video_path=video,
        interval_seconds=interval,
        scale_width=scale_width,
        output_dir=output_dir,
        manifest_path=manifest,
        overwrite=overwrite,
        video_id=video_id,
        image_format=image_format,
        quality=quality,
        ffmpeg_binary=ffmpeg_binary,
        ffmpeg_loglevel=ffmpeg_loglevel,
    )
    stages.extract_frames(config)


@app.command("extract-burst")
def extract_burst_cmd(
    video: Path = typer.Argument(..., exists=True, help="Input video file."),
    interval: float = typer.Option(
        3.0, "--interval", "-i", help="Sampling interval in seconds."
    ),
    burst_size: int = typer.Option(
        6, "--burst-size", help="Number of consecutive frames per interval."
    ),
    scale_width: int = typer.Option(
        1920, "--scale-width", help="Width to resize frames before saving."
    ),
    output_dir: Path = typer.Option(
        Path("data/frames"),
        "--output-dir",
        "-o",
        help="Directory where selected frames will be written.",
    ),
    manifest: Path = typer.Option(
        Path("data/manifests/frames.parquet"),
        "--manifest",
        help="Metadata manifest path to write frame records.",
    ),
    video_id: str = typer.Option(
        None,
        "--video-id",
        help="Optional custom identifier for the source video.",
    ),
    image_format: str = typer.Option(
        "jpg",
        "--image-format",
        help="Image format extension for extracted frames.",
    ),
    quality: int = typer.Option(
        90,
        "--quality",
        min=1,
        max=100,
        help="JPEG quality for saved frames.",
    ),
) -> None:
    """Extract bursts and keep the sharpest frame per interval."""
    config = BurstExtractionConfig(
        video_path=video,
        interval_seconds=interval,
        burst_size=burst_size,
        output_dir=output_dir,
        manifest_path=manifest,
        video_id=video_id,
        scale_width=scale_width,
        image_format=image_format,
        quality=quality,
    )
    stages.extract_burst(config)


@app.command("filter")
def filter_command(
    manifest: Path = typer.Argument(..., help="Input frame manifest to quality-filter."),
    output: Path = typer.Option(
        Path("data/manifests/frames-filtered.parquet"),
        "--output",
        "-o",
        help="Path to write the filtered manifest.",
    ),
    min_std: float = typer.Option(
        6.0,
        "--min-std",
        help="Minimum grayscale standard deviation to keep a frame.",
    ),
    min_mean: float = typer.Option(
        12.0,
        "--min-mean",
        help="Minimum average brightness (frames darker than this are dropped).",
    ),
    max_mean: float = typer.Option(
        243.0,
        "--max-mean",
        help="Maximum average brightness (frames brighter than this are dropped).",
    ),
    min_sharpness: float = typer.Option(
        15.0,
        "--min-sharpness",
        help="Minimum Laplacian variance to consider a frame sharp.",
    ),
    analysis_width: int = typer.Option(
        256,
        "--analysis-width",
        help="Resize frames to this width (keeping aspect) before analysis.",
    ),
) -> None:
    """Filter out blank or blurry frames before embedding."""
    config = FilterConfig(
        input_manifest=manifest,
        output_manifest=output,
        blank_std_threshold=min_std,
        dark_mean_threshold=min_mean,
        bright_mean_threshold=max_mean,
        blur_laplacian_threshold=min_sharpness,
        analysis_width=analysis_width,
    )
    stages.filter_frames(config)


@app.command()
def embed(
    manifest: Path = typer.Argument(..., help="Input frame manifest."),
    output: Path = typer.Option(
        Path("data/manifests/embeddings.parquet"),
        "--output",
        "-o",
        help="Output manifest path to write embedding metadata.",
    ),
    embeddings_path: Path = typer.Option(
        Path("data/embeddings/dinov2-base.npy"),
        "--embeddings-path",
        help="Path to save the NumPy array of embeddings.",
    ),
    model_name: str = typer.Option(
        "facebook/dinov2-base", "--model-name", help="Hugging Face model name."
    ),
    batch_size: int = typer.Option(
        256, "--batch-size", "-b", help="Number of frames per inference batch."
    ),
    precision: str = typer.Option(
        "float16",
        "--precision",
        help="Computation precision (float32, float16, bfloat16).",
    ),
    device: str = typer.Option(
        None,
        "--device",
        help="Computation device override (mps, cuda, cpu). Defaults to auto.",
    ),
) -> None:
    """Generate DINOv2 embeddings."""
    config = EmbeddingConfig(
        input_manifest=manifest,
        output_manifest=output,
        embeddings_path=embeddings_path,
        model_name=model_name,
        batch_size=batch_size,
        precision=precision,
        device=device,
    )
    stages.embed_frames(config)


@app.command()
def cluster(
    manifest: Path = typer.Argument(..., help="Embedding manifest."),
    output: Path = typer.Option(
        Path("data/manifests/clusters.parquet"),
        "--output",
        "-o",
        help="Output manifest path for cluster assignments.",
    ),
    embeddings_path: Path = typer.Option(
        None,
        "--embeddings-path",
        help="Optional path to embeddings .npy file (defaults to manifest column).",
    ),
    similarity_threshold: float = typer.Option(
        0.85,
        "--threshold",
        "-t",
        min=0.0,
        max=1.0,
        help="Cosine similarity threshold for linking frames.",
    ),
    top_k: int = typer.Option(
        50,
        "--top-k",
        help="Number of nearest neighbors to inspect per frame.",
    ),
    min_cluster_size: int = typer.Option(
        1,
        "--min-cluster-size",
        help="Minimum cluster size; smaller clusters become singletons.",
    ),
) -> None:
    """Cluster similar frames."""
    config = ClusterConfig(
        input_manifest=manifest,
        output_manifest=output,
        embeddings_path=embeddings_path,
        similarity_threshold=similarity_threshold,
        top_k=top_k,
        min_cluster_size=min_cluster_size,
    )
    stages.cluster_frames(config)


@app.command()
def rank(
    manifest: Path = typer.Argument(..., help="Cluster manifest."),
    output: Path = typer.Option(
        Path("data/manifests/scores.parquet"),
        "--output",
        "-o",
        help="Output manifest path for aesthetic scores.",
    ),
    model_name: str = typer.Option(
        "cafeai/cafe_aesthetic",
        "--model-name",
        help="Hugging Face model to use for scoring (when --scorer hf).",
    ),
    batch_size: int = typer.Option(
        128, "--batch-size", "-b", help="Images per inference batch (hf only)."
    ),
    precision: str = typer.Option(
        "float16",
        "--precision",
        help="Computation precision for Hugging Face models.",
    ),
    device: str = typer.Option(
        None,
        "--device",
        help="Computation device override (mps, cuda, cpu). Defaults to auto.",
    ),
    scorer: str = typer.Option(
        "hf",
        "--scorer",
        help="Scoring backend: 'hf' for Hugging Face, 'charm' for local Charm checkpoint.",
        show_default=True,
    ),
    charm_checkpoint: Path = typer.Option(
        None,
        "--charm-checkpoint",
        help="Path to Charm checkpoint (.pth). Required when --scorer charm.",
    ),
    charm_dataset: str = typer.Option(
        "ava",
        "--charm-dataset",
        help="Charm training dataset tag (ava, aadb, tad66k, etc.).",
    ),
    charm_patch_selection: str = typer.Option(
        "frequency",
        "--charm-patch-selection",
        help="Patch selection strategy for Charm tokenizer.",
    ),
    charm_backbone: str = typer.Option(
        "facebook/dinov2-large",
        "--charm-backbone",
        help="Backbone identifier passed to Charm tokenizer.",
    ),
    charm_factor: float = typer.Option(
        0.5,
        "--charm-factor",
        help="Charm tokenizer downscaling factor for low-importance patches.",
    ),
    charm_scales: int = typer.Option(
        2,
        "--charm-scales",
        help="Number of multi-scale steps for Charm tokenizer.",
    ),
    charm_without_pad: bool = typer.Option(
        True,
        "--charm-without-pad/--charm-allow-pad",
        help="Whether to avoid padding/dropping tokens in Charm tokenizer.",
    ),
    charm_seed: int = typer.Option(
        0,
        "--charm-seed",
        help="Random seed for Charm tokenizer (set -1 to disable).",
    ),
) -> None:
    """Score frames with the chosen aesthetic model."""
    config = RankingConfig(
        input_manifest=manifest,
        output_manifest=output,
        model_name=model_name,
        batch_size=batch_size,
        precision=precision,
        device=device,
        scorer=scorer,
        charm_checkpoint=charm_checkpoint,
        charm_dataset=charm_dataset,
        charm_patch_selection=charm_patch_selection,
        charm_backbone=charm_backbone,
        charm_factor=charm_factor,
        charm_scales=charm_scales,
        charm_without_pad=charm_without_pad,
        charm_seed=None if charm_seed < 0 else charm_seed,
    )
    stages.rank_frames(config)


@app.command()
def select(
    manifest: Path = typer.Argument(..., help="Scores manifest."),
    output: Path = typer.Option(
        Path("data/manifests/selected.parquet"),
        "--output",
        "-o",
        help="Manifest of selected representative frames.",
    ),
    export_dir: Path = typer.Option(
        Path("data/exports"),
        "--export-dir",
        help="Directory to copy/link the selected frames into.",
    ),
    per_cluster: int = typer.Option(
        1, "--per-cluster", help="Number of frames to keep per cluster."
    ),
    copy_mode: str = typer.Option(
        "copy",
        "--copy-mode",
        help="copy, hardlink, or symlink selected frames.",
    ),
    overwrite: bool = typer.Option(
        True, "--overwrite/--no-overwrite", help="Overwrite existing exports."
    ),
) -> None:
    """Select top frames per cluster and export them."""
    config = SelectionConfig(
        input_manifest=manifest,
        output_manifest=output,
        export_dir=export_dir,
        per_cluster=per_cluster,
        copy_mode=copy_mode,
        overwrite=overwrite,
    )
    stages.select_frames(config)


@app.command("run-wizard")
def run_wizard() -> None:
    """Interactive prompt that runs the full pipeline end-to-end."""
    console.print("[bold]Pipeline Wizard[/bold] – answer a few questions to get started.")

    video_input = typer.prompt("Video file path")
    video_path = Path(video_input).expanduser()
    if not video_path.exists():
        console.print(f"[red]Video not found: {video_path}[/red]")
        raise typer.Exit(code=1)

    video_id = typer.prompt("Video ID", default=video_path.stem)
    reuse_existing = typer.confirm(
        "Reuse existing frames/embeddings if they exist?", default=False
    )
    overwrite = not reuse_existing
    extraction_mode = (
        typer.prompt("Extraction mode [standard/burst]", default="standard").strip().lower()
    )
    if extraction_mode not in {"standard", "burst"}:
        console.print("[red]Extraction mode must be 'standard' or 'burst'.[/red]")
        raise typer.Exit(code=1)
    burst_size = 6
    if extraction_mode == "burst":
        burst_size = int(typer.prompt("Burst size (frames per interval)", default="6"))
    interval = float(typer.prompt("Frame sampling interval (seconds)", default="3.0"))
    scale_width = int(typer.prompt("Scale width (pixels)", default="1920"))
    similarity_threshold = float(typer.prompt("Cluster similarity threshold (0-1)", default="0.85"))
    top_k = int(typer.prompt("Top-K neighbors for clustering", default="50"))
    per_cluster = int(typer.prompt("Frames to keep per cluster", default="1"))
    filter_enabled = typer.confirm(
        "Filter blank/blurred frames before embedding?", default=True
    )
    scorer = typer.prompt("Aesthetic scorer [hf/charm]", default="hf").strip().lower()
    device = typer.prompt("Device to use (mps/cuda/cpu)", default="mps").strip() or None

    hf_model = "cafeai/cafe_aesthetic"
    hf_batch = 128
    hf_precision = "float16"
    if scorer == "hf":
        hf_model = typer.prompt("HF model name", default=hf_model)
        hf_batch = int(typer.prompt("HF batch size", default=str(hf_batch)))
        hf_precision = typer.prompt("HF precision", default=hf_precision)

    charm_checkpoint = None
    charm_dataset = "ava"
    charm_patch_selection = "frequency"
    charm_backbone = "facebook/dinov2-large"
    charm_seed = 0

    if scorer == "charm":
        checkpoint_input = typer.prompt("Charm checkpoint path (.pth)")
        charm_checkpoint = Path(checkpoint_input).expanduser()
        if not charm_checkpoint.exists():
            console.print(f"[red]Charm checkpoint not found: {charm_checkpoint}[/red]")
            raise typer.Exit(code=1)
        charm_dataset = typer.prompt("Charm dataset tag", default=charm_dataset)
        charm_patch_selection = typer.prompt("Charm patch selection", default=charm_patch_selection)
        charm_backbone = typer.prompt("Charm backbone", default=charm_backbone)
        charm_seed = int(typer.prompt("Charm tokenizer seed (-1 for random)", default="0"))
    elif scorer != "hf":
        console.print(f"[red]Unsupported scorer '{scorer}'. Choose 'hf' or 'charm'.[/red]")
        raise typer.Exit(code=1)

    params = PipelineParams(
        video_path=video_path,
        video_id=video_id,
        reuse_existing=reuse_existing,
        overwrite_frames=overwrite,
        use_burst=(extraction_mode == "burst"),
        burst_size=burst_size,
        interval_seconds=interval,
        scale_width=scale_width,
        similarity_threshold=similarity_threshold,
        top_k=top_k,
        per_cluster=per_cluster,
        scorer=scorer,
        model_name=hf_model,
        batch_size=hf_batch,
        precision=hf_precision,
        device=device,
        charm_checkpoint=charm_checkpoint,
        charm_dataset=charm_dataset,
        charm_patch_selection=charm_patch_selection,
        charm_backbone=charm_backbone,
        charm_seed=None if charm_seed < 0 else charm_seed,
        filter_enabled=filter_enabled,
    )

    try:
        summary = run_pipeline(params)
    except Exception as exc:  # pragma: no cover - runtime safety
        console.print(f"[red]Pipeline failed: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print("\n[bold]Artifacts[/bold]:")
    for label, path in summary.items():
        console.print(f" • {label.replace('_', ' ')}: {path}")


@app.command()
def cleanup(
    video_id: str = typer.Argument(..., help="Video identifier (matches data/frames/<video_id>)."),
    selected_manifest: Optional[Path] = typer.Option(
        None,
        "--selected-manifest",
        help="Explicit path to the selected manifest. Defaults to the newest data/manifests/<video_id>-selected*.parquet.",
    ),
    frames_root: Path = typer.Option(
        Path("data/frames"),
        "--frames-root",
        help="Root directory that contains frame subfolders.",
    ),
    embeddings_path: Optional[Path] = typer.Option(
        None,
        "--embeddings-path",
        help="Path to embeddings .npy file (defaults to data/embeddings/<video_id>-dinov2-base.npy).",
    ),
    keep_embeddings: bool = typer.Option(
        False, "--keep-embeddings", help="Do not delete the embeddings file."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview deletions without removing files."
    ),
) -> None:
    """Remove non-selected frames (and optionally embeddings) to save disk space."""

    frames_dir = (frames_root / video_id).expanduser()
    manifests_dir = Path("data/manifests")

    if selected_manifest is None:
        candidates = sorted(manifests_dir.glob(f"{video_id}-selected*.parquet"))
        if not candidates:
            console.print(
                f"[red]No selected manifest found for '{video_id}'. "
                "Specify --selected-manifest explicitly.[/red]"
            )
            raise typer.Exit(code=1)
        selected_manifest = max(candidates, key=lambda p: p.stat().st_mtime)

    if embeddings_path is None:
        default_embed = Path("data/embeddings") / f"{video_id}-dinov2-base.npy"
        embeddings_path = default_embed if default_embed.exists() else None

    try:
        stats = cleanup_video(
            frames_dir=frames_dir,
            selected_manifest=selected_manifest,
            embeddings_path=embeddings_path,
            keep_embeddings=keep_embeddings,
            dry_run=dry_run,
        )
    except Exception as exc:
        console.print(f"[red]Cleanup failed: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(
        f"Removed {stats['removed_frames']} frame(s). "
        + ("Embeddings kept." if keep_embeddings else f"Embeddings removed: {stats['removed_embeddings']}.")
    )


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Entry point for the CLI when no command is supplied."""
    if ctx.invoked_subcommand is None:
        console.print(app.get_help())


if __name__ == "__main__":
    app()

