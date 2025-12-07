"""Stage entry points for the pipeline (currently placeholders)."""

from __future__ import annotations

from rich.console import Console

from .config import (
    BurstExtractionConfig,
    ClusterConfig,
    EmbeddingConfig,
    FilterConfig,
    FrameExtractionConfig,
    RankingConfig,
    SelectionConfig,
    StageConfig,
)
from .burst_extraction import run_burst_extraction
from .clustering import run_similarity_clustering
from .embeddings import run_embedding_generation
from .extraction import run_frame_extraction
from .filtering import run_frame_filter
from .ranking import run_aesthetic_ranking
from .selection import run_selection

console = Console()


def extract_frames(config: FrameExtractionConfig) -> None:
    """Validate inputs and stub out the ffmpeg extraction step."""
    resolved = config.resolved()
    if not resolved.video_path.exists():
        raise FileNotFoundError(f"Video not found: {resolved.video_path}")

    run_frame_extraction(resolved)


def extract_burst(config: BurstExtractionConfig) -> None:
    """Extract bursts of frames and keep only the sharpest per interval."""
    run_burst_extraction(config.resolved())


def filter_frames(config: FilterConfig) -> None:
    """Filter out blank or blurry frames before embedding."""
    run_frame_filter(config.resolved())


def embed_frames(config: EmbeddingConfig) -> None:
    """Generate embeddings for extracted frames."""
    run_embedding_generation(config.resolved())


def cluster_frames(config: ClusterConfig) -> None:
    """Group similar frames into clusters."""
    run_similarity_clustering(config.resolved())


def rank_frames(config: RankingConfig) -> None:
    """Score frames with an aesthetic model."""
    run_aesthetic_ranking(config.resolved())


def select_frames(config: SelectionConfig) -> None:
    """Select top frames per cluster and export copies."""
    run_selection(config.resolved())


def _log_not_implemented(stage_name: str, config: StageConfig) -> None:
    resolved = config.resolved()
    console.log(f"[yellow]{stage_name}[/yellow] is not implemented yet.", emoji="⚠️")
    console.log(
        {
            "input_manifest": str(resolved.input_manifest),
            "output_manifest": str(resolved.output_manifest)
            if resolved.output_manifest
            else None,
        }
    )

