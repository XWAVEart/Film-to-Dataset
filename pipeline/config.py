"""Dataclasses and helpers for configuring pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class FrameExtractionConfig:
    """Configuration values for frame extraction."""

    video_path: Path
    interval_seconds: float = 2.0
    scale_width: int = 1920
    output_dir: Path = PROJECT_ROOT / "data" / "frames"
    manifest_path: Path = PROJECT_ROOT / "data" / "manifests" / "frames.parquet"
    overwrite: bool = False
    video_id: Optional[str] = None
    image_format: str = "jpg"
    quality: int = 2
    ffmpeg_binary: str = "ffmpeg"
    ffmpeg_loglevel: str = "error"

    def resolved(self) -> "FrameExtractionConfig":
        """Return a copy with absolute paths."""
        return FrameExtractionConfig(
            video_path=self.video_path.resolve(),
            interval_seconds=self.interval_seconds,
            scale_width=self.scale_width,
            output_dir=self.output_dir.resolve(),
            manifest_path=self.manifest_path.resolve(),
            overwrite=self.overwrite,
            video_id=self.video_id,
            image_format=self.image_format,
            quality=self.quality,
            ffmpeg_binary=self.ffmpeg_binary,
            ffmpeg_loglevel=self.ffmpeg_loglevel,
        )

    @property
    def effective_video_id(self) -> str:
        """Return video_id or fall back to the source filename stem."""
        return self.video_id or self.video_path.stem


@dataclass
class BurstExtractionConfig:
    """Config for burst-based frame extraction with sharpness selection."""

    video_path: Path
    interval_seconds: float = 3.0
    burst_size: int = 6
    output_dir: Path = PROJECT_ROOT / "data" / "frames"
    manifest_path: Path = PROJECT_ROOT / "data" / "manifests" / "frames.parquet"
    video_id: Optional[str] = None
    scale_width: int = 1920
    image_format: str = "jpg"
    quality: int = 90

    def resolved(self) -> "BurstExtractionConfig":
        return BurstExtractionConfig(
            video_path=self.video_path.resolve(),
            interval_seconds=self.interval_seconds,
            burst_size=self.burst_size,
            output_dir=self.output_dir.resolve(),
            manifest_path=self.manifest_path.resolve(),
            video_id=self.video_id,
            scale_width=self.scale_width,
            image_format=self.image_format,
            quality=self.quality,
        )

    @property
    def effective_video_id(self) -> str:
        return self.video_id or self.video_path.stem


@dataclass
class FilterConfig:
    """Configuration for low-quality frame filtering."""

    input_manifest: Path
    output_manifest: Path = PROJECT_ROOT / "data" / "manifests" / "frames-filtered.parquet"
    blank_std_threshold: float = 6.0
    dark_mean_threshold: float = 12.0
    bright_mean_threshold: float = 243.0
    blur_laplacian_threshold: float = 15.0
    analysis_width: int = 256

    def resolved(self) -> "FilterConfig":
        return FilterConfig(
            input_manifest=self.input_manifest.resolve(),
            output_manifest=self.output_manifest.resolve(),
            blank_std_threshold=self.blank_std_threshold,
            dark_mean_threshold=self.dark_mean_threshold,
            bright_mean_threshold=self.bright_mean_threshold,
            blur_laplacian_threshold=self.blur_laplacian_threshold,
            analysis_width=self.analysis_width,
        )


@dataclass
class EmbeddingConfig:
    """Configuration for embedding generation."""

    input_manifest: Path
    output_manifest: Path = PROJECT_ROOT / "data" / "manifests" / "embeddings.parquet"
    embeddings_path: Path = PROJECT_ROOT / "data" / "embeddings" / "dinov2-base.npy"
    model_name: str = "facebook/dinov2-base"
    batch_size: int = 256
    precision: str = "float16"
    device: Optional[str] = None  # "mps", "cuda", "cpu"

    def resolved(self) -> "EmbeddingConfig":
        return EmbeddingConfig(
            input_manifest=self.input_manifest.resolve(),
            output_manifest=self.output_manifest.resolve(),
            embeddings_path=self.embeddings_path.resolve(),
            model_name=self.model_name,
            batch_size=self.batch_size,
            precision=self.precision,
            device=self.device,
        )


@dataclass
class StageConfig:
    """Generic placeholder config for yet-to-be-defined stages."""

    input_manifest: Path
    output_manifest: Optional[Path] = None

    def resolved(self) -> "StageConfig":
        return StageConfig(
            input_manifest=self.input_manifest.resolve(),
            output_manifest=self.output_manifest.resolve()
            if self.output_manifest
            else None,
        )


@dataclass
class ClusterConfig:
    """Configuration for similarity clustering."""

    input_manifest: Path
    output_manifest: Path = PROJECT_ROOT / "data" / "manifests" / "clusters.parquet"
    embeddings_path: Optional[Path] = None
    similarity_threshold: float = 0.85
    top_k: int = 50
    min_cluster_size: int = 1

    def resolved(self) -> "ClusterConfig":
        return ClusterConfig(
            input_manifest=self.input_manifest.resolve(),
            output_manifest=self.output_manifest.resolve(),
            embeddings_path=self.embeddings_path.resolve()
            if self.embeddings_path
            else None,
            similarity_threshold=self.similarity_threshold,
            top_k=self.top_k,
            min_cluster_size=self.min_cluster_size,
        )


@dataclass
class RankingConfig:
    """Configuration for aesthetic scoring."""

    input_manifest: Path
    output_manifest: Path = PROJECT_ROOT / "data" / "manifests" / "scores.parquet"
    model_name: str = "cafeai/cafe_aesthetic"
    batch_size: int = 128
    precision: str = "float16"
    device: Optional[str] = None
    scorer: str = "hf"  # 'hf' or 'charm'
    charm_checkpoint: Optional[Path] = None
    charm_dataset: str = "ava"
    charm_patch_selection: str = "frequency"
    charm_backbone: str = "facebook/dinov2-large"
    charm_factor: float = 0.5
    charm_scales: int = 2
    charm_without_pad: bool = True
    charm_seed: Optional[int] = 0

    def resolved(self) -> "RankingConfig":
        return RankingConfig(
            input_manifest=self.input_manifest.resolve(),
            output_manifest=self.output_manifest.resolve(),
            model_name=self.model_name,
            batch_size=self.batch_size,
            precision=self.precision,
            device=self.device,
            scorer=self.scorer,
            charm_checkpoint=self.charm_checkpoint.resolve()
            if self.charm_checkpoint
            else None,
            charm_dataset=self.charm_dataset,
            charm_patch_selection=self.charm_patch_selection,
            charm_backbone=self.charm_backbone,
            charm_factor=self.charm_factor,
            charm_scales=self.charm_scales,
            charm_without_pad=self.charm_without_pad,
            charm_seed=self.charm_seed,
        )


@dataclass
class SelectionConfig:
    """Configuration for selecting top frames per cluster."""

    input_manifest: Path
    output_manifest: Path = PROJECT_ROOT / "data" / "manifests" / "selected.parquet"
    export_dir: Path = PROJECT_ROOT / "data" / "exports"
    per_cluster: int = 1
    copy_mode: Literal["copy", "hardlink", "symlink"] = "copy"
    overwrite: bool = True

    def resolved(self) -> "SelectionConfig":
        return SelectionConfig(
            input_manifest=self.input_manifest.resolve(),
            output_manifest=self.output_manifest.resolve(),
            export_dir=self.export_dir.resolve(),
            per_cluster=self.per_cluster,
            copy_mode=self.copy_mode,
            overwrite=self.overwrite,
        )

