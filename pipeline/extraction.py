"""Utilities for extracting frames via ffmpeg and writing manifests."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import List

import pandas as pd
from rich.console import Console

from .config import FrameExtractionConfig

console = Console()


def run_frame_extraction(config: FrameExtractionConfig) -> None:
    """Extract frames via ffmpeg and update the manifest."""
    cfg = config.resolved()
    video_id = cfg.effective_video_id

    frames_dir = cfg.output_dir / video_id
    if frames_dir.exists():
        existing = list(frames_dir.glob(f"{video_id}_*.{cfg.image_format}"))
        if existing and not cfg.overwrite:
            raise FileExistsError(
                f"Frames already exist at {frames_dir}. Use --overwrite to regenerate."
            )
        if cfg.overwrite:
            shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    output_pattern = frames_dir / f"{video_id}_%06d.{cfg.image_format}"
    ffmpeg_cmd = _build_ffmpeg_cmd(cfg, output_pattern)

    console.log(f"Running ffmpeg for video '{video_id}'...")
    _run_command(ffmpeg_cmd)

    frame_files = sorted(frames_dir.glob(f"{video_id}_*.{cfg.image_format}"))
    if not frame_files:
        raise RuntimeError("ffmpeg produced zero frames. Check the input video and fps.")

    manifest = _build_manifest_records(cfg, frame_files)
    _write_manifest(cfg, manifest)
    console.log(
        f"Recorded {len(frame_files)} frames for video '{video_id}' at {cfg.interval_seconds}s intervals."
    )


def _build_ffmpeg_cmd(cfg: FrameExtractionConfig, output_pattern: Path) -> List[str]:
    interval = cfg.interval_seconds
    if interval <= 0:
        raise ValueError("interval_seconds must be greater than zero.")
    fps_filter = f"fps=1/{interval:.6f},scale={cfg.scale_width}:-1"

    cmd: List[str] = [
        cfg.ffmpeg_binary,
        "-hide_banner",
        "-loglevel",
        cfg.ffmpeg_loglevel,
        "-y" if cfg.overwrite else "-n",
        "-i",
        str(cfg.video_path),
        "-vf",
        fps_filter,
        "-qscale:v",
        str(cfg.quality),
        "-vsync",
        "vfr",
        str(output_pattern),
    ]
    return cmd


def _run_command(cmd: List[str]) -> None:
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:  # pragma: no cover - depends on system
        raise FileNotFoundError(
            f"Command '{cmd[0]}' not found. Ensure ffmpeg is installed."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Command failed with exit code {exc.returncode}") from exc


def _build_manifest_records(
    cfg: FrameExtractionConfig, frame_files: List[Path]
) -> pd.DataFrame:
    records = []
    base = cfg.output_dir.resolve()
    for idx, frame in enumerate(frame_files):
        timestamp = round(idx * cfg.interval_seconds, 3)
        records.append(
            {
                "video_id": cfg.effective_video_id,
                "source_video": str(cfg.video_path),
                "frame_index": idx,
                "timestamp_s": timestamp,
                "frame_path": str(frame),
                "relative_path": str(frame.relative_to(base))
                if frame.is_relative_to(base)
                else str(frame),
                "interval_seconds": cfg.interval_seconds,
                "scale_width": cfg.scale_width,
                "image_format": cfg.image_format,
            }
        )
    return pd.DataFrame.from_records(records)


def _write_manifest(cfg: FrameExtractionConfig, df: pd.DataFrame) -> None:
    manifest_path = cfg.manifest_path
    if manifest_path.exists():
        existing = pd.read_parquet(manifest_path)
        filtered = existing[existing["video_id"] != cfg.effective_video_id]
        combined = pd.concat([filtered, df], ignore_index=True)
    else:
        combined = df
    combined.sort_values(["video_id", "frame_index"], inplace=True)
    combined.reset_index(drop=True, inplace=True)
    combined.to_parquet(manifest_path, index=False)

