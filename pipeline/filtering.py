"""Utilities for filtering low-quality frames before embedding."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from rich.console import Console
from rich.progress import track

try:  # pragma: no cover - import check
    from scipy import ndimage
except ImportError as exc:  # pragma: no cover - environment guard
    raise ImportError(
        "Frame filtering requires scipy. Please install it via `pip install scipy`."
    ) from exc

from .config import FilterConfig

console = Console()


def run_frame_filter(config: FilterConfig) -> None:
    """Filter blank or blurry frames based on simple statistics."""

    cfg = config.resolved()
    if not cfg.input_manifest.exists():
        raise FileNotFoundError(f"Input manifest not found: {cfg.input_manifest}")

    df = pd.read_parquet(cfg.input_manifest)
    if df.empty:
        console.log("Input manifest contains no frames; skipping filtering.")
        df.to_parquet(cfg.output_manifest, index=False)
        return

    keep_flags = []
    drop_reasons: Counter[str] = Counter()
    total = len(df)

    console.log(
        "Filtering frames (blank std < "
        f"{cfg.blank_std_threshold}, blur var < {cfg.blur_laplacian_threshold})…"
    )
    for _, row in track(
        df.iterrows(), total=total, description="Analyzing frames", transient=True
    ):
        frame_path = Path(row["frame_path"])
        keep, reason = _evaluate_frame(frame_path, cfg)
        keep_flags.append(keep)
        if not keep and reason:
            drop_reasons[reason] += 1

    filtered_df = df[keep_flags].reset_index(drop=True)
    if filtered_df.empty:
        raise RuntimeError(
            "All frames were filtered out. Consider relaxing the blank/blur thresholds."
        )

    filtered_df.to_parquet(cfg.output_manifest, index=False)

    kept = len(filtered_df)
    console.log(
        f"Kept {kept}/{total} frames after filtering. "
        f"Removed {total - kept} frame(s)."
    )
    if drop_reasons:
        for reason, count in drop_reasons.items():
            console.log(f" • {reason}: {count}")


def _evaluate_frame(path: Path, cfg: FilterConfig) -> Tuple[bool, str | None]:
    if not path.exists():
        return False, "missing_file"
    try:
        gray = _load_grayscale(path, cfg.analysis_width)
    except Exception as exc:
        console.log(f"[yellow]Warning:[/yellow] failed to load {path}: {exc}")
        return False, "load_error"

    mean = float(np.mean(gray))
    std = float(np.std(gray))
    lap_var = float(np.var(ndimage.laplace(gray)))

    if std < cfg.blank_std_threshold or mean < cfg.dark_mean_threshold or mean > cfg.bright_mean_threshold:
        return False, "low_contrast"
    if lap_var < cfg.blur_laplacian_threshold:
        return False, "blur"
    return True, None


def _load_grayscale(path: Path, target_width: int) -> np.ndarray:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("L")
        width, height = img.size
        if target_width > 0 and width > target_width:
            ratio = target_width / float(width)
            new_width = target_width
            new_height = max(1, int(height * ratio))
            img = img.resize((new_width, new_height), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)

