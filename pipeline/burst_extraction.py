"""Burst-based frame extraction that keeps only the sharpest frame per interval."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import av
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from rich.console import Console
from scipy import ndimage

from .config import BurstExtractionConfig

console = Console()


def run_burst_extraction(config: BurstExtractionConfig) -> None:
    """Decode bursts of frames and keep the sharpest frame per interval."""

    cfg = config.resolved()
    video_id = cfg.effective_video_id

    if not cfg.video_path.exists():
        raise FileNotFoundError(f"Video not found: {cfg.video_path}")

    output_dir = cfg.output_dir / video_id
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    console.log(
        f"Decoding '{cfg.video_path.name}' with bursts of {cfg.burst_size} frames "
        f"every {cfg.interval_seconds}s."
    )

    container = av.open(str(cfg.video_path))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    frame_iter = _frame_generator(container, stream)
    next_sample_time: float | None = None
    records: List[dict] = []
    frame_index = 0

    while True:
        try:
            frame = next(frame_iter)
        except StopIteration:
            break

        timestamp = _frame_time_seconds(frame, stream)
        if timestamp is None:
            continue

        if next_sample_time is None:
            next_sample_time = timestamp

        if timestamp + 1e-6 < next_sample_time:
            continue

        burst = [frame]
        for _ in range(cfg.burst_size - 1):
            try:
                burst.append(next(frame_iter))
            except StopIteration:
                break

        best_frame, sharpness, best_frame_time = _select_sharpest(burst, stream)
        if best_frame is None:
            break

        image = best_frame.to_image()
        image = _scale_image(image, cfg.scale_width)

        filename = f"{video_id}_{frame_index:06d}.{cfg.image_format}"
        frame_path = output_dir / filename
        image.save(
            frame_path,
            quality=cfg.quality,
            optimize=True,
        )

        records.append(
            {
                "video_id": video_id,
                "source_video": str(cfg.video_path),
                "frame_index": frame_index,
                "timestamp_s": best_frame_time,
                "frame_path": str(frame_path),
                "relative_path": str(frame_path.relative_to(cfg.output_dir)),
                "interval_seconds": cfg.interval_seconds,
                "scale_width": cfg.scale_width,
                "image_format": cfg.image_format,
                "sharpness": sharpness,
            }
        )

        frame_index += 1
        next_sample_time += cfg.interval_seconds

        if len(burst) < cfg.burst_size:
            break

    if not records:
        raise RuntimeError("Burst extraction produced zero frames.")

    df = pd.DataFrame.from_records(records)
    df.to_parquet(cfg.manifest_path, index=False)
    console.log(
        f"Saved {len(records)} frames to {output_dir} and manifest to {cfg.manifest_path}."
    )


def _frame_generator(container: av.container.input.InputContainer, stream: av.video.stream.VideoStream):
    for packet in container.demux(stream):
        for frame in packet.decode():
            yield frame


def _frame_time_seconds(frame: av.VideoFrame, stream: av.video.stream.VideoStream) -> float | None:
    if frame.time is not None:
        return float(frame.time)
    if frame.pts is not None and stream.time_base is not None:
        return float(frame.pts * stream.time_base)
    return None


def _select_sharpest(
    frames: List[av.VideoFrame], stream: av.video.stream.VideoStream
) -> Tuple[av.VideoFrame | None, float, float]:
    best_frame = None
    best_score = -math.inf
    best_time = 0.0

    for frame in frames:
        pil_image = frame.to_image()
        pil_image = ImageOps.exif_transpose(pil_image)
        gray = pil_image.convert("L")
        arr = np.asarray(gray, dtype=np.float32)
        score = float(np.var(ndimage.laplace(arr)))
        timestamp = _frame_time_seconds(frame, stream) or 0.0

        if score > best_score:
            best_score = score
            best_frame = frame
            best_time = timestamp

    return best_frame, best_score, best_time


def _scale_image(image: Image.Image, target_width: int) -> Image.Image:
    if target_width <= 0:
        return image
    width, height = image.size
    if width <= target_width:
        return image
    ratio = target_width / float(width)
    new_height = max(1, int(height * ratio))
    return image.resize((target_width, new_height), resample=Image.BILINEAR)

