"""Embedding generation utilities using DINOv2."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rich.console import Console
from rich.progress import track
from transformers import AutoImageProcessor, AutoModel

from .config import EmbeddingConfig

console = Console()


def run_embedding_generation(config: EmbeddingConfig) -> None:
    cfg = config.resolved()
    if not cfg.input_manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {cfg.input_manifest}")

    df = pd.read_parquet(cfg.input_manifest)
    if "frame_path" not in df.columns:
        raise ValueError("Input manifest must contain a 'frame_path' column.")
    frame_paths = df["frame_path"].tolist()
    if not frame_paths:
        raise ValueError("Input manifest contains zero frames.")

    device = _resolve_device(cfg.device)
    dtype = _resolve_dtype(cfg.precision)
    dtype = _maybe_adjust_precision(device, dtype)
    model, processor = _load_model_and_processor(cfg.model_name, device, dtype)

    embeddings = _compute_embeddings(
        frame_paths, model, processor, device, dtype, cfg.batch_size
    )

    cfg.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cfg.embeddings_path, embeddings)

    enriched = df.copy()
    enriched["embedding_index"] = range(len(enriched))
    enriched["embedding_model"] = cfg.model_name
    enriched["embedding_path"] = str(cfg.embeddings_path)

    cfg.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(cfg.output_manifest, index=False)

    console.log(
        f"Saved embeddings to {cfg.embeddings_path} "
        f"and manifest to {cfg.output_manifest}."
    )


def _resolve_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _resolve_dtype(precision: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    key = precision.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported precision '{precision}'.")
    return mapping[key]


def _maybe_adjust_precision(device: torch.device, dtype: torch.dtype) -> torch.dtype:
    """Work around known MPS issues with float16/bfloat16."""
    if device.type == "mps" and dtype in {torch.float16, torch.bfloat16}:
        console.log(
            "[yellow]MPS backend is unstable with half precision. Falling back to float32.[/yellow]"
        )
        return torch.float32
    return dtype


def _load_model_and_processor(
    model_name: str, device: torch.device, dtype: torch.dtype
) -> Tuple[AutoModel, AutoImageProcessor]:
    console.log(f"Loading model '{model_name}' on device {device} ({dtype}).")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    if dtype == torch.float16:
        model = model.half()
    elif dtype == torch.bfloat16:
        model = model.to(torch.bfloat16)
    model.to(device)
    model.eval()
    return model, processor


def _compute_embeddings(
    frame_paths: List[str],
    model: AutoModel,
    processor: AutoImageProcessor,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> np.ndarray:
    batches = _batch(frame_paths, batch_size)
    outputs: List[torch.Tensor] = []

    for chunk in track(batches, description="Embedding frames"):
        images = [_load_image(path) for path in chunk]
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        if dtype == torch.float16:
            inputs = {k: v.half() if v.is_floating_point() else v for k, v in inputs.items()}
        elif dtype == torch.bfloat16:
            inputs = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in inputs.items()}
        with torch.no_grad():
            features = model(**inputs).last_hidden_state.mean(dim=1)
        features = torch.nn.functional.normalize(features, dim=1)
        outputs.append(features.cpu())

    embeddings = torch.cat(outputs, dim=0).numpy().astype(np.float32)
    return embeddings


def _load_image(path: str) -> Image.Image:
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Frame not found: {img_path}")
    return Image.open(img_path).convert("RGB")


def _batch(items: List[str], batch_size: int) -> Iterable[List[str]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    for idx in range(0, len(items), batch_size):
        yield items[idx : idx + batch_size]

