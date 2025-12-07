"""Aesthetic scoring using Hugging Face image classification models."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rich.console import Console
from rich.progress import track
from transformers import AutoImageProcessor, AutoModelForImageClassification

from .config import RankingConfig
from .charm_inference import CharmScorer, CharmTokenizerNotFound

console = Console()


def run_aesthetic_ranking(config: RankingConfig) -> None:
    cfg = config.resolved()
    if not cfg.input_manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {cfg.input_manifest}")

    df = pd.read_parquet(cfg.input_manifest)
    if df.empty:
        raise ValueError("Input manifest contains zero rows.")

    if "frame_path" not in df.columns:
        raise ValueError("Manifest must contain 'frame_path'.")
    if "cluster_id" not in df.columns:
        console.log(
            "[yellow]Warning:[/yellow] manifest lacks 'cluster_id'; scoring without grouping."
        )

    frame_paths = df["frame_path"].tolist()
    if cfg.scorer == "charm":
        enriched = _score_with_charm(cfg, df, frame_paths)
    else:
        enriched = _score_with_hf(cfg, df, frame_paths)

    cfg.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(cfg.output_manifest, index=False)

    console.log(
        f"Scored {len(df)} frames with "
        f"'{enriched['aesthetic_model'].iloc[0] if not enriched.empty else cfg.model_name}'. "
        f"Saved manifest to {cfg.output_manifest}."
    )


def _score_with_hf(
    cfg: RankingConfig, df: pd.DataFrame, frame_paths: List[str]
) -> pd.DataFrame:
    device = _resolve_device(cfg.device)
    dtype = _resolve_dtype(cfg.precision)
    model, processor = _load_model(cfg.model_name, device, dtype)
    scores = _score_images(
        frame_paths, model, processor, device, dtype, cfg.batch_size
    )
    enriched = df.copy()
    enriched["aesthetic_score"] = scores
    enriched["aesthetic_model"] = cfg.model_name
    enriched["aesthetic_device"] = str(device)
    return enriched


def _score_with_charm(
    cfg: RankingConfig, df: pd.DataFrame, frame_paths: List[str]
) -> pd.DataFrame:
    if not cfg.charm_checkpoint:
        raise ValueError(
            "Charm scoring requires --charm-checkpoint pointing to a local .pth file."
        )
    try:
        scorer = CharmScorer(
            checkpoint=cfg.charm_checkpoint,
            dataset=cfg.charm_dataset,
            backbone=cfg.charm_backbone,
            patch_selection=cfg.charm_patch_selection,
            factor=cfg.charm_factor,
            scales=cfg.charm_scales,
            without_pad=cfg.charm_without_pad,
            seed=cfg.charm_seed,
            device=cfg.device,
        )
    except CharmTokenizerNotFound as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "Charm scoring selected but Charm-tokenizer is not installed. "
            "Install it with `pip install Charm-tokenizer` and retry."
        ) from exc

    scores: List[float] = []
    for path in track(frame_paths, description="Scoring aesthetics (Charm)"):
        scores.append(scorer.score(path))

    enriched = df.copy()
    enriched["aesthetic_score"] = scores
    enriched["aesthetic_model"] = f"Charm/{cfg.charm_dataset}"
    enriched["aesthetic_device"] = str(scorer.device)
    return enriched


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
    dtype = mapping[key]
    # MPS struggles with bf16/float16, fall back to float32.
    if torch.backends.mps.is_available() and dtype in {torch.float16, torch.bfloat16}:
        console.log(
            "[yellow]MPS backend is unstable with half precision. Falling back to float32.[/yellow]"
        )
        return torch.float32
    return dtype


def _load_model(
    model_name: str, device: torch.device, dtype: torch.dtype
) -> Tuple[AutoModelForImageClassification, AutoImageProcessor]:
    console.log(f"Loading aesthetic model '{model_name}' on {device} ({dtype}).")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    if dtype == torch.float16:
        model = model.half()
    elif dtype == torch.bfloat16:
        model = model.to(torch.bfloat16)
    model.to(device)
    model.eval()
    return model, processor


def _score_images(
    frame_paths: List[str],
    model: AutoModelForImageClassification,
    processor: AutoImageProcessor,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> List[float]:
    batches = _batch(frame_paths, batch_size)
    scores: List[float] = []
    for chunk in track(batches, description="Scoring aesthetics"):
        images = [_load_image(path) for path in chunk]
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        if dtype == torch.float16:
            inputs = {k: v.half() if v.is_floating_point() else v for k, v in inputs.items()}
        elif dtype == torch.bfloat16:
            inputs = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        logits = outputs.logits
        if logits.ndim == 1:
            batch_scores = logits.detach().cpu().tolist()
        else:
            batch_scores = logits[..., 0].detach().cpu().tolist()
        scores.extend(batch_scores)
    return scores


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

