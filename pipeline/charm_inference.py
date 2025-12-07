"""Charm aesthetic scoring integration."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.serialization import safe_globals

try:  # Optional dependency; older installs may lack Dinov2Layer
    from transformers.models.dinov2.modeling_dinov2 import Dinov2Layer  # type: ignore
except Exception:  # pragma: no cover - best-effort guard
    Dinov2Layer = None

THIRD_PARTY_CHARM_DIR = Path(__file__).resolve().parent.parent / "third_party" / "charm"
USER_SITE = Path.home() / "Library" / "Python" / "3.10" / "lib" / "python" / "site-packages"


def _ensure_paths() -> None:
    """Ensure Charm deps are importable."""
    if THIRD_PARTY_CHARM_DIR.exists():
        path_str = str(THIRD_PARTY_CHARM_DIR)
        if path_str not in sys.path:
            sys.path.append(path_str)
    if USER_SITE.exists():
        path_str = str(USER_SITE)
        if path_str not in sys.path:
            sys.path.append(path_str)


class CharmTokenizerNotFound(RuntimeError):
    """Raised when Charm-tokenizer package is missing."""


def _import_charm_modules():
    _ensure_paths()
    try:
        from Charm_tokenizer.ImageProcessor import Charm_Tokenizer  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on user install
        raise CharmTokenizerNotFound(
            "Charm_tokenizer is not installed. Run `pip install Charm-tokenizer`."
        ) from exc

    return Charm_Tokenizer


def _load_charm_model(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    _ensure_paths()
    import model as charm_model  # type: ignore

    with safe_globals([charm_model.Model]):
        data = torch.load(
            checkpoint, map_location=device, weights_only=False  # type: ignore[arg-type]
        )
    model = data["model_state_dict"] if isinstance(data, dict) else data
    model = model.to(device)
    model.eval()
    if Dinov2Layer is not None:
        identity = torch.nn.Identity()
        for module in model.modules():
            if isinstance(module, Dinov2Layer) and not hasattr(module, "drop_path"):
                module.drop_path = identity  # type: ignore[attr-defined]
    return model


class CharmScorer:
    """Wraps Charm tokenizer + model for local checkpoint inference."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        dataset: str = "ava",
        backbone: str = "facebook/dinov2-large",
        patch_selection: str = "frequency",
        factor: float = 0.5,
        scales: int = 2,
        without_pad: bool = True,
        seed: Optional[int] = 0,
        device: Optional[str] = None,
    ) -> None:
        device_str = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device_str)
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        Charm_Tokenizer = _import_charm_modules()
        self.tokenizer = Charm_Tokenizer(
            patch_selection=patch_selection,
            training_dataset=dataset,
            backbone=backbone,
            factor=factor,
            scales=scales,
            without_pad_or_dropping=without_pad,
        )
        self.dataset = dataset
        self.model = _load_charm_model(checkpoint, self.device)

    def score(self, image_path: str | Path) -> float:
        tokens, pos_embed, mask = self.tokenizer.preprocess(str(image_path))
        tokens = self._to_device(tokens)
        pos_embed = self._to_device(pos_embed)
        mask = self._to_device(mask) if mask.numel() else mask

        with torch.no_grad():
            prediction = self.model(
                tokens.unsqueeze(0),
                pos_embed.unsqueeze(0),
                mask.unsqueeze(0) if mask.numel() else mask,
            )

        if self.dataset in {"ava", "para"}:
            score_values = (
                torch.arange(1, 5.5, step=0.5, dtype=torch.float32, device=self.device)
                if self.dataset == "para"
                else torch.arange(1, 11, dtype=torch.float32, device=self.device)
            )
            final_score = torch.sum(prediction * score_values, dim=-1)
        else:
            final_score = prediction.squeeze()
        return float(final_score.detach().cpu().item())

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(self.device) if isinstance(tensor, torch.Tensor) else tensor

