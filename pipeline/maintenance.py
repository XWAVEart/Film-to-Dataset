"""Utilities for cleaning up intermediate artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from rich.console import Console

console = Console()


def cleanup_video(
    frames_dir: Path,
    selected_manifest: Path,
    embeddings_path: Optional[Path],
    keep_embeddings: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    """Remove non-selected frames (and optionally embeddings) for a video."""

    frames_dir = frames_dir.resolve()
    selected_manifest = selected_manifest.resolve()

    if not selected_manifest.exists():
        raise FileNotFoundError(f"Selected manifest not found: {selected_manifest}")
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")

    selected_df = pd.read_parquet(selected_manifest)
    if "source_path" not in selected_df.columns:
        raise ValueError(
            f"'source_path' column missing from {selected_manifest}. "
            "Re-run selection to include source paths."
        )

    keep_paths = {str(Path(path).resolve()) for path in selected_df["source_path"]}
    removed_files: list[Path] = []

    for file_path in frames_dir.rglob("*"):
        if file_path.is_file():
            if str(file_path.resolve()) not in keep_paths:
                removed_files.append(file_path)

    if dry_run:
        console.log(
            f"[yellow]Dry run:[/yellow] would remove {len(removed_files)} frame(s) "
            f"from {frames_dir}."
        )
    else:
        for file_path in removed_files:
            try:
                file_path.unlink()
            except OSError as exc:  # pragma: no cover - filesystem dependent
                console.log(f"[red]Failed to delete {file_path}: {exc}[/red]")
        _prune_empty_dirs(frames_dir)

    removed_embeddings = 0
    if embeddings_path and embeddings_path.exists() and not keep_embeddings:
        if dry_run:
            console.log(
                f"[yellow]Dry run:[/yellow] would remove embeddings file {embeddings_path}."
            )
        else:
            try:
                embeddings_path.unlink()
                removed_embeddings = 1
            except OSError as exc:  # pragma: no cover
                console.log(f"[red]Failed to delete {embeddings_path}: {exc}[/red]")

    console.log(
        f"Cleanup complete. Removed {len(removed_files)} frame(s)"
        + ("" if keep_embeddings else f", embeddings removed: {removed_embeddings}")
    )

    return {
        "removed_frames": len(removed_files),
        "removed_embeddings": removed_embeddings,
    }


def _prune_empty_dirs(root: Path) -> None:
    dirs = sorted(
        [path for path in root.rglob("*") if path.is_dir()], key=lambda p: len(p.parts), reverse=True
    )
    for directory in dirs:
        try:
            next(directory.iterdir())
        except StopIteration:
            try:
                directory.rmdir()
            except OSError:
                continue

