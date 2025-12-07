"""Select representative frames per cluster and export them."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from rich.console import Console

from .config import SelectionConfig

console = Console()


def run_selection(config: SelectionConfig) -> None:
    cfg = config.resolved()
    if not cfg.input_manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {cfg.input_manifest}")

    df = pd.read_parquet(cfg.input_manifest)
    required_cols = {"frame_path", "cluster_id", "aesthetic_score", "video_id"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {missing}")

    cfg.export_dir.mkdir(parents=True, exist_ok=True)
    selections = []

    grouped = df.groupby("cluster_id", sort=True)
    for cluster_id, group in grouped:
        ordered = group.sort_values(
            ["aesthetic_score", "timestamp_s"], ascending=[False, True]
        )
        subset = ordered.head(cfg.per_cluster)
        for rank, row in enumerate(subset.itertuples(), start=1):
            dest = _build_destination_path(cfg.export_dir, row.video_id, cluster_id, rank, Path(row.frame_path).suffix)
            _copy_file(Path(row.frame_path), dest, cfg.copy_mode, cfg.overwrite)
            selections.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_rank": rank,
                    "video_id": row.video_id,
                    "source_path": row.frame_path,
                    "dest_path": str(dest),
                    "timestamp_s": getattr(row, "timestamp_s", None),
                    "aesthetic_score": row.aesthetic_score,
                }
            )

    if not selections:
        console.log("[yellow]No frames selected.[/yellow]")
        return

    selected_df = pd.DataFrame(selections)
    cfg.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    selected_df.to_parquet(cfg.output_manifest, index=False)

    console.log(
        f"Exported {len(selected_df)} frames to {cfg.export_dir} "
        f"({selected_df['cluster_id'].nunique()} clusters)."
    )


def _build_destination_path(
    export_dir: Path, video_id: str, cluster_id: int, rank: int, suffix: str
) -> Path:
    video_folder = export_dir / video_id
    video_folder.mkdir(parents=True, exist_ok=True)
    filename = f"{video_id}_cluster-{cluster_id:04d}_rank-{rank}{suffix}"
    return video_folder / filename


def _copy_file(src: Path, dest: Path, mode: str, overwrite: bool) -> None:
    if dest.exists():
        if overwrite:
            dest.unlink()
        else:
            raise FileExistsError(f"Destination already exists: {dest}")

    if mode == "copy":
        shutil.copy2(src, dest)
    elif mode == "hardlink":
        if dest.exists():
            dest.unlink()
        dest.hardlink_to(src)
    elif mode == "symlink":
        dest.symlink_to(src)
    else:
        raise ValueError(f"Unsupported copy mode '{mode}'.")

