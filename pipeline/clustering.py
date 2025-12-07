"""Similarity clustering using FAISS + union-find."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np
import pandas as pd
from rich.console import Console

from .config import ClusterConfig

console = Console()


def run_similarity_clustering(config: ClusterConfig) -> None:
    cfg = config.resolved()
    if not cfg.input_manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {cfg.input_manifest}")

    df = pd.read_parquet(cfg.input_manifest)
    if df.empty:
        raise ValueError("Input manifest contains zero rows.")

    embed_path = _resolve_embeddings_path(df, cfg.embeddings_path)
    embeddings = np.load(embed_path)
    if embeddings.shape[0] != len(df):
        raise ValueError(
            f"Embedding rows ({embeddings.shape[0]}) do not match manifest rows ({len(df)})."
        )

    embeddings = embeddings.astype(np.float32, copy=False)
    embeddings = _ensure_normalized(embeddings)

    top_k = max(2, min(cfg.top_k, embeddings.shape[0]))
    console.log(
        f"Clustering {embeddings.shape[0]} frames "
        f"(threshold={cfg.similarity_threshold}, top_k={top_k})."
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    similarities, neighbors = index.search(embeddings, top_k)

    dsu = _DisjointSet(len(embeddings))
    threshold = cfg.similarity_threshold
    for i in range(len(embeddings)):
        for sim, j in zip(similarities[i], neighbors[i]):
            j = int(j)
            if i == j:
                continue
            if sim >= threshold:
                dsu.union(i, j)

    cluster_ids = dsu.labels()
    cluster_ids = _enforce_min_cluster_size(cluster_ids, cfg.min_cluster_size)
    cluster_ids = _reindex_clusters(cluster_ids)

    counts = Counter(cluster_ids)
    cluster_sizes = [counts[cid] for cid in cluster_ids]

    enriched = df.copy()
    enriched["cluster_id"] = cluster_ids
    enriched["cluster_size"] = cluster_sizes
    enriched["clusters_threshold"] = cfg.similarity_threshold
    enriched["clusters_top_k"] = top_k
    enriched["clusters_embeddings_path"] = str(embed_path)

    cfg.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(cfg.output_manifest, index=False)

    console.log(
        f"Wrote clusters for {len(df)} frames to {cfg.output_manifest} "
        f"(clusters={len(counts)})."
    )


def _resolve_embeddings_path(df: pd.DataFrame, override: Optional[Path]) -> Path:
    if override:
        if not override.exists():
            raise FileNotFoundError(f"Embeddings file not found: {override}")
        return override
    if "embedding_path" not in df.columns:
        raise ValueError(
            "Manifest is missing 'embedding_path'. Provide --embeddings-path."
        )
    paths = df["embedding_path"].dropna().unique()
    if len(paths) != 1:
        raise ValueError(
            "Manifest references multiple embedding files. "
            "Pass --embeddings-path to select one."
        )
    embed_path = Path(paths[0])
    if not embed_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embed_path}")
    return embed_path


def _ensure_normalized(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embeddings contain zero vectors; cannot normalize.")
    normalized = embeddings / norms
    return normalized


class _DisjointSet:
    """Union-find with path compression."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            self.parent[root_a] = root_b
        elif self.rank[root_a] > self.rank[root_b]:
            self.parent[root_b] = root_a
        else:
            self.parent[root_b] = root_a
            self.rank[root_a] += 1

    def labels(self) -> List[int]:
        return [self.find(i) for i in range(len(self.parent))]


def _enforce_min_cluster_size(cluster_ids: List[int], min_size: int) -> List[int]:
    if min_size <= 1:
        return cluster_ids
    counts = Counter(cluster_ids)
    small_clusters = {cid for cid, cnt in counts.items() if cnt < min_size}
    if not small_clusters:
        return cluster_ids
    next_id = max(cluster_ids) + 1
    adjusted = cluster_ids[:]
    for idx, cid in enumerate(cluster_ids):
        if cid in small_clusters:
            adjusted[idx] = next_id
            next_id += 1
    return adjusted


def _reindex_clusters(cluster_ids: List[int]) -> List[int]:
    mapping: Dict[int, int] = {}
    next_id = 0
    reindexed = []
    for cid in cluster_ids:
        if cid not in mapping:
            mapping[cid] = next_id
            next_id += 1
        reindexed.append(mapping[cid])
    return reindexed

