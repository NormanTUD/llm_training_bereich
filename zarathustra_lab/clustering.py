from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .activations import load_activation
from .config import Config
from .stats import load_pca_coords, load_stats, split_indices
from .utils import (
    chunk_ranges,
    coverage_fraction,
    effective_sample_size,
    ensure_dir,
    entropy_from_counts,
    percentile_rank,
    read_json,
    write_json,
)


HASH_BYTES = 16


def _hash_rows(rows: np.ndarray) -> np.ndarray:
    """Stable 128-bit hash of each uint16 row."""
    rows = np.ascontiguousarray(rows.astype("<u2", copy=False))
    out = np.empty(rows.shape[0], dtype=f"S{HASH_BYTES}")
    for i, row in enumerate(rows):
        out[i] = hashlib.blake2b(row.tobytes(), digest_size=HASH_BYTES).digest()
    return out


def _hash_codes(codes: np.ndarray) -> np.ndarray:
    return _hash_rows(codes.astype(np.uint16, copy=False))


def _bin_rows(X: np.ndarray, low: np.ndarray, high: np.ndarray, n_bins: int):
    width = high - low
    width = np.where(width < 1e-8, 1e-8, width)
    u = (X - low[None, :]) / width[None, :]
    b = np.floor(u * n_bins).astype(np.int32)
    b = np.clip(b, 0, n_bins - 1)
    center = low[None, :] + (b.astype(np.float32) + 0.5) * (width / n_bins)[None, :]
    return b.astype(np.uint16), center.astype(np.float32), u


def _cell_stats(
    cell_ids: np.ndarray,
    cell_dists: np.ndarray,
    n_cells: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(cell_ids, kind="stable")
    sorted_ids = cell_ids[order]
    sorted_d = cell_dists[order].astype(np.float32)
    offsets = np.searchsorted(sorted_ids, np.arange(n_cells + 1, dtype=np.int64))
    counts = np.diff(offsets).astype(np.int64)
    return counts, offsets, sorted_d


def _p_cell_for(
    cell_id: int,
    dist: float,
    counts: np.ndarray,
    offsets: np.ndarray,
    sorted_d: np.ndarray,
) -> float:
    if cell_id < 0 or cell_id >= counts.size:
        return 1.0
    start, end = int(offsets[cell_id]), int(offsets[cell_id + 1])
    if end <= start:
        return 1.0
    return float(np.searchsorted(sorted_d[start:end], dist, side="right")) / float(end - start)


def _top_clusters(counts: np.ndarray, k: int = 20) -> List[Dict[str, Any]]:
    if counts.size == 0:
        return []
    k = min(k, counts.size)
    order = np.argsort(counts)[::-1][:k]
    total = float(counts.sum())
    return [
        {
            "cluster_id": int(i),
            "count": int(counts[i]),
            "fraction": float(counts[i] / total) if total else 0.0,
        }
        for i in order
    ]


def _standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std = np.where(std < 1e-8, 1.0, std)
    return (X - mean[None, :]) / std[None, :]


def _kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=np.float32)
    centers[0] = X[rng.integers(0, n)]
    d2 = np.square(X - centers[0], dtype=np.float64).sum(axis=1)
    for i in range(1, k):
        total = float(d2.sum())
        if total <= 0:
            idx = int(rng.integers(0, n))
        else:
            probs = d2 / total
            idx = int(rng.choice(n, p=probs))
        centers[i] = X[idx]
        new_d2 = np.square(X - centers[i], dtype=np.float64).sum(axis=1)
        d2 = np.minimum(d2, new_d2)
    return centers


def _kmeans_assign(X: np.ndarray, centers: np.ndarray, chunk_size: int = 2048):
    n = X.shape[0]
    labels = np.empty(n, dtype=np.int32)
    dists = np.empty(n, dtype=np.float32)
    c_norm = np.square(centers, dtype=np.float64).sum(axis=1)
    for start, end in chunk_ranges(n, chunk_size):
        block = X[start:end]
        d2 = (
            np.square(block, dtype=np.float64).sum(axis=1)[:, None]
            + c_norm[None, :]
            - 2.0 * (block @ centers.T)
        )
        np.maximum(d2, 0.0, out=d2)
        idx = np.argmin(d2, axis=1)
        labels[start:end] = idx
        dists[start:end] = np.sqrt(d2[np.arange(end - start), idx]).astype(np.float32)
    return labels, dists


def kmeans_fit(
    X: np.ndarray,
    k: int,
    iterations: int,
    rng: np.random.Generator,
    log=None,
) -> np.ndarray:
    n, d = X.shape
    k = min(k, n)
    centers = _kmeans_pp_init(X, k, rng)
    for it in range(iterations):
        labels, _ = _kmeans_assign(X, centers, chunk_size=4096)
        new_centers = centers.copy()
        for ci in range(k):
            mask = labels == ci
            if mask.any():
                new_centers[ci] = X[mask].mean(axis=0)
            else:
                new_centers[ci] = X[int(rng.integers(0, n))]
        shift = float(np.sqrt(np.square(new_centers - centers).sum(axis=1)).mean())
        centers = new_centers
        if log is not None and (it == 0 or it == iterations - 1):
            log(f"k-means: iter {it + 1}/{iterations}, shift={shift:.5f}")
        if shift < 1e-4:
            break
    return centers.astype(np.float32)


@dataclass
class ClusterQuery:
    cluster_id: int
    cell_key: str
    coverage: bool
    cell_count: int
    cell_fraction: float
    dist_to_center: float
    p_cell: float
    bins: List[int]
    cell_center: List[float]
    extra: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "cell_key": self.cell_key,
            "coverage": self.coverage,
            "cell_count": self.cell_count,
            "cell_fraction": self.cell_fraction,
            "dist_to_center": self.dist_to_center,
            "p_cell": self.p_cell,
            "bins": self.bins,
            "cell_center": self.cell_center,
            **self.extra,
        }


class ClusterModel:
    def __init__(self, meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> None:
        self.meta = meta
        self.arrays = arrays
        self.mode = str(meta["mode"])
        self.space = str(meta["space"])
        self.layer = int(meta["layer"])
        self.n_bins = int(meta.get("n_bins", 0))
        self.n_clusters = int(meta["n_clusters"])
        self.cell_counts = arrays["cell_counts"]
        self.cell_offsets = arrays["cell_offsets"]
        self.cell_dists_sorted = arrays["cell_dists_sorted"]
        self.cell_ids_train = arrays["cell_ids_train"]
        self.cell_dists_train = arrays["cell_dists_train"]
        self.cell_keys = arrays.get("cell_keys")
        self.key_to_index = {}
        if self.cell_keys is not None:
            for i, key in enumerate(self.cell_keys.tolist()):
                self.key_to_index[bytes(key)] = i
        self.bin_low = arrays.get("bin_low")
        self.bin_high = arrays.get("bin_high")
        self.grid_dims = int(meta.get("grid_dims", 0))
        self.pca_mean = arrays.get("pca_mean")
        self.pca_components = arrays.get("pca_components")
        self.centers = arrays.get("centers")
        self.kmeans_mean = arrays.get("kmeans_mean")
        self.kmeans_std = arrays.get("kmeans_std")
        self.codebooks = [
            arrays[f"codebook_{i}"] for i in range(int(meta.get("pq_blocks", 0)))
        ]

    # ---------------------------------------------------------------- save
    def save(self, prefix: str | Path) -> None:
        prefix = Path(prefix)
        ensure_dir(prefix.parent)
        np.savez_compressed(str(prefix) + ".npz", **self.arrays)
        write_json(str(prefix) + ".json", self.meta)

    @classmethod
    def load(cls, prefix: str | Path) -> "ClusterModel":
        prefix = Path(prefix)
        meta = read_json(str(prefix) + ".json", default={})
        data = np.load(str(prefix) + ".npz", allow_pickle=False)
        arrays = {k: data[k] for k in data.files}
        return cls(meta, arrays)

    # --------------------------------------------------------------- query
    def _project_pca(self, x: np.ndarray) -> np.ndarray:
        if self.pca_mean is None or self.pca_components is None:
            return np.zeros(0, dtype=np.float32)
        return ((x - self.pca_mean) @ self.pca_components).astype(np.float32)

    def _lookup_grid(self, bins: np.ndarray, center: np.ndarray, dist: float) -> ClusterQuery:
        key = bytes(_hash_rows(bins[None, :])[0])
        cid = self.key_to_index.get(key, -1)
        if cid < 0:
            return ClusterQuery(
                cluster_id=-1,
                cell_key=key.hex(),
                coverage=False,
                cell_count=0,
                cell_fraction=0.0,
                dist_to_center=float(dist),
                p_cell=1.0,
                bins=[int(v) for v in bins],
                cell_center=[float(v) for v in center[:16]],
                extra={},
            )
        count = int(self.cell_counts[cid])
        return ClusterQuery(
            cluster_id=int(cid),
            cell_key=key.hex(),
            coverage=count > 0,
            cell_count=count,
            cell_fraction=float(count / max(1, self.cell_counts.sum())),
            dist_to_center=float(dist),
            p_cell=_p_cell_for(cid, dist, self.cell_counts, self.cell_offsets, self.cell_dists_sorted),
            bins=[int(v) for v in bins],
            cell_center=[float(v) for v in center[:16]],
            extra={},
        )

    def assign(self, x: np.ndarray, x_pca: Optional[np.ndarray] = None) -> ClusterQuery:
        x = np.asarray(x, dtype=np.float32)
        if self.mode in {"full", "pca"}:
            if self.mode == "pca":
                if x_pca is None:
                    x_pca = self._project_pca(x)
                z = x_pca[: self.grid_dims]
            else:
                z = x
            bins, center, _ = _bin_rows(
                z[None, :], self.bin_low, self.bin_high, self.n_bins
            )
            dist = float(np.linalg.norm(z - center[0]))
            return self._lookup_grid(bins[0], center[0], dist)

        if self.mode == "pq":
            xz = (x - self.kmeans_mean) / np.where(self.kmeans_std < 1e-8, 1.0, self.kmeans_std)
            codes: List[int] = []
            center_parts: List[np.ndarray] = []
            for bi, cb in enumerate(self.codebooks):
                start, end = self.meta["block_dims"][bi]
                block = xz[start:end]
                d2 = np.square(cb - block[None, :], dtype=np.float64).sum(axis=1)
                ci = int(np.argmin(d2))
                codes.append(ci)
                center_parts.append(cb[ci])
            center = np.concatenate(center_parts)
            codes_arr = np.asarray(codes, dtype=np.uint16)
            key = bytes(_hash_codes(codes_arr[None, :])[0])
            cid = self.key_to_index.get(key, -1)
            dist = float(np.linalg.norm(xz - center))
            if cid < 0:
                return ClusterQuery(
                    cluster_id=-1,
                    cell_key=key.hex(),
                    coverage=False,
                    cell_count=0,
                    cell_fraction=0.0,
                    dist_to_center=dist,
                    p_cell=1.0,
                    bins=[],
                    cell_center=[float(v) for v in center[:16]],
                    extra={"pq_codes": codes},
                )
            count = int(self.cell_counts[cid])
            return ClusterQuery(
                cluster_id=int(cid),
                cell_key=key.hex(),
                coverage=count > 0,
                cell_count=count,
                cell_fraction=float(count / max(1, self.cell_counts.sum())),
                dist_to_center=dist,
                p_cell=_p_cell_for(cid, dist, self.cell_counts, self.cell_offsets, self.cell_dists_sorted),
                bins=[],
                cell_center=[float(v) for v in center[:16]],
                extra={"pq_codes": codes},
            )

        if self.mode == "kmeans":
            if x_pca is None:
                x_pca = self._project_pca(x)
            if int(self.meta.get("kmeans_dims", 0)) > 0:
                z = x_pca[: int(self.meta["kmeans_dims"])]
            else:
                z = x
            z = (z - self.kmeans_mean) / np.where(self.kmeans_std < 1e-8, 1.0, self.kmeans_std)
            d2 = np.square(self.centers - z[None, :], dtype=np.float64).sum(axis=1)
            cid = int(np.argmin(d2))
            dist = float(math.sqrt(max(0.0, float(d2[cid]))))
            count = int(self.cell_counts[cid])
            return ClusterQuery(
                cluster_id=cid,
                cell_key=f"km:{cid}",
                coverage=count > 0,
                cell_count=count,
                cell_fraction=float(count / max(1, self.cell_counts.sum())),
                dist_to_center=dist,
                p_cell=_p_cell_for(cid, dist, self.cell_counts, self.cell_offsets, self.cell_dists_sorted),
                bins=[],
                cell_center=[float(v) for v in self.centers[cid][:16]],
                extra={},
            )

        raise ValueError(f"Unbekannter Cluster-Modus: {self.mode}")

    # ------------------------------------------------------------- summary
    def summary(self, top_k: int = 20) -> Dict[str, Any]:
        total = float(self.cell_counts.sum()) if self.cell_counts.size else 0.0
        h, eff = entropy_from_counts(self.cell_counts)
        return {
            "mode": self.mode,
            "space": self.space,
            "layer": self.layer,
            "n_bins": self.n_bins,
            "n_clusters": self.n_clusters,
            "n_clusters_effective": eff,
            "entropy": h,
            "n_train": int(total),
            "top_clusters": _top_clusters(self.cell_counts, top_k),
            "coverage_90": coverage_fraction(self.cell_counts, 0.9),
            "coverage_50": coverage_fraction(self.cell_counts, 0.5),
            "grid_dims": self.grid_dims,
            "knn": self.meta.get("knn", {}),
        }


def _cluster_key(
    config: Config,
    stats_index: Dict[str, Any],
    space: str,
    layer: int,
    mode: str,
    n_bins: int,
) -> str:
    payload = {
        "stats": stats_index.get("fingerprint", ""),
        "space": space,
        "layer": layer,
        "mode": mode,
        "n_bins": 0 if mode in {"pq", "kmeans"} else n_bins,
        "pca_grid_dims": config.clustering.pca_grid_dims,
        "pq_blocks": config.clustering.pq_blocks,
        "pq_codebook_size": config.clustering.pq_codebook_size,
        "kmeans_clusters": config.clustering.kmeans_clusters,
        "kmeans_dims": config.clustering.kmeans_dims,
        "kmeans_iterations": config.clustering.kmeans_iterations,
        "kmeans_sample": config.clustering.kmeans_sample,
        "bin_low_q": config.clustering.bin_low_q,
        "bin_high_q": config.clustering.bin_high_q,
        "seed": config.clustering.seed,
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def cluster_prefix(config: Config, space: str, layer: int, key: str) -> Path:
    return ensure_dir(Path(config.data.run_dir) / "clusters") / f"{space}_L{layer}__{key}"


def _prepare_pca_bins(
    pca_coords: np.ndarray,
    train_idx: np.ndarray,
    dims: int,
    low_q: float,
    high_q: float,
) -> Tuple[np.ndarray, np.ndarray]:
    dims = min(dims, pca_coords.shape[1])
    sample_idx = train_idx
    if len(sample_idx) > 50000:
        rng = np.random.default_rng(123)
        sample_idx = rng.choice(sample_idx, size=50000, replace=False)
    block = np.asarray(pca_coords[sample_idx, :dims], dtype=np.float32)
    low = np.percentile(block, low_q, axis=0).astype(np.float32)
    high = np.percentile(block, high_q, axis=0).astype(np.float32)
    span = high - low
    span[span < 1e-8] = 1e-8
    high = low + span
    return low, high


def build_full_grid(
    config: Config,
    space: str,
    layer: int,
    stats: Dict[str, Any],
    train_idx: np.ndarray,
    log=print,
) -> ClusterModel:
    X = load_activation(config, space, layer, mmap_mode="r")
    n_bins = int(config.clustering.n_bins)
    low = stats["q_low"].astype(np.float32)
    high = stats["q_high"].astype(np.float32)
    keys: List[bytes] = []
    dists: List[np.ndarray] = []
    chunk_size = 2048 if X.shape[1] > 512 else 4096
    t0 = time.time()
    for si, (start, end) in enumerate(chunk_ranges(len(train_idx), chunk_size)):
        idx = train_idx[start:end]
        block = np.asarray(X[idx], dtype=np.float32)
        bins, center, _ = _bin_rows(block, low, high, n_bins)
        keys.extend(_hash_rows(bins).tolist())
        dists.append(np.linalg.norm(block - center, axis=1).astype(np.float32))
        if si % max(1, len(train_idx) // chunk_size // 5) == 0:
            log(f"Grid full {space} L{layer}: {start + len(idx)}/{len(train_idx)}")
    keys_arr = np.asarray(keys, dtype=f"S{HASH_BYTES}")
    dists_arr = np.concatenate(dists)
    cell_keys, inverse, counts = np.unique(keys_arr, return_inverse=True, return_counts=True)
    cell_ids = inverse.astype(np.int32)
    cell_counts, offsets, sorted_d = _cell_stats(cell_ids, dists_arr, len(cell_keys))
    meta = {
        "mode": "full",
        "space": space,
        "layer": layer,
        "n_bins": n_bins,
        "n_clusters": int(len(cell_keys)),
        "grid_dims": int(X.shape[1]),
        "n_train": int(len(train_idx)),
        "elapsed": time.time() - t0,
    }
    arrays = {
        "cell_keys": cell_keys,
        "cell_counts": cell_counts,
        "cell_offsets": offsets,
        "cell_dists_sorted": sorted_d,
        "cell_ids_train": cell_ids,
        "cell_dists_train": dists_arr,
        "bin_low": low,
        "bin_high": high,
    }
    log(
        f"Grid full {space} L{layer}: {len(cell_keys)} Zellen aus "
        f"{len(train_idx)} Tokens ({time.time() - t0:.1f}s)."
    )
    return ClusterModel(meta, arrays)


def build_pca_grid(
    config: Config,
    space: str,
    layer: int,
    stats: Dict[str, Any],
    pca_coords: np.ndarray,
    train_idx: np.ndarray,
    log=print,
) -> ClusterModel:
    n_bins = int(config.clustering.n_bins)
    dims = min(int(config.clustering.pca_grid_dims), pca_coords.shape[1])
    low, high = _prepare_pca_bins(
        pca_coords, train_idx, dims, config.clustering.bin_low_q, config.clustering.bin_high_q
    )
    keys: List[bytes] = []
    dists: List[np.ndarray] = []
    for start, end in chunk_ranges(len(train_idx), 8192):
        idx = train_idx[start:end]
        block = np.asarray(pca_coords[idx, :dims], dtype=np.float32)
        bins, center, _ = _bin_rows(block, low, high, n_bins)
        keys.extend(_hash_rows(bins).tolist())
        dists.append(np.linalg.norm(block - center, axis=1).astype(np.float32))
    keys_arr = np.asarray(keys, dtype=f"S{HASH_BYTES}")
    dists_arr = np.concatenate(dists)
    cell_keys, inverse, counts = np.unique(keys_arr, return_inverse=True, return_counts=True)
    cell_ids = inverse.astype(np.int32)
    cell_counts, offsets, sorted_d = _cell_stats(cell_ids, dists_arr, len(cell_keys))
    meta = {
        "mode": "pca",
        "space": space,
        "layer": layer,
        "n_bins": n_bins,
        "n_clusters": int(len(cell_keys)),
        "grid_dims": int(dims),
        "n_train": int(len(train_idx)),
    }
    arrays = {
        "cell_keys": cell_keys,
        "cell_counts": cell_counts,
        "cell_offsets": offsets,
        "cell_dists_sorted": sorted_d,
        "cell_ids_train": cell_ids,
        "cell_dists_train": dists_arr,
        "bin_low": low,
        "bin_high": high,
        "pca_mean": stats["pca_mean"],
        "pca_components": stats["pca_components"],
    }
    log(
        f"Grid PCA {space} L{layer}: {len(cell_keys)} Zellen "
        f"({dims} PCA-Dimensionen, n={n_bins})."
    )
    return ClusterModel(meta, arrays)


def build_pq(
    config: Config,
    space: str,
    layer: int,
    stats: Dict[str, Any],
    train_idx: np.ndarray,
    log=print,
) -> ClusterModel:
    X = load_activation(config, space, layer, mmap_mode="r")
    d = int(X.shape[1])
    B = min(int(config.clustering.pq_blocks), d)
    block_dims = []
    for block in np.array_split(np.arange(d), B):
        if block.size:
            block_dims.append((int(block[0]), int(block[-1]) + 1))
    B = len(block_dims)
    K = int(config.clustering.pq_codebook_size)
    rng = np.random.default_rng(config.clustering.seed)
    sample_size = effective_sample_size(len(train_idx), config.clustering.kmeans_sample)
    sample_pos = rng.choice(len(train_idx), size=sample_size, replace=False)
    sample_idx = np.sort(train_idx[sample_pos])
    sample = np.asarray(X[sample_idx], dtype=np.float32)
    mean = stats["mean"].astype(np.float32)
    std = stats["std"].astype(np.float32)
    sample_z = _standardize(sample, mean, std)

    codebooks: List[np.ndarray] = []
    for bi, (start, end) in enumerate(block_dims):
        log(f"PQ {space} L{layer}: trainiere Block {bi + 1}/{B} ...")
        centers = kmeans_fit(
            sample_z[:, start:end],
            min(K, sample_z.shape[0]),
            config.clustering.kmeans_iterations,
            rng,
            log=None,
        )
        codebooks.append(centers.astype(np.float32))

    keys: List[bytes] = []
    dists: List[np.ndarray] = []
    for start, end in chunk_ranges(len(train_idx), 2048):
        idx = train_idx[start:end]
        block = np.asarray(X[idx], dtype=np.float32)
        block_z = _standardize(block, mean, std)
        codes = np.empty((block_z.shape[0], B), dtype=np.uint16)
        centers_parts = []
        for bi, (bs, be) in enumerate(block_dims):
            cb = codebooks[bi]
            sub = block_z[:, bs:be]
            d2 = (
                np.square(sub, dtype=np.float64).sum(axis=1)[:, None]
                + np.square(cb, dtype=np.float64).sum(axis=1)[None, :]
                - 2.0 * (sub @ cb.T)
            )
            ci = np.argmin(d2, axis=1)
            codes[:, bi] = ci.astype(np.uint16)
            centers_parts.append(cb[ci])
        center = np.concatenate(centers_parts, axis=1)
        keys.extend(_hash_codes(codes).tolist())
        dists.append(np.linalg.norm(block_z - center, axis=1).astype(np.float32))

    keys_arr = np.asarray(keys, dtype=f"S{HASH_BYTES}")
    dists_arr = np.concatenate(dists)
    cell_keys, inverse, counts = np.unique(keys_arr, return_inverse=True, return_counts=True)
    cell_ids = inverse.astype(np.int32)
    cell_counts, offsets, sorted_d = _cell_stats(cell_ids, dists_arr, len(cell_keys))
    meta = {
        "mode": "pq",
        "space": space,
        "layer": layer,
        "n_bins": 0,
        "n_clusters": int(len(cell_keys)),
        "grid_dims": d,
        "n_train": int(len(train_idx)),
        "pq_blocks": B,
        "pq_codebook_size": K,
        "block_dims": block_dims,
    }
    arrays = {
        "cell_keys": cell_keys,
        "cell_counts": cell_counts,
        "cell_offsets": offsets,
        "cell_dists_sorted": sorted_d,
        "cell_ids_train": cell_ids,
        "cell_dists_train": dists_arr,
        "kmeans_mean": mean,
        "kmeans_std": std,
    }
    for i, cb in enumerate(codebooks):
        arrays[f"codebook_{i}"] = cb
    log(f"PQ {space} L{layer}: {len(cell_keys)} Zellen (B={B}, K={K}).")
    return ClusterModel(meta, arrays)


def build_kmeans(
    config: Config,
    space: str,
    layer: int,
    stats: Dict[str, Any],
    pca_coords: np.ndarray,
    train_idx: np.ndarray,
    log=print,
) -> ClusterModel:
    X = load_activation(config, space, layer, mmap_mode="r")
    d = int(X.shape[1])
    use_pca = int(config.clustering.kmeans_dims) > 0 and pca_coords.shape[1] > 0
    if use_pca:
        dims = min(int(config.clustering.kmeans_dims), pca_coords.shape[1])
        matrix = pca_coords[:, :dims]
        train_block = np.asarray(matrix[train_idx], dtype=np.float32)
        mean = train_block.mean(axis=0)
        std = train_block.std(axis=0)
    else:
        dims = d
        matrix = X
        mean = stats["mean"]
        std = stats["std"]

    rng = np.random.default_rng(config.clustering.seed)
    sample_size = effective_sample_size(len(train_idx), config.clustering.kmeans_sample)
    sample_pos = rng.choice(len(train_idx), size=sample_size, replace=False)
    sample_idx = np.sort(train_idx[sample_pos])
    sample = np.asarray(matrix[sample_idx], dtype=np.float32)
    sample_z = _standardize(sample, mean, std)
    log(f"k-means {space} L{layer}: K={config.clustering.kmeans_clusters}, dims={dims} ...")
    centers = kmeans_fit(
        sample_z,
        int(config.clustering.kmeans_clusters),
        config.clustering.kmeans_iterations,
        rng,
        log=log,
    )

    labels = np.empty(len(train_idx), dtype=np.int32)
    dists = np.empty(len(train_idx), dtype=np.float32)
    for start, end in chunk_ranges(len(train_idx), 8192):
        idx = train_idx[start:end]
        block = np.asarray(matrix[idx], dtype=np.float32)
        block_z = _standardize(block, mean, std)
        lab, dis = _kmeans_assign(block_z, centers)
        labels[start:end] = lab
        dists[start:end] = dis

    cell_counts, offsets, sorted_d = _cell_stats(labels, dists, centers.shape[0])
    meta = {
        "mode": "kmeans",
        "space": space,
        "layer": layer,
        "n_bins": 0,
        "n_clusters": int(centers.shape[0]),
        "grid_dims": int(dims),
        "n_train": int(len(train_idx)),
        "kmeans_clusters": int(config.clustering.kmeans_clusters),
        "kmeans_dims": int(dims if use_pca else 0),
        "kmeans_iterations": int(config.clustering.kmeans_iterations),
    }
    arrays = {
        "cell_counts": cell_counts,
        "cell_offsets": offsets,
        "cell_dists_sorted": sorted_d,
        "cell_ids_train": labels,
        "cell_dists_train": dists,
        "centers": centers,
        "kmeans_mean": mean.astype(np.float32),
        "kmeans_std": std.astype(np.float32),
        "pca_mean": stats["pca_mean"],
        "pca_components": stats["pca_components"],
    }
    log(f"k-means {space} L{layer}: {centers.shape[0]} Cluster.")
    return ClusterModel(meta, arrays)


def get_or_build_cluster(
    config: Config,
    stats_index: Dict[str, Any],
    space: str,
    layer: int,
    mode: Optional[str] = None,
    n_bins: Optional[int] = None,
    state: Any = None,
    log=print,
) -> ClusterModel:
    mode = mode or config.clustering.grid_mode
    n_bins = int(n_bins if n_bins is not None else config.clustering.n_bins)
    key = _cluster_key(config, stats_index, space, layer, mode, n_bins)
    prefix = cluster_prefix(config, space, layer, key)
    if Path(str(prefix) + ".npz").exists() and Path(str(prefix) + ".json").exists():
        return ClusterModel.load(prefix)

    stats = load_stats(config, space, layer)
    token_data = {
        "split": np.load(Path(config.data.run_dir) / "split.npy", mmap_mode="r"),
        "special": np.load(Path(config.data.run_dir) / "special.npy", mmap_mode="r"),
    }
    train_idx, _ = split_indices(token_data, config.activations.exclude_special)
    pca_coords = load_pca_coords(config, space, layer)

    cfg = copy.deepcopy(config)
    cfg.clustering.n_bins = n_bins
    if mode == "full":
        model = build_full_grid(cfg, space, layer, stats, train_idx, log=log)
    elif mode == "pca":
        model = build_pca_grid(
            cfg, space, layer, stats, pca_coords, train_idx, log=log
        )
    elif mode == "pq":
        model = build_pq(cfg, space, layer, stats, train_idx, log=log)
    elif mode == "kmeans":
        model = build_kmeans(
            cfg, space, layer, stats, pca_coords, train_idx, log=log
        )
    else:
        raise ValueError(f"Unbekannter Cluster-Modus: {mode}")

    model.meta["stats_fingerprint"] = stats_index.get("fingerprint", "")
    model.meta["config_key"] = key
    model.save(prefix)
    return model


def cluster_sweep(
    config: Config,
    stats_index: Dict[str, Any],
    space: str,
    layer: int,
    mode: str = "pca",
    log=print,
) -> Dict[str, Any]:
    X = load_activation(config, space, layer, mmap_mode="r")
    stats = load_stats(config, space, layer)
    token_data = {
        "split": np.load(Path(config.data.run_dir) / "split.npy", mmap_mode="r"),
        "special": np.load(Path(config.data.run_dir) / "special.npy", mmap_mode="r"),
    }
    train_idx, _ = split_indices(token_data, config.activations.exclude_special)
    pca_coords = load_pca_coords(config, space, layer)
    rng = np.random.default_rng(config.clustering.seed)
    sample_limit = config.clustering.sweep_sample
    if X.shape[1] > 512:
        sample_limit = min(sample_limit, 5000)
    n_sample = min(len(train_idx), max(32, sample_limit))
    sample_pos = rng.choice(len(train_idx), size=n_sample, replace=False)
    sample_idx = np.sort(train_idx[sample_pos])

    points: List[Dict[str, Any]] = []
    if mode == "full":
        sample = np.asarray(X[sample_idx], dtype=np.float32)
        low = stats["q_low"].astype(np.float32)
        high = stats["q_high"].astype(np.float32)
        for nb in config.clustering.sweep_n_bins:
            bins, _, _ = _bin_rows(sample, low, high, nb)
            keys = _hash_rows(bins)
            _, counts = np.unique(keys, return_counts=True)
            h, eff = entropy_from_counts(counts)
            points.append(
                {
                    "n_bins": int(nb),
                    "n_clusters": int(counts.size),
                    "effective_clusters": eff,
                    "coverage_90": coverage_fraction(counts, 0.9),
                    "n_sample": n_sample,
                }
            )
    elif mode == "pca":
        dims = min(int(config.clustering.pca_grid_dims), pca_coords.shape[1])
        low, high = _prepare_pca_bins(
            pca_coords,
            train_idx,
            dims,
            config.clustering.bin_low_q,
            config.clustering.bin_high_q,
        )
        sample = np.asarray(pca_coords[sample_idx, :dims], dtype=np.float32)
        for nb in config.clustering.sweep_n_bins:
            bins, _, _ = _bin_rows(sample, low, high, nb)
            keys = _hash_rows(bins)
            _, counts = np.unique(keys, return_counts=True)
            h, eff = entropy_from_counts(counts)
            points.append(
                {
                    "n_bins": int(nb),
                    "n_clusters": int(counts.size),
                    "effective_clusters": eff,
                    "coverage_90": coverage_fraction(counts, 0.9),
                    "n_sample": n_sample,
                }
            )
    else:
        model = get_or_build_cluster(
            config, stats_index, space, layer, mode=mode, n_bins=config.clustering.n_bins, log=log
        )
        summary = model.summary()
        if mode == "kmeans":
            effective_n = int(config.clustering.kmeans_clusters)
        elif mode == "pq":
            effective_n = int(config.clustering.pq_codebook_size)
        else:
            effective_n = int(config.clustering.n_bins)
        points.append(
            {
                "n_bins": effective_n,
                "n_clusters": summary["n_clusters"],
                "effective_clusters": summary["n_clusters_effective"],
                "coverage_90": summary["coverage_90"],
                "n_sample": summary["n_train"],
            }
        )
    return {
        "mode": mode,
        "space": space,
        "layer": layer,
        "points": points,
        "n_sample": n_sample,
        "note": "Sweep auf Stichprobe; exakte Zellzahl des gewaehlten n wird auf allen Train-Tokens berechnet.",
    }


def build_viz_grid(
    config: Config,
    space: str,
    layer: int,
    stats: Dict[str, Any],
    pca_coords: np.ndarray,
    train_idx: np.ndarray,
    max_cells: int = 600,
    dims_override: Optional[int] = None,
    max_points: Optional[int] = 50000,
) -> Dict[str, Any]:
    dims = int(dims_override if dims_override is not None else config.clustering.viz_dims)
    dims = max(2, min(dims, pca_coords.shape[1]))
    viz_bins = int(config.clustering.viz_bins)
    low, high = _prepare_pca_bins(
        pca_coords, train_idx, dims, config.clustering.bin_low_q, config.clustering.bin_high_q
    )
    # Use up to max_points training points to estimate the occupancy.  The
    # universe view passes max_points=None to count every training token.
    rng = np.random.default_rng(config.clustering.seed)
    limit = len(train_idx) if max_points is None else max(1, int(max_points))
    take = min(len(train_idx), limit)
    idx = train_idx if take >= len(train_idx) else np.sort(rng.choice(train_idx, size=take, replace=False))
    block = np.asarray(pca_coords[idx, :dims], dtype=np.float32)
    bins, center, _ = _bin_rows(block, low, high, viz_bins)
    if dims == 2:
        keys = (bins[:, 0].astype(np.int64) << 16) | bins[:, 1].astype(np.int64)
    else:
        keys = (
            (bins[:, 0].astype(np.int64) << 32)
            | (bins[:, 1].astype(np.int64) << 16)
            | bins[:, 2].astype(np.int64)
        )
    uniq, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    # geometric centers
    first_idx = np.full(uniq.size, -1, dtype=np.int64)
    for i, inv in enumerate(inverse):
        if first_idx[inv] < 0:
            first_idx[inv] = i
    centers = center[first_idx]
    order = np.argsort(counts)[::-1][:max_cells]
    total = float(counts.sum())
    cells = []
    for j in order:
        cells.append(
            {
                "key": int(uniq[j]),
                "count": int(counts[j]),
                "fraction": float(counts[j] / total) if total else 0.0,
                "center": [float(v) for v in centers[j][:dims]],
                "bins": [int(v) for v in bins[first_idx[j]][:dims]],
            }
        )
    # 2D density for the visible plane
    density = None
    if dims == 2:
        grid = int(config.clustering.viz_bins) * 8
        hist, xe, ye = np.histogram2d(
            block[:, 0], block[:, 1], bins=grid, range=[[low[0], high[0]], [low[1], high[1]]]
        )
        density = {
            "counts": hist.astype(np.int32).tolist(),
            "x_edges": xe.astype(float).tolist(),
            "y_edges": ye.astype(float).tolist(),
        }
    return {
        "dims": dims,
        "viz_bins": viz_bins,
        "low": low[:dims].astype(float).tolist(),
        "high": high[:dims].astype(float).tolist(),
        "cells": cells,
        "n_cells_total": int(uniq.size),
        "n_cells_shown": len(cells),
        "density": density,
    }
