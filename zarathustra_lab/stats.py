from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .activations import load_activation, load_activation_index
from .config import Config
from .utils import (
    StopRequested,
    chunk_ranges,
    effective_sample_size,
    ensure_dir,
    percentile_rank,
    read_json,
    write_json,
)


QUANTILES = [0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9]


def split_indices(token_data: Dict[str, Any], exclude_special: bool) -> Tuple[np.ndarray, np.ndarray]:
    split = np.asarray(token_data["split"])
    special = np.asarray(token_data["special"]).astype(bool)
    train_mask = split == 0
    val_mask = split == 1
    if exclude_special:
        train_mask &= ~special
        val_mask &= ~special
    train_idx = np.flatnonzero(train_mask).astype(np.int64)
    val_idx = np.flatnonzero(val_mask).astype(np.int64)
    return train_idx, val_idx


def _stats_path(config: Config, space: str, layer: int) -> Path:
    return Path(config.data.run_dir) / "stats" / f"{space}_L{layer}.npz"


def _pca_coords_path(config: Config, space: str, layer: int) -> Path:
    return Path(config.data.run_dir) / "pca" / f"{space}_L{layer}.npy"


def _sample_rows(X, indices: np.ndarray, sample_size: int, rng: np.random.Generator) -> np.ndarray:
    n = len(indices)
    take = effective_sample_size(n, sample_size)
    if take >= n:
        chosen = indices
    else:
        chosen = rng.choice(indices, size=take, replace=False)
    chosen = np.sort(chosen)
    return np.asarray(X[chosen], dtype=np.float32)


def compute_dim_stats(
    X,
    train_idx: np.ndarray,
    sample_size: int,
    rng: np.random.Generator,
    chunk_size: int = 4096,
) -> Dict[str, np.ndarray]:
    d = int(X.shape[1])
    count = 0
    total = np.zeros(d, dtype=np.float64)
    total_sq = np.zeros(d, dtype=np.float64)
    vmin = np.full(d, np.inf, dtype=np.float64)
    vmax = np.full(d, -np.inf, dtype=np.float64)

    for start, end in chunk_ranges(len(train_idx), chunk_size):
        idx = train_idx[start:end]
        block = np.asarray(X[idx], dtype=np.float32)
        count += block.shape[0]
        total += block.sum(axis=0, dtype=np.float64)
        total_sq += np.square(block, dtype=np.float64).sum(axis=0)
        vmin = np.minimum(vmin, block.min(axis=0))
        vmax = np.maximum(vmax, block.max(axis=0))

    mean = total / max(1, count)
    var = np.maximum(0.0, total_sq / max(1, count) - np.square(mean))
    std = np.sqrt(var)
    std[std < 1e-8] = 1.0

    sample = _sample_rows(X, train_idx, sample_size, rng)
    qs = np.percentile(sample, QUANTILES, axis=0).astype(np.float32)
    q_map = {f"q{q:g}": qs[i] for i, q in enumerate(QUANTILES)}
    return {
        "count": np.asarray(count, dtype=np.int64),
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "min": vmin.astype(np.float32),
        "max": vmax.astype(np.float32),
        **q_map,
    }


def compute_pca(
    X,
    train_idx: np.ndarray,
    mean: np.ndarray,
    config: Config,
    rng: np.random.Generator,
    log=print,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, d = int(X.shape[0]), int(X.shape[1])
    k = min(int(config.activations.pca_store_dims), max(2, d - 1))
    sample = _sample_rows(X, train_idx, config.activations.pca_fit_sample, rng)
    if sample.shape[0] < 2:
        comps = np.zeros((d, k), dtype=np.float32)
        comps[np.arange(k), np.arange(k)] = 1.0
        explained = np.full(k, 1.0 / k, dtype=np.float32)
    else:
        centered = torch.from_numpy(sample - mean[None, :])
        q = min(k, min(centered.shape) - 1)
        q = max(1, q)
        try:
            _, s, v = torch.pca_lowrank(centered, q=q, center=False, niter=5)
            comps = v[:, :k].detach().cpu().numpy().astype(np.float32)
            s2 = (s[:k] ** 2).detach().cpu().numpy().astype(np.float64)
            explained = (s2 / max(1e-12, s2.sum())).astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            log(f"PCA: Fallback auf Zufallsprojektion ({exc}).")
            rng2 = np.random.default_rng(config.activations.seed)
            comps = rng2.normal(size=(d, k)).astype(np.float32)
            comps, _ = np.linalg.qr(comps)
            explained = np.full(k, 1.0 / k, dtype=np.float32)
    if comps.shape[1] < k:
        pad = np.zeros((d, k - comps.shape[1]), dtype=np.float32)
        comps = np.concatenate([comps, pad], axis=1)
        explained = np.pad(explained, (0, k - explained.size))
    return comps, explained, sample, mean.astype(np.float32)


def project_pca(
    X,
    mean: np.ndarray,
    components: np.ndarray,
    chunk_size: int = 8192,
) -> np.ndarray:
    n = int(X.shape[0])
    k = int(components.shape[1])
    out = np.empty((n, k), dtype=np.float32)
    for start, end in chunk_ranges(n, chunk_size):
        block = np.asarray(X[start:end], dtype=np.float32)
        out[start:end] = (block - mean[None, :]) @ components
    return out


def compute_global_distances(
    X,
    train_idx: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    chunk_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    dists = np.empty(len(train_idx), dtype=np.float32)
    for start, end in chunk_ranges(len(train_idx), chunk_size):
        idx = train_idx[start:end]
        block = np.asarray(X[idx], dtype=np.float32)
        z = (block - mean[None, :]) / std[None, :]
        dists[start:end] = np.sqrt(np.square(z, dtype=np.float64).sum(axis=1)).astype(np.float32)
    sorted_d = np.sort(dists)
    return sorted_d, dists


def _choose_knn_space(
    X,
    pca_coords: np.ndarray,
    config: Config,
) -> Tuple[str, np.ndarray, int]:
    d = int(X.shape[1])
    pref = config.metrics.knn_distance_space
    if pref == "pca" or (pref == "auto" and d > 512):
        k = min(pca_coords.shape[1], 16)
        return "pca", pca_coords[:, :k], k
    return "full", X, d


def compute_knn_calibration(
    X,
    pca_coords: np.ndarray,
    train_idx: np.ndarray,
    config: Config,
    rng: np.random.Generator,
    log=print,
) -> Dict[str, Any]:
    n_train = len(train_idx)
    k = int(config.activations.knn_k)
    if n_train < k + 2:
        return {
            "knn_space": "none",
            "knn_dims": 0,
            "knn_k": k,
            "knn_ref_indices": np.zeros(0, dtype=np.int64),
            "knn_calib_sorted": np.zeros(0, dtype=np.float32),
            "knn_ref_size": 0,
            "knn_calib_size": 0,
        }

    space, matrix, dims = _choose_knn_space(X, pca_coords, config)
    max_ref = min(config.activations.knn_ref_size, max(1, n_train // 2))
    max_calib = min(config.activations.knn_calib_size, max(1, n_train - max_ref))
    ref_size = min(max_ref, n_train - k - 1)
    calib_size = min(max_calib, n_train - ref_size)
    if ref_size < k + 1 or calib_size < 1:
        ref_size = max(k + 1, min(n_train - 1, ref_size))
        calib_size = max(1, min(n_train - ref_size, calib_size))

    perm = rng.permutation(n_train)
    ref_pos = perm[:ref_size]
    calib_pos = perm[ref_size : ref_size + calib_size]
    ref_indices = train_idx[np.sort(ref_pos)]
    calib_indices = train_idx[np.sort(calib_pos)]

    R = np.asarray(matrix[ref_indices], dtype=np.float32)
    Q = np.asarray(matrix[calib_indices], dtype=np.float32)
    R_norm = np.square(R, dtype=np.float64).sum(axis=1)
    calib_d: List[np.ndarray] = []
    q_chunk = 256 if dims > 256 else 512
    for start, end in chunk_ranges(Q.shape[0], q_chunk):
        qb = Q[start:end]
        d2 = (
            np.square(qb, dtype=np.float64).sum(axis=1)[:, None]
            + R_norm[None, :]
            - 2.0 * (qb @ R.T)
        )
        np.maximum(d2, 0.0, out=d2)
        part = np.partition(d2, k - 1, axis=1)[:, k - 1]
        calib_d.append(np.sqrt(part).astype(np.float32))
    calib = np.concatenate(calib_d) if calib_d else np.zeros(0, dtype=np.float32)
    calib.sort()
    log(
        f"kNN: space={space} dims={dims} ref={ref_size} calib={calib_size} k={k}."
    )
    return {
        "knn_space": space,
        "knn_dims": dims,
        "knn_k": k,
        "knn_ref_indices": ref_indices.astype(np.int64),
        "knn_calib_sorted": calib,
        "knn_ref_size": int(ref_size),
        "knn_calib_size": int(calib_size),
    }


def compute_stats(
    config: Config,
    token_data: Dict[str, Any],
    fingerprint: str,
    state: Any = None,
    log=print,
    stop_event: Any = None,
) -> Dict[str, Any]:
    run_dir = ensure_dir(config.data.run_dir)
    stats_dir = ensure_dir(run_dir / "stats")
    pca_dir = ensure_dir(run_dir / "pca")
    index_path = stats_dir / "index.json"
    existing = read_json(index_path, default={})
    if existing.get("fingerprint") == fingerprint:
        missing = [
            s for s in existing.get("specs", []) if not _stats_path(config, s["space"], s["layer"]).exists()
        ]
        if not missing:
            log("Statistik: vorhandene Stats werden wiederverwendet.")
            return existing

    act_index = load_activation_index(config)
    specs = act_index.get("specs", [])
    if not specs:
        raise RuntimeError("Keine Aktivierungsspezifikationen gefunden.")

    train_idx, val_idx = split_indices(token_data, config.activations.exclude_special)
    if train_idx.size < 10:
        raise RuntimeError("Zu wenige Trainings-Tokens fuer die Statistik.")
    log(
        f"Statistik: {len(specs)} Tensoren, {len(train_idx)} Train-Tokens, "
        f"{len(val_idx)} Val-Tokens."
    )

    out_specs: List[Dict[str, Any]] = []
    t0 = time.time()
    for si, spec in enumerate(specs):
        if stop_event is not None and stop_event.is_set():
            raise StopRequested("Statistik-Berechnung gestoppt.")
        space, layer, dim = spec["space"], spec["layer"], spec["dim"]
        X = load_activation(config, space, layer, mmap_mode="r")
        rng = np.random.default_rng(config.activations.seed + si * 101 + layer)
        log(f"Statistik: {space} L{layer} dim={dim} ...")
        dim_stats = compute_dim_stats(X, train_idx, config.activations.stats_sample, rng)
        mean = dim_stats["mean"]
        std = dim_stats["std"]
        comps, explained, _, _ = compute_pca(X, train_idx, mean, config, rng, log=log)
        coords = project_pca(X, mean, comps)
        np.save(_pca_coords_path(config, space, layer), coords)

        global_sorted, global_all = compute_global_distances(X, train_idx, mean, std)
        knn = compute_knn_calibration(X, coords, train_idx, config, rng, log=log)

        low_q = config.clustering.bin_low_q
        high_q = config.clustering.bin_high_q
        q_low = np.percentile(
            _sample_rows(X, train_idx, config.activations.stats_sample, rng),
            low_q,
            axis=0,
        ).astype(np.float32)
        q_high = np.percentile(
            _sample_rows(X, train_idx, config.activations.stats_sample, rng),
            high_q,
            axis=0,
        ).astype(np.float32)
        span = q_high - q_low
        span[span < 1e-8] = 1e-8
        q_high = q_low + span

        payload = {
            "space": np.asarray(space),
            "layer": np.asarray(layer),
            "dim": np.asarray(dim),
            "n_train": np.asarray(len(train_idx)),
            "n_val": np.asarray(len(val_idx)),
            "n_tokens": np.asarray(int(X.shape[0])),
            "mean": mean,
            "std": std,
            "min": dim_stats["min"],
            "max": dim_stats["max"],
            "q_low": q_low,
            "q_high": q_high,
            "bin_low_q": np.asarray(low_q),
            "bin_high_q": np.asarray(high_q),
            "pca_mean": mean,
            "pca_components": comps,
            "pca_explained": explained,
            "global_dist_sorted": global_sorted,
            "global_dist_mean": np.asarray(float(global_all.mean())),
            "global_dist_std": np.asarray(float(global_all.std())),
            "knn_space": np.asarray(knn["knn_space"]),
            "knn_dims": np.asarray(knn["knn_dims"]),
            "knn_k": np.asarray(knn["knn_k"]),
            "knn_ref_indices": knn["knn_ref_indices"],
            "knn_calib_sorted": knn["knn_calib_sorted"],
            "knn_ref_size": np.asarray(knn["knn_ref_size"]),
            "knn_calib_size": np.asarray(knn["knn_calib_size"]),
        }
        for key, value in dim_stats.items():
            if key.startswith("q") and key not in {"q_low", "q_high"}:
                payload[key] = value
        np.savez_compressed(_stats_path(config, space, layer), **payload)

        out_specs.append(
            {
                **spec,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "pca_explained": [float(x) for x in explained[: min(8, explained.size)]],
                "knn_space": knn["knn_space"],
                "knn_dims": int(knn["knn_dims"]),
                "knn_ref_size": int(knn["knn_ref_size"]),
                "knn_calib_size": int(knn["knn_calib_size"]),
            }
        )
        progress = (si + 1) / len(specs)
        if state is not None and hasattr(state, "update"):
            state.update(
                stage="stats",
                stage_progress=progress,
                message=f"Statistik: {space} L{layer}",
                extra={"elapsed": time.time() - t0},
            )

    index = {
        "fingerprint": fingerprint,
        "specs": out_specs,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "quantiles": QUANTILES,
        "elapsed": time.time() - t0,
    }
    write_json(index_path, index)
    log(f"Statistik: fertig in {time.time() - t0:.1f}s.")
    return index


def load_stats(config: Config, space: str, layer: int) -> Dict[str, Any]:
    path = _stats_path(config, space, layer)
    if not path.exists():
        raise FileNotFoundError(f"Stats fehlen: {path}")
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def load_pca_coords(config: Config, space: str, layer: int, mmap_mode: str = "r"):
    return np.load(_pca_coords_path(config, space, layer), mmap_mode=mmap_mode)


def load_stats_index(config: Config) -> Dict[str, Any]:
    return read_json(Path(config.data.run_dir) / "stats" / "index.json", default={})
