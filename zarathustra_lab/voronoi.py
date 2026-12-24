from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .activations import load_activation
from .clustering import kmeans_fit, _kmeans_assign
from .config import Config
from .stats import load_pca_coords, load_stats, split_indices
from .tokenizer import decode_token
from .utils import StopRequested, chunk_ranges, ensure_dir, now_iso, read_json, write_json


def _cell_stats(cell_ids: np.ndarray, cell_dists: np.ndarray, n_cells: int):
    order = np.argsort(cell_ids, kind="stable")
    sorted_ids = cell_ids[order]
    sorted_d = cell_dists[order].astype(np.float32)
    offsets = np.searchsorted(sorted_ids, np.arange(n_cells + 1, dtype=np.int64))
    counts = np.diff(offsets).astype(np.int64)
    return counts, offsets, sorted_d


def _p_cell(cell_id: int, dist: float, counts, offsets, sorted_d) -> float:
    if cell_id < 0 or cell_id >= counts.size:
        return 1.0
    start, end = int(offsets[cell_id]), int(offsets[cell_id + 1])
    if end <= start:
        return 1.0
    return float(np.searchsorted(sorted_d[start:end], dist, side="right")) / float(end - start)


def _cell_radius(counts, offsets, sorted_d) -> np.ndarray:
    radius = np.zeros(len(counts), dtype=np.float32)
    for c in range(len(counts)):
        start, end = int(offsets[c]), int(offsets[c + 1])
        if end > start:
            idx = start + int(0.95 * max(0, end - start - 1))
            radius[c] = float(sorted_d[idx])
    return radius


def _cell_mean(counts, offsets, sorted_d) -> np.ndarray:
    out = np.zeros(len(counts), dtype=np.float32)
    for c in range(len(counts)):
        start, end = int(offsets[c]), int(offsets[c + 1])
        if end > start:
            out[c] = float(sorted_d[start:end].mean())
    return out


def _nn_one(X: np.ndarray, q: np.ndarray, exclude: Optional[int] = None) -> Tuple[float, int, int]:
    x_norm = np.square(X, dtype=np.float64).sum(axis=1)
    d2 = x_norm + float(np.square(q, dtype=np.float64).sum()) - 2.0 * (X @ q)
    np.maximum(d2, 0.0, out=d2)
    if exclude is not None:
        d2[int(exclude)] = np.inf
    idx = int(np.argmin(d2))
    dmin = float(np.sqrt(d2[idx]))
    n2 = int(np.count_nonzero(d2 <= (2.0 * dmin) ** 2))
    return dmin, idx, n2


def _calibration(X_train: np.ndarray, samples: int, k: int, rng: np.random.Generator, state=None) -> np.ndarray:
    n = len(X_train)
    take = min(max(8, samples), n)
    pos = rng.choice(n, size=take, replace=False)
    vals = np.empty(take, dtype=np.float32)
    for i, p in enumerate(pos):
        if state is not None and i % 32 == 0:
            state.update(
                stage="voronoi",
                stage_progress=0.15 + 0.45 * i / max(1, take),
                message=f"Voronoi: exakte NN-Kalibrierung {i}/{take}",
            )
        dmin, _, _ = _nn_one(X_train, X_train[p], exclude=int(p))
        vals[i] = dmin
    vals.sort()
    return vals


def _build_coarse(X_train: np.ndarray, k: int, sample_size: int, iterations: int, rng: np.random.Generator):
    n = len(X_train)
    take = min(max(k * 8, sample_size), n)
    sample_pos = rng.choice(n, size=take, replace=False)
    sample = np.asarray(X_train[np.sort(sample_pos)], dtype=np.float32)
    centers = kmeans_fit(sample, k, iterations, rng, log=None)
    labels = np.empty(n, dtype=np.int32)
    dists = np.empty(n, dtype=np.float32)
    for start, end in chunk_ranges(n, 8192):
        lab, dis = _kmeans_assign(X_train[start:end], centers, chunk_size=2048)
        labels[start:end] = lab
        dists[start:end] = dis
    counts, offsets, sorted_d = _cell_stats(labels, dists, centers.shape[0])
    return {
        "centroids": centers.astype(np.float32),
        "labels_train": labels,
        "dists_train": dists,
        "cell_counts": counts,
        "cell_offsets": offsets,
        "cell_dists_sorted": sorted_d,
        "cell_radius_q95": _cell_radius(counts, offsets, sorted_d),
        "cell_mean": _cell_mean(counts, offsets, sorted_d),
        "k": int(centers.shape[0]),
    }


def build_voronoi_layer(
    config: Config,
    space: str,
    layer: int,
    token_data: Dict[str, Any],
    state: Any = None,
    log=print,
    stop_event: Any = None,
) -> Dict[str, Any]:
    run_dir = ensure_dir(Path(config.data.run_dir) / "voronoi")
    fp = config.cluster_fingerprint()
    meta_path = run_dir / f"{space}_L{layer}.json"
    npz_path = run_dir / f"{space}_L{layer}.npz"
    existing_meta = read_json(meta_path, default={})
    if npz_path.exists() and existing_meta.get("fingerprint") == fp:
        log(f"Voronoi: {space} L{layer} aus Cache wiederverwendet.")
        return existing_meta
    X = load_activation(config, space, layer, mmap_mode="r")
    train_idx, _ = split_indices(token_data, config.activations.exclude_special)
    if len(train_idx) < 16:
        raise RuntimeError(f"Zu wenige Trainingspunkte fuer Voronoi in {space} L{layer}.")
    X_train = np.asarray(X[train_idx], dtype=np.float32)
    if state is not None:
        state.update(
            stage="voronoi",
            stage_progress=0.1,
            message=f"Voronoi: {space} L{layer} — exakte Seeds ({len(train_idx)} Punkte)",
        )
    rng = np.random.default_rng(config.voronoi.kmeans_sample + layer * 97)
    calibration = _calibration(
        X_train, config.voronoi.exact_calibration_samples, config.voronoi.exact_knn_k, rng, state
    )
    if stop_event is not None and stop_event.is_set():
        raise StopRequested("Voronoi-Berechnung gestoppt.")
    if state is not None:
        state.update(
            stage="voronoi",
            stage_progress=0.65,
            message=f"Voronoi: {space} L{layer} — k-Means-Regionen",
        )
    k = int(config.voronoi.k_overrides.get(str(layer), config.voronoi.k_per_layer))
    coarse = _build_coarse(
        X_train,
        k,
        config.voronoi.kmeans_sample,
        config.voronoi.kmeans_iterations,
        rng,
    )
    meta = {
        "space": space,
        "layer": int(layer),
        "dim": int(X.shape[1]),
        "n_train": int(len(train_idx)),
        "k": int(coarse["k"]),
        "kmeans_sample": int(min(max(k * 8, config.voronoi.kmeans_sample), len(train_idx))),
        "kmeans_iterations": int(config.voronoi.kmeans_iterations),
        "calibration_samples": int(calibration.size),
        "exact_knn_k": int(config.voronoi.exact_knn_k),
        "created_at": now_iso(),
        "fingerprint": fp,
    }
    payload = {
        **coarse,
        "train_idx": train_idx.astype(np.int64),
        "exact_calibration_sorted": calibration,
        "meta_space": np.asarray(space),
        "meta_layer": np.asarray(layer),
        "meta_dim": np.asarray(X.shape[1]),
    }
    path = run_dir / f"{space}_L{layer}.npz"
    np.savez_compressed(path, **payload)
    write_json(run_dir / f"{space}_L{layer}.json", meta)
    index_path = run_dir / "index.json"
    index = read_json(index_path, default={"specs": []})
    specs = [s for s in index.get("specs", []) if not (s.get("space") == space and int(s.get("layer", -1)) == int(layer))]
    specs.append(meta)
    write_json(index_path, {"specs": specs, "updated_at": now_iso()})
    log(
        f"Voronoi: {space} L{layer} fertig — {len(train_idx)} exakte Punkte, "
        f"k={coarse['k']} Regionen."
    )
    return meta


class VoronoiLayer:
    def __init__(self, analyzer: "VoronoiAnalyzer", space: str, layer: int) -> None:
        self.analyzer = analyzer
        self.space = str(space)
        self.layer = int(layer)
        run_dir = analyzer.run_dir / "voronoi"
        path = run_dir / f"{self.space}_L{self.layer}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Voronoi-Daten fehlen: {path}")
        data = np.load(path, allow_pickle=False)
        self.arrays = {k: data[k] for k in data.files}
        self.meta = read_json(run_dir / f"{self.space}_L{self.layer}.json", default={})
        self._X_train: Optional[np.ndarray] = None
        self._seed_cache: Dict[int, Dict[str, float]] = {}
        self._coarse_cache: Dict[int, Dict[str, Any]] = {}

    @property
    def d(self) -> int:
        return int(self.meta.get("dim", 0))

    @property
    def n_train(self) -> int:
        return int(self.meta.get("n_train", 0))

    @property
    def train_idx(self) -> np.ndarray:
        return self.arrays["train_idx"]

    def X_train(self) -> np.ndarray:
        if self._X_train is None:
            X = load_activation(self.analyzer.config, self.space, self.layer, mmap_mode="r")
            self._X_train = np.asarray(X[self.train_idx], dtype=np.float32)
        return self._X_train

    def coarse(self, k: Optional[int] = None) -> Dict[str, Any]:
        k = int(k or self.meta.get("k", self.analyzer.config.voronoi.k_per_layer))
        if k == int(self.meta.get("k", -1)):
            return {
                "centroids": self.arrays["centroids"],
                "labels_train": self.arrays["labels_train"],
                "dists_train": self.arrays["dists_train"],
                "cell_counts": self.arrays["cell_counts"],
                "cell_offsets": self.arrays["cell_offsets"],
                "cell_dists_sorted": self.arrays["cell_dists_sorted"],
                "cell_radius_q95": self.arrays["cell_radius_q95"],
                "cell_mean": self.arrays["cell_mean"],
                "k": k,
            }
        if k not in self._coarse_cache:
            rng = np.random.default_rng(1234 + self.layer * 17 + k)
            self._coarse_cache[k] = _build_coarse(
                self.X_train(),
                k,
                self.analyzer.config.voronoi.kmeans_sample,
                self.analyzer.config.voronoi.kmeans_iterations,
                rng,
            )
        return self._coarse_cache[k]

    def seed_density(self, seed_idx: int) -> Dict[str, float]:
        seed_idx = int(seed_idx)
        if seed_idx in self._seed_cache:
            return self._seed_cache[seed_idx]
        X = self.X_train()
        d = np.sqrt(np.square(X - X[seed_idx], dtype=np.float64).sum(axis=1))
        d[seed_idx] = np.inf
        k = min(int(self.analyzer.config.voronoi.exact_knn_k), len(d) - 1)
        kth = float(np.partition(d, k - 1)[k - 1]) if k > 0 else float("inf")
        info = {
            "seed_knn_distance": kth,
            "seed_knn_k": int(k),
            "seed_density_within_knn": int(np.count_nonzero(d <= kth)),
        }
        self._seed_cache[seed_idx] = info
        return info

    def query_exact(self, Q: np.ndarray) -> List[Dict[str, Any]]:
        X = self.X_train()
        q = np.asarray(Q, dtype=np.float32)
        out: List[Dict[str, Any]] = []
        calib = self.arrays["exact_calibration_sorted"]
        tokens = self.analyzer.token_data["tokens"]
        tokenizer = self.analyzer.tokenizer
        for row in q:
            dmin, idx, n2 = _nn_one(X, row)
            train_pos = int(idx)
            seed_full_idx = int(self.train_idx[train_pos])
            seed_token_id = int(tokens[seed_full_idx])
            density = self.seed_density(train_pos)
            p_nn = (
                float(np.searchsorted(calib, dmin, side="right") / max(1, calib.size))
                if calib.size
                else None
            )
            ratio = None
            if float(dmin) <= 1e-6:
                ratio = 0.0
            elif density.get("seed_knn_distance"):
                ratio = float(dmin / density["seed_knn_distance"])
            out.append(
                {
                    "d_nn": float(dmin),
                    "nn_percentile": p_nn,
                    "coverage_ratio": ratio,
                    "covered_exact": bool(
                        ratio is not None
                        and ratio <= self.analyzer.config.voronoi.coverage_knn_factor
                    ),
                    "seed_train_pos": train_pos,
                    "seed_token_index": seed_full_idx,
                    "seed_token_id": seed_token_id,
                    "seed_token": decode_token(tokenizer, seed_token_id),
                    "n_within_2d": int(n2),
                    **density,
                }
            )
        return out

    def query_coarse(self, Q: np.ndarray, k: Optional[int] = None) -> List[Dict[str, Any]]:
        coarse = self.coarse(k)
        C = np.asarray(coarse["centroids"], dtype=np.float32)
        q = np.asarray(Q, dtype=np.float32)
        q_norm = np.square(q, dtype=np.float64).sum(axis=1)
        c_norm = np.square(C, dtype=np.float64).sum(axis=1)
        d2 = q_norm[:, None] + c_norm[None, :] - 2.0 * (q @ C.T)
        np.maximum(d2, 0.0, out=d2)
        idx = np.argmin(d2, axis=1)
        dist = np.sqrt(d2[np.arange(len(q)), idx])
        counts = coarse["cell_counts"]
        offsets = coarse["cell_offsets"]
        sorted_d = coarse["cell_dists_sorted"]
        total = float(counts.sum()) if counts.size else 0.0
        out: List[Dict[str, Any]] = []
        for i in range(len(q)):
            cid = int(idx[i])
            radius = float(coarse["cell_radius_q95"][cid])
            radius_ratio = float(dist[i] / radius) if radius > 0 else None
            p_cell = _p_cell(cid, float(dist[i]), counts, offsets, sorted_d)
            covered = bool(
                (radius_ratio is None or radius_ratio <= self.analyzer.config.voronoi.coverage_radius_factor)
                and p_cell <= self.analyzer.config.voronoi.coverage_pcell_threshold
            )
            out.append(
                {
                    "cluster_id": cid,
                    "distance": float(dist[i]),
                    "radius_ratio": radius_ratio,
                    "covered_coarse": covered,
                    "cell_count": int(counts[cid]),
                    "cell_fraction": float(counts[cid] / total) if total else 0.0,
                    "p_cell": p_cell,
                    "cell_radius_q95": radius,
                    "cell_mean_distance": float(coarse["cell_mean"][cid]),
                    "k": int(coarse["k"]),
                }
            )
        return out

    def analyze(self, Q: np.ndarray, k: Optional[int] = None) -> List[Dict[str, Any]]:
        exact = self.query_exact(Q)
        coarse = self.query_coarse(Q, k=k)
        out = []
        for e, c in zip(exact, coarse):
            out.append({"exact": e, "coarse": c})
        return out


class VoronoiAnalyzer:
    def __init__(self, config: Config, run_dir: Path, token_data: Dict[str, Any], tokenizer) -> None:
        self.config = config
        self.run_dir = Path(run_dir)
        self.token_data = token_data
        self.tokenizer = tokenizer
        self.index = read_json(self.run_dir / "voronoi" / "index.json", default={"specs": []})
        self._layers: Dict[Tuple[str, int], VoronoiLayer] = {}

    def layers(self) -> List[Dict[str, Any]]:
        return list(self.index.get("specs", []))

    def layer(self, space: str, layer: int) -> VoronoiLayer:
        key = (str(space), int(layer))
        if key not in self._layers:
            self._layers[key] = VoronoiLayer(self, key[0], key[1])
        return self._layers[key]

    def layer_payload(
        self,
        space: str,
        layer: int,
        k: Optional[int] = None,
        sample: int = 6000,
        pca_dims: int = 3,
    ) -> Dict[str, Any]:
        vl = self.layer(space, layer)
        coarse = vl.coarse(k)
        stats = load_stats(self.config, space, layer)
        coords = load_pca_coords(self.config, space, layer, mmap_mode="r")
        tokens = self.token_data["tokens"]
        rng = np.random.default_rng(99 + layer)
        n = len(vl.train_idx)
        take = min(n, max(100, int(sample)))
        pos = rng.choice(n, size=take, replace=False) if take < n else np.arange(n)
        chosen = np.asarray(coords[vl.train_idx[pos], :pca_dims], dtype=np.float32)
        labels = coarse["labels_train"][pos]
        counts = coarse["cell_counts"]
        total = float(counts.sum()) if counts.size else 0.0
        points = []
        for i in range(len(pos)):
            cid = int(labels[i])
            full_idx = int(vl.train_idx[pos[i]])
            points.append(
                {
                    "idx": full_idx,
                    "x": float(chosen[i, 0]),
                    "y": float(chosen[i, 1]) if chosen.shape[1] > 1 else 0.0,
                    "z": float(chosen[i, 2]) if chosen.shape[1] > 2 else 0.0,
                    "cluster_id": cid,
                    "cell_fraction": float(counts[cid] / total) if total else 0.0,
                    "token_id": int(tokens[full_idx]),
                    "token": decode_token(self.tokenizer, int(tokens[full_idx])),
                    "voro": True,
                }
            )
        C = np.asarray(coarse["centroids"], dtype=np.float32)
        C_pca = ((C - stats["pca_mean"][None, :]) @ stats["pca_components"][:, :pca_dims]).astype(np.float32)
        labels_all = np.asarray(coarse["labels_train"], dtype=np.int64)
        first_token: Dict[int, int] = {}
        for j, cid in enumerate(labels_all):
            cid = int(cid)
            if cid not in first_token:
                first_token[cid] = int(tokens[int(vl.train_idx[j])])
        cells = []
        for cid in range(len(counts)):
            if counts[cid] <= 0:
                continue
            tok_id = first_token.get(int(cid))
            cells.append(
                {
                    "cluster_id": int(cid),
                    "count": int(counts[cid]),
                    "fraction": float(counts[cid] / total) if total else 0.0,
                    "radius_q95": float(coarse["cell_radius_q95"][cid]),
                    "mean_distance": float(coarse["cell_mean"][cid]),
                    "center": [float(v) for v in C_pca[cid][:pca_dims]],
                    "token_id": tok_id,
                    "token": decode_token(self.tokenizer, tok_id) if tok_id is not None else "",
                }
            )
        cells.sort(key=lambda c: c["count"], reverse=True)
        calib = vl.arrays["exact_calibration_sorted"]
        return {
            "space": str(space),
            "layer": int(layer),
            "dim": int(vl.d),
            "n_train": int(vl.n_train),
            "k": int(coarse["k"]),
            "centroids": C_pca.astype(float).tolist(),
            "cells": cells,
            "points": points,
            "pca_explained": [float(x) for x in stats["pca_explained"][:pca_dims]],
            "exact_calibration": {
                "n": int(calib.size),
                "p10": float(np.percentile(calib, 10)) if calib.size else None,
                "median": float(np.median(calib)) if calib.size else None,
                "p90": float(np.percentile(calib, 90)) if calib.size else None,
                "mean": float(np.mean(calib)) if calib.size else None,
            },
            "meta": vl.meta,
            "source": "voronoi",
        }
