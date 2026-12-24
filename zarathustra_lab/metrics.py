from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .activations import load_activation, load_activation_index
from .clustering import ClusterModel, get_or_build_cluster
from .config import Config
from .stats import (
    load_pca_coords,
    load_stats,
    load_stats_index,
    split_indices,
)
from .utils import (
    StopRequested,
    chunk_ranges,
    ensure_dir,
    percentile_rank,
    read_json,
    write_json,
)


def _pca_project(stats: Dict[str, Any], x: np.ndarray) -> np.ndarray:
    return ((x - stats["pca_mean"]) @ stats["pca_components"]).astype(np.float32)


def _range_fraction(x: np.ndarray, stats: Dict[str, Any]) -> float:
    low = stats["q_low"]
    high = stats["q_high"]
    return float(np.mean((x < low) | (x > high)))


def _global_distance(x: np.ndarray, stats: Dict[str, Any]) -> float:
    z = (x - stats["mean"]) / np.where(stats["std"] < 1e-8, 1.0, stats["std"])
    return float(np.sqrt(np.square(z, dtype=np.float64).sum()))


class Scorer:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.stats_index = load_stats_index(config)
        self.stats_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self.pca_cache: Dict[Tuple[str, int], np.ndarray] = {}
        self.model_cache: Dict[Tuple[str, int, str, int], ClusterModel] = {}
        self.activation_cache: Dict[Tuple[str, int], Any] = {}
        self.knn_ref_cache: Dict[Tuple[str, int], np.ndarray] = {}

    def stats(self, space: str, layer: int) -> Dict[str, Any]:
        key = (space, layer)
        if key not in self.stats_cache:
            self.stats_cache[key] = load_stats(self.config, space, layer)
        return self.stats_cache[key]

    def pca_coords(self, space: str, layer: int):
        key = (space, layer)
        if key not in self.pca_cache:
            self.pca_cache[key] = load_pca_coords(self.config, space, layer)
        return self.pca_cache[key]

    def activation(self, space: str, layer: int):
        key = (space, layer)
        if key not in self.activation_cache:
            self.activation_cache[key] = load_activation(self.config, space, layer, mmap_mode="r")
        return self.activation_cache[key]

    def cluster_model(
        self,
        space: str,
        layer: int,
        mode: Optional[str] = None,
        n_bins: Optional[int] = None,
    ) -> ClusterModel:
        mode = mode or self.config.clustering.grid_mode
        n_bins = int(n_bins if n_bins is not None else self.config.clustering.n_bins)
        key = (space, layer, mode, n_bins)
        if key not in self.model_cache:
            self.model_cache[key] = get_or_build_cluster(
                self.config,
                self.stats_index,
                space,
                layer,
                mode=mode,
                n_bins=n_bins,
                log=lambda *_: None,
            )
        return self.model_cache[key]

    def _knn_ref(self, space: str, layer: int, stats: Dict[str, Any]) -> np.ndarray:
        key = (space, layer)
        if key not in self.knn_ref_cache:
            knn_space = str(stats["knn_space"]) if "knn_space" in stats else "none"
            idx = stats["knn_ref_indices"].astype(np.int64)
            if knn_space == "pca" and idx.size:
                coords = self.pca_coords(space, layer)
                dims = int(stats["knn_dims"])
                self.knn_ref_cache[key] = np.asarray(coords[idx, :dims], dtype=np.float32)
            elif knn_space == "full" and idx.size:
                X = self.activation(space, layer)
                self.knn_ref_cache[key] = np.asarray(X[idx], dtype=np.float32)
            else:
                self.knn_ref_cache[key] = np.zeros((0, 0), dtype=np.float32)
        return self.knn_ref_cache[key]

    def _knn_distance(self, x: np.ndarray, x_pca: np.ndarray, stats: Dict[str, Any], ref: np.ndarray) -> Optional[float]:
        if ref.size == 0:
            return None
        knn_space = str(stats["knn_space"]) if "knn_space" in stats else "none"
        if knn_space == "pca":
            q = x_pca[: int(stats["knn_dims"])]
        elif knn_space == "full":
            q = x
        else:
            return None
        d2 = np.square(ref - q[None, :], dtype=np.float64).sum(axis=1)
        k = min(int(stats["knn_k"]), ref.shape[0])
        part = np.partition(d2, k - 1)[:k]
        return float(math.sqrt(max(0.0, float(part[k - 1]))))

    def _knn_batch(self, Q: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
        n = Q.shape[0]
        out = np.empty(n, dtype=np.float32)
        ref_norm = np.square(ref, dtype=np.float64).sum(axis=1)
        for start, end in chunk_ranges(n, 512):
            qb = Q[start:end]
            d2 = (
                np.square(qb, dtype=np.float64).sum(axis=1)[:, None]
                + ref_norm[None, :]
                - 2.0 * (qb @ ref.T)
            )
            np.maximum(d2, 0.0, out=d2)
            kk = min(k, ref.shape[0])
            part = np.partition(d2, kk - 1, axis=1)[:, kk - 1]
            out[start:end] = np.sqrt(part).astype(np.float32)
        return out

    def score_one(
        self,
        space: str,
        layer: int,
        x: np.ndarray,
        x_pca: Optional[np.ndarray] = None,
        cluster_model: Optional[ClusterModel] = None,
    ) -> Dict[str, Any]:
        stats = self.stats(space, layer)
        if x_pca is None:
            x_pca = _pca_project(stats, x)
        cm = cluster_model or self.cluster_model(space, layer)
        cq = cm.assign(x, x_pca)
        range_fraction = _range_fraction(x, stats)
        d_global = _global_distance(x, stats)
        p_global = percentile_rank(stats["global_dist_sorted"], d_global)
        ref = self._knn_ref(space, layer, stats)
        d_knn = self._knn_distance(x, x_pca, stats, ref)
        p_knn = (
            percentile_rank(stats["knn_calib_sorted"], d_knn)
            if d_knn is not None and stats["knn_calib_sorted"].size
            else None
        )

        components = {
            "coverage": 1.0 - (1.0 if cq.coverage else 0.0),
            "cell": float(cq.p_cell),
            "knn": p_knn,
            "global": float(p_global),
            "range": float(range_fraction),
        }
        weights = self.config.metrics.weights
        num = 0.0
        den = 0.0
        contributions = {}
        for name, value in components.items():
            if value is None:
                continue
            w = float(weights.get(name, 0.0))
            if w <= 0:
                continue
            contrib = w * float(value)
            contributions[name] = contrib
            num += contrib
            den += w
        score = float(num / den) if den > 0 else 0.0

        return {
            "space": space,
            "layer": layer,
            "score": score,
            "components": components,
            "weights_used": {k: float(weights.get(k, 0.0)) for k in components},
            "contributions": contributions,
            "coverage": bool(cq.coverage),
            "cluster_id": cq.cluster_id,
            "cell_key": cq.cell_key,
            "cell_count": cq.cell_count,
            "cell_fraction": cq.cell_fraction,
            "dist_cell": cq.dist_to_center,
            "p_cell": cq.p_cell,
            "d_global": d_global,
            "p_global": p_global,
            "d_knn": d_knn,
            "p_knn": p_knn,
            "range_fraction": range_fraction,
            "bins": cq.bins,
            "cell_center": cq.cell_center,
            "extra": cq.extra,
            "cluster_mode": cm.mode,
            "cluster_n_bins": cm.n_bins,
            "cluster_n_clusters": cm.n_clusters,
        }

    def score_arrays(
        self,
        space: str,
        layer: int,
        x: np.ndarray,
        x_pca: Optional[np.ndarray] = None,
        cluster_model: Optional[ClusterModel] = None,
    ) -> Dict[str, Any]:
        stats = self.stats(space, layer)
        x = np.asarray(x, dtype=np.float32)
        if x_pca is None:
            x_pca = np.asarray([_pca_project(stats, row) for row in x], dtype=np.float32)
        else:
            x_pca = np.asarray(x_pca, dtype=np.float32)
        cm = cluster_model or self.cluster_model(space, layer)

        n = x.shape[0]
        scores = np.empty(n, dtype=np.float32)
        coverage = np.empty(n, dtype=np.float32)
        p_cell = np.empty(n, dtype=np.float32)
        range_fraction = ((x < stats["q_low"][None, :]) | (x > stats["q_high"][None, :])).mean(axis=1).astype(np.float32)
        global_d = np.sqrt(
            np.square((x - stats["mean"][None, :]) / np.where(stats["std"][None, :] < 1e-8, 1.0, stats["std"][None, :]), dtype=np.float64).sum(axis=1)
        ).astype(np.float32)
        p_global = np.searchsorted(stats["global_dist_sorted"], global_d, side="right").astype(np.float32) / max(1, stats["global_dist_sorted"].size)

        ref = self._knn_ref(space, layer, stats)
        knn_space = str(stats["knn_space"]) if "knn_space" in stats else "none"
        d_knn = np.full(n, np.nan, dtype=np.float32)
        p_knn = np.full(n, np.nan, dtype=np.float32)
        if ref.size > 0 and knn_space in {"pca", "full"}:
            Q = x_pca[:, : int(stats["knn_dims"])] if knn_space == "pca" else x
            d_knn = self._knn_batch(Q, ref, int(stats["knn_k"]))
            p_knn = np.searchsorted(stats["knn_calib_sorted"], d_knn, side="right").astype(np.float32) / max(1, stats["knn_calib_sorted"].size)

        weights = self.config.metrics.weights
        w_cov = float(weights.get("coverage", 0.0))
        w_cell = float(weights.get("cell", 0.0))
        w_knn = float(weights.get("knn", 0.0))
        w_glob = float(weights.get("global", 0.0))
        w_range = float(weights.get("range", 0.0))
        den = w_cov + w_cell + w_glob + w_range
        if ref.size > 0 and knn_space in {"pca", "full"}:
            den += w_knn

        cluster_ids = np.empty(n, dtype=np.int32)
        cell_counts = np.empty(n, dtype=np.int32)
        cell_fraction = np.empty(n, dtype=np.float32)
        dists_cell = np.empty(n, dtype=np.float32)
        cell_keys: List[str] = []
        total_cells = float(cm.cell_counts.sum()) if cm.cell_counts.size else 0.0
        for i in range(n):
            cq = cm.assign(x[i], x_pca[i])
            cluster_ids[i] = cq.cluster_id
            cell_counts[i] = cq.cell_count
            cell_fraction[i] = float(cq.cell_count / total_cells) if total_cells else 0.0
            cov = 1.0 if cq.coverage else 0.0
            coverage[i] = cov
            p_cell[i] = cq.p_cell
            dists_cell[i] = cq.dist_to_center
            cell_keys.append(cq.cell_key)
            val = (
                w_cov * (1.0 - cov)
                + w_cell * cq.p_cell
                + w_glob * p_global[i]
                + w_range * range_fraction[i]
            )
            if not math.isnan(p_knn[i]):
                val += w_knn * p_knn[i]
            scores[i] = val / den if den > 0 else 0.0

        return {
            "space": space,
            "layer": layer,
            "score": scores,
            "coverage": coverage,
            "p_cell": p_cell,
            "p_global": p_global,
            "p_knn": p_knn,
            "range_fraction": range_fraction,
            "d_global": global_d,
            "d_knn": d_knn,
            "cluster_id": cluster_ids,
            "cell_count": cell_counts,
            "cell_fraction": cell_fraction,
            "dist_cell": dists_cell,
            "cell_keys": cell_keys,
            "cluster_mode": cm.mode,
            "cluster_n_bins": cm.n_bins,
            "cluster_n_clusters": cm.n_clusters,
        }

    def score_batch(
        self,
        space: str,
        layer: int,
        idx: np.ndarray,
        cluster_model: Optional[ClusterModel] = None,
    ) -> Dict[str, Any]:
        stats = self.stats(space, layer)
        X = self.activation(space, layer)
        coords = self.pca_coords(space, layer)
        x = np.asarray(X[idx], dtype=np.float32)
        x_pca = np.asarray(coords[idx], dtype=np.float32)
        res = self.score_arrays(space, layer, x, x_pca, cluster_model=cluster_model)
        res["idx"] = idx.astype(np.int64)
        return res

    def aggregate_token(self, by_spec: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        vals = [float(v["score"]) for v in by_spec.values()]
        if not vals:
            return {"max": 0.0, "mean": 0.0}
        return {"max": float(max(vals)), "mean": float(sum(vals) / len(vals))}


def _summary(values: np.ndarray) -> Dict[str, Any]:
    if values.size == 0:
        return {"n": 0}
    values = np.asarray(values, dtype=np.float64)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
        "min": float(values.min()),
        "std": float(values.std()),
    }


def compute_metrics_artifacts(
    config: Config,
    token_data: Dict[str, Any],
    state: Any = None,
    log=print,
    stop_event: Any = None,
) -> Dict[str, Any]:
    run_dir = ensure_dir(config.data.run_dir)
    metrics_dir = ensure_dir(run_dir / "metrics")
    existing_index = read_json(metrics_dir / "index.json", default={})
    if existing_index.get("fingerprint") == config.cluster_fingerprint():
        missing = [
            f"{spec['space']}_L{spec['layer']}.npz"
            for spec in existing_index.get("specs", [])
            if not (metrics_dir / f"{spec['space']}_L{spec['layer']}.npz").exists()
        ]
        overall_needed = bool(
            existing_index.get("overall", {}).get("train", {}).get("n", 0)
        )
        if not missing and (not overall_needed or (metrics_dir / "overall.npz").exists()):
            log("Metriken: vorhandene Metriken werden wiederverwendet.")
            return existing_index
    act_index = load_activation_index(config)
    specs = act_index.get("specs", [])
    if not specs:
        raise RuntimeError("Keine Aktivierungsspezifikationen fuer Metriken gefunden.")

    train_idx, val_idx = split_indices(token_data, config.activations.exclude_special)
    rng = np.random.default_rng(config.activations.seed + 777)
    train_take = min(len(train_idx), max(64, config.activations.metric_sample))
    val_take = min(len(val_idx), max(64, config.activations.metric_sample * 2))
    train_sample = np.sort(rng.choice(train_idx, size=train_take, replace=False)) if train_take < len(train_idx) else train_idx
    val_sample = np.sort(rng.choice(val_idx, size=val_take, replace=False)) if val_take < len(val_idx) else val_idx

    scorer = Scorer(config)
    summary_specs: List[Dict[str, Any]] = []
    overall_train_scores: List[np.ndarray] = []
    overall_val_scores: List[np.ndarray] = []
    t0 = time.time()

    for si, spec in enumerate(specs):
        if stop_event is not None and stop_event.is_set():
            raise StopRequested("Metrik-Berechnung gestoppt.")
        space, layer = spec["space"], spec["layer"]
        cm = scorer.cluster_model(space, layer)
        log(f"Metriken: {space} L{layer} ...")
        train_res = scorer.score_batch(space, layer, train_sample, cluster_model=cm)
        val_res = scorer.score_batch(space, layer, val_sample, cluster_model=cm) if val_sample.size else None

        np.savez_compressed(
            metrics_dir / f"{space}_L{layer}.npz",
            train_idx=train_res["idx"],
            train_score=train_res["score"],
            train_coverage=train_res["coverage"],
            train_p_cell=train_res["p_cell"],
            train_p_global=train_res["p_global"],
            train_p_knn=train_res["p_knn"],
            train_range_fraction=train_res["range_fraction"],
            train_cluster_id=train_res["cluster_id"],
            val_idx=(val_res["idx"] if val_res else np.zeros(0, dtype=np.int64)),
            val_score=(val_res["score"] if val_res else np.zeros(0, dtype=np.float32)),
            val_coverage=(val_res["coverage"] if val_res else np.zeros(0, dtype=np.float32)),
            val_p_cell=(val_res["p_cell"] if val_res else np.zeros(0, dtype=np.float32)),
            val_p_global=(val_res["p_global"] if val_res else np.zeros(0, dtype=np.float32)),
            val_p_knn=(val_res["p_knn"] if val_res else np.zeros(0, dtype=np.float32)),
            val_range_fraction=(val_res["range_fraction"] if val_res else np.zeros(0, dtype=np.float32)),
            val_cluster_id=(val_res["cluster_id"] if val_res else np.zeros(0, dtype=np.int32)),
        )

        overall_train_scores.append(train_res["score"])
        if val_res is not None:
            overall_val_scores.append(val_res["score"])

        summary_specs.append(
            {
                "space": space,
                "layer": layer,
                "mode": cm.mode,
                "n_bins": cm.n_bins,
                "n_clusters": cm.n_clusters,
                "train": _summary(train_res["score"]),
                "val": _summary(val_res["score"]) if val_res is not None else {"n": 0},
                "train_coverage_rate": float(train_res["coverage"].mean()) if len(train_res["coverage"]) else 0.0,
                "val_coverage_rate": float(val_res["coverage"].mean()) if val_res is not None and len(val_res["coverage"]) else 0.0,
                "train_p_cell": _summary(train_res["p_cell"]),
                "val_p_cell": _summary(val_res["p_cell"]) if val_res is not None else {"n": 0},
                "train_p_knn": _summary(train_res["p_knn"][~np.isnan(train_res["p_knn"])]) if np.any(~np.isnan(train_res["p_knn"])) else {"n": 0},
                "val_p_knn": _summary(val_res["p_knn"][~np.isnan(val_res["p_knn"])]) if val_res is not None and np.any(~np.isnan(val_res["p_knn"])) else {"n": 0},
            }
        )
        progress = (si + 1) / len(specs)
        if state is not None and hasattr(state, "update"):
            state.update(
                stage="metrics",
                stage_progress=progress,
                message=f"Metriken: {space} L{layer}",
                extra={"elapsed": time.time() - t0},
            )

    overall: Dict[str, Any] = {"train": {"n": 0}, "val": {"n": 0}}
    if overall_train_scores:
        stack = np.stack(overall_train_scores, axis=1)
        overall["train"] = _summary(stack.mean(axis=1))
        overall["train_max"] = _summary(stack.max(axis=1))
        np.savez_compressed(
            metrics_dir / "overall.npz",
            train_idx=train_sample,
            train_mean=stack.mean(axis=1).astype(np.float32),
            train_max=stack.max(axis=1).astype(np.float32),
        )
    if overall_val_scores:
        stack_v = np.stack(overall_val_scores, axis=1)
        overall["val"] = _summary(stack_v.mean(axis=1))
        overall["val_max"] = _summary(stack_v.max(axis=1))

    index = {
        "fingerprint": config.cluster_fingerprint(),
        "specs": summary_specs,
        "overall": overall,
        "train_sample_size": int(train_sample.size),
        "val_sample_size": int(val_sample.size),
        "weights": config.metrics.weights,
        "elapsed": time.time() - t0,
        "note": (
            "p_knn ist eine Stichproben-Schaetzung gegen die in den Stats gespeicherte "
            "kNN-Referenzmenge; p_cell nutzt die exakte Zell-Distanzverteilung der Train-Tokens."
        ),
    }
    write_json(metrics_dir / "index.json", index)
    log(f"Metriken: fertig in {time.time() - t0:.1f}s.")
    return index


def load_metrics_index(config: Config) -> Dict[str, Any]:
    return read_json(Path(config.data.run_dir) / "metrics" / "index.json", default={})


def load_metrics(config: Config, space: str, layer: int) -> Dict[str, np.ndarray]:
    path = Path(config.data.run_dir) / "metrics" / f"{space}_L{layer}.npz"
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}
