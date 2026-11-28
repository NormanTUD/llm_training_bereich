from __future__ import annotations

import copy
import hashlib
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .activations import extract_activations
from .clustering import get_or_build_cluster
from .config import Config
from .metrics import Scorer, compute_metrics_artifacts
from .stats import compute_stats
from .utils import StopRequested, ensure_dir, now_iso, read_json, write_json
from .voronoi import build_voronoi_layer


def _stats_fingerprint(cfg: Config, prefix: str) -> str:
    payload = (
        f"{prefix}|{cfg.activation_fingerprint()}|{cfg.clustering.bin_low_q}|"
        f"{cfg.clustering.bin_high_q}|{cfg.activations.stats_sample}|"
        f"{cfg.activations.pca_store_dims}|{cfg.activations.knn_k}|"
        f"{cfg.activations.knn_ref_size}|{cfg.activations.knn_calib_size}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _sample(
    cfg: Config,
    token_data: Dict[str, Any],
    full: bool,
) -> tuple[Dict[str, Any], int, int]:
    tokens = np.asarray(token_data["tokens"])
    split = np.asarray(token_data["split"])
    special = np.asarray(token_data["special"])
    paragraph_ids = np.asarray(
        token_data.get("paragraph_ids", np.full(len(tokens), -1, dtype=np.int32))
    )
    n_total = len(tokens)
    if full or cfg.live.sample_tokens <= 0 or cfg.live.sample_tokens >= n_total:
        start = 0
        idx = np.arange(n_total, dtype=np.int64)
        is_full = True
    else:
        n = max(64, int(cfg.live.sample_tokens))
        start = int(np.random.default_rng(cfg.train.seed + n).integers(0, max(1, n_total - n)))
        idx = np.arange(start, min(n_total, start + n), dtype=np.int64)
        is_full = False
    live = {
        "tokens": tokens[idx].astype(np.int32),
        "split": split[idx].astype(np.int8),
        "special": special[idx].astype(np.int8),
        "paragraph_ids": paragraph_ids[idx].astype(np.int32),
        "meta": dict(token_data.get("meta", {})),
    }
    return live, start, 1 if is_full else 0


def build_live_feature_space(
    main_config: Config,
    token_data: Dict[str, Any],
    model,
    device,
    build_dir: str | Path,
    full: bool,
    checkpoint_id: str,
    checkpoint_step: Optional[int],
    state: Any = None,
    log=print,
    stop_event: Any = None,
) -> Dict[str, Any]:
    build_dir = ensure_dir(build_dir)
    live_token_data, start, _ = _sample(main_config, token_data, full)

    np.save(build_dir / "tokens.npy", live_token_data["tokens"])
    np.save(build_dir / "split.npy", live_token_data["split"])
    np.save(build_dir / "special.npy", live_token_data["special"])
    np.save(build_dir / "paragraph_ids.npy", live_token_data["paragraph_ids"])

    live_cfg = copy.deepcopy(main_config)
    live_cfg.data.run_dir = str(build_dir)
    live_cfg.data.max_chars = 0
    live_cfg.train.quick = False
    live_cfg.live.enabled = False
    live_cfg.save(build_dir / "config.json")

    fingerprint = hashlib.sha256(
        (
            f"live|{checkpoint_id}|{full}|{start}|{len(live_token_data['tokens'])}|"
            f"{live_cfg.activation_fingerprint()}"
        ).encode("utf-8")
    ).hexdigest()[:20]

    if stop_event is not None and stop_event.is_set():
        raise StopRequested("Live-Feature-Space gestoppt.")
    if state is not None:
        state.update(
            stage="live",
            stage_progress=0.03,
            message=(
                f"Live-Feature-Space: {len(live_token_data['tokens'])} Tokens "
                f"({'alle' if full else 'Stichprobe'}) — Aktivierungen ..."
            ),
        )
    log(
        f"Live: starte {'vollen' if full else 'Stichproben'}-Build "
        f"({len(live_token_data['tokens'])} Tokens, Start {start}, Checkpoint {checkpoint_id})."
    )

    act_index = extract_activations(
        live_cfg,
        model,
        live_token_data,
        device,
        fingerprint,
        state=state,
        log=log,
        stop_event=stop_event,
    )
    if stop_event is not None and stop_event.is_set():
        raise StopRequested("Live-Feature-Space gestoppt.")
    stats_fp = _stats_fingerprint(live_cfg, fingerprint)
    stats_index = compute_stats(
        live_cfg,
        live_token_data,
        stats_fp,
        state=state,
        log=log,
        stop_event=stop_event,
    )

    specs = act_index.get("specs", [])
    for i, spec in enumerate(specs):
        if stop_event is not None and stop_event.is_set():
            raise StopRequested("Live-Feature-Space gestoppt.")
        space, layer = str(spec["space"]), int(spec["layer"])
        if state is not None:
            state.update(
                stage="live",
                stage_progress=0.62 + 0.22 * (i / max(1, len(specs))),
                message=f"Live-Cluster: {space} L{layer}",
            )
        get_or_build_cluster(
            live_cfg,
            stats_index,
            space,
            layer,
            mode=live_cfg.clustering.grid_mode,
            n_bins=live_cfg.clustering.n_bins,
            log=log,
        )

    if stop_event is not None and stop_event.is_set():
        raise StopRequested("Live-Feature-Space gestoppt.")
    metrics_index = compute_metrics_artifacts(
        live_cfg, live_token_data, state=state, log=log, stop_event=stop_event
    )
    voronoi_index = {"specs": []}
    if main_config.voronoi.enabled and main_config.voronoi.build_live:
        order = {space: i for i, space in enumerate(main_config.voronoi.spaces)}
        specs = [s for s in specs if s.get("space") in main_config.voronoi.spaces]
        specs.sort(key=lambda s: (order.get(s.get("space"), 99), int(s.get("layer", 0))))
        for i, spec in enumerate(specs):
            if stop_event is not None and stop_event.is_set():
                raise StopRequested("Live-Voronoi gestoppt.")
            space = str(spec["space"])
            if state is not None:
                state.update(
                    stage="voronoi",
                    stage_progress=i / max(1, len(specs)),
                    message=f"Live-Voronoi: {space} L{int(spec['layer'])}",
                )
            build_voronoi_layer(
                live_cfg,
                space,
                int(spec["layer"]),
                live_token_data,
                state=state,
                log=log,
                stop_event=stop_event,
            )
        voronoi_index = read_json(build_dir / "voronoi" / "index.json", default={"specs": []})
    scorer = Scorer(live_cfg)

    meta = {
        "build_id": build_dir.name,
        "full": bool(full),
        "sample_tokens": int(len(live_token_data["tokens"])),
        "start": int(start),
        "checkpoint_id": checkpoint_id,
        "checkpoint_step": checkpoint_step,
        "created_at": now_iso(),
        "run_dir": str(build_dir),
        "source": "live",
        "n_total_tokens": int(len(token_data["tokens"])),
    }
    write_json(build_dir / "live_meta.json", meta)
    log(
        f"Live: fertig — {meta['sample_tokens']} Tokens, "
        f"{'alle' if full else 'Stichprobe'}, Build {build_dir.name}."
    )
    return {
        "config": live_cfg,
        "scorer": scorer,
        "token_data": live_token_data,
        "activation_index": act_index,
        "stats_index": stats_index,
        "metrics_index": metrics_index,
        "voronoi_index": voronoi_index,
        "meta": meta,
    }


def prune_live_builds(main_config: Config, active_build_id: str) -> None:
    root = Path(main_config.data.run_dir) / "live"
    if not root.exists():
        return
    dirs = [p for p in root.iterdir() if p.is_dir() and p.name != active_build_id]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    keep = max(0, int(main_config.live.keep_builds) - 1)
    for old in dirs[keep:]:
        shutil.rmtree(old, ignore_errors=True)
