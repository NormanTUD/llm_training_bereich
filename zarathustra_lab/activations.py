from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .config import Config
from .utils import StopRequested, ensure_dir, read_json, write_json


def space_specs(config: Config) -> List[Dict[str, Any]]:
    m = config.model
    specs: List[Dict[str, Any]] = []
    for space in config.activations.spaces:
        if space == "residual":
            for layer in range(m.n_layers + 1):
                specs.append(
                    {
                        "space": "residual",
                        "layer": layer,
                        "dim": m.d_model,
                        "label": "Embedding" if layer == 0 else f"Residual Block {layer}",
                    }
                )
        elif space == "attention":
            for layer in range(1, m.n_layers + 1):
                specs.append(
                    {
                        "space": "attention",
                        "layer": layer,
                        "dim": m.d_model,
                        "label": f"Attention Block {layer}",
                    }
                )
        elif space == "mlp":
            dim = m.d_ff if config.activations.mlp_mode == "hidden" else m.d_model
            for layer in range(1, m.n_layers + 1):
                specs.append(
                    {
                        "space": "mlp",
                        "layer": layer,
                        "dim": dim,
                        "label": f"MLP Block {layer} ({config.activations.mlp_mode})",
                    }
                )
        elif space == "logits":
            specs.append(
                {
                    "space": "logits",
                    "layer": m.n_layers,
                    "dim": 0,  # filled with vocab size later
                    "label": "Next-Token Logits",
                }
            )
    return specs


def activation_filename(space: str, layer: int) -> str:
    return f"{space}_L{layer}.npy"


def extract_activations(
    config: Config,
    model,
    token_data: Dict[str, Any],
    device: torch.device,
    fingerprint: str,
    state: Any = None,
    log=print,
    stop_event: Any = None,
) -> Dict[str, Any]:
    run_dir = ensure_dir(config.data.run_dir)
    act_dir = ensure_dir(run_dir / "activations")
    index_path = act_dir / "index.json"
    existing = read_json(index_path, default={})
    if existing.get("fingerprint") == fingerprint:
        missing = [
            s
            for s in existing.get("specs", [])
            if not (act_dir / s["file"]).exists()
        ]
        if not missing:
            log("Aktivierungen: vorhandene Extraktion wird wiederverwendet.")
            return existing

    full_ids = token_data["tokens"]
    n_tokens = int(len(full_ids))
    special = token_data["special"]
    vocab_size = int(token_data["meta"].get("vocab_size", 0))
    if n_tokens == 0:
        raise RuntimeError("Keine Tokens fuer die Aktivierungsextraktion.")

    specs = space_specs(config)
    for spec in specs:
        if spec["space"] == "logits":
            spec["dim"] = vocab_size
        spec["file"] = activation_filename(spec["space"], spec["layer"])
        spec["dtype"] = config.activations.storage_dtype
    specs = [s for s in specs if s["dim"] > 0]

    dtype = np.float16 if config.activations.storage_dtype == "float16" else np.float32
    memmaps: Dict[tuple, np.memmap] = {}
    for spec in specs:
        path = act_dir / spec["file"]
        if path.exists():
            path.unlink()
        memmaps[(spec["space"], spec["layer"])] = np.lib.format.open_memmap(
            path, mode="w+", dtype=dtype, shape=(n_tokens, spec["dim"])
        )

    ctx = config.model.context_length
    stride = max(1, int(round(ctx * (1.0 - config.activations.overlap))))
    windows: List[Dict[str, Any]] = []
    for block_start in range(0, n_tokens, stride):
        block_end = min(n_tokens, block_start + stride)
        window_start = max(0, block_end - ctx)
        window = np.asarray(full_ids[window_start:block_end], dtype=np.int64)
        if window.size:
            windows.append(
                {
                    "block_start": block_start,
                    "block_end": block_end,
                    "window_start": window_start,
                    "window": window,
                }
            )
    total = len(windows)
    start_time = time.time()
    model.eval()
    model.set_mlp_mode(config.activations.mlp_mode)
    batch_size = 8
    processed = 0

    log(
        "Aktivierungen: extrahiere "
        f"{n_tokens} Tokens in {total} Fenstern (ctx={ctx}, stride={stride}, "
        f"batch={batch_size})."
    )

    def write_acts(batch: List[Dict[str, Any]]) -> None:
        nonlocal processed
        if not batch:
            return
        if stop_event is not None and stop_event.is_set():
            raise StopRequested("Aktivierungsextraktion gestoppt.")
        x = torch.as_tensor(
            np.stack([w["window"] for w in batch]), dtype=torch.long, device=device
        )
        _, acts, _ = model(x, return_activations=True)
        for bi, w in enumerate(batch):
            block_start = w["block_start"]
            block_end = w["block_end"]
            own_start = block_start - w["window_start"]
            own_end = block_end - w["window_start"]
            for spec in specs:
                space, layer = spec["space"], spec["layer"]
                if space == "residual":
                    arr = acts["residual"][layer]
                elif space == "attention":
                    arr = acts["attention"][layer - 1]
                elif space == "mlp":
                    arr = acts["mlp"][layer - 1]
                elif space == "logits":
                    arr = acts["logits"][0]
                else:
                    continue
                chunk = (
                    arr[bi, own_start:own_end, :]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                    .astype(dtype, copy=False)
                )
                memmaps[(space, layer)][block_start:block_end] = chunk
        processed += len(batch)
        elapsed = time.time() - start_time
        progress = processed / max(1, total)
        if state is not None and hasattr(state, "update"):
            state.update(
                stage="activations",
                stage_progress=progress,
                message=f"Aktivierungen: Fenster {processed}/{total}",
                extra={"elapsed": elapsed},
            )
        if processed % max(1, total // 40) < len(batch) or processed == total:
            log(
                f"Aktivierungen: {processed}/{total} Fenster "
                f"({100 * progress:.1f}%, {elapsed:.1f}s)."
            )

    with torch.inference_mode():
        full_batch: List[Dict[str, Any]] = []
        for w in windows:
            if len(w["window"]) == ctx:
                full_batch.append(w)
                if len(full_batch) >= batch_size:
                    write_acts(full_batch)
                    full_batch = []
            else:
                if full_batch:
                    write_acts(full_batch)
                    full_batch = []
                write_acts([w])
        if full_batch:
            write_acts(full_batch)

    for mm in memmaps.values():
        mm.flush()
    del memmaps

    index = {
        "fingerprint": fingerprint,
        "n_tokens": n_tokens,
        "n_special": int(special.sum()),
        "context_length": ctx,
        "overlap": config.activations.overlap,
        "stride": stride,
        "mlp_mode": config.activations.mlp_mode,
        "storage_dtype": config.activations.storage_dtype,
        "specs": specs,
        "elapsed": time.time() - start_time,
    }
    write_json(index_path, index)
    log(
        f"Aktivierungen: fertig in {time.time() - start_time:.1f}s "
        f"({len(specs)} Tensoren)."
    )
    return index


def load_activation_index(config: Config) -> Dict[str, Any]:
    return read_json(Path(config.data.run_dir) / "activations" / "index.json", default={})


def load_activation(config: Config, space: str, layer: int, mmap_mode: str = "r"):
    path = Path(config.data.run_dir) / "activations" / activation_filename(space, layer)
    if not path.exists():
        raise FileNotFoundError(f"Aktivierungsdatei fehlt: {path}")
    return np.load(path, mmap_mode=mmap_mode)
