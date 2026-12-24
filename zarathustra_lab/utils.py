from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


class StopRequested(Exception):
    """Raised when the user requests a cooperative stop."""


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _cuda_usable(torch_mod) -> bool:
    try:
        if not torch_mod.cuda.is_available() or torch_mod.cuda.device_count() < 1:
            return False
        torch_mod.cuda.init()
        probe = torch_mod.zeros(1, device="cuda")
        probe = probe + 1
        torch_mod.cuda.synchronize()
        del probe
        return True
    except Exception:
        return False


def _mps_usable(torch_mod) -> bool:
    try:
        mps = getattr(torch_mod.backends, "mps", None)
        return bool(mps and mps.is_available())
    except Exception:
        return False


def get_device(preference: str = "auto"):
    import torch

    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        return torch.device("cuda" if _cuda_usable(torch) else "cpu")
    if preference == "mps":
        return torch.device("mps" if _mps_usable(torch) else "cpu")
    if _cuda_usable(torch):
        return torch.device("cuda")
    if _mps_usable(torch):
        return torch.device("mps")
    return torch.device("cpu")


def configure_device_backend(device) -> None:
    """Enable fast CUDA/CPU backends safely for the selected device."""
    try:
        import torch

        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
    except Exception:
        pass


def read_gpu_memory() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "available": False,
        "torch_cuda": False,
        "torch_version": "",
        "name": None,
        "device_index": None,
        "device_count": 0,
        "total_bytes": 0,
        "free_bytes": 0,
        "used_bytes": 0,
        "cu_major": None,
        "cu_minor": None,
        "bf16": False,
    }
    try:
        import torch

        info["torch_cuda"] = bool(torch.cuda.is_available())
        info["torch_version"] = str(getattr(torch, "__version__", ""))
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return info
        idx = int(torch.cuda.current_device())
        props = torch.cuda.get_device_properties(idx)
        free, total = torch.cuda.mem_get_info(idx)
        info.update(
            {
                "available": True,
                "name": torch.cuda.get_device_name(idx),
                "device_index": idx,
                "device_count": int(torch.cuda.device_count()),
                "total_bytes": int(total),
                "free_bytes": int(free),
                "used_bytes": int(max(0, total - free)),
                "cu_major": int(getattr(props, "major", 0)),
                "cu_minor": int(getattr(props, "minor", 0)),
                "bf16": bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)()),
            }
        )
    except Exception:
        pass
    return info


def jsonable(value: Any) -> Any:
    """Convert numpy/torch values into JSON-serialisable Python objects."""
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, (np.ndarray,)):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if hasattr(value, "item"):
        try:
            return jsonable(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return jsonable(value.tolist())
        except Exception:
            pass
    return str(value)


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(jsonable(data), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def format_bytes(num: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if abs(num) < 1024.0:
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} PiB"


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {seconds:.0f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m"


def chunk_ranges(n: int, chunk_size: int) -> Iterator[Tuple[int, int]]:
    for start in range(0, n, chunk_size):
        yield start, min(n, start + chunk_size)


def effective_sample_size(n: int, requested: int) -> int:
    return int(min(max(0, n), max(1, requested)))


def sample_indices(n: int, k: int, rng: np.random.Generator, exclude: Optional[Sequence[int]] = None) -> np.ndarray:
    if k >= n:
        return np.arange(n, dtype=np.int64)
    if exclude is None or len(exclude) == 0:
        return rng.choice(n, size=k, replace=False).astype(np.int64)
    mask = np.ones(n, dtype=bool)
    mask[np.asarray(exclude, dtype=np.int64)] = False
    pool = np.flatnonzero(mask)
    if len(pool) <= k:
        return pool.astype(np.int64)
    return rng.choice(pool, size=k, replace=False).astype(np.int64)


def entropy_from_counts(counts: Sequence[float]) -> Tuple[float, float]:
    counts = np.asarray(counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return 0.0, 1.0
    p = counts[counts > 0] / total
    h = float(-(p * np.log(p)).sum())
    return h, float(np.exp(h))


def coverage_fraction(counts: Sequence[float], fraction: float = 0.9) -> int:
    counts = np.asarray(counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return 0
    order = np.argsort(counts)[::-1]
    cum = np.cumsum(counts[order]) / total
    return int(np.searchsorted(cum, fraction) + 1)


class Timer:
    def __init__(self) -> None:
        self.start = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.start

    def reset(self) -> None:
        self.start = time.time()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return float(a / b) if b else default


def percentile_rank(sorted_values: np.ndarray, x: float) -> float:
    if sorted_values.size == 0:
        return 0.0
    idx = int(np.searchsorted(sorted_values, x, side="right"))
    return float(idx) / float(sorted_values.size)


def topk_indices(values: np.ndarray, k: int) -> List[int]:
    k = min(k, values.size)
    if k <= 0:
        return []
    idx = np.argpartition(values, -k)[-k:]
    return [int(i) for i in idx[np.argsort(values[idx])[::-1]]]

def read_system_memory() -> Dict[str, Any]:
    """Read physical RAM and swap info (Linux /proc, safe fallback to zeros)."""
    info: Dict[str, Any] = {
        "ram_total_bytes": 0,
        "ram_available_bytes": 0,
        "swap_total_bytes": 0,
        "swap_free_bytes": 0,
        "swap_used_bytes": 0,
        "process_rss_bytes": 0,
    }
    try:
        values: Dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts:
                values[key] = int(parts[0]) * 1024
        total = int(values.get("MemTotal", 0))
        available = int(values.get("MemAvailable", values.get("MemFree", 0)))
        swap_total = int(values.get("SwapTotal", 0))
        swap_free = int(values.get("SwapFree", 0))
        info.update(
            {
                "ram_total_bytes": total,
                "ram_available_bytes": available,
                "swap_total_bytes": swap_total,
                "swap_free_bytes": swap_free,
                "swap_used_bytes": max(0, swap_total - swap_free),
            }
        )
    except Exception:
        pass
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        info["process_rss_bytes"] = pages * page_size
    except Exception:
        pass
    return info


def estimate_model_parameter_count(model_cfg: Any, vocab_size: int) -> int:
    d = int(model_cfg.d_model)
    ff = int(model_cfg.d_ff)
    layers = int(model_cfg.n_layers)
    ctx = int(model_cfg.context_length)
    vocab = int(vocab_size)
    # tok_emb (tied with lm_head) + pos_emb + blocks (qkv, proj, fc1, fc2, LayerNorms) + ln_f
    return int(vocab * d + ctx * d + layers * (4 * d * d + 2 * d * ff + 4 * d) + 2 * d)


def auto_batch_plan(config: Any) -> Dict[str, Any]:
    """Compute a safe automatic batch size from available physical RAM.

    Budget is ``train.batch_ram_fraction`` of total physical RAM (default 70%).
    Swap is not treated as free memory; used swap is subtracted conservatively.
    """
    mem = read_system_memory()
    tcfg = config.train
    mcfg = config.model
    vocab = int(config.tokenizer.vocab_size)
    fraction = float(getattr(tcfg, "batch_ram_fraction", 0.7))
    auto = bool(getattr(tcfg, "auto_batch_size", True))
    max_batch = max(1, int(getattr(tcfg, "batch_size_max", 256)))
    configured = max(1, int(tcfg.batch_size))

    params = estimate_model_parameter_count(mcfg, vocab)
    param_bytes = params * 16  # weights + grads + AdamW states (fp32)
    d = int(mcfg.d_model)
    ff = int(mcfg.d_ff)
    ctx = int(mcfg.context_length)
    layers = int(mcfg.n_layers)
    heads = int(mcfg.n_heads)
    # Flash/SDPA does not materialize full attention matrices; AMP stores
    # activations in bf16/fp16. These factors match typical GPU usage much
    # better than the old conservative FP32 estimate.
    per_token_layer = (6 * d + 2 * ff) * 4
    base_activation = int(ctx * (layers * per_token_layer + vocab * 4 + 4 * d * 4))
    cpu_activation_per_sample = max(1, base_activation * 2)
    gpu_activation_per_sample = max(1, int(base_activation * 0.6))

    total = int(mem["ram_total_bytes"])
    available = int(mem["ram_available_bytes"])
    swap_used = int(mem["swap_used_bytes"])
    rss = int(mem["process_rss_bytes"])
    ram_cap = int(total * fraction) if total > 0 else 0
    physical_free_no_swap = max(0, available - swap_used) if total > 0 else 0
    usable = min(max(0, ram_cap - rss), physical_free_no_swap) if total > 0 else 0
    by_ram = int(max(0, usable - param_bytes) // cpu_activation_per_sample) if total > 0 else 0

    device_pref = str(getattr(tcfg, "device", "auto"))
    gpu = read_gpu_memory() if device_pref in {"auto", "cuda"} else {"available": False}
    gpu_available = bool(gpu.get("available")) and device_pref in {"auto", "cuda"}
    gpu_fraction = float(getattr(tcfg, "gpu_memory_fraction", 0.8))

    if gpu_available:
        device_type = "cuda"
        gpu_total = int(gpu.get("total_bytes", 0))
        gpu_free = int(gpu.get("free_bytes", 0))
        # Target ~80% of currently free VRAM (and never more than total*fraction).
        usable_gpu = int(min(gpu_total, gpu_free) * gpu_fraction)
        gpu_context_overhead = int(0.5 * 1024 * 1024 * 1024)  # CUDA context/cudnn workspace
        available_for_batch = max(0, usable_gpu - param_bytes - gpu_context_overhead)
        by_mem = int(available_for_batch // gpu_activation_per_sample)
        activation_per_sample = gpu_activation_per_sample
        usable_for_display = usable_gpu
        if auto:
            batch_size = max(1, min(by_mem, max_batch))
            limiting = "max_batch" if by_mem > max_batch else "gpu_vram"
        else:
            batch_size = configured
            limiting = "fixed"
    else:
        device_type = "cpu"
        gpu_total = int(gpu.get("total_bytes", 0))
        gpu_free = int(gpu.get("free_bytes", 0))
        usable_gpu = 0
        by_mem = by_ram
        activation_per_sample = cpu_activation_per_sample
        usable_for_display = usable
        if total > 0:
            if auto:
                batch_size = max(1, min(by_ram, max_batch))
                limiting = "max_batch" if by_ram > max_batch else "ram"
            else:
                batch_size = configured
                limiting = "fixed"
        else:
            batch_size = configured if not auto else max(1, min(configured, max_batch))
            limiting = "unbekannt"

    return {
        "auto": auto,
        "batch_size": int(batch_size),
        "configured_batch_size": configured,
        "max_batch_size": max_batch,
        "batch_ram_fraction": fraction,
        "gpu_memory_fraction": gpu_fraction,
        "device_type": device_type,
        "gpu_available": bool(gpu_available),
        "gpu_name": gpu.get("name"),
        "gpu_total_bytes": gpu_total,
        "gpu_free_bytes": gpu_free,
        "gpu_used_bytes": int(gpu.get("used_bytes", 0)),
        "gpu_usable_bytes": int(usable_gpu),
        "gpu_bf16": bool(gpu.get("bf16")),
        "ram_total_bytes": total,
        "ram_available_bytes": available,
        "swap_total_bytes": int(mem["swap_total_bytes"]),
        "swap_free_bytes": int(mem["swap_free_bytes"]),
        "swap_used_bytes": swap_used,
        "process_rss_bytes": rss,
        "ram_cap_bytes": int(ram_cap),
        "physical_free_no_swap_bytes": int(physical_free_no_swap),
        "usable_bytes": int(usable_for_display),
        "model_parameter_count": int(params),
        "model_and_optimizer_bytes": int(param_bytes),
        "activation_bytes_per_sample": int(activation_per_sample),
        "batch_memory_estimate_bytes": int(param_bytes + batch_size * activation_per_sample),
        "by_ram_batch_size": int(by_ram),
        "by_memory_batch_size": int(by_mem),
        "limiting_factor": limiting,
        "safety_factor": 0.6 if device_type == "cuda" else 2.0,
    }

def code_revision() -> str:
    try:
        root = Path(__file__).resolve().parent.parent
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
    except Exception:
        return ""


def file_sha256(path: str | Path) -> str:
    target = Path(path)
    if not target.exists() or not target.is_file():
        return ""
    h = hashlib.sha256()
    with target.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
