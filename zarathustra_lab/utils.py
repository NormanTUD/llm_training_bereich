from __future__ import annotations

import json
import math
import os
import random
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


def get_device(preference: str = "auto"):
    import torch

    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "mps":
        return torch.device(
            "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
        )
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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
