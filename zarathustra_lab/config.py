from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar, get_type_hints


CONFIG_REVISION = 26

GUTENBERG_URLS = [
    "https://gutenberg.pglaf.org/7/2/0/7205/7205-0.txt",
    "https://mirrors.xmission.com/gutenberg/7/2/0/7205/7205-0.txt",
    "https://www.gutenberg.org/cache/epub/7205/pg7205.txt",
    "https://www.gutenberg.org/files/7205/7205-0.txt",
    "https://www.gutenberg.org/dirs/7/2/0/7205/7205-0.txt",
]


@dataclass
class DataConfig:
    data_dir: str = "data"
    run_dir: str = "runs/default"
    text_path: str = "data/zarathustra.txt"
    raw_path: str = "data/zarathustra_raw.txt"
    qa_path: str = "data/qa.jsonl"
    qa_count: int = 20000
    extra_texts_enabled: bool = True
    extra_texts_dir: str = "data/nietzsche"
    extra_raw_dir: str = "data/nietzsche_raw"
    combined_text_path: str = "data/nietzsche_all.txt"
    urls: List[str] = field(default_factory=lambda: list(GUTENBERG_URLS))
    download: bool = True
    val_fraction: float = 0.08
    split_mode: str = "random"  # contiguous | random | none
    min_paragraph_chars: int = 20
    max_chars: int = 0  # 0 = use the whole cleaned text
    spotlight_text: str = "Der Mensch ist ein Seil,"
    spotlight_repeats: int = 50
    use_training_context: bool = True
    min_context_chars: int = 8
    min_context_tokens: int = 2
    seed: int = 42


@dataclass
class TokenizerConfig:
    vocab_size: int = 2048
    min_frequency: int = 2


@dataclass
class ModelConfig:
    context_length: int = 256
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 192
    d_ff: int = 768
    dropout: float = 0.25
    label_smoothing: float = 0.08
    tie_weights: bool = True
    init_std: float = 0.02


@dataclass
class TrainConfig:
    device: str = "auto"  # auto | cpu | cuda | mps
    batch_size: int = 24
    auto_batch_size: bool = True
    batch_size_max: int = 4096
    batch_ram_fraction: float = 0.7
    gpu_memory_fraction: float = 0.8
    auto_steps_from_batch: bool = True
    target_epochs_pretrain: float = 120.0
    target_epochs_posttrain: float = 150.0
    min_steps_pretrain: int = 300
    min_steps_posttrain: int = 200
    max_steps: int = 3500
    qa_enabled: bool = True
    qa_max_steps: int = 1500
    qa_learning_rate: float = 5e-4
    qa_val_fraction: float = 0.1
    qa_test_fraction: float = 0.1
    qa_curriculum: bool = False
    eval_interval: int = 100
    eval_batches: int = 10
    learning_rate: float = 3e-3
    adaptive_lr: bool = True
    lr_min_factor: float = 0.05
    lr_decay: float = 0.7
    lr_patience: int = 30
    lr_stagnation_threshold: float = 5e-4
    lr_ema_alpha: float = 0.05
    val_lr_patience: int = 2
    val_lr_stagnation_threshold: float = 1e-3
    weight_decay: float = 8e-2
    warmup_steps: int = 100
    grad_clip: float = 1.0
    epoch_sampler: bool = True
    patience: int = 5
    convergence_stop: bool = True
    convergence_patience: int = 4
    resume_extra_steps_when_done: int = 500
    min_improvement_abs: float = 0.002
    min_improvement_rel: float = 0.001
    min_train_improvement_abs: float = 0.01
    min_train_improvement_rel: float = 0.01
    min_train_loss_slope: float = 5e-5
    extend_steps_chunk: int = 500
    num_threads: int = 2
    log_interval: int = 20
    checkpoint_selection: str = "best"  # best | last
    autosave: bool = True
    autosave_interval: int = 50
    autosave_keep: int = 3
    quick: bool = False
    seed: int = 42


@dataclass
class ActivationConfig:
    spaces: List[str] = field(
        default_factory=lambda: ["residual", "attention", "mlp", "logits"]
    )
    mlp_mode: str = "hidden"  # hidden (d_ff) | out (d_model)
    overlap: float = 0.5
    storage_dtype: str = "float16"
    exclude_special: bool = True
    stats_sample: int = 20000
    pca_store_dims: int = 16
    pca_fit_sample: int = 20000
    knn_k: int = 10
    knn_ref_size: int = 16000
    knn_calib_size: int = 4000
    metric_sample: int = 4000
    seed: int = 42


@dataclass
class ClusterConfig:
    grid_mode: str = "full"  # full | pca | pq | kmeans
    n_bins: int = 4
    pca_grid_dims: int = 4
    pq_blocks: int = 8
    pq_codebook_size: int = 16
    kmeans_clusters: int = 64
    kmeans_dims: int = 32
    kmeans_iterations: int = 20
    kmeans_sample: int = 16000
    bin_low_q: float = 0.5
    bin_high_q: float = 99.5
    sweep_n_bins: List[int] = field(
        default_factory=lambda: [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32]
    )
    sweep_sample: int = 12000
    viz_bins: int = 8
    viz_dims: int = 2
    seed: int = 42


@dataclass
class VoronoiConfig:
    enabled: bool = True
    spaces: List[str] = field(default_factory=lambda: ["residual", "mlp"])
    k_per_layer: int = 64
    k_overrides: Dict[str, int] = field(default_factory=dict)
    kmeans_sample: int = 12000
    kmeans_iterations: int = 20
    exact_calibration_samples: int = 160
    exact_knn_k: int = 10
    coverage_knn_factor: float = 1.0
    coverage_pcell_threshold: float = 0.95
    coverage_radius_factor: float = 1.0
    build_full: bool = True
    build_live: bool = True
    viz_sample: int = 6000


@dataclass
class LiveConfig:
    enabled: bool = False
    sample_tokens: int = 3000
    auto_every_checkpoint: int = 1
    include_val: bool = True
    keep_builds: int = 2


@dataclass
class MetricConfig:
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "coverage": 0.25,
            "cell": 0.20,
            "knn": 0.25,
            "global": 0.15,
            "range": 0.15,
        }
    )
    cell_distance_space: str = "auto"  # auto | full | pca
    knn_distance_space: str = "auto"  # auto | full | pca
    aggregate: str = "both"  # max | mean | both
    p_cell_empty: float = 1.0


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8765
    open_browser: bool = True
    auth_token: str = ""  # optional API token; empty = no auth


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    activations: ActivationConfig = field(default_factory=ActivationConfig)
    clustering: ClusterConfig = field(default_factory=ClusterConfig)
    metrics: MetricConfig = field(default_factory=MetricConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    voronoi: VoronoiConfig = field(default_factory=VoronoiConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    # ------------------------------------------------------------------ io
    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        return _dataclass_from_dict(cls, data)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["_revision"] = CONFIG_REVISION
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------ validation
    def _coerce_numeric(self) -> None:
        for obj in [
            self.data,
            self.tokenizer,
            self.model,
            self.train,
            self.activations,
            self.clustering,
            self.metrics,
            self.live,
            self.voronoi,
            self.server,
        ]:
            hints = get_type_hints(type(obj))
            for f in dataclasses.fields(obj):
                val = getattr(obj, f.name)
                ftype = hints.get(f.name)
                if ftype is int and not isinstance(val, bool):
                    try:
                        setattr(obj, f.name, int(val))
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"{type(obj).__name__}.{f.name} muss eine ganze Zahl sein "
                            f"(aktuell: {val!r})."
                        ) from None
                elif ftype is float:
                    try:
                        setattr(obj, f.name, float(val))
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"{type(obj).__name__}.{f.name} muss eine Zahl sein "
                            f"(aktuell: {val!r})."
                        ) from None
                elif ftype is bool and isinstance(val, str):
                    setattr(
                        obj,
                        f.name,
                        val.strip().lower() in {"1", "true", "yes", "on"},
                    )
                elif getattr(ftype, "__origin__", None) is list:
                    args = getattr(ftype, "__args__", ())
                    if args and args[0] is int and isinstance(val, list):
                        try:
                            setattr(obj, f.name, [int(x) for x in val])
                        except (TypeError, ValueError):
                            raise ValueError(
                                f"{type(obj).__name__}.{f.name} muss eine Liste "
                                f"ganzer Zahlen sein (aktuell: {val!r})."
                            ) from None
        if not isinstance(self.metrics.weights, dict):
            raise ValueError(
                "metrics.weights muss ein Objekt/Dict sein "
                f"(aktuell: {self.metrics.weights!r})."
            )
        try:
            self.metrics.weights = {
                str(k): float(v) for k, v in self.metrics.weights.items()
            }
        except (TypeError, ValueError):
            raise ValueError(
                "metrics.weights muss Zahlen enthalten "
                f"(aktuell: {self.metrics.weights!r})."
            ) from None

    def validate(self) -> "Config":
        self._coerce_numeric()
        d, t, m, tr = self.data, self.tokenizer, self.model, self.train
        a, c, me, lv, vo = self.activations, self.clustering, self.metrics, self.live, self.voronoi

        if not (0.0 <= d.val_fraction < 1.0):
            raise ValueError("data.val_fraction muss in [0, 1) liegen.")
        if d.split_mode not in {"contiguous", "random", "none"}:
            raise ValueError("data.split_mode muss contiguous, random oder none sein.")
        if d.max_chars < 0:
            raise ValueError("data.max_chars muss >= 0 sein.")
        if d.min_paragraph_chars < 1:
            raise ValueError("data.min_paragraph_chars muss >= 1 sein.")
        if d.qa_count < 1:
            raise ValueError("data.qa_count muss >= 1 sein.")
        if d.spotlight_repeats < 0:
            raise ValueError("data.spotlight_repeats muss >= 0 sein.")
        if d.min_context_chars < 1:
            raise ValueError("data.min_context_chars muss >= 1 sein.")
        if d.min_context_tokens < 1:
            raise ValueError("data.min_context_tokens muss >= 1 sein.")

        if t.vocab_size < 128:
            raise ValueError("tokenizer.vocab_size muss >= 128 sein.")
        if t.min_frequency < 1:
            raise ValueError("tokenizer.min_frequency muss >= 1 sein.")

        if m.context_length < 8:
            raise ValueError("model.context_length muss >= 8 sein.")
        if m.n_layers < 1:
            raise ValueError("model.n_layers muss >= 1 sein.")
        if m.d_model < 8 or m.d_model % m.n_heads != 0:
            raise ValueError("model.d_model muss >= 8 und durch n_heads teilbar sein.")
        if m.d_ff < m.d_model:
            raise ValueError("model.d_ff muss >= d_model sein.")
        if not (0.0 <= m.dropout < 1.0):
            raise ValueError("model.dropout muss in [0, 1) liegen.")
        if not (0.0 <= m.label_smoothing < 0.5):
            raise ValueError("model.label_smoothing muss in [0, 0.5) liegen.")

        if tr.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("train.device muss auto, cpu, cuda oder mps sein.")
        if tr.batch_size < 1 or tr.max_steps < 1:
            raise ValueError("train.batch_size und train.max_steps muessen >= 1 sein.")
        if tr.batch_size_max < 1:
            raise ValueError("train.batch_size_max muss >= 1 sein.")
        if not (0.05 <= tr.batch_ram_fraction <= 0.95):
            raise ValueError("train.batch_ram_fraction muss in [0.05, 0.95] liegen.")
        if not (0.1 <= tr.gpu_memory_fraction <= 0.95):
            raise ValueError("train.gpu_memory_fraction muss in [0.1, 0.95] liegen.")
        if tr.target_epochs_pretrain <= 0:
            raise ValueError("train.target_epochs_pretrain muss > 0 sein.")
        if tr.target_epochs_posttrain <= 0:
            raise ValueError("train.target_epochs_posttrain muss > 0 sein.")
        if tr.min_steps_pretrain < 1:
            raise ValueError("train.min_steps_pretrain muss >= 1 sein.")
        if tr.min_steps_posttrain < 1:
            raise ValueError("train.min_steps_posttrain muss >= 1 sein.")
        if tr.qa_max_steps < 1:
            raise ValueError("train.qa_max_steps muss >= 1 sein.")
        if not (0.0 < tr.lr_min_factor <= 1.0):
            raise ValueError("train.lr_min_factor muss in (0, 1] liegen.")
        if not (0.0 < tr.lr_decay < 1.0):
            raise ValueError("train.lr_decay muss in (0, 1) liegen.")
        if tr.lr_patience < 1:
            raise ValueError("train.lr_patience muss >= 1 sein.")
        if tr.lr_stagnation_threshold < 0:
            raise ValueError("train.lr_stagnation_threshold muss >= 0 sein.")
        if not (0.0 < tr.lr_ema_alpha <= 1.0):
            raise ValueError("train.lr_ema_alpha muss in (0, 1] liegen.")
        if tr.val_lr_patience < 1:
            raise ValueError("train.val_lr_patience muss >= 1 sein.")
        if tr.val_lr_stagnation_threshold < 0:
            raise ValueError("train.val_lr_stagnation_threshold muss >= 0 sein.")
        if tr.qa_learning_rate <= 0:
            raise ValueError("train.qa_learning_rate muss > 0 sein.")
        if not (0.0 <= tr.qa_val_fraction < 1.0):
            raise ValueError("train.qa_val_fraction muss in [0, 1) liegen.")
        if not (0.0 <= tr.qa_test_fraction < 1.0):
            raise ValueError("train.qa_test_fraction muss in [0, 1) liegen.")
        if tr.qa_val_fraction + tr.qa_test_fraction >= 1.0:
            raise ValueError("train.qa_val_fraction + qa_test_fraction muss < 1 sein.")
        if tr.autosave_keep < 1:
            raise ValueError("train.autosave_keep muss >= 1 sein.")
        if tr.eval_interval < 1 or tr.eval_batches < 1:
            raise ValueError("train.eval_interval und eval_batches muessen >= 1 sein.")
        if tr.num_threads < 1:
            raise ValueError("train.num_threads muss >= 1 sein.")
        if tr.checkpoint_selection not in {"best", "last"}:
            raise ValueError("train.checkpoint_selection muss best oder last sein.")
        if tr.autosave_interval < 1:
            raise ValueError("train.autosave_interval muss >= 1 sein.")
        if tr.convergence_patience < 1:
            raise ValueError("train.convergence_patience muss >= 1 sein.")
        if tr.min_improvement_abs < 0 or tr.min_improvement_rel < 0:
            raise ValueError("train.min_improvement_* muessen >= 0 sein.")
        if tr.min_train_improvement_abs < 0 or tr.min_train_improvement_rel < 0:
            raise ValueError("train.min_train_improvement_* muessen >= 0 sein.")
        if tr.min_train_loss_slope < 0:
            raise ValueError("train.min_train_loss_slope muss >= 0 sein.")
        if tr.extend_steps_chunk < 1:
            raise ValueError("train.extend_steps_chunk muss >= 1 sein.")
        if tr.resume_extra_steps_when_done < 1:
            raise ValueError("train.resume_extra_steps_when_done muss >= 1 sein.")

        allowed_spaces = {"residual", "attention", "mlp", "logits"}
        a.spaces = list(dict.fromkeys(a.spaces))
        if not a.spaces or any(s not in allowed_spaces for s in a.spaces):
            raise ValueError(
                "activations.spaces muss eine nicht-leere Teilmenge von "
                f"{sorted(allowed_spaces)} sein."
            )
        if a.mlp_mode not in {"hidden", "out"}:
            raise ValueError("activations.mlp_mode muss hidden oder out sein.")
        if not (0.0 <= a.overlap < 1.0):
            raise ValueError("activations.overlap muss in [0, 1) liegen.")
        if a.storage_dtype not in {"float16", "float32"}:
            raise ValueError("activations.storage_dtype muss float16 oder float32 sein.")
        if a.knn_k < 1:
            raise ValueError("activations.knn_k muss >= 1 sein.")
        if a.pca_store_dims < 2:
            raise ValueError("activations.pca_store_dims muss >= 2 sein.")

        if c.grid_mode not in {"full", "pca", "pq", "kmeans"}:
            raise ValueError("clustering.grid_mode muss full, pca, pq oder kmeans sein.")
        if c.n_bins < 2:
            raise ValueError("clustering.n_bins muss >= 2 sein.")
        if c.pca_grid_dims < 2:
            raise ValueError("clustering.pca_grid_dims muss >= 2 sein.")
        if c.pq_blocks < 1 or c.pq_codebook_size < 2:
            raise ValueError("clustering.pq_blocks >= 1 und pq_codebook_size >= 2.")
        if c.kmeans_clusters < 2:
            raise ValueError("clustering.kmeans_clusters muss >= 2 sein.")
        if not (0.0 <= c.bin_low_q < c.bin_high_q <= 100.0):
            raise ValueError("clustering.bin_low_q < bin_high_q muss in [0, 100] sein.")
        if c.viz_dims not in {2, 3}:
            raise ValueError("clustering.viz_dims muss 2 oder 3 sein.")
        if c.viz_bins < 2:
            raise ValueError("clustering.viz_bins muss >= 2 sein.")
        c.sweep_n_bins = sorted({int(n) for n in c.sweep_n_bins if int(n) >= 2})
        if not c.sweep_n_bins:
            raise ValueError("clustering.sweep_n_bins darf nicht leer sein.")

        needed_pca = max(3, c.pca_grid_dims)
        if c.grid_mode == "kmeans" and c.kmeans_dims > 0:
            needed_pca = max(needed_pca, min(c.kmeans_dims, a.pca_store_dims))
        if a.pca_store_dims < needed_pca:
            a.pca_store_dims = needed_pca

        if me.aggregate not in {"max", "mean", "both"}:
            raise ValueError("metrics.aggregate muss max, mean oder both sein.")
        if me.cell_distance_space not in {"auto", "full", "pca"}:
            raise ValueError("metrics.cell_distance_space muss auto, full oder pca sein.")
        if me.knn_distance_space not in {"auto", "full", "pca"}:
            raise ValueError("metrics.knn_distance_space muss auto, full oder pca sein.")
        if any(v < 0 for v in me.weights.values()):
            raise ValueError("metrics.weights muessen nicht-negativ sein.")
        total = float(sum(me.weights.values()))
        if total <= 0:
            raise ValueError("metrics.weights muessen eine positive Summe haben.")
        me.weights = {k: float(v) / total for k, v in me.weights.items()}

        if lv.sample_tokens < 64:
            raise ValueError("live.sample_tokens muss >= 64 sein.")
        if lv.auto_every_checkpoint < 1:
            raise ValueError("live.auto_every_checkpoint muss >= 1 sein.")
        if lv.keep_builds < 1:
            raise ValueError("live.keep_builds muss >= 1 sein.")

        allowed_voro = {"residual", "attention", "mlp", "logits"}
        vo.spaces = list(dict.fromkeys(vo.spaces))
        if not vo.spaces or any(s not in allowed_voro for s in vo.spaces):
            raise ValueError(
                "voronoi.spaces muss eine nicht-leere Teilmenge von "
                f"{sorted(allowed_voro)} sein."
            )
        if vo.k_per_layer < 2:
            raise ValueError("voronoi.k_per_layer muss >= 2 sein.")
        if vo.coverage_knn_factor <= 0:
            raise ValueError("voronoi.coverage_knn_factor muss > 0 sein.")
        if vo.coverage_radius_factor <= 0:
            raise ValueError("voronoi.coverage_radius_factor muss > 0 sein.")
        if not (0.0 <= vo.coverage_pcell_threshold <= 1.0):
            raise ValueError("voronoi.coverage_pcell_threshold muss in [0, 1] liegen.")
        if vo.kmeans_sample < vo.k_per_layer:
            raise ValueError("voronoi.kmeans_sample muss >= k_per_layer sein.")
        if vo.kmeans_iterations < 1:
            raise ValueError("voronoi.kmeans_iterations muss >= 1 sein.")
        if vo.exact_calibration_samples < 8:
            raise ValueError("voronoi.exact_calibration_samples muss >= 8 sein.")
        if vo.exact_knn_k < 1:
            raise ValueError("voronoi.exact_knn_k muss >= 1 sein.")
        for key, value in vo.k_overrides.items():
            if int(value) < 2:
                raise ValueError(f"voronoi.k_overrides[{key}] muss >= 2 sein.")

        if not (0 < self.server.port < 65536):
            raise ValueError("server.port muss in (0, 65536) liegen.")

        return self

    # -------------------------------------------------------------- quick
    def apply_quick(self) -> "Config":
        self.train.quick = True
        if self.data.max_chars == 0:
            self.data.max_chars = 50000
        self.tokenizer.vocab_size = min(self.tokenizer.vocab_size, 1024)
        self.model.context_length = min(self.model.context_length, 64)
        self.model.n_layers = 1
        self.model.n_heads = 4
        self.model.d_model = 64
        self.model.d_ff = 128
        self.train.batch_size = min(self.train.batch_size, 16)
        self.train.max_steps = min(self.train.max_steps, 80)
        self.train.qa_max_steps = min(self.train.qa_max_steps, 60)
        self.train.auto_batch_size = False
        self.train.warmup_steps = min(self.train.warmup_steps, max(1, self.train.max_steps // 10))
        self.train.eval_interval = min(self.train.eval_interval, 40)
        self.train.eval_batches = min(self.train.eval_batches, 5)
        self.train.patience = min(self.train.patience, 2)
        self.activations.stats_sample = min(self.activations.stats_sample, 2000)
        self.activations.pca_fit_sample = min(self.activations.pca_fit_sample, 2000)
        self.activations.pca_store_dims = min(self.activations.pca_store_dims, 8)
        self.activations.knn_ref_size = min(self.activations.knn_ref_size, 1000)
        self.activations.knn_calib_size = min(self.activations.knn_calib_size, 300)
        self.activations.metric_sample = min(self.activations.metric_sample, 300)
        self.activations.knn_k = min(self.activations.knn_k, 5)
        self.clustering.sweep_sample = min(self.clustering.sweep_sample, 1000)
        self.clustering.kmeans_sample = min(self.clustering.kmeans_sample, 1000)
        self.clustering.kmeans_iterations = min(self.clustering.kmeans_iterations, 8)
        self.live.sample_tokens = min(self.live.sample_tokens, 800)
        self.live.keep_builds = min(self.live.keep_builds, 1)
        self.voronoi.spaces = ["residual", "mlp"]
        self.voronoi.k_per_layer = min(self.voronoi.k_per_layer, 16)
        self.voronoi.kmeans_sample = min(self.voronoi.kmeans_sample, 1500)
        self.voronoi.kmeans_iterations = min(self.voronoi.kmeans_iterations, 8)
        self.voronoi.exact_calibration_samples = min(self.voronoi.exact_calibration_samples, 24)
        self.voronoi.viz_sample = min(self.voronoi.viz_sample, 1000)
        return self.validate()

    # --------------------------------------------------------------- hashes
    def _hash(self, obj: Any) -> str:
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def data_fingerprint(self) -> str:
        data = dataclasses.asdict(self.data)
        for key in ("use_training_context", "min_context_chars", "min_context_tokens"):
            data.pop(key, None)
        return self._hash(
            {
                "data": data,
                "tokenizer": dataclasses.asdict(self.tokenizer),
            }
        )

    def model_fingerprint(self) -> str:
        return self._hash(
            {
                "data": self.data_fingerprint(),
                "model": dataclasses.asdict(self.model),
                "train": {
                    k: v
                    for k, v in dataclasses.asdict(self.train).items()
                    if k not in {
                        "quick", "num_threads", "autosave", "autosave_interval",
                        "max_steps", "patience", "eval_interval", "eval_batches",
                        "log_interval", "qa_enabled", "qa_max_steps",
                        "qa_learning_rate", "qa_val_fraction",
                    }
                },
            }
        )

    def activation_fingerprint(self) -> str:
        return self._hash(
            {
                "model": self.model_fingerprint(),
                "activations": dataclasses.asdict(self.activations),
            }
        )

    def cluster_fingerprint(self) -> str:
        return self._hash(
            {
                "activation": self.activation_fingerprint(),
                "clustering": dataclasses.asdict(self.clustering),
                "metrics": dataclasses.asdict(self.metrics),
            }
        )


T = TypeVar("T")


def _dataclass_from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
    hints = get_type_hints(cls)
    kwargs: Dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        ftype = hints.get(f.name, f.type)
        if dataclasses.is_dataclass(ftype) and isinstance(value, dict):
            kwargs[f.name] = _dataclass_from_dict(ftype, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def deep_patch(config: Config, patch: Dict[str, Any]) -> Config:
    """Return a validated Config with a nested dict patch applied."""
    base = config.to_dict()
    _deep_update(base, patch)
    return Config.from_dict(base).validate()


def _deep_update(dst: Dict[str, Any], patch: Dict[str, Any]) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_update(dst[key], value)
        else:
            dst[key] = value
