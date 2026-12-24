from __future__ import annotations

import codecs
import copy
import hashlib
import math
import re
import shutil
import threading
import time
import traceback
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .activations import (
    extract_activations,
    load_activation,
    load_activation_index,
    space_specs,
)
from .clustering import (
    build_viz_grid,
    cluster_sweep,
    get_or_build_cluster,
)
from .config import Config, deep_patch
from .data import ensure_dataset, load_dataset
from .live import build_live_feature_space, prune_live_builds
from .metrics import (
    Scorer,
    compute_metrics_artifacts,
    load_metrics,
    load_metrics_index,
)
from .model import build_model, load_model, save_model
from .qa import (
    build_qa_sequences,
    ensure_qa_dataset,
    evaluate_qa_metrics,
    format_qa_prompt,
    qa_fingerprint,
)
from .stats import (
    compute_stats,
    load_pca_coords,
    load_stats,
    load_stats_index,
    split_indices,
)
from .tokenizer import (
    build_token_sequences,
    decode_ids,
    decode_token,
    decode_token_displays,
    load_token_data,
    load_tokenizer,
    special_ids,
    token_bytes,
    train_or_load_tokenizer,
)
from .train import load_best_model, train_model
from .voronoi import VoronoiAnalyzer, build_voronoi_layer
from .utils import (
    StopRequested,
    auto_batch_plan,
    configure_device_backend,
    ensure_dir,
    code_revision,
    file_sha256,
    format_bytes,
    get_device,
    read_gpu_memory,
    jsonable,
    now_iso,
    read_json,
    set_seed,
    write_json,
)


STAGES = ["data", "tokenizer", "training", "activations", "stats", "clusters", "metrics", "voronoi", "ready"]


def stats_fingerprint(config: Config) -> str:
    payload = (
        f"{config.activation_fingerprint()}|{config.clustering.bin_low_q}|"
        f"{config.clustering.bin_high_q}|{config.activations.stats_sample}|"
        f"{config.activations.pca_store_dims}|{config.activations.pca_fit_sample}|"
        f"{config.activations.knn_k}|{config.activations.knn_ref_size}|"
        f"{config.activations.knn_calib_size}|{config.metrics.knn_distance_space}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class State:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.stage = "idle"
        self.stage_progress = 0.0
        self.message = "Bereit."
        self.error: Optional[str] = None
        self.logs: deque[str] = deque(maxlen=1200)
        self.live_history: deque[Dict[str, Any]] = deque(maxlen=3000)
        self.extra: Dict[str, Any] = {}
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.stage_status = {s: "pending" for s in STAGES}
        self.stage_progresses = {s: 0.0 for s in STAGES}
        self.log_path: Optional[Path] = None

    def set_stage(self, stage: str, message: Optional[str] = None, progress: float = 0.0) -> None:
        with self.lock:
            if self.started_at is None:
                self.started_at = time.time()
            self.stage = stage
            self.stage_progress = float(max(0.0, min(1.0, progress)))
            self.stage_progresses[stage] = self.stage_progress
            if message is not None:
                self.message = message
            if stage in self.stage_status:
                for s in STAGES:
                    if STAGES.index(s) < STAGES.index(stage):
                        if self.stage_status[s] != "error":
                            self.stage_status[s] = "done"
                if self.stage_status[stage] != "error":
                    self.stage_status[stage] = "running"
            self.error = None

    def update(
        self,
        stage: Optional[str] = None,
        stage_progress: Optional[float] = None,
        message: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.lock:
            if stage is not None and stage != self.stage:
                self.set_stage(stage, message=message, progress=stage_progress or 0.0)
            else:
                if stage_progress is not None:
                    self.stage_progress = float(max(0.0, min(1.0, stage_progress)))
                    if self.stage in self.stage_progresses:
                        self.stage_progresses[self.stage] = self.stage_progress
                if message is not None:
                    self.message = message
            if extra:
                self.extra.update(extra)
                if "step" in extra and "train_loss" in extra:
                    entry = {
                        "step": int(extra["step"]),
                        "train_loss": float(extra["train_loss"]),
                        "lr": float(extra.get("lr", 0.0)),
                        "elapsed": float(extra.get("elapsed", 0.0)),
                    }
                    if extra.get("val_loss") is not None:
                        entry["val_loss"] = float(extra["val_loss"])
                    if self.live_history and self.live_history[-1]["step"] == entry["step"]:
                        self.live_history[-1].update(entry)
                    else:
                        self.live_history.append(entry)

    def log(self, message: str) -> None:
        line = f"[{now_iso()}] {message}"
        with self.lock:
            self.logs.append(line)
            path = self.log_path
        print(line, flush=True)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except Exception:
                pass

    def finish(self, message: str = "Bereit.") -> None:
        with self.lock:
            self.stage = "ready"
            self.stage_progress = 1.0
            self.stage_progresses["ready"] = 1.0
            self.stage_status["ready"] = "done"
            for s in STAGES:
                if self.stage_status[s] not in {"error"}:
                    self.stage_status[s] = "done"
            self.message = message
            self.finished_at = time.time()
            self.error = None

    def fail(self, error: str) -> None:
        with self.lock:
            self.stage_status[self.stage] = "error"
            self.error = error
            self.message = "Fehler."
            self.finished_at = time.time()

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            if self.stage == "ready":
                overall = 1.0
            elif self.stage in STAGES:
                overall = (STAGES.index(self.stage) + self.stage_progress) / len(STAGES)
            else:
                overall = 0.0
            return {
                "stage": self.stage,
                "stage_index": STAGES.index(self.stage) if self.stage in STAGES else -1,
                "stages": [
                    {
                        "name": s,
                        "status": self.stage_status[s],
                        "progress": self.stage_progresses[s],
                    }
                    for s in STAGES
                ],
                "overall_progress": float(max(0.0, min(1.0, overall))),
                "stage_progress": self.stage_progress,
                "message": self.message,
                "error": self.error,
                "logs": list(self.logs)[-300:],
                "live_history": list(self.live_history)[-1000:],
                "extra": dict(self.extra),
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed": (time.time() - self.started_at) if self.started_at else 0.0,
            }


def _spec_key(spec: Dict[str, Any]) -> Tuple[str, int]:
    return str(spec["space"]), int(spec["layer"])


class Runtime:
    def __init__(self, config: Config, state: State) -> None:
        self.config = config
        self.state = state
        self.lock = threading.RLock()
        self.model_lock = threading.RLock()
        self.pipeline_thread: Optional[threading.Thread] = None
        self.ready = False
        self.full_artifacts_valid = False
        self.analysis_pending = False
        self.analysis_active = False
        self.model_ready = False
        self.stop_event = threading.Event()
        self.live_stop_event = threading.Event()
        self.stopped = False
        self.stop_requested = False
        self.device = get_device(config.train.device)
        configure_device_backend(self.device)
        self.tokenizer = None
        self.token_data: Optional[Dict[str, Any]] = None
        self.model = None
        self.model_step: Optional[int] = None
        self.model_val_loss: Optional[float] = None
        self.model_source: Optional[str] = None
        self.live_state = State()
        self.live_lock = threading.RLock()
        self.live_thread: Optional[threading.Thread] = None
        self.live_config: Optional[Config] = None
        self.live_scorer: Optional[Scorer] = None
        self.live_token_data: Optional[Dict[str, Any]] = None
        self.live_stats_index: Dict[str, Any] = {}
        self.live_metrics_index: Dict[str, Any] = {}
        self.live_activation_index: Dict[str, Any] = {}
        self.live_meta: Dict[str, Any] = {}
        self.live_ready = False
        self.live_checkpoint_count = 0
        self.voronoi_index: Dict[str, Any] = {}
        self.voronoi_analyzer: Optional[VoronoiAnalyzer] = None
        self.live_voronoi_index: Dict[str, Any] = {}
        self.live_voronoi_analyzer: Optional[VoronoiAnalyzer] = None
        self._training_text_norm: Optional[str] = None
        self._paragraphs: Optional[List[str]] = None
        self._full_text: Optional[str] = None
        self._full_encoding: Any = None
        self._full_norm_encoding: Any = None
        self._paragraph_split_cache: Dict[int, str] = {}
        self._context_record_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._activation_arrays: Dict[Tuple[str, int], Any] = {}
        self._token_byte_cache: Dict[int, List[bytes]] = {}
        self._likelihood_cache: Dict[str, Dict[str, Any]] = {}
        self.activation_index: Dict[str, Any] = {}
        self.stats_index: Dict[str, Any] = {}
        self.metrics_index: Dict[str, Any] = {}
        self.scorer: Optional[Scorer] = None
        self.cluster_models: Dict[Tuple[str, int], Any] = {}
        self.dataset_meta: Dict[str, Any] = {}
        self._last_error: Optional[str] = None
        self.state.log_path = Path(config.data.run_dir) / "pipeline.log"

    # ------------------------------------------------------------- helpers
    @property
    def run_dir(self) -> Path:
        return Path(self.config.data.run_dir)

    def is_running(self) -> bool:
        return bool(self.pipeline_thread and self.pipeline_thread.is_alive())

    def request_stop(self) -> Dict[str, Any]:
        with self.lock:
            live_running = self.live_thread is not None and self.live_thread.is_alive()
            if not self.is_running() and not live_running:
                return {
                    "ok": False,
                    "message": "Es läuft gerade kein Training und kein Live-Build.",
                    "status": self.status(),
                }
            self.stop_requested = True
            self.stop_event.set()
            self.live_stop_event.set()
            self.state.log(
                "Stop angefordert. Der aktuelle Schritt/Fenster wird noch beendet, "
                "danach bricht der Lauf ab."
            )
            return {
                "ok": True,
                "message": "Stop angefordert. Warte auf den aktuellen Schritt.",
                "status": self.status(),
            }

    def _require_ready(self) -> None:
        if not self.ready:
            raise RuntimeError("Die Pipeline ist noch nicht bereit.")
        self.ensure_loaded()

    def _require_model(self) -> None:
        if not self.model_ready or self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "Das Modell ist noch nicht geladen. Bitte warten, bis das Training "
                "einen Checkpoint geschrieben hat."
            )

    def ensure_model_loaded(self) -> None:
        """Load tokenizer and checkpoint for direct questions without full artifacts."""
        cfg = self.config
        with self.lock:
            if self.tokenizer is None:
                self.tokenizer = load_tokenizer(cfg)
            if self.model is None:
                model, payload = load_best_model(cfg, self.device)
                model.set_mlp_mode(cfg.activations.mlp_mode)
                with self.model_lock:
                    self.model = model
                    self.model_ready = True
                    if payload.get("step") is not None:
                        self.model_step = int(payload["step"])
                    self.model_val_loss = payload.get("val_loss")
                    self.model_source = "model_best.pt"
            with self.model_lock:
                self.model_ready = True

    def specs(self) -> List[Dict[str, Any]]:
        return list(self.activation_index.get("specs", []))

    def _spec_by_key(self, space: str, layer: int) -> Dict[str, Any]:
        for spec in self.specs():
            if spec["space"] == space and int(spec["layer"]) == layer:
                return spec
        raise KeyError(f"Unbekannter Feature-Space: {space} L{layer}")

    def _active_source(self) -> Optional[Dict[str, Any]]:
        with self.live_lock:
            if self.ready and self.scorer is not None:
                return {
                    "name": "full",
                    "config": self.config,
                    "scorer": self.scorer,
                    "token_data": self.token_data,
                    "activation_index": self.activation_index,
                    "stats_index": self.stats_index,
                    "metrics_index": self.metrics_index,
                    "run_dir": self.run_dir,
                    "meta": {"source": "full", "checkpoint_step": self.model_step},
                }
            if self.live_ready and self.live_scorer is not None and self.live_config is not None:
                return {
                    "name": "live",
                    "config": self.live_config,
                    "scorer": self.live_scorer,
                    "token_data": self.live_token_data,
                    "activation_index": self.live_activation_index,
                    "stats_index": self.live_stats_index,
                    "metrics_index": self.live_metrics_index,
                    "run_dir": Path(self.live_config.data.run_dir),
                    "meta": dict(self.live_meta),
                }
        return None

    def _active_spec(self, src: Dict[str, Any], space: str, layer: int) -> Dict[str, Any]:
        for spec in src["activation_index"].get("specs", []):
            if str(spec["space"]) == space and int(spec["layer"]) == int(layer):
                return spec
        raise KeyError(
            f"Space/Layer {space} L{layer} ist in der aktiven Quelle nicht vorhanden."
        )

    def _active_voronoi(self) -> Optional[Dict[str, Any]]:
        if self.ready and self.voronoi_analyzer is not None:
            return {"name": "full", "analyzer": self.voronoi_analyzer, "meta": {"source": "full"}}
        if self.live_ready and self.live_voronoi_analyzer is not None:
            return {"name": "live", "analyzer": self.live_voronoi_analyzer, "meta": dict(self.live_meta)}
        return None

    def voronoi_layers(self, space: Optional[str] = None, k: Optional[int] = None) -> Dict[str, Any]:
        src = self._active_voronoi()
        if src is None:
            return {"layers": [], "source": None, "readiness": self.readiness()}
        space_order = {s: i for i, s in enumerate(self.config.voronoi.spaces)}
        layers = [
            s
            for s in src["analyzer"].layers()
            if str(s.get("space")) in self.config.voronoi.spaces
            and (space is None or str(s.get("space")) == space)
        ]
        layers = sorted(
            layers,
            key=lambda s: (space_order.get(str(s.get("space")), 99), int(s.get("layer", 0))),
        )
        out_layers: List[Dict[str, Any]] = []
        for meta in layers:
            item = dict(meta)
            try:
                vl = src["analyzer"].layer(str(meta["space"]), int(meta["layer"]))
                coarse = vl.coarse(k)
                item["k"] = int(coarse["k"])
                counts = coarse["cell_counts"]
                total = float(counts.sum()) if counts.size else 0.0
                item["cells"] = [
                    {
                        "cluster_id": int(i),
                        "count": int(counts[i]),
                        "fraction": float(counts[i] / total) if total else 0.0,
                        "radius_q95": float(coarse["cell_radius_q95"][i]),
                        "mean_distance": float(coarse["cell_mean"][i]),
                    }
                    for i in range(len(counts))
                ]
            except Exception as exc:  # noqa: BLE001
                item["cells"] = []
                item["error"] = str(exc)
            out_layers.append(item)
        return {
            "layers": out_layers,
            "source": src["name"],
            "spaces": sorted({str(s.get("space")) for s in out_layers}),
            "meta": jsonable(src["meta"]),
            "readiness": self.readiness(),
        }

    def voronoi_layer_payload(
        self,
        space: str,
        layer: int,
        k: Optional[int] = None,
        sample: int = 6000,
        pca_dims: int = 3,
    ) -> Dict[str, Any]:
        src = self._active_voronoi()
        if src is None:
            raise RuntimeError(self.readiness()["actionable"])
        out = src["analyzer"].layer_payload(
            space, layer, k=k, sample=sample, pca_dims=pca_dims
        )
        out["source"] = src["name"]
        out["source_meta"] = jsonable(src["meta"])
        out["readiness"] = self.readiness()
        return out

    def _active_specs(self, src: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if src is not None:
            specs = list(src["activation_index"].get("specs", []))
            if specs:
                return specs
        specs = space_specs(self.config)
        vocab = self.tokenizer.get_vocab_size() if self.tokenizer is not None else 0
        for spec in specs:
            if spec["space"] == "logits":
                spec["dim"] = vocab
        return [spec for spec in specs if spec["dim"] > 0]

    def readiness(self) -> Dict[str, Any]:
        stage = self.state.stage
        live_snap = self.live_state.snapshot()
        src = self._active_source()
        source = src["name"] if src else None
        stage_text = {
            "idle": (
                "Noch kein Lauf gestartet.",
                "Es wurde absichtlich noch nicht trainiert.",
                "Klicke im Pipeline-Tab auf „Training starten“ oder lade passende vorhandene Artefakte.",
            ),
            "data": (
                "Daten werden vorbereitet.",
                "Der Text wird geladen, bereinigt und in Train/Val gesplittet.",
                "Warte auf den Tokenizer; danach startet das Training. Feature-Space-Scores brauchen ein Modell.",
            ),
            "tokenizer": (
                "Tokenizer wird trainiert/geladen.",
                "Das BPE-Vokabular wird aus den Trainings-Paragraphen gebaut.",
                "Warte auf das Training. Der Generator wird nach dem ersten Checkpoint verfügbar.",
            ),
            "training": (
                "Training läuft.",
                "Das Modell lernt; nach Step 1 gibt es einen Early-Checkpoint.",
                "Der Generator funktioniert nach Step 1. Live-Feature-Space startet nach einem Checkpoint; volle Scores folgen nach Training + Statistik.",
            ),
            "activations": (
                "Aktivierungen werden extrahiert.",
                "Das Modell ist geladen; jetzt werden pro Layer/Spaces die Aktivierungen aller Tokens berechnet.",
                "Der Generator funktioniert bereits. Warte auf Statistik/Cluster für volle Scores oder starte einen Live-Build auf einer Stichprobe.",
            ),
            "stats": (
                "Statistik, PCA und kNN werden berechnet.",
                "Pro Dimension werden Quantile, PCA-Projektionen und Distanzverteilungen berechnet.",
                "Der Generator funktioniert bereits. Volle Feature-Space-Scores folgen nach Clustern und Metriken.",
            ),
            "clusters": (
                "Voronoi-Cluster werden gebaut.",
                "Die Trainings-Aktivierungen werden in Zellen/Cluster einsortiert und gezählt.",
                "Volle Scores folgen nach der Metrik-Berechnung.",
            ),
            "metrics": (
                "Novelty-Metriken werden berechnet.",
                "Für eine Trainings-/Val-Stichprobe werden Coverage, kNN-, Zell- und globale Distanzen berechnet.",
                "Fast fertig: Danach werden die vollen Feature-Space-Scores freigeschaltet. Live-Scores können bereits verfügbar sein.",
            ),
            "voronoi": (
                "Voronoi-Kerne und Regionen werden berechnet.",
                "Alle Trainings-Residualpunkte werden als exakte Seeds gespeichert; zusätzlich entstehen grobe k-Means-Regionen pro Layer.",
                "Warte auf den Abschluss. Danach kannst du exakte Punkt-Distanzen und Regionen/Hit-Unhit im Voronoi-Tab nutzen.",
            ),
            "ready": (
                "Alles bereit.",
                "Modell, Aktivierungen, Cluster und Metriken sind geladen.",
                "Du kannst Feature Space, Generator und Modellbibliothek nutzen.",
            ),
        }
        title, detail, actionable = stage_text.get(
            stage,
            ("Pipeline-Status", self.state.message or "", "Siehe Pipeline-Log."),
        )
        live_running = self.live_thread is not None and self.live_thread.is_alive()
        live_stage = live_snap.get("stage")
        live_message = live_snap.get("message")
        if self.analysis_pending and not self.ready and not self.state.error and not self.stopped and not self.is_running():
            title = "Training fertig — Analyse auf allen Daten ausstehend."
            detail = (
                "Aktivierungen, Statistik, Cluster, Metriken und Voronoi wurden nach dem "
                "Training nicht automatisch berechnet."
            )
            actionable = (
                "Klicke auf der Startseite oder im Pipeline-Tab auf "
                "„Analyse auf allen Daten“ — dann wird der komplette Trainingskorpus "
                "einmal durchgegangen."
            )
        elif self.state.error:
            title = "Pipeline-Fehler."
            detail = "Ein Schritt ist fehlgeschlagen; die Artefakte sind unvollständig."
            actionable = "Öffne den Pipeline-Tab und lies den Fehler im Log. Behebe die Ursache und starte den Lauf erneut."
        elif self.stopped:
            title = "Lauf gestoppt."
            detail = (
                "Der Lauf wurde auf deinen Wunsch beendet. Ein Checkpoint ist geladen; "
                "die restlichen Feature-Space-Artefakte fehlen."
            )
            if self.live_ready:
                detail += (
                    f" Live-Scores von Step {self.live_meta.get('checkpoint_step')} "
                    "bleiben verfügbar."
                )
            actionable = (
                "Der Generator funktioniert mit dem geladenen Checkpoint. "
                "Starte einen neuen Lauf für volle Scores, berechne einen Live-Feature-Space "
                "oder speichere das Modell in der Modellbibliothek."
            )
        elif live_running:
            title = "Live-Feature-Space wird berechnet."
            detail = (
                f"Der Live-Build läuft gerade: {live_stage} — {live_message}. "
                f"Die Haupt-Pipeline ist bei {stage}: {self.state.message}."
            )
            if self.live_ready:
                detail += (
                    f" Die bisherigen Live-Scores von Step "
                    f"{self.live_meta.get('checkpoint_step')} bleiben sichtbar, "
                    "bis der neue Build fertig ist."
                )
            actionable = (
                "Warte auf den Live-Build. Der Generator funktioniert bereits; "
                "Cluster-/Novelty-Scores erscheinen nach Abschluss. Wenn es zu lange dauert, "
                "reduziere live.sample_tokens oder starte später einen Full-Build."
            )
        elif not self.ready and live_snap.get("error") and not live_running:
            title = "Live-Feature-Space-Fehler."
            detail = "Der letzte Live-Build ist fehlgeschlagen."
            if self.live_ready:
                detail += (
                    f" Die bisherigen Live-Scores von Step "
                    f"{self.live_meta.get('checkpoint_step')} bleiben sichtbar."
                )
            else:
                detail += " Es gibt aktuell keine Live-Scores."
            actionable = (
                "Öffne das Live-Log unter runs/<run>/live/<build>/pipeline.log oder im "
                "Pipeline-Log. Starte den Live-Build erneut, ggf. mit kleinerer "
                "live.sample_tokens. Die Haupt-Pipeline ist davon unabhängig."
            )
        elif self.live_ready and not self.ready and stage in {"training", "activations", "stats", "clusters", "metrics", "ready"}:
            is_full_live = bool(self.live_meta.get("full"))
            scope = "alle Tokens" if is_full_live else "Stichprobe"
            if stage == "ready":
                title = (
                    f"Live-Scores für geladenes Modell (Step "
                    f"{self.live_meta.get('checkpoint_step')}, "
                    f"{self.live_meta.get('sample_tokens', '?')} Tokens — {scope})."
                )
                detail = (
                    "Die vollen Artefakte gehören zu einem anderen Checkpoint. "
                    f"Für dieses geladene Modell gilt der Live-{'Full-Build (alle Tokens)' if is_full_live else 'Build auf der Stichprobe'}."
                )
                actionable = (
                    "Feature Space und Generator funktionieren mit Live-Scores. "
                    + (
                        "Der Full-Build nutzt bereits alle Tokens. "
                        if is_full_live
                        else "Für alle Tokens klicke „Live auf allen Daten berechnen“. "
                    )
                    + "Für volle Artefakte starte ein neues Training mit dieser Config."
                )
            else:
                title = (
                    f"Live-Scores verfügbar — {scope} (Step {self.live_meta.get('checkpoint_step')}, "
                    f"{self.live_meta.get('sample_tokens', '?')} Tokens)."
                )
                detail = (
                    f"Die vollen Artefakte sind noch nicht fertig (Haupt-Stage: {stage} — "
                    f"{self.state.message}). Bis dahin nutzt die App den "
                    f"Live-{'Full-Build (alle Tokens)' if is_full_live else 'Build auf der Stichprobe'}."
                )
                actionable = (
                    "Feature Space und Generator funktionieren bereits mit Live-Scores. "
                    + (
                        "Der Full-Build nutzt bereits alle Tokens. "
                        if is_full_live
                        else "Für alle Trainingsdaten klicke „Live auf allen Daten berechnen“. "
                    )
                    + "Volle Scores kommen automatisch nach Abschluss der Pipeline."
                )
        elif stage == "ready" and not self.ready and not self.live_ready and not live_running:
            title = "Config gespeichert, aber keine gültigen Artefakte."
            detail = (
                "Die aktuelle Config passt nicht zu den vorhandenen Artefakten, "
                "oder die vollen Artefakte wurden invalidiert."
            )
            actionable = (
                "Starte „Training starten“ oder lade ein passendes Modell. "
                "Für reine Cluster-/Metrik-Änderungen nutze „Cluster neu berechnen“."
            )
        elif stage == "training":
            extra = self.state.extra or {}
            step_info = (
                f"Step {extra.get('step')}"
                + (f" · Loss {float(extra.get('train_loss')):.4f}" if extra.get("train_loss") is not None else "")
                if extra.get("step") is not None
                else "Training aktiv"
            )
            title = f"Training läuft ({step_info})."
            detail = (
                "Early-Checkpoint nach Step 1; Live-Feature-Space ist deaktiviert. "
                "Die volle Analyse läuft später manuell auf Knopfdruck."
            )
            actionable = "Warte auf Abschluss oder stoppe; der Generator ist ab Step 1 nutzbar."
        elif stage in {"activations", "stats", "clusters", "metrics"} and not self.live_ready:
            title = f"Noch keine Live-Scores; Haupt-Pipeline bei {stage}."
            detail = (
                f"{self.state.message}. Volle Scores sind erst nach Abschluss aller Schritte verfügbar."
            )
            actionable = (
                "Warte auf den Abschluss oder starte im Pipeline-Tab "
                "„Live auf allen Daten berechnen“, um mit dem aktuellen Checkpoint "
                "sofort eine Stichprobe/alle Daten zu clustern."
            )
        return {
            "stage": stage,
            "message": self.state.message,
            "ready": self.ready,
            "model_ready": self.model_ready,
            "live_ready": self.live_ready,
            "live_running": live_running,
            "live_error": bool(live_snap.get("error")),
            "stopped": self.stopped,
            "stop_requested": self.stop_requested,
            "live_stage": live_stage,
            "live_message": live_message,
            "live_tokens": self.live_meta.get("sample_tokens"),
            "live_checkpoint_step": self.live_meta.get("checkpoint_step"),
            "source": source,
            "live": live_snap,
            "live_meta": dict(self.live_meta),
            "title": title,
            "detail": detail,
            "actionable": actionable,
            "waiting_for": stage,
            "error": self.state.error,
            "model_step": self.model_step,
        }

    def _maybe_start_live_build(self, path: Path, step: int) -> None:
        if not self.config.live.enabled or self.stop_event.is_set():
            return
        self.live_checkpoint_count += 1
        every = max(1, int(self.config.live.auto_every_checkpoint))
        if self.live_checkpoint_count % every != 0:
            return
        self._start_live_build(checkpoint_path=path, step=step, full=False, label="sample")

    def _start_live_build(
        self,
        checkpoint_path: Optional[Path] = None,
        model=None,
        step: Optional[int] = None,
        full: bool = False,
        label: Optional[str] = None,
    ) -> bool:
        with self.live_lock:
            if self.live_thread is not None and self.live_thread.is_alive():
                self.state.log(
                    "Live-Feature-Space: ein Build läuft bereits; der neue Build wird uebersprungen."
                )
                return False
            self.live_stop_event.clear()
            build_id = (
                f"{label or ('full' if full else 'sample')}_"
                f"{step if step is not None else 'loaded'}_{int(time.time())}"
            )
            build_dir = self.run_dir / "live" / build_id
            self.live_state = State()
            self.live_state.log_path = build_dir / "pipeline.log"
            self.live_state.set_stage("live", "Live-Feature-Space startet ...", 0.0)
            self.live_thread = threading.Thread(
                target=self._live_worker,
                args=(build_dir, full, checkpoint_path, model, step, build_id),
                daemon=True,
                name="zarathustra-live",
            )
            self.live_thread.start()
            return True

    def _live_worker(self, build_dir, full, checkpoint_path, model, step, build_id) -> None:
        try:
            if model is None:
                if checkpoint_path is not None:
                    model, _ = load_model(checkpoint_path, device=self.device)
                else:
                    with self.model_lock:
                        model = self.model
            if model is None:
                raise RuntimeError("Kein Modell fuer den Live-Feature-Space verfuegbar.")
            model.set_mlp_mode(self.config.activations.mlp_mode)
            token_data = self.token_data or load_token_data(self.config)
            result = build_live_feature_space(
                self.config,
                token_data,
                model,
                self.device,
                build_dir,
                full=full,
                checkpoint_id=str(checkpoint_path or build_id),
                checkpoint_step=step,
                state=self.live_state,
                log=self.live_state.log,
                stop_event=self.live_stop_event,
            )
            with self.live_lock:
                self.live_config = result["config"]
                self.live_scorer = result["scorer"]
                self.live_token_data = result["token_data"]
                self.live_activation_index = result["activation_index"]
                self.live_stats_index = result["stats_index"]
                self.live_metrics_index = result["metrics_index"]
                self.live_meta = result["meta"]
                self.live_voronoi_index = result.get("voronoi_index", {})
                if self.live_voronoi_index.get("specs") and self.tokenizer is not None:
                    self.live_voronoi_analyzer = VoronoiAnalyzer(
                        self.live_config,
                        Path(self.live_config.data.run_dir),
                        result["token_data"],
                        self.tokenizer,
                    )
                else:
                    self.live_voronoi_analyzer = None
                self.live_ready = True
            self.live_state.finish("Live-Feature-Space bereit.")
            self.state.log(
                "Live-Feature-Space bereit: "
                f"{result['meta']['sample_tokens']} Tokens, "
                f"{'alle' if full else 'Stichprobe'}, Step {step}."
            )
            prune_live_builds(self.config, build_dir.name)
        except StopRequested:
            self.live_state.stage = "idle"
            self.live_state.message = "Live-Feature-Space gestoppt."
            self.live_state.error = None
            self.live_state.finished_at = time.time()
            self.state.log("Live-Feature-Space gestoppt.")
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            self.live_state.fail(err)
            self.state.log("LIVE-FEATURE-SPACE-FEHLER:\n" + err)

    # -------------------------------------------------------------- start
    def load_ready_or_idle(self) -> str:
        with self.lock:
            if self.is_running():
                return "running"
        if self._can_load_ready():
            try:
                self.full_artifacts_valid = True
                self.state.set_stage("ready", "Lade vorhandene Artefakte ...", 1.0)
                self.ensure_loaded()
                self.state.finish("Bereit (Artefakte geladen).")
                return "loaded"
            except Exception as exc:  # noqa: BLE001
                self.state.log(f"Laden fehlgeschlagen: {exc}")
        self.ready = False
        self.full_artifacts_valid = False
        self.voronoi_index = {}
        self.voronoi_analyzer = None
        self.stopped = False
        self.stop_requested = False
        self.stop_event.clear()
        self.model_ready = self.model is not None
        self.state.stage = "idle"
        self.state.stage_progress = 0.0
        self.state.message = "Bereit für Training. Noch kein passender Lauf geladen."
        self.state.error = None
        self.state.stage_status = {s: "pending" for s in STAGES}
        self.state.stage_progresses = {s: 0.0 for s in STAGES}
        self.state.log("Idle: Es wird nicht automatisch trainiert. Warte auf „Training starten“.")
        return "idle"

    def start_or_load(self, retrain: bool = False, refresh_data: bool = False) -> str:
        with self.lock:
            if self.is_running():
                return "running"
        if not retrain and not refresh_data and self._can_load_ready():
            try:
                self.full_artifacts_valid = True
                self.state.set_stage("ready", "Lade vorhandene Artefakte ...", 1.0)
                self.ensure_loaded()
                self.state.finish("Bereit (Artefakte geladen).")
                return "loaded"
            except Exception as exc:  # noqa: BLE001
                self.state.log(f"Laden fehlgeschlagen, starte Pipeline neu: {exc}")
        self.start_pipeline(retrain=retrain, refresh_data=refresh_data)
        return "started"

    def _can_load_ready(self) -> bool:
        ready = read_json(self.run_dir / "ready.json", default={})
        if not ready:
            return False
        checks = {
            "model": self.config.model_fingerprint(),
            "activation": self.config.activation_fingerprint(),
            "stats": stats_fingerprint(self.config),
            "cluster": self.config.cluster_fingerprint(),
        }
        for key, expected in checks.items():
            if ready.get(key) != expected:
                return False
        required = [
            self.run_dir / "model_best.pt",
            self.run_dir / "tokenizer.json",
            self.run_dir / "activations" / "index.json",
            self.run_dir / "stats" / "index.json",
            self.run_dir / "metrics" / "index.json",
        ]
        return all(p.exists() for p in required)

    def start_pipeline(
        self,
        retrain: bool = False,
        refresh_data: bool = False,
        mode: str = "pretrain",
        resume: bool = False,
        extra_steps: int = 0,
        warm_start: bool = False,
        reset_optimizer: bool = False,
    ) -> bool:
        with self.lock:
            if self.is_running():
                return False
            if resume:
                info = self.autosave_info()
                item = next(
                    (a for a in info.get("autosaves", []) if a.get("stage") == mode),
                    None,
                )
                if item is not None and not item.get("compatible", True):
                    raise RuntimeError(
                        f"Autosave ({mode}) ist nicht kompatibel: "
                        f"{item.get('incompatible_reason') or 'Config geändert'}. "
                        "Bitte diese Stufe neu starten oder den Autosave verwerfen."
                    )
            self.ready = False
            self.full_artifacts_valid = False
            self.analysis_pending = False
            self.analysis_active = False
            self.model_ready = False
            self.voronoi_index = {}
            self.voronoi_analyzer = None
            self._activation_arrays.clear()
            self._context_record_cache.clear()
            self._likelihood_cache.clear()
            self._paragraphs = None
            self._full_text = None
            self._full_encoding = None
            self._training_text_norm = None
            self.stopped = False
            self.stop_requested = False
            self.stop_event.clear()
            self.live_stop_event.clear()
            try:
                (self.run_dir / "ready.json").unlink()
            except FileNotFoundError:
                pass
            self.state.started_at = time.time()
            self.state.finished_at = None
            self.state.error = None
            self.state.extra = {
                "training_stage": mode,
                "resumed": bool(resume),
                "extra_steps": int(extra_steps or 0),
                "warm_start": bool(warm_start),
                "reset_optimizer": bool(reset_optimizer),
            }
            if not resume:
                self.state.live_history.clear()
            self.state.stage_status = {s: "pending" for s in STAGES}
            self.state.stage_progresses = {s: 0.0 for s in STAGES}
            self.pipeline_thread = threading.Thread(
                target=self._pipeline_worker,
                args=(retrain, refresh_data, mode, resume, extra_steps, warm_start, reset_optimizer),
                daemon=True,
                name="zarathustra-pipeline",
            )
            self.pipeline_thread.start()
            return True

    def _handle_stopped(self, message: str) -> None:
        self.state.log(message)
        self.ready = False
        self.full_artifacts_valid = False
        self.voronoi_index = {}
        self.voronoi_analyzer = None
        self.stopped = True
        self.stop_requested = False
        self.stop_event.clear()
        try:
            model, payload = load_best_model(self.config, self.device)
            model.set_mlp_mode(self.config.activations.mlp_mode)
            with self.model_lock:
                self.model = model
                self.model_ready = True
                self.model_step = (
                    int(payload.get("step"))
                    if payload.get("step") is not None
                    else self.model_step
                )
                self.model_val_loss = payload.get("val_loss")
                self.model_source = "model_best.pt"
        except Exception as exc:  # noqa: BLE001
            self.state.log(f"Stop: Checkpoint konnte nicht geladen werden: {exc}")
        if self.state.stage in self.state.stage_status:
            self.state.stage_status[self.state.stage] = "done"
        self.state.stage = "idle"
        self.state.stage_progress = 0.0
        self.state.message = message
        self.state.error = None
        self.state.finished_at = time.time()

    def _load_autosave_payload(
        self,
        stage: str,
        cfg: Config,
        tokenizer: Any,
        model_fp: str,
        qa_fp: Optional[str] = None,
        text_sha: Optional[str] = None,
    ) -> Dict[str, Any]:
        path = self.run_dir / f"autosave_{stage}.pt"
        if not path.exists():
            raise RuntimeError(
                f"Kein Autosave für {stage} gefunden ({path.name})."
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if str(payload.get("stage", "")) != stage:
            raise RuntimeError("Autosave-Stage passt nicht.")
        if payload.get("config_fingerprint") != model_fp:
            raise RuntimeError(
                "Autosave passt nicht zur aktuellen Modell-/Trainings-Config. "
                "Bitte gleiche Config verwenden oder neu starten."
            )
        saved_cfg = payload.get("model_config") or {}
        for key in ("n_layers", "n_heads", "d_model", "d_ff", "context_length"):
            if key in saved_cfg and int(saved_cfg[key]) != int(getattr(cfg.model, key)):
                raise RuntimeError(
                    f"Autosave-Modell passt nicht zur Config: {key} "
                    f"{saved_cfg[key]} vs. {getattr(cfg.model, key)}."
                )
        if int(payload.get("vocab_size", 0)) != int(tokenizer.get_vocab_size()):
            raise RuntimeError("Autosave-Vokabular passt nicht zum aktuellen Tokenizer.")
        meta = payload.get("meta") or {}
        current_tok_sha = self._tokenizer_sha()
        if meta.get("tokenizer_sha") and current_tok_sha and meta["tokenizer_sha"] != current_tok_sha:
            raise RuntimeError("Autosave wurde mit einem anderen Tokenizer erstellt.")
        if stage == "posttrain" and qa_fp and meta.get("qa_fp") and meta["qa_fp"] != qa_fp:
            raise RuntimeError(
                "Autosave passt nicht zum aktuellen QA-Datensatz/QA-Config."
            )
        if text_sha and meta.get("text_sha") and meta["text_sha"] != text_sha:
            raise RuntimeError("Autosave passt nicht zum aktuellen Text.")
        return payload

    def _pipeline_worker(
        self,
        retrain: bool,
        refresh_data: bool,
        mode: str = "pretrain",
        resume: bool = False,
        extra_steps: int = 0,
        warm_start: bool = False,
        reset_optimizer: bool = False,
    ) -> None:
        try:
            cfg = self.config
            ensure_dir(self.run_dir)
            self.state.log_path = self.run_dir / "pipeline.log"
            cfg.save(self.run_dir / "config.json")
            if self.device.type == "cuda":
                gpu = read_gpu_memory()
                self.state.log(
                    f"Device: CUDA ({gpu.get('name') or 'GPU'}, "
                    f"{format_bytes(gpu.get('free_bytes', 0))} frei / "
                    f"{format_bytes(gpu.get('total_bytes', 0))} gesamt)"
                )
            else:
                self.state.log(f"Device: {self.device}")

            self.state.set_stage("data", "Daten laden ...", 0.0)
            dataset = ensure_dataset(cfg, log=self.state.log, refresh=refresh_data)
            self.dataset_meta = dataset["stats"]

            self.state.set_stage("tokenizer", "Tokenizer ...", 0.0)
            tokenizer, tokenizer_meta = train_or_load_tokenizer(
                cfg,
                dataset["paragraphs"],
                dataset["train_indices"],
                dataset["stats"]["text_sha256"],
                log=self.state.log,
            )
            self.tokenizer = tokenizer
            token_data = build_token_sequences(
                cfg,
                tokenizer,
                dataset["paragraphs"],
                dataset["train_indices"],
                dataset["val_indices"],
                log=self.state.log,
            )
            self.token_data = token_data

            model_fp = cfg.model_fingerprint()
            model_meta = read_json(self.run_dir / "model_meta.json", default={})

            if mode == "posttrain":
                if not cfg.train.qa_enabled:
                    raise RuntimeError(
                        "Post-Training ist deaktiviert (train.qa_enabled = false)."
                    )
                stage1_best = self.run_dir / "model_stage1_best.pt"
                stage1_last = self.run_dir / "model_stage1_last.pt"
                if not warm_start:
                    if not stage1_best.exists() and not stage1_last.exists():
                        if (
                            (self.run_dir / "model_best.pt").exists()
                            and model_meta.get("fingerprint") == model_fp
                        ):
                            shutil.copy2(self.run_dir / "model_best.pt", stage1_best)
                            if (self.run_dir / "model_last.pt").exists():
                                shutil.copy2(self.run_dir / "model_last.pt", stage1_last)
                        else:
                            raise RuntimeError(
                                "Post-Training braucht zuerst ein abgeschlossenes Pre-Training "
                                "(Stufe 1 auf dem Text). Bitte zuerst „Pre-Training“ starten."
                            )
                    if not model_meta or model_meta.get("fingerprint") != model_fp:
                        raise RuntimeError(
                            "Das Pre-Training passt nicht zur aktuellen Modell-/Trainings-Config. "
                            "Bitte zuerst Pre-Training neu starten."
                        )
                ensure_qa_dataset(cfg, dataset["paragraphs"], log=self.state.log)
                qa_fp = qa_fingerprint(cfg)
                self.state.extra["training_stage"] = "posttrain"
                self.state.set_stage(
                    "training", "Stufe 2: Post-Training auf Fragen und Antworten ...", 0.0
                )
                self.state.log(
                    "Post-Training Stufe 2: trainiere auf menschlichen Fragen und Antworten ..."
                )
                qa_data = build_qa_sequences(cfg, tokenizer, log=self.state.log)
                resume_state = None
                if warm_start:
                    with self.model_lock:
                        warm_model = self.model
                    if warm_model is None:
                        raise RuntimeError(
                            "Warmstart braucht ein geladenes Modell. Bitte zuerst ein Modell laden."
                        )
                    model = build_model(cfg.model, tokenizer.get_vocab_size())
                    try:
                        model.load_state_dict(warm_model.state_dict())
                    except Exception as exc:  # noqa: BLE001
                        raise RuntimeError(
                            f"Geladenes Modell passt nicht zur aktuellen Modell-Config: {exc}"
                        ) from exc
                    self.state.log("Post-Training Warmstart aus geladenem Modell (neuer Optimizer).")
                elif resume:
                    resume_state = self._load_autosave_payload(
                        "posttrain",
                        cfg,
                        tokenizer,
                        model_fp,
                        qa_fp=qa_fp,
                        text_sha=dataset["stats"]["text_sha256"],
                    )
                    model = build_model(cfg.model, tokenizer.get_vocab_size())
                else:
                    if cfg.train.checkpoint_selection == "last" and stage1_last.exists():
                        stage1_path = stage1_last
                    else:
                        stage1_path = stage1_best if stage1_best.exists() else stage1_last
                    model, _ = load_model(stage1_path, device=self.device)
                model.set_mlp_mode(cfg.activations.mlp_mode)
                qa_steps = int(cfg.train.qa_max_steps)
                qa_summary = train_model(
                    cfg,
                    model,
                    qa_data["train_ids"],
                    qa_data["val_ids"],
                    self.device,
                    state=self.state,
                    on_checkpoint=self._on_checkpoint,
                    stop_event=self.stop_event,
                    max_steps=qa_steps,
                    learning_rate=cfg.train.qa_learning_rate,
                    warmup_steps=min(cfg.train.warmup_steps, max(1, qa_steps // 10)),
                    eval_interval=min(cfg.train.eval_interval, max(1, qa_steps // 5)),
                    summary_name="qa_training_history.json",
                    log_label="Training Stufe 2 (Post/Q&A)",
                    extra_summary={"stage": 2},
                    train_loss_mask=qa_data.get("train_mask"),
                    val_loss_mask=qa_data.get("val_mask"),
                    train_examples=qa_data.get("train_examples"),
                    val_examples=qa_data.get("val_examples"),
                    pad_id=int(special_ids(tokenizer).get("<pad>", 0)),
                    resume_state=resume_state,
                    extra_steps=extra_steps,
                    reset_optimizer=reset_optimizer,
                    allow_auto_extension=True,
                    stage_name="posttrain",
                    autosave_meta={
                        "model_fp": model_fp,
                        "qa_fp": qa_fp,
                        "tokenizer_sha": self._tokenizer_sha(),
                        "text_sha": dataset["stats"]["text_sha256"],
                        "resume": bool(resume),
                    },
                )
                for src_name, dst_name in (
                    ("model_best.pt", "model_stage2_best.pt"),
                    ("model_last.pt", "model_stage2_last.pt"),
                ):
                    src = self.run_dir / src_name
                    if src.exists():
                        shutil.copy2(src, self.run_dir / dst_name)
                qa_eval: Dict[str, Any] = {}
                try:
                    eval_model, _ = load_best_model(cfg, self.device)
                    eval_model.set_mlp_mode(cfg.activations.mlp_mode)
                    qa_eval = evaluate_qa_metrics(
                        eval_model,
                        tokenizer,
                        qa_data.get("val_rows", qa_data.get("val_examples", [])),
                        cfg,
                        self.device,
                        max_examples=100,
                        max_generation_examples=12,
                    )
                    qa_summary["qa_eval"] = qa_eval
                    hist_path = self.run_dir / "qa_training_history.json"
                    hist_data = read_json(hist_path, default={})
                    hist_data["qa_eval"] = qa_eval
                    write_json(hist_path, hist_data)
                    self.state.log(
                        "QA-Eval: "
                        f"Token-Acc {qa_eval.get('token_accuracy')} · "
                        f"Exact {qa_eval.get('exact_match')} · "
                        f"PPL {qa_eval.get('perplexity')}"
                    )
                except Exception as exc:  # noqa: BLE001
                    qa_eval = {"error": str(exc)}
                    self.state.log(f"QA-Eval fehlgeschlagen: {exc}")
                qa_test_eval: Dict[str, Any] = {}
                try:
                    if qa_data.get("test_rows"):
                        test_model, _ = load_best_model(cfg, self.device)
                        test_model.set_mlp_mode(cfg.activations.mlp_mode)
                        qa_test_eval = evaluate_qa_metrics(
                            test_model,
                            tokenizer,
                            qa_data.get("test_rows", []),
                            cfg,
                            self.device,
                            max_examples=200,
                        )
                        qa_summary["qa_test_eval"] = qa_test_eval
                        hist_path = self.run_dir / "qa_training_history.json"
                        hist_data = read_json(hist_path, default={})
                        hist_data["qa_test_eval"] = qa_test_eval
                        write_json(hist_path, hist_data)
                        self.state.log(
                            "QA-Test-Eval: "
                            f"Token-Acc {qa_test_eval.get('token_accuracy')} · "
                            f"Exact {qa_test_eval.get('exact_match')} · "
                            f"PPL {qa_test_eval.get('perplexity')}"
                        )
                except Exception as exc:  # noqa: BLE001
                    qa_test_eval = {"error": str(exc)}
                    self.state.log(f"QA-Test-Eval fehlgeschlagen: {exc}")
                meta = dict(model_meta)
                meta.update(
                    {
                        "fingerprint": model_fp,
                        "qa_fingerprint": qa_fp,
                        "stage1_ready": True,
                        "stage2_ready": not self.stop_event.is_set(),
                        "model_config": cfg.model.__dict__,
                        "vocab_size": tokenizer.get_vocab_size(),
                        "qa_training": qa_summary,
                        "qa": qa_data["meta"],
                        "qa_eval": qa_eval,
                        "qa_test_eval": qa_test_eval,
                    }
                )
                write_json(self.run_dir / "model_meta.json", meta)
                try:
                    last_v = qa_summary.get("last_val_loss")
                    self._record_run(
                        {
                            "stage": "posttrain",
                            "stage_label": qa_summary.get("stage_label"),
                            "steps": qa_summary.get("steps"),
                            "max_steps": qa_summary.get("max_steps"),
                            "best_step": qa_summary.get("best_step"),
                            "best_val_loss": qa_summary.get("best_val_loss"),
                            "last_val_loss": last_v,
                            "val_perplexity": math.exp(last_v) if last_v is not None and last_v < 50 else None,
                            "best_train_loss": qa_summary.get("best_train_loss"),
                            "elapsed": qa_summary.get("elapsed"),
                            "device": str(self.device),
                            "effective_batch_size": qa_summary.get("effective_batch_size"),
                            "lr_schedule": qa_summary.get("lr_schedule"),
                            "lr_reductions": qa_summary.get("lr_reductions"),
                            "num_parameters": qa_summary.get("num_parameters"),
                            "answer_only_loss": bool(qa_summary.get("answer_only_loss")),
                            "history": qa_summary.get("history", []),
                            "qa_eval": qa_eval,
                            "qa_test_eval": qa_test_eval,
                            "model_fp": model_fp,
                            "qa_fp": qa_fp,
                            "text_sha256": dataset["stats"]["text_sha256"],
                            "qa_sha256": qa_data["meta"].get("qa_sha256"),
                            "checkpoint_sha256": file_sha256(self.run_dir / "model_stage2_best.pt"),
                            "code_revision": code_revision(),
                            "config": cfg.to_dict(),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    self.state.log(f"Run-Historie (Post) konnte nicht geschrieben werden: {exc}")
            else:
                resume_state = None
                if resume:
                    resume_state = self._load_autosave_payload(
                        "pretrain",
                        cfg,
                        tokenizer,
                        model_fp,
                        text_sha=dataset["stats"]["text_sha256"],
                    )
                    need_train = True
                elif warm_start:
                    need_train = True
                else:
                    need_train = (
                        retrain
                        or not model_meta
                        or model_meta.get("fingerprint") != model_fp
                        or not (self.run_dir / "model_best.pt").exists()
                    )
                if need_train:
                    self.state.extra["training_stage"] = "pretrain"
                    self.state.set_stage(
                        "training", "Stufe 1: Pre-Training auf dem Text ...", 0.0
                    )
                    self.state.log(
                        "Pre-Training Stufe 1: trainiere auf dem Zarathustra-Text selbst ..."
                    )
                    set_seed(cfg.train.seed)
                    warm_model = None
                    if warm_start:
                        with self.model_lock:
                            warm_model = self.model
                        if warm_model is None:
                            raise RuntimeError(
                                "Warmstart braucht ein geladenes Modell. Bitte zuerst ein Modell laden."
                            )
                    model = build_model(cfg.model, tokenizer.get_vocab_size())
                    if warm_model is not None:
                        try:
                            model.load_state_dict(warm_model.state_dict())
                        except Exception as exc:  # noqa: BLE001
                            raise RuntimeError(
                                f"Geladenes Modell passt nicht zur aktuellen Modell-Config: {exc}"
                            ) from exc
                        self.state.log("Pre-Training Warmstart aus geladenem Modell (neuer Optimizer).")
                    stage1_summary = train_model(
                        cfg,
                        model,
                        token_data["train_ids"],
                        token_data["val_ids"],
                        self.device,
                        state=self.state,
                        on_checkpoint=self._on_checkpoint,
                        stop_event=self.stop_event,
                        log_label="Training Stufe 1 (Pre/Text)",
                        extra_summary={"stage": 1},
                        resume_state=resume_state,
                        extra_steps=extra_steps,
                        reset_optimizer=reset_optimizer,
                        allow_auto_extension=True,
                        stage_name="pretrain",
                        autosave_meta={
                            "model_fp": model_fp,
                            "qa_fp": None,
                            "tokenizer_sha": self._tokenizer_sha(),
                            "text_sha": dataset["stats"]["text_sha256"],
                            "resume": bool(resume),
                        },
                    )
                    for src_name, dst_name in (
                        ("model_best.pt", "model_stage1_best.pt"),
                        ("model_last.pt", "model_stage1_last.pt"),
                    ):
                        src = self.run_dir / src_name
                        if src.exists():
                            shutil.copy2(src, self.run_dir / dst_name)
                    # A new pre-training invalidates any previous post-training.
                    for stale_name in (
                        "model_stage2_best.pt",
                        "model_stage2_last.pt",
                        "qa_training_history.json",
                    ):
                        try:
                            (self.run_dir / stale_name).unlink()
                        except FileNotFoundError:
                            pass
                    write_json(
                        self.run_dir / "model_meta.json",
                        {
                            "fingerprint": model_fp,
                            "qa_fingerprint": None,
                            "stage1_ready": not self.stop_event.is_set(),
                            "stage2_ready": False,
                            "model_config": cfg.model.__dict__,
                            "vocab_size": tokenizer.get_vocab_size(),
                            "training": stage1_summary,
                            "qa_training": None,
                            "qa": None,
                        },
                    )
                    try:
                        last_v = stage1_summary.get("last_val_loss")
                        self._record_run(
                            {
                                "stage": "pretrain",
                                "stage_label": stage1_summary.get("stage_label"),
                                "steps": stage1_summary.get("steps"),
                                "max_steps": stage1_summary.get("max_steps"),
                                "best_step": stage1_summary.get("best_step"),
                                "best_val_loss": stage1_summary.get("best_val_loss"),
                                "last_val_loss": last_v,
                                "val_perplexity": math.exp(last_v) if last_v is not None and last_v < 50 else None,
                                "best_train_loss": stage1_summary.get("best_train_loss"),
                                "elapsed": stage1_summary.get("elapsed"),
                                "device": str(self.device),
                                "effective_batch_size": stage1_summary.get("effective_batch_size"),
                                "lr_schedule": stage1_summary.get("lr_schedule"),
                                "lr_reductions": stage1_summary.get("lr_reductions"),
                                "num_parameters": stage1_summary.get("num_parameters"),
                                "answer_only_loss": False,
                                "history": stage1_summary.get("history", []),
                                "model_fp": model_fp,
                                "text_sha256": dataset["stats"]["text_sha256"],
                                "checkpoint_sha256": file_sha256(self.run_dir / "model_stage1_best.pt"),
                                "code_revision": code_revision(),
                                "config": cfg.to_dict(),
                            }
                        )
                    except Exception as exc:  # noqa: BLE001
                        self.state.log(f"Run-Historie (Pre) konnte nicht geschrieben werden: {exc}")
                else:
                    self.state.log(
                        "Pre-Training: vorhandener Checkpoint passt zur Config."
                    )
                    self.state.update(
                        stage="training",
                        stage_progress=1.0,
                        message="Pre-Training Checkpoint geladen",
                    )
                    if (
                        not (self.run_dir / "model_stage1_best.pt").exists()
                        and (self.run_dir / "model_best.pt").exists()
                    ):
                        shutil.copy2(
                            self.run_dir / "model_best.pt",
                            self.run_dir / "model_stage1_best.pt",
                        )
                    if (
                        not (self.run_dir / "model_stage1_last.pt").exists()
                        and (self.run_dir / "model_last.pt").exists()
                    ):
                        shutil.copy2(
                            self.run_dir / "model_last.pt",
                            self.run_dir / "model_stage1_last.pt",
                        )

            model, payload = load_best_model(cfg, self.device)
            model.set_mlp_mode(cfg.activations.mlp_mode)
            with self.model_lock:
                self.model = model
                self.model_ready = True
                self.model_step = int(payload.get("step")) if payload.get("step") is not None else self.model_step
                self.model_val_loss = payload.get("val_loss")
                self.model_source = "model_best.pt"
            self.state.log(
                "Modell geladen: der Generator ist ab jetzt nutzbar, "
                "auch wenn Cluster/Metriken noch berechnet werden."
            )
            if self.stop_event.is_set():
                self._handle_stopped(
                    "Lauf gestoppt. Checkpoint geladen; Aktivierungen/Cluster/Metriken "
                    "wurden nicht abgeschlossen."
                )
                return
            if cfg.live.enabled and (
                not self.live_ready
                or (self.model_step is not None and self.live_meta.get("checkpoint_step") != self.model_step)
            ):
                selected = (
                    "model_last.pt"
                    if cfg.train.checkpoint_selection == "last"
                    else "model_best.pt"
                )
                selected_path = self.run_dir / selected
                if not selected_path.exists():
                    selected_path = self.run_dir / "model_best.pt"
                self._start_live_build(
                    checkpoint_path=selected_path,
                    step=self.model_step,
                    full=True,
                    label="full",
                )

            self.analysis_pending = True
            self.analysis_active = False
            self.ready = False
            self.full_artifacts_valid = False
            self.state.finish(
                "Training fertig — Analyse/Voronoi noch nicht berechnet. "
                "Klicke „Analyse auf allen Daten“."
            )
            for pending_stage in ("activations", "stats", "clusters", "metrics", "voronoi"):
                self.state.stage_status[pending_stage] = "pending"
                self.state.stage_progresses[pending_stage] = 0.0
            self.state.extra["analysis_pending"] = True
            self.state.log(
                "Training abgeschlossen. Aktivierungen/Cluster/Metriken/Voronoi werden "
                "nicht automatisch berechnet — nutze „Analyse auf allen Daten“."
            )
        except StopRequested as exc:
            self._handle_stopped(str(exc) or "Lauf gestoppt.")
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            self._last_error = err
            self.state.fail(err)
            self.state.log("PIPELINE-FEHLER:\n" + err)

    def _compute_full_analysis(
        self,
        cfg: Config,
        model: Any,
        token_data: Dict[str, Any],
        model_fp: str,
    ) -> None:
        self.state.set_stage("activations", "Aktivierungen auf allen Daten ...", 0.0)
        self.activation_index = extract_activations(
            cfg,
            model,
            token_data,
            self.device,
            cfg.activation_fingerprint(),
            state=self.state,
            log=self.state.log,
            stop_event=self.stop_event,
        )

        self.state.set_stage("stats", "Statistik, PCA, kNN (alle Daten) ...", 0.0)
        self.stats_index = compute_stats(
            cfg,
            token_data,
            stats_fingerprint(cfg),
            state=self.state,
            log=self.state.log,
            stop_event=self.stop_event,
        )

        self.state.set_stage("clusters", "Voronoi-Cluster bauen (alle Daten) ...", 0.0)
        self._build_all_clusters(state=self.state)

        self.state.set_stage("metrics", "Novelty-Metriken (alle Daten) ...", 0.0)
        self.metrics_index = compute_metrics_artifacts(
            cfg,
            token_data,
            state=self.state,
            log=self.state.log,
            stop_event=self.stop_event,
        )

        self.state.set_stage("voronoi", "Voronoi-Kerne (alle Daten) ...", 0.0)
        self._build_voronoi(cfg, token_data, state=self.state)

        write_json(
            self.run_dir / "ready.json",
            {
                "model": model_fp,
                "activation": cfg.activation_fingerprint(),
                "stats": stats_fingerprint(cfg),
                "cluster": cfg.cluster_fingerprint(),
                "created_at": now_iso(),
                "config": cfg.to_dict(),
                "analysis": "manual_full",
            },
        )
        self.full_artifacts_valid = True
        self.analysis_pending = False
        self.analysis_active = False
        self.ensure_loaded(force=True)
        self.state.finish("Analyse auf allen Daten fertig.")
        self.state.log("Analyse auf allen Daten abgeschlossen.")
        try:
            self._record_run(
                {
                    "stage": "analysis",
                    "elapsed": (self.state.snapshot().get("elapsed") or None),
                    "device": str(self.device),
                    "model_fp": model_fp,
                }
            )
        except Exception:
            pass

    def _analysis_worker(self) -> None:
        try:
            cfg = self.config
            ensure_dir(self.run_dir)
            cfg.save(self.run_dir / "config.json")
            self.state.log(
                "Analyse auf allen Daten: Aktivierungen, Statistik, Cluster, Metriken und Voronoi ..."
            )
            if self.tokenizer is None:
                self.tokenizer = load_tokenizer(cfg)
            if self.token_data is None:
                self.token_data = load_token_data(cfg)
            with self.model_lock:
                model = self.model
            if model is None:
                model, payload = load_best_model(cfg, self.device)
            model.set_mlp_mode(cfg.activations.mlp_mode)
            model.to(self.device)
            self._compute_full_analysis(cfg, model, self.token_data, cfg.model_fingerprint())
        except StopRequested as exc:
            self.analysis_active = False
            self._handle_stopped(str(exc) or "Analyse gestoppt.")
        except Exception:  # noqa: BLE001
            self.analysis_active = False
            err = traceback.format_exc()
            self._last_error = err
            self.state.fail(err)
            self.state.log("ANALYSE-FEHLER:\n" + err)

    def start_full_analysis(self) -> bool:
        with self.lock:
            if self.is_running():
                return False
            cfg = self.config
            run_dir = ensure_dir(cfg.data.run_dir)
            if not (run_dir / "model_best.pt").exists() and not (run_dir / "model_last.pt").exists():
                raise RuntimeError(
                    "Kein trainiertes Modell gefunden. Bitte zuerst Pre- oder Post-Training starten."
                )
            if not (run_dir / "tokenizer.json").exists() or not (run_dir / "tokens.npy").exists():
                raise RuntimeError(
                    "Keine Trainingsdaten/Tokenizer gefunden. Bitte zuerst trainieren."
                )
            self.ready = False
            self.full_artifacts_valid = False
            self.analysis_pending = True
            self.analysis_active = True
            self.voronoi_index = {}
            self.voronoi_analyzer = None
            self._activation_arrays.clear()
            self._context_record_cache.clear()
            self._likelihood_cache.clear()
            self._paragraphs = None
            self._full_text = None
            self._full_encoding = None
            self._training_text_norm = None
            self.stopped = False
            self.stop_requested = False
            self.stop_event.clear()
            self.live_stop_event.clear()
            try:
                (run_dir / "ready.json").unlink()
            except FileNotFoundError:
                pass
            self.state.started_at = time.time()
            self.state.finished_at = None
            self.state.error = None
            self.state.extra = {"analysis_pending": True, "analysis_active": True}
            self.state.live_history.clear()
            self.state.stage_status = {s: "pending" for s in STAGES}
            self.state.stage_progresses = {s: 0.0 for s in STAGES}
            self.pipeline_thread = threading.Thread(
                target=self._analysis_worker,
                daemon=True,
                name="zarathustra-analysis",
            )
            self.pipeline_thread.start()
            return True

    def _on_checkpoint(self, path: Path, step: int, val_loss: Optional[float]) -> None:
        model, _ = load_model(path, device=self.device)
        model.set_mlp_mode(self.config.activations.mlp_mode)
        with self.model_lock:
            self.model = model
            self.model_ready = True
            self.model_step = step
            self.model_val_loss = val_loss
            self.model_source = path.name
        self.state.log(
            f"Checkpoint step {step} geladen: der Generator ist ab jetzt nutzbar "
            f"(val_loss={val_loss})."
        )
        self._maybe_start_live_build(path, step)

    def _build_all_clusters(self, state: Optional[State] = None) -> None:
        specs = self.specs()
        models: Dict[Tuple[str, int], Any] = {}
        for i, spec in enumerate(specs):
            if self.stop_event.is_set():
                raise StopRequested("Cluster-Berechnung gestoppt.")
            space, layer = spec["space"], int(spec["layer"])
            if state is not None:
                state.update(
                    stage="clusters",
                    stage_progress=i / max(1, len(specs)),
                    message=f"Cluster: {space} L{layer}",
                )
            model = get_or_build_cluster(
                self.config,
                self.stats_index,
                space,
                layer,
                mode=self.config.clustering.grid_mode,
                n_bins=self.config.clustering.n_bins,
                log=self.state.log,
            )
            models[(space, layer)] = model
        self.cluster_models = models
        if state is not None:
            state.update(stage="clusters", stage_progress=1.0, message="Cluster fertig")

    # ------------------------------------------------------------- loading
    def ensure_loaded(self, force: bool = False) -> None:
        with self.lock:
            if self.ready and not force:
                return
            cfg = self.config
            if self.tokenizer is None:
                self.tokenizer = load_tokenizer(cfg)
            if self.token_data is None:
                self.token_data = load_token_data(cfg)
            if not self.activation_index:
                self.activation_index = load_activation_index(cfg)
            if not self.stats_index:
                self.stats_index = load_stats_index(cfg)
            if not self.metrics_index:
                self.metrics_index = load_metrics_index(cfg)
            if not self.voronoi_index:
                self.voronoi_index = read_json(
                    self.run_dir / "voronoi" / "index.json", default={"specs": []}
                )
            if (
                self.voronoi_index.get("specs")
                and self.voronoi_analyzer is None
                and self.token_data is not None
                and self.tokenizer is not None
            ):
                self.voronoi_analyzer = VoronoiAnalyzer(
                    cfg, self.run_dir, self.token_data, self.tokenizer
                )
            if self.model is None:
                model, payload = load_best_model(cfg, self.device)
                model.set_mlp_mode(cfg.activations.mlp_mode)
                with self.model_lock:
                    self.model = model
                    self.model_step = int(payload.get("step")) if payload.get("step") is not None else self.model_step
                    self.model_val_loss = payload.get("val_loss")
                    self.model_source = "model_best.pt"
            with self.model_lock:
                self.model_ready = True
            self.scorer = Scorer(cfg)
            self.dataset_meta = read_json(self.run_dir / "dataset.json", default=self.dataset_meta)
            if not self.state.live_history:
                hist = read_json(self.run_dir / "training_history.json", default={})
                for entry in (hist.get("live_history") or hist.get("history", [])):
                    if "step" not in entry or "train_loss" not in entry:
                        continue
                    self.state.live_history.append(
                        {
                            "step": int(entry["step"]),
                            "train_loss": float(entry["train_loss"]),
                            "val_loss": float(entry["val_loss"]) if entry.get("val_loss") is not None else None,
                            "lr": float(entry.get("lr", 0.0)),
                            "elapsed": float(entry.get("elapsed", 0.0)),
                        }
                    )
                if self.state.live_history:
                    self.state.extra.update(self.state.live_history[-1])
            self.ready = self.full_artifacts_valid and self._can_load_ready()
            if force and not self.ready:
                raise RuntimeError(
                    "Die Pipeline-Artefakte sind nach dem Lauf nicht vollstaendig "
                    "oder passen nicht zur Config."
                )

    # ---------------------------------------------------------- config patch
    # -------------------------------------------------------- model summary
    def model_summary(self, patch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cfg = deep_patch(self.config, patch or {})
        cfg.validate()
        vocab_size = int(cfg.tokenizer.vocab_size)
        try:
            tok = self.tokenizer or load_tokenizer(cfg)
            vocab_size = int(tok.get_vocab_size())
        except Exception:
            pass
        try:
            with torch.device("meta"):
                model = build_model(cfg.model, vocab_size)
        except Exception:
            model = build_model(cfg.model, vocab_size)
        modules = []
        for name, param in model.named_parameters():
            modules.append(
                {
                    "name": name,
                    "params": int(param.numel()),
                    "shape": [int(x) for x in param.shape],
                }
            )
        total = sum(int(p.numel()) for p in model.parameters())
        trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
        blocks: List[Dict[str, Any]] = []
        for layer in range(1, cfg.model.n_layers + 1):
            prefix = f"blocks.{layer - 1}."
            items = [m for m in modules if m["name"].startswith(prefix)]
            attn = sum(m["params"] for m in items if ".attn." in m["name"])
            mlp = sum(m["params"] for m in items if ".mlp." in m["name"])
            norm = sum(m["params"] for m in items if ".ln" in m["name"])
            blocks.append(
                {
                    "layer": layer,
                    "params": attn + mlp + norm,
                    "attn": attn,
                    "mlp": mlp,
                    "norm": norm,
                }
            )
        embedding = sum(
            m["params"] for m in modules if m["name"] in {"tok_emb.weight", "pos_emb.weight"}
        )
        final_norm = sum(m["params"] for m in modules if m["name"] == "ln_f.weight" or m["name"] == "ln_f.bias")
        head = sum(m["params"] for m in modules if m["name"].startswith("lm_head."))
        d = int(cfg.model.d_model)
        ff = int(cfg.model.d_ff)
        ctx = int(cfg.model.context_length)
        layers = int(cfg.model.n_layers)
        per_block_flops = 4 * d * d + 2 * d * ff + 2 * ctx * d
        forward_flops = layers * per_block_flops + d * vocab_size
        active_specs: List[Dict[str, Any]] = []
        src = self._active_source()
        if src is not None:
            active_specs = [
                {
                    "space": str(spec["space"]),
                    "layer": int(spec["layer"]),
                    "label": str(spec.get("label", f"{spec['space']} L{spec['layer']}")),
                    "dim": int(spec.get("dim", 0)),
                }
                for spec in src["activation_index"].get("specs", [])
            ]
        loaded_model: Dict[str, Any] = {"present": bool(self.model_ready)}
        if self.model_ready and self.model is not None:
            try:
                real_total = sum(int(p.numel()) for p in self.model.parameters())
                real_trainable = sum(
                    int(p.numel()) for p in self.model.parameters() if p.requires_grad
                )
                live_specs = [
                    {
                        "space": str(spec["space"]),
                        "layer": int(spec["layer"]),
                        "label": str(spec.get("label", f"{spec['space']} L{spec['layer']}")),
                        "dim": int(spec.get("dim", 0)),
                    }
                    for spec in self.live_activation_index.get("specs", [])
                ]
                loaded_model.update(
                    {
                        "step": self.model_step,
                        "val_loss": self.model_val_loss,
                        "source": self.model_source,
                        "total_params": real_total,
                        "trainable_params": real_trainable,
                        "config": dict(self.model.cfg.__dict__),
                        "vocab_size": int(self.model.vocab_size),
                        "live_ready": bool(self.live_ready),
                        "live_specs": live_specs,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                loaded_model["error"] = str(exc)
                loaded_model["step"] = self.model_step
                loaded_model["source"] = self.model_source
        return {
            "config": dict(cfg.model.__dict__),
            "vocab_size": vocab_size,
            "loaded_model": loaded_model,
            "active_specs": active_specs,
            "live_ready": bool(self.live_ready),
            "total_params": total,
            "trainable_params": trainable,
            "non_trainable_params": total - trainable,
            "param_bytes_fp32": total * 4,
            "param_bytes_fp16": total * 2,
            "adamw_state_bytes_estimate": total * 8,
            "embedding_params": embedding,
            "block_params": sum(b["params"] for b in blocks),
            "final_norm_params": final_norm,
            "head_params": head,
            "tied_weights": bool(cfg.model.tie_weights),
            "blocks": blocks,
            "modules": modules,
            "forward_flops_per_token_estimate": int(forward_flops),
            "kv_cache_bytes_per_token_fp16": layers * 2 * d * 2,
            "kv_cache_bytes_context_fp16": layers * 2 * d * 2 * ctx,
            "checkpoint_selection": cfg.train.checkpoint_selection,
            "model_step": self.model_step,
            "model_source": self.model_source,
        }

    # -------------------------------------------------------- live / models
    def trigger_live_build(self, full: bool = False) -> Dict[str, Any]:
        if not self.model_ready or self.model is None:
            raise RuntimeError(self.readiness()["actionable"])
        if not self.is_running():
            self.stopped = False
            self.stop_requested = False
            self.stop_event.clear()
        with self.model_lock:
            model = self.model
        started = self._start_live_build(
            model=model,
            step=self.model_step,
            full=full,
            label="full" if full else "sample",
        )
        return {
            "ok": started,
            "started": started,
            "full": bool(full),
            "message": (
                "Live-Feature-Space gestartet."
                if started
                else "Es läuft bereits ein Live-Build. Warte auf dessen Abschluss."
            ),
            "readiness": self.readiness(),
            "status": self.status(),
        }

    def _tokenizer_sha(self) -> str:
        path = self.run_dir / "tokenizer.json"
        if not path.exists():
            return ""
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def run_history(self) -> List[Dict[str, Any]]:
        rows = read_json(self.run_dir / "run_history.json", default=[])
        return rows if isinstance(rows, list) else []

    def _record_run(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        rows = self.run_history()
        next_id = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        item = {
            "id": next_id,
            "timestamp": now_iso(),
            "saved_at_ts": time.time(),
            **entry,
        }
        rows.append(item)
        write_json(self.run_dir / "run_history.json", rows[-200:])
        return item

    def _autosave_compatibility(self, stage: str, sidecar: Dict[str, Any]) -> tuple[bool, str]:
        model_fp = self.config.model_fingerprint()
        if sidecar.get("config_fingerprint") != model_fp:
            return False, "Modell-/Trainings-Config hat sich geändert"
        if stage == "posttrain" and sidecar.get("qa_fingerprint") != qa_fingerprint(self.config):
            return False, "QA-Datensatz oder QA-Config hat sich geändert"
        tok_sha = sidecar.get("tokenizer_sha")
        cur_tok = self._tokenizer_sha()
        if tok_sha and cur_tok and tok_sha != cur_tok:
            return False, "Tokenizer hat sich geändert"
        meta = sidecar.get("meta") or {}
        text_sha = meta.get("text_sha")
        dataset = read_json(self.run_dir / "dataset.json", default={})
        cur_text = dataset.get("text_sha256")
        if text_sha and cur_text and text_sha != cur_text:
            return False, "Trainingskorpus hat sich geändert"
        return True, ""

    def autosave_summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for stage in ("pretrain", "posttrain"):
            sidecar = read_json(self.run_dir / f"autosave_{stage}.json", default={})
            path = self.run_dir / f"autosave_{stage}.pt"
            if not sidecar or not path.exists():
                continue
            compatible, reason = self._autosave_compatibility(stage, sidecar)
            out[stage] = {
                "stage": stage,
                "compatible": compatible,
                "incompatible_reason": reason,
                "step": sidecar.get("step"),
                "max_steps": sidecar.get("max_steps"),
                "status": sidecar.get("status"),
                "completed": sidecar.get("completed"),
                "best_val_loss": sidecar.get("best_val_loss"),
                "last_val_loss": sidecar.get("last_val_loss"),
                "elapsed": sidecar.get("elapsed"),
                "updated_at": sidecar.get("updated_at"),
                "saved_at_ts": sidecar.get("saved_at_ts"),
                "size": path.stat().st_size,
            }
        return out

    def autosave_info(self) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        for stage in ("pretrain", "posttrain"):
            sidecar = read_json(self.run_dir / f"autosave_{stage}.json", default={})
            path = self.run_dir / f"autosave_{stage}.pt"
            if not sidecar or not path.exists():
                continue
            item = dict(sidecar)
            item["stage"] = stage
            item["file"] = path.name
            item["size"] = path.stat().st_size
            compatible, reason = self._autosave_compatibility(stage, sidecar)
            item["compatible"] = compatible
            item["incompatible_reason"] = reason
            items.append(item)
        items.sort(key=lambda x: float(x.get("saved_at_ts") or 0.0), reverse=True)
        return {
            "available": bool(items),
            "latest": items[0] if items else None,
            "autosaves": items,
        }

    def clear_autosaves(self, stage: Optional[str] = None) -> Dict[str, Any]:
        stages = [stage] if stage in {"pretrain", "posttrain"} else ["pretrain", "posttrain"]
        removed = []
        for name in stages:
            for suffix in (".pt", ".json"):
                path = self.run_dir / f"autosave_{name}{suffix}"
                if path.exists():
                    try:
                        path.unlink()
                        removed.append(path.name)
                    except OSError:
                        pass
        self.state.log(f"Autosaves verworfen: {', '.join(removed) if removed else 'keine'}.")
        return {"ok": True, "removed": removed, **self.autosave_info()}

    def load_autosave_model(self, stage: str = "pretrain") -> Dict[str, Any]:
        if self.is_running():
            raise RuntimeError("Training läuft gerade. Warte auf das Ende, bevor du einen Autosave lädst.")
        stage = str(stage or "pretrain")
        if stage not in {"pretrain", "posttrain"}:
            raise RuntimeError("Unbekannte Autosave-Stage.")
        path = self.run_dir / f"autosave_{stage}.pt"
        if not path.exists():
            raise RuntimeError(f"Kein Autosave für {stage} gefunden.")
        payload = torch.load(path, map_location=self.device, weights_only=False)
        saved_cfg = payload.get("model_config") or {}
        current_cfg = self.config.model.__dict__
        for key in ("n_layers", "n_heads", "d_model", "d_ff", "context_length"):
            if key in saved_cfg and int(saved_cfg[key]) != int(current_cfg[key]):
                raise RuntimeError(
                    f"Autosave passt nicht zur aktuellen Modell-Config: {key} "
                    f"{saved_cfg[key]} vs. {current_cfg[key]}."
                )
        meta = payload.get("meta") or {}
        current_tok_sha = self._tokenizer_sha()
        if meta.get("tokenizer_sha") and current_tok_sha and meta["tokenizer_sha"] != current_tok_sha:
            raise RuntimeError("Autosave wurde mit einem anderen Tokenizer erstellt.")
        model, payload = load_model(path, device=self.device)
        model.set_mlp_mode(self.config.activations.mlp_mode)
        with self.model_lock:
            self.model = model
            self.model_ready = True
            self.model_step = int(payload.get("step") or 0)
            self.model_val_loss = payload.get("val_loss")
            self.model_source = f"autosave_{stage}.pt"
        self.ready = False
        self.full_artifacts_valid = False
        self._activation_arrays.clear()
        self._context_record_cache.clear()
        self._likelihood_cache.clear()
        self.voronoi_index = {}
        self.voronoi_analyzer = None
        self.scorer = None
        self.cluster_models = {}
        self.stopped = False
        self.stop_requested = False
        self.stop_event.clear()
        self.state.stage = "idle"
        self.state.message = (
            f"Autosave ({stage}, Step {self.model_step}) geladen — bereit zum Weitertrainieren."
        )
        self.state.log(
            f"Autosave {stage} geladen (Step {self.model_step}); "
            "zum Weitertrainieren „Weiter trainieren“ bzw. den Stage-Button starten."
        )
        return {
            "ok": True,
            "stage": stage,
            "step": self.model_step,
            "readiness": self.readiness(),
        }

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        meta = read_json(self.run_dir / "model_meta.json", default={})
        hist = read_json(self.run_dir / "training_history.json", default={})
        best_path = self.run_dir / "model_best.pt"
        if best_path.exists():
            tr = meta.get("training", {})
            out.append(
                {
                    "name": "model_best",
                    "file": "model_best.pt",
                    "kind": "builtin",
                    "step": tr.get("best_step"),
                    "val_loss": tr.get("best_val_loss"),
                    "size": best_path.stat().st_size,
                }
            )
        last_path = self.run_dir / "model_last.pt"
        if last_path.exists():
            out.append(
                {
                    "name": "model_last",
                    "file": "model_last.pt",
                    "kind": "builtin",
                    "step": hist.get("steps"),
                    "val_loss": hist.get("last_val_loss"),
                    "size": last_path.stat().st_size,
                }
            )
        cdir = self.run_dir / "checkpoints"
        if cdir.exists():
            for sidecar in sorted(cdir.glob("*.json")):
                data = read_json(sidecar, default={})
                pt = cdir / data.get("file", sidecar.stem + ".pt")
                if not pt.exists():
                    continue
                out.append(
                    {
                        "name": data.get("name", sidecar.stem),
                        "file": str(pt.relative_to(self.run_dir)),
                        "kind": "saved",
                        "step": data.get("step"),
                        "val_loss": data.get("val_loss"),
                        "size": pt.stat().st_size,
                        "created_at": data.get("created_at"),
                    }
                )
        return out

    def save_checkpoint(self, name: str) -> Dict[str, Any]:
        if not self.model_ready or self.model is None:
            raise RuntimeError("Kein Modell geladen. Warte auf einen Checkpoint oder starte das Training.")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name or "").strip("._-")
        if not safe:
            safe = f"checkpoint_{int(time.time())}"
        cdir = ensure_dir(self.run_dir / "checkpoints")
        path = cdir / f"{safe}.pt"
        save_model(
            path,
            self.model,
            int(self.model_step or 0),
            self.model_val_loss,
            extra={
                "name": safe,
                "tokenizer_sha": self._tokenizer_sha(),
                "source": "manual",
            },
        )
        sidecar = {
            "name": safe,
            "file": path.name,
            "step": self.model_step,
            "val_loss": self.model_val_loss,
            "created_at": now_iso(),
            "tokenizer_sha": self._tokenizer_sha(),
            "model_config": dict(self.model.cfg.__dict__),
            "vocab_size": int(self.model.vocab_size),
        }
        write_json(cdir / f"{safe}.json", sidecar)
        self.state.log(f"Modell gespeichert: checkpoints/{safe}.pt")
        return {"ok": True, "checkpoint": sidecar, "checkpoints": self.list_checkpoints()}

    def load_checkpoint(self, name: str) -> Dict[str, Any]:
        if self.is_running():
            raise RuntimeError(
                "Training läuft gerade. Warte auf das Ende, bevor du einen Checkpoint lädst — "
                "sonst würde der nächste Trainings-Checkpoint das geladene Modell überschreiben."
            )
        name = str(name or "")
        candidates: Dict[str, Path] = {
            "model_best": self.run_dir / "model_best.pt",
            "model_last": self.run_dir / "model_last.pt",
        }
        cdir = self.run_dir / "checkpoints"
        if cdir.exists():
            for pt in cdir.glob("*.pt"):
                candidates[pt.stem] = pt
        if name not in candidates or not candidates[name].exists():
            raise RuntimeError(
                f"Checkpoint '{name}' nicht gefunden. Verfügbar: {', '.join(sorted(candidates)) or 'keine'}."
            )
        path = candidates[name]
        sidecar = read_json(cdir / f"{name}.json", default={}) if (cdir / f"{name}.json").exists() else {}
        if sidecar.get("tokenizer_sha"):
            current = self._tokenizer_sha()
            if current and sidecar["tokenizer_sha"] != current:
                raise RuntimeError(
                    "Dieser Checkpoint wurde mit einem anderen Tokenizer trainiert. "
                    "Lade ihn in einem Run mit passendem Tokenizer oder starte einen neuen Run."
                )
        model, payload = load_model(path, device=self.device)
        model.set_mlp_mode(self.config.activations.mlp_mode)
        saved_cfg = sidecar.get("model_config") or payload.get("model_config") or {}
        current_cfg = self.config.model.__dict__
        for key in ["n_layers", "n_heads", "d_model", "d_ff", "context_length"]:
            if key in saved_cfg and int(saved_cfg[key]) != int(current_cfg[key]):
                raise RuntimeError(
                    f"Checkpoint passt nicht zur aktuellen Modell-Config: {key} "
                    f"{saved_cfg[key]} im Checkpoint vs. {current_cfg[key]} aktuell. "
                    "Passe die Hyperparameter an oder starte einen neuen Run."
                )
        with self.model_lock:
            self.model = model
            self.model_ready = True
            self.model_step = int(payload.get("step") or sidecar.get("step") or 0)
            self.model_val_loss = payload.get("val_loss", sidecar.get("val_loss"))
            self.model_source = str(path)
        self._activation_arrays.clear()
        self._context_record_cache.clear()
        self._likelihood_cache.clear()
        with self.live_lock:
            self.live_config = None
            self.live_scorer = None
            self.live_token_data = None
            self.live_stats_index = {}
            self.live_metrics_index = {}
            self.live_activation_index = {}
            self.live_meta = {}
            self.live_ready = False
        self.ready = False
        self.full_artifacts_valid = False
        self.voronoi_index = {}
        self.voronoi_analyzer = None
        self.live_voronoi_index = {}
        self.live_voronoi_analyzer = None
        self.stopped = False
        self.stop_requested = False
        self.stop_event.clear()
        self.scorer = None
        self.cluster_models = {}
        self.state.stage = "ready"
        self.state.message = (
            f"Checkpoint '{name}' geladen. Live-Feature-Space wird für dieses Modell berechnet."
        )
        self.state.log(
            f"Checkpoint '{name}' geladen (step {self.model_step}); "
            "volle Artefakte gelten nicht mehr, Live-Scores werden berechnet."
        )
        started = self._start_live_build(
            model=model, step=self.model_step, full=True, label="checkpoint_full"
        )
        return {
            "ok": True,
            "checkpoint": name,
            "live_started": started,
            "readiness": self.readiness(),
            "status": self.status(),
        }

    def validate_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        new = deep_patch(self.config, patch or {})
        new.validate()
        return {"ok": True, "config": jsonable(new.to_dict())}

    def apply_patch(self, patch: Dict[str, Any], action: str = "clusters") -> Dict[str, Any]:
        with self.lock:
            if self.is_running():
                raise RuntimeError("Die Pipeline laeuft bereits. Bitte warten.")
            old = self.config
            new = deep_patch(old, patch or {})
            self.device = get_device(new.train.device)
            # Save immediately so the UI and a restart agree.
            ensure_dir(new.data.run_dir)
            new.save(Path(new.data.run_dir) / "config.json")
            self.config = new
            self.state.log_path = Path(new.data.run_dir) / "pipeline.log"
            self.state.log(f"Config aktualisiert (action={action}).")

            model_changed = new.model_fingerprint() != old.model_fingerprint()
            activation_changed = new.activation_fingerprint() != old.activation_fingerprint()
            stats_changed = stats_fingerprint(new) != stats_fingerprint(old)

            if action == "save":
                self.full_artifacts_valid = self.full_artifacts_valid and self._can_load_ready()
                self.ready = bool(self.full_artifacts_valid and self.scorer is not None)
                self.state.log("Config gespeichert (ohne Lauf).")
                return {"action": "save", "started": False}

            if action in {"train", "retrain", "refresh", "pretrain", "posttrain", "warmstart"}:
                self.ready = False
                self.full_artifacts_valid = False
                self.model_ready = False
                self.scorer = None
                self.cluster_models = {}
                if action == "warmstart":
                    self.start_pipeline(
                        retrain=False,
                        refresh_data=False,
                        mode="pretrain",
                        warm_start=True,
                    )
                elif action == "posttrain":
                    self.start_pipeline(retrain=True, refresh_data=False, mode="posttrain")
                else:
                    self.start_pipeline(
                        retrain=action in {"retrain", "pretrain"},
                        refresh_data=action == "refresh",
                        mode="pretrain",
                    )
                return {"action": action, "started": True}

            if action == "retrain" or model_changed or activation_changed or stats_changed:
                self.ready = False
                self.scorer = None
                self.cluster_models = {}
                self.start_pipeline(retrain=action == "retrain", refresh_data=False)
                return {"action": "retrain", "started": True}

            # Only clustering/metrics changed.
            self.ready = False
            self.full_artifacts_valid = False
            self.scorer = None
            self.cluster_models = {}
            self.state.started_at = time.time()
            self.state.finished_at = None
            self.state.error = None
            self.state.stage_status = {s: "pending" for s in STAGES}
            self.state.stage_progresses = {s: 0.0 for s in STAGES}
            self.pipeline_thread = threading.Thread(
                target=self._recluster_worker,
                daemon=True,
                name="zarathustra-recluster",
            )
            self.pipeline_thread.start()
            return {"action": "recluster", "started": True}

    def _build_voronoi(self, cfg: Config, token_data: Dict[str, Any], state: Optional[State] = None) -> None:
        if not (cfg.voronoi.enabled and cfg.voronoi.build_full):
            self.voronoi_index = {}
            self.voronoi_analyzer = None
            return
        order = {space: i for i, space in enumerate(cfg.voronoi.spaces)}
        specs = [
            s
            for s in self.activation_index.get("specs", [])
            if s.get("space") in cfg.voronoi.spaces
        ]
        specs.sort(key=lambda s: (order.get(s.get("space"), 99), int(s.get("layer", 0))))
        if not specs:
            self.voronoi_index = {}
            self.voronoi_analyzer = None
            return
        for i, spec in enumerate(specs):
            if self.stop_event.is_set():
                raise StopRequested("Voronoi-Berechnung gestoppt.")
            space = str(spec["space"])
            layer = int(spec["layer"])
            if state is not None:
                state.update(
                    stage="voronoi",
                    stage_progress=i / max(1, len(specs)),
                    message=f"Voronoi: {space} L{layer}",
                )
            build_voronoi_layer(
                cfg,
                space,
                layer,
                token_data,
                state=state,
                log=self.state.log,
                stop_event=self.stop_event,
            )
        self.voronoi_index = read_json(
            self.run_dir / "voronoi" / "index.json", default={"specs": []}
        )
        self.voronoi_analyzer = VoronoiAnalyzer(
            cfg, self.run_dir, token_data, self.tokenizer
        )
        if state is not None:
            state.update(stage="voronoi", stage_progress=1.0, message="Voronoi fertig")

    def _recluster_worker(self) -> None:
        try:
            cfg = self.config
            ensure_dir(self.run_dir)
            try:
                (self.run_dir / "ready.json").unlink()
            except FileNotFoundError:
                pass
            if not self.activation_index:
                self.activation_index = load_activation_index(cfg)
            if not self.stats_index:
                self.stats_index = load_stats_index(cfg)
            if self.token_data is None:
                self.token_data = load_token_data(cfg)
            self.state.set_stage("clusters", "Cluster neu berechnen ...", 0.0)
            self._build_all_clusters(state=self.state)
            self.state.set_stage("metrics", "Metriken neu berechnen ...", 0.0)
            self.metrics_index = compute_metrics_artifacts(
                cfg, self.token_data, state=self.state, log=self.state.log
            )
            write_json(
                self.run_dir / "ready.json",
                {
                    "model": cfg.model_fingerprint(),
                    "activation": cfg.activation_fingerprint(),
                    "stats": stats_fingerprint(cfg),
                    "cluster": cfg.cluster_fingerprint(),
                    "created_at": now_iso(),
                    "config": cfg.to_dict(),
                },
            )
            self.full_artifacts_valid = True
            self.ensure_loaded(force=True)
            self.state.finish("Cluster und Metriken aktualisiert.")
            self.state.log("Recluster abgeschlossen.")
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            self._last_error = err
            self.state.fail(err)
            self.state.log("RECLUSTER-FEHLER:\n" + err)

    # --------------------------------------------------------------- status
    def status(self) -> Dict[str, Any]:
        snap = self.state.snapshot()
        if not self.ready and self.live_ready:
            step = self.live_meta.get("checkpoint_step")
            snap["message"] = (
                f"Live-Feature-Space bereit (Step {step}) — Scores für das geladene Modell verfügbar."
                if step is not None
                else "Live-Feature-Space bereit — Scores für das geladene Modell verfügbar."
            )
        snap["ready"] = self.ready
        snap["model_ready"] = self.model_ready
        snap["running"] = self.is_running()
        snap["readiness"] = self.readiness()
        snap["live"] = {
            **self.live_state.snapshot(),
            "ready": self.live_ready,
            "meta": dict(self.live_meta),
        }
        vsrc = self._active_voronoi()
        vspecs = (
            [
                s
                for s in vsrc["analyzer"].layers()
                if str(s.get("space")) in self.config.voronoi.spaces
            ]
            if vsrc
            else []
        )
        snap["voronoi"] = {
            "source": vsrc["name"] if vsrc else None,
            "layers": len(vspecs),
            "layer_ids": [int(s.get("layer", 0)) for s in vspecs],
            "spaces": sorted({str(s.get("space")) for s in vspecs}),
            "specs": [{"space": str(s.get("space")), "layer": int(s.get("layer", 0))} for s in vspecs],
        }
        snap["model_step"] = self.model_step
        snap["model_source"] = self.model_source
        snap["stopped"] = self.stopped
        snap["stop_requested"] = self.stop_requested
        snap["device"] = str(self.device)
        snap["run_dir"] = str(self.run_dir)
        snap["config"] = jsonable(self.config.to_dict())
        snap["artifacts"] = self._artifact_summary()
        snap["dataset"] = jsonable(self.dataset_meta)
        meta = read_json(self.run_dir / "model_meta.json", default={})

        def _stage_summary(filename: str) -> Dict[str, Any]:
            data = read_json(self.run_dir / filename, default={})
            return {
                "history": data.get("history", []),
                "live_history": data.get("live_history", []),
                "steps": data.get("steps"),
                "max_steps": data.get("max_steps"),
                "best_step": data.get("best_step"),
                "best_val_loss": data.get("best_val_loss"),
                "last_val_loss": data.get("last_val_loss"),
                "elapsed": data.get("elapsed"),
                "stopped": data.get("stopped"),
                "stopped_early": data.get("stopped_early"),
                "label": data.get("stage_label"),
                "answer_only_loss": data.get("answer_only_loss"),
                "qa_eval": data.get("qa_eval"),
                "qa_test_eval": data.get("qa_test_eval"),
            }

        model_fp = self.config.model_fingerprint()
        qa_fp = qa_fingerprint(self.config)
        pre_summary = _stage_summary("training_history.json")
        post_summary = _stage_summary("qa_training_history.json")
        batch_plan_now = auto_batch_plan(self.config)
        snap["batch_plan"] = batch_plan_now
        snap["gpu"] = read_gpu_memory()
        token_meta_now = read_json(self.run_dir / "token_meta.json", default={})
        n_train_tokens = int(token_meta_now.get("n_tokens_train", 0) or 0)
        ctx_now = int(self.config.model.context_length)
        steps_now = int(self.config.train.max_steps)
        qa_steps_now = int(self.config.train.qa_max_steps)
        batch_now = int(batch_plan_now.get("batch_size", 1))
        tokens_per_step = batch_now * ctx_now
        qa_meta_now = read_json(self.run_dir / "qa_meta.json", default={}) or {}
        qa_train_examples = int(qa_meta_now.get("n_train", 0) or 0)
        auto_steps_cfg = bool(getattr(self.config.train, "auto_steps_from_batch", True))
        pre_steps_eff = steps_now
        if auto_steps_cfg and n_train_tokens > 0:
            pre_steps_eff = min(
                steps_now,
                max(1, int(math.ceil(
                    float(getattr(self.config.train, "target_epochs_pretrain", 40.0))
                    * n_train_tokens / max(1, tokens_per_step)
                ))),
            )
        qa_batch_eff = min(batch_now, qa_train_examples) if qa_train_examples else batch_now
        qa_steps_eff = qa_steps_now
        if auto_steps_cfg and qa_train_examples > 0:
            steps_per_epoch_qa = max(1, int(math.ceil(qa_train_examples / max(1, qa_batch_eff))))
            qa_steps_eff = min(
                qa_steps_now,
                max(1, int(math.ceil(
                    float(getattr(self.config.train, "target_epochs_posttrain", 100.0))
                    * steps_per_epoch_qa
                ))),
            )
        snap["training_plan"] = {
            "max_steps": pre_steps_eff,
            "configured_max_steps": steps_now,
            "qa_max_steps": qa_steps_eff,
            "configured_qa_max_steps": qa_steps_now,
            "effective_batch_size": batch_now,
            "qa_effective_batch_size": qa_batch_eff,
            "context_length": ctx_now,
            "tokens_per_step": tokens_per_step,
            "train_tokens_epoch": n_train_tokens,
            "epochs_pretrain_estimate": (pre_steps_eff * tokens_per_step / n_train_tokens) if n_train_tokens else None,
            "qa_train_examples": qa_train_examples,
            "qa_examples_per_step_estimate": qa_batch_eff,
            "auto_steps_from_batch": auto_steps_cfg,
            "device": str(self.device),
        }
        snap["autosaves"] = self.autosave_summary()
        snap["analysis_pending"] = bool(self.analysis_pending)
        snap["analysis_active"] = bool(self.analysis_active)
        snap["analysis_ready"] = bool(self.ready)
        snap["training_stage"] = self.state.extra.get("training_stage")
        snap["training_stages"] = {
            "pretrain_ready": bool(
                meta
                and meta.get("fingerprint") == model_fp
                and (self.run_dir / "model_stage1_best.pt").exists()
            ),
            "posttrain_ready": bool(
                meta
                and meta.get("fingerprint") == model_fp
                and meta.get("qa_fingerprint") == qa_fp
                and meta.get("stage2_ready", True)
                and (self.run_dir / "model_stage2_best.pt").exists()
            ),
            "pretrain": pre_summary,
            "posttrain": post_summary,
        }
        return snap

    def _artifact_summary(self) -> Dict[str, Any]:
        run_dir = self.run_dir
        files = []
        total = 0
        for pattern in ["*.pt", "*.json", "activations/*.npy", "stats/*.npz", "pca/*.npy", "clusters/*.npz", "metrics/*.npz"]:
            for p in sorted(run_dir.glob(pattern)):
                try:
                    size = p.stat().st_size
                except OSError:
                    size = 0
                files.append({"path": str(p.relative_to(run_dir)), "size": size})
                total += size
        return {"files": files[-80:], "total_size": total, "total_size_human": format_bytes(total)}

    # ----------------------------------------------------------- overview
    def overview(self) -> Dict[str, Any]:
        src = self._active_source()
        if src is None:
            return {
                "overall": {},
                "specs": [],
                "source": None,
                "readiness": self.readiness(),
            }
        cfg = src["config"]
        metrics_index = src["metrics_index"]
        return {
            "overall": jsonable(metrics_index.get("overall", {})),
            "specs": jsonable(metrics_index.get("specs", [])),
            "weights": jsonable(cfg.metrics.weights),
            "train_sample_size": metrics_index.get("train_sample_size", 0),
            "val_sample_size": metrics_index.get("val_sample_size", 0),
            "cluster_mode": cfg.clustering.grid_mode,
            "n_bins": cfg.clustering.n_bins,
            "source": src["name"],
            "source_meta": jsonable(src["meta"]),
            "readiness": self.readiness(),
            "config": jsonable(cfg.to_dict()),
        }

    # ----------------------------------------------------------- space data
    def space_list(self) -> List[Dict[str, Any]]:
        src = self._active_source()
        if src is None:
            return []
        cfg = src["config"]
        metrics_specs = {
            (str(s["space"]), int(s["layer"])): s
            for s in src["metrics_index"].get("specs", [])
        }
        out = []
        for spec in src["activation_index"].get("specs", []):
            key = _spec_key(spec)
            m = metrics_specs.get(key, {})
            out.append(
                {
                    "space": spec["space"],
                    "layer": int(spec["layer"]),
                    "dim": int(spec["dim"]),
                    "label": spec.get("label", f"{spec['space']} L{spec['layer']}"),
                    "n_clusters": m.get("n_clusters"),
                    "cluster_mode": m.get("mode", cfg.clustering.grid_mode),
                    "train_summary": m.get("train", {}),
                    "val_summary": m.get("val", {}),
                    "source": src["name"],
                }
            )
        return out

    def space_details(
        self,
        space: str,
        layer: int,
        mode: Optional[str] = None,
        n_bins: Optional[int] = None,
    ) -> Dict[str, Any]:
        src = self._active_source()
        if src is None:
            raise RuntimeError(self.readiness()["actionable"])
        cfg = src["config"]
        scorer = src["scorer"]
        token_data = src["token_data"]
        stats_index = src["stats_index"]
        metrics_index = src["metrics_index"]
        self._active_spec(src, space, layer)
        mode = mode or cfg.clustering.grid_mode
        n_bins = int(n_bins if n_bins is not None else cfg.clustering.n_bins)
        stats = load_stats(cfg, space, layer)
        pca_coords = load_pca_coords(cfg, space, layer)
        train_idx, val_idx = split_indices(token_data, cfg.activations.exclude_special)
        cm = scorer.cluster_model(space, layer, mode=mode, n_bins=n_bins)
        summary = cm.summary(top_k=30)
        viz = build_viz_grid(cfg, space, layer, stats, pca_coords, train_idx)
        sweep = cluster_sweep(
            cfg,
            stats_index,
            space,
            layer,
            mode=mode,
            log=self.state.log,
        )
        metrics_summary = next(
            (
                s
                for s in metrics_index.get("specs", [])
                if str(s["space"]) == space and int(s["layer"]) == int(layer)
            ),
            {},
        )
        if mode == "kmeans":
            expected_n = cfg.clustering.kmeans_clusters
        elif mode == "pq":
            expected_n = cfg.clustering.pq_codebook_size
        else:
            expected_n = cfg.clustering.n_bins
        stale = mode != cfg.clustering.grid_mode or n_bins != expected_n
        return {
            "space": space,
            "layer": int(layer),
            "dim": int(stats["dim"]),
            "n_train": int(stats["n_train"]),
            "n_val": int(stats["n_val"]),
            "mode": mode,
            "n_bins": n_bins,
            "stale_metrics": stale,
            "cluster": jsonable(summary),
            "sweep": jsonable(sweep),
            "viz": jsonable(viz),
            "metrics": jsonable(metrics_summary),
            "pca_explained": [float(x) for x in stats["pca_explained"]],
            "pca_components_shape": list(stats["pca_components"].shape),
            "dim_stats": {
                name: [float(v) for v in stats[name]]
                for name in ["mean", "std", "min", "max", "q_low", "q_high", "q50", "q95", "q99"]
                if name in stats
            },
            "bin_low_q": cfg.clustering.bin_low_q,
            "bin_high_q": cfg.clustering.bin_high_q,
            "knn": {
                "space": str(stats["knn_space"]),
                "dims": int(stats["knn_dims"]),
                "k": int(stats["knn_k"]),
                "ref_size": int(stats["knn_ref_size"]),
                "calib_size": int(stats["knn_calib_size"]),
            },
            "weights": cfg.metrics.weights,
            "source": src["name"],
            "source_meta": jsonable(src["meta"]),
            "readiness": self.readiness(),
            "config": jsonable(cfg.to_dict()),
        }

    def space_points(
        self,
        space: str,
        layer: int,
        sample: int = 5000,
        mode: Optional[str] = None,
        n_bins: Optional[int] = None,
    ) -> Dict[str, Any]:
        src = self._active_source()
        if src is None:
            raise RuntimeError(self.readiness()["actionable"])
        cfg = src["config"]
        scorer = src["scorer"]
        token_data = src["token_data"]
        run_dir = src["run_dir"]
        self._active_spec(src, space, layer)
        mode = mode or cfg.clustering.grid_mode
        n_bins = int(n_bins if n_bins is not None else cfg.clustering.n_bins)
        coords = load_pca_coords(cfg, space, layer, mmap_mode="r")
        tokens = np.load(Path(run_dir) / "tokens.npy", mmap_mode="r")
        metrics = load_metrics(cfg, space, layer)
        stats = load_stats(cfg, space, layer)
        train_idx, val_idx = split_indices(token_data, cfg.activations.exclude_special)

        rng = np.random.default_rng(cfg.activations.seed + 991)
        bg_train_n = min(len(train_idx), max(1000, sample // 2))
        bg_val_n = min(len(val_idx), max(500, sample // 4))
        bg_train = (
            rng.choice(train_idx, size=bg_train_n, replace=False)
            if bg_train_n < len(train_idx)
            else train_idx
        )
        bg_val = (
            rng.choice(val_idx, size=bg_val_n, replace=False)
            if bg_val_n < len(val_idx)
            else val_idx
        )
        background_idx = np.concatenate([bg_train, bg_val]) if bg_val.size else bg_train
        background_split = (
            np.concatenate(
                [np.zeros(len(bg_train), dtype=np.int8), np.ones(len(bg_val), dtype=np.int8)]
            )
            if bg_val.size
            else np.zeros(len(bg_train), dtype=np.int8)
        )
        bg_coords = np.asarray(coords[background_idx, :3], dtype=np.float32)

        metric_points: List[Dict[str, Any]] = []
        if metrics:
            train_m_idx = metrics.get("train_idx", np.zeros(0, dtype=np.int64))
            train_m_score = metrics.get("train_score", np.zeros(0, dtype=np.float32))
            val_m_idx = metrics.get("val_idx", np.zeros(0, dtype=np.int64))
            val_m_score = metrics.get("val_score", np.zeros(0, dtype=np.float32))
            pairs = []
            for i, idx in enumerate(train_m_idx):
                pairs.append((int(idx), 0, float(train_m_score[i]), i))
            for i, idx in enumerate(val_m_idx):
                pairs.append((int(idx), 1, float(val_m_score[i]), len(train_m_idx) + i))
            if len(pairs) > sample:
                chosen = rng.choice(len(pairs), size=sample, replace=False)
                pairs = [pairs[int(i)] for i in chosen]
            idx_arr = np.asarray([p[0] for p in pairs], dtype=np.int64)
            coord_arr = np.asarray(coords[idx_arr, :3], dtype=np.float32)
            token_arr = np.asarray(tokens[idx_arr])
            for j, (idx, tag, score, row) in enumerate(pairs):
                item = {
                    "idx": int(idx),
                    "split": int(tag),
                    "x": float(coord_arr[j, 0]),
                    "y": float(coord_arr[j, 1]) if coord_arr.shape[1] > 1 else 0.0,
                    "z": float(coord_arr[j, 2]) if coord_arr.shape[1] > 2 else 0.0,
                    "token_id": int(token_arr[j]),
                    "token": decode_token(self.tokenizer, int(token_arr[j])),
                    "score": score,
                }
                for prefix, target in [("train_", 0), ("val_", 1)]:
                    if target != tag:
                        continue
                    item.update(
                        {
                            "coverage": float(metrics.get(prefix + "coverage", np.zeros(0))[row]) if len(metrics.get(prefix + "coverage", [])) > row else 0.0,
                            "p_cell": float(metrics.get(prefix + "p_cell", np.zeros(0))[row]) if len(metrics.get(prefix + "p_cell", [])) > row else 0.0,
                            "p_global": float(metrics.get(prefix + "p_global", np.zeros(0))[row]) if len(metrics.get(prefix + "p_global", [])) > row else 0.0,
                            "p_knn": float(metrics.get(prefix + "p_knn", np.zeros(0))[row]) if len(metrics.get(prefix + "p_knn", [])) > row else 0.0,
                            "range_fraction": float(metrics.get(prefix + "range_fraction", np.zeros(0))[row]) if len(metrics.get(prefix + "range_fraction", [])) > row else 0.0,
                            "cluster_id": int(metrics.get(prefix + "cluster_id", np.zeros(0))[row]) if len(metrics.get(prefix + "cluster_id", [])) > row else -1,
                        }
                    )
                metric_points.append(item)

        viz = build_viz_grid(cfg, space, layer, stats, coords, train_idx)
        bg_xy = bg_coords[:, :2]
        all_xy = (
            np.concatenate(
                [bg_xy, np.asarray([[p["x"], p["y"]] for p in metric_points], dtype=np.float32)],
                axis=0,
            )
            if metric_points
            else bg_xy
        )
        bounds = (
            {
                "x": [float(np.nanmin(all_xy[:, 0])), float(np.nanmax(all_xy[:, 0]))],
                "y": [float(np.nanmin(all_xy[:, 1])), float(np.nanmax(all_xy[:, 1]))],
            }
            if all_xy.size
            else {"x": [-1, 1], "y": [-1, 1]}
        )
        if mode == "kmeans":
            expected_n = cfg.clustering.kmeans_clusters
        elif mode == "pq":
            expected_n = cfg.clustering.pq_codebook_size
        else:
            expected_n = cfg.clustering.n_bins
        return {
            "space": space,
            "layer": int(layer),
            "mode": mode,
            "n_bins": n_bins,
            "stale_metrics": mode != cfg.clustering.grid_mode or n_bins != expected_n,
            "background": {
                "x": bg_coords[:, 0].astype(float).tolist(),
                "y": bg_coords[:, 1].astype(float).tolist() if bg_coords.shape[1] > 1 else [],
                "z": bg_coords[:, 2].astype(float).tolist() if bg_coords.shape[1] > 2 else [],
                "split": background_split.astype(int).tolist(),
                "n": int(len(background_idx)),
            },
            "points": metric_points,
            "viz": jsonable(viz),
            "bounds": bounds,
            "pca_explained": [float(x) for x in stats["pca_explained"]],
            "n_total": int(coords.shape[0]),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "metrics_available": bool(metrics),
            "source": src["name"],
            "source_meta": jsonable(src["meta"]),
            "readiness": self.readiness(),
            "config": jsonable(cfg.to_dict()),
        }

    def pca_layer_overview(
        self,
        space: Optional[str] = None,
        sample: int = 1200,
        k: Optional[int] = None,
        token_idx: Optional[int] = None,
        dims: int = 2,
        include_points: bool = True,
        max_points: Optional[int] = 50000,
    ) -> Dict[str, Any]:
        """PCA scatter + Voronoi regions for every active space/layer.

        This is the data source for the "PCA · Alle Layer" tab.  Every layer gets
        a compact point cloud, its coarse Voronoi cells (or PCA grid cells when
        no exact Voronoi artifact exists) and - if a token index is supplied -
        the regions around that token in every layer.
        """
        src = self._active_source()
        if src is None:
            raise RuntimeError(self.readiness()["actionable"])
        cfg = src["config"]
        run_dir = Path(src["run_dir"])
        token_data = src["token_data"]
        tokens = np.load(run_dir / "tokens.npy", mmap_mode="r")
        split_arr = np.asarray(token_data["split"])
        train_idx, val_idx = split_indices(token_data, cfg.activations.exclude_special)
        n_total = int(tokens.shape[0])

        space_order = {s: i for i, s in enumerate(cfg.activations.spaces)}
        specs = [
            spec
            for spec in src["activation_index"].get("specs", [])
            if not space or str(spec["space"]) == space
        ]
        specs.sort(
            key=lambda spec: (
                space_order.get(str(spec["space"]), 99),
                int(spec["layer"]),
            )
        )

        voro_src = self._active_voronoi()
        analyzer = voro_src["analyzer"] if voro_src is not None else None
        voro_keys: set = set()
        if analyzer is not None:
            voro_keys = {
                (str(meta["space"]), int(meta["layer"]))
                for meta in analyzer.layers()
            }

        sample = max(200, int(sample))
        k_req = int(k) if k is not None else int(cfg.voronoi.k_per_layer)
        selected_global: Optional[Dict[str, Any]] = None
        out_specs: List[Dict[str, Any]] = []

        for spec in specs:
            s_space = str(spec["space"])
            s_layer = int(spec["layer"])
            label = str(spec.get("label", f"{s_space} L{s_layer}"))
            stats = load_stats(cfg, s_space, s_layer)
            coords = load_pca_coords(cfg, s_space, s_layer, mmap_mode="r")
            dim = int(stats["dim"])
            pca_explained = [float(x) for x in stats["pca_explained"][:4]]
            proj_dims = max(
                2,
                min(
                    int(dims),
                    3,
                    int(coords.shape[1]),
                    int(stats["pca_components"].shape[1]),
                ),
            )
            comps3 = np.asarray(stats["pca_components"][:, :3], dtype=np.float32)
            mean_vec = np.asarray(stats["pca_mean"], dtype=np.float32)
            rng = np.random.default_rng(
                cfg.activations.seed + 7717 + 101 * s_layer + len(s_space)
            )

            n_train_take = min(len(train_idx), max(150, sample // 2))
            n_val_take = min(len(val_idx), max(80, sample // 4))
            bg_train = (
                np.sort(rng.choice(train_idx, size=n_train_take, replace=False))
                if n_train_take < len(train_idx)
                else train_idx
            )
            bg_val = (
                np.sort(rng.choice(val_idx, size=n_val_take, replace=False))
                if n_val_take < len(val_idx)
                else val_idx
            )
            sample_idx = np.concatenate([bg_train, bg_val]) if bg_val.size else bg_train
            sample_split = (
                np.concatenate(
                    [
                        np.zeros(len(bg_train), dtype=np.int8),
                        np.ones(len(bg_val), dtype=np.int8),
                    ]
                )
                if bg_val.size
                else np.zeros(len(bg_train), dtype=np.int8)
            )
            xy = np.asarray(coords[sample_idx, :2], dtype=np.float32)

            has_voronoi = (s_space, s_layer) in voro_keys
            cells: List[Dict[str, Any]] = []
            labels_by_index: Optional[np.ndarray] = None
            if has_voronoi:
                vl = analyzer.layer(s_space, s_layer)
                coarse = vl.coarse(k_req)
                centroids = np.asarray(coarse["centroids"], dtype=np.float32)
                centroids_pca3 = (
                    (centroids - mean_vec[None, :]) @ comps3
                ).astype(np.float32)
                if centroids_pca3.shape[1] < 3:
                    centroids_pca3 = np.pad(
                        centroids_pca3,
                        ((0, 0), (0, 3 - centroids_pca3.shape[1])),
                        mode="constant",
                    )
                centroids_pca = centroids_pca3[:, :proj_dims]
                counts = np.asarray(coarse["cell_counts"], dtype=np.int64)
                total = float(counts.sum()) if counts.size else 0.0
                labels_all = np.asarray(coarse["labels_train"], dtype=np.int64)
                labels_by_index = np.full(n_total, -1, dtype=np.int64)
                labels_by_index[np.asarray(vl.train_idx, dtype=np.int64)] = labels_all
                first_token: Dict[int, int] = {}
                for j, cid in enumerate(labels_all):
                    cid = int(cid)
                    if cid not in first_token:
                        first_token[cid] = int(tokens[int(vl.train_idx[j])])
                for cid in range(len(counts)):
                    if counts[cid] <= 0:
                        continue
                    tok_id = first_token.get(int(cid))
                    cells.append(
                        {
                            "cluster_id": int(cid),
                            "count": int(counts[cid]),
                            "fraction": float(counts[cid] / total) if total else 0.0,
                            "center": [
                                float(v) for v in centroids_pca[cid][:proj_dims]
                            ],
                            "center3": [
                                float(v) for v in centroids_pca3[cid][:3]
                            ],
                            "token_id": tok_id,
                            "token": decode_token(self.tokenizer, tok_id)
                            if tok_id is not None
                            else "",
                            "radius_q95": float(coarse["cell_radius_q95"][cid]),
                            "mean_distance": float(coarse["cell_mean"][cid]),
                        }
                    )
            else:
                viz = build_viz_grid(
                    cfg,
                    s_space,
                    s_layer,
                    stats,
                    coords,
                    train_idx,
                    dims_override=3,
                    max_points=max_points,
                )
                for cell in viz.get("cells", []):
                    center_vals = [
                        float(v) for v in cell.get("center", [])[:3]
                    ]
                    while len(center_vals) < 3:
                        center_vals.append(0.0)
                    cells.append(
                        {
                            "cluster_id": int(cell.get("key", len(cells))),
                            "count": int(cell.get("count", 0)),
                            "fraction": float(cell.get("fraction", 0.0)),
                            "center": center_vals[:proj_dims],
                            "center3": center_vals,
                            "token_id": None,
                            "token": "",
                            "radius_q95": None,
                            "mean_distance": None,
                        }
                    )
            cells.sort(key=lambda c: c["count"], reverse=True)
            centers = (
                np.asarray(
                    [c["center"][:2] for c in cells if len(c["center"]) >= 2],
                    dtype=np.float32,
                )
                if cells
                else np.zeros((0, 2), dtype=np.float32)
            )
            frac_by_id = {int(c["cluster_id"]): float(c["fraction"]) for c in cells}

            points: List[Dict[str, Any]] = []
            for row, raw_idx in enumerate(sample_idx):
                idx = int(raw_idx)
                cid = -1
                if labels_by_index is not None and 0 <= idx < len(labels_by_index):
                    cid = int(labels_by_index[idx])
                if cid < 0 and centers.size:
                    cid = int(
                        cells[
                            int(
                                np.argmin(
                                    np.square(centers - xy[row]).sum(axis=1)
                                )
                            )
                        ]["cluster_id"]
                    )
                tok_id = int(tokens[idx])
                points.append(
                    {
                        "idx": idx,
                        "x": float(xy[row, 0]),
                        "y": float(xy[row, 1]),
                        "split": int(sample_split[row]),
                        "cluster_id": int(cid),
                        "cell_fraction": float(frac_by_id.get(cid, 0.0)),
                        "token_id": tok_id,
                        "token": decode_token(self.tokenizer, tok_id),
                        "voro": True,
                    }
                )

            selected: Optional[Dict[str, Any]] = None
            if token_idx is not None and 0 <= int(token_idx) < n_total:
                idx = int(token_idx)
                sel_xy = np.asarray(coords[idx, :2], dtype=np.float32)
                tok_id = int(tokens[idx])
                sel: Dict[str, Any] = {
                    "idx": idx,
                    "x": float(sel_xy[0]),
                    "y": float(sel_xy[1]),
                    "split": int(split_arr[idx]) if idx < len(split_arr) else -1,
                    "token_id": tok_id,
                    "token": decode_token(self.tokenizer, tok_id),
                    "has_voronoi": bool(has_voronoi),
                }
                neighbors: List[Dict[str, Any]] = []
                if cells:
                    for cell in cells:
                        center = cell.get("center") or []
                        if len(center) < 2:
                            continue
                        d2d = float(
                            np.hypot(sel_xy[0] - center[0], sel_xy[1] - center[1])
                        )
                        neighbors.append(
                            {
                                "cluster_id": int(cell["cluster_id"]),
                                "token": cell.get("token", ""),
                                "token_id": cell.get("token_id"),
                                "count": int(cell["count"]),
                                "fraction": float(cell["fraction"]),
                                "distance_2d": d2d,
                                "center": [float(center[0]), float(center[1])],
                                "is_selected": False,
                            }
                        )
                if has_voronoi:
                    vl = analyzer.layer(s_space, s_layer)
                    Q = np.asarray(
                        load_activation(cfg, s_space, s_layer, mmap_mode="r")[idx],
                        dtype=np.float32,
                    )[None, :]
                    res = vl.analyze(Q, k=k_req)[0]
                    sel["cluster_id"] = int(res["coarse"]["cluster_id"])
                    sel["cell_fraction"] = float(res["coarse"]["cell_fraction"])
                    sel["distance"] = float(res["coarse"]["distance"])
                    sel["p_cell"] = float(res["coarse"]["p_cell"])
                    sel["covered_coarse"] = bool(res["coarse"]["covered_coarse"])
                    sel["radius_ratio"] = res["coarse"].get("radius_ratio")
                    sel["exact"] = res["exact"]
                    for nb in neighbors:
                        nb["is_selected"] = nb["cluster_id"] == sel["cluster_id"]
                else:
                    if centers.size:
                        nearest = int(
                            np.argmin(
                                np.square(centers - sel_xy[None, :]).sum(axis=1)
                            )
                        )
                        sel["cluster_id"] = int(cells[nearest]["cluster_id"])
                        sel["cell_fraction"] = float(cells[nearest]["fraction"])
                        sel["distance"] = float(
                            np.hypot(
                                sel_xy[0] - centers[nearest, 0],
                                sel_xy[1] - centers[nearest, 1],
                            )
                        )
                        for nb in neighbors:
                            nb["is_selected"] = nb["cluster_id"] == sel["cluster_id"]
                    else:
                        sel["cluster_id"] = -1
                        sel["cell_fraction"] = 0.0
                        sel["distance"] = None
                neighbors.sort(
                    key=lambda nb: (
                        0 if nb["is_selected"] else 1,
                        nb["distance_2d"],
                    )
                )
                sel["neighbors"] = neighbors[:8]
                selected = sel
                if selected_global is None:
                    selected_global = {
                        "idx": idx,
                        "token_id": tok_id,
                        "token": sel["token"],
                        "split": sel["split"],
                    }

            out_specs.append(
                {
                    "space": s_space,
                    "layer": s_layer,
                    "label": label,
                    "dim": dim,
                    "n_train": int(len(train_idx)),
                    "n_val": int(len(val_idx)),
                    "has_voronoi": bool(has_voronoi),
                    "pca_explained": pca_explained,
                    "k": int(k_req) if has_voronoi else None,
                    "background": (
                        {
                            "x": xy[sample_split == 1, 0].astype(float).tolist(),
                            "y": xy[sample_split == 1, 1].astype(float).tolist(),
                            "split": [1] * int(np.count_nonzero(sample_split == 1)),
                        }
                        if np.any(sample_split == 1)
                        else {"x": [], "y": [], "split": []}
                    ),
                    "points": points,
                    "cells": cells,
                    "selected": selected,
                }
            )

        return {
            "space": space or "all",
            "sample": int(sample),
            "k": int(k_req),
            "token": selected_global,
            "specs": out_specs,
            "n_specs": len(out_specs),
            "source": src["name"],
            "source_meta": jsonable(src["meta"]),
            "voronoi_source": voro_src["name"] if voro_src is not None else None,
            "readiness": self.readiness(),
            "config": jsonable(cfg.to_dict()),
        }

    def raw_points(
        self,
        space: str,
        layer: int,
        dim_x: int = 0,
        dim_y: int = 1,
        sample: int = 5000,
    ) -> Dict[str, Any]:
        src = self._active_source()
        if src is None:
            raise RuntimeError(self.readiness()["actionable"])
        cfg = src["config"]
        run_dir = src["run_dir"]
        self._active_spec(src, space, layer)
        X = load_activation(cfg, space, layer, mmap_mode="r")
        d = int(X.shape[1])
        dim_x = max(0, min(d - 1, int(dim_x)))
        dim_y = max(0, min(d - 1, int(dim_y)))
        tokens = np.load(Path(run_dir) / "tokens.npy", mmap_mode="r")
        metrics = load_metrics(cfg, space, layer)
        stats = load_stats(cfg, space, layer)
        train_idx, val_idx = split_indices(src["token_data"], cfg.activations.exclude_special)
        rng = np.random.default_rng(cfg.activations.seed + 31337)

        bg_train_n = min(len(train_idx), max(1000, sample // 2))
        bg_val_n = min(len(val_idx), max(500, sample // 4))
        bg_train = rng.choice(train_idx, size=bg_train_n, replace=False) if bg_train_n < len(train_idx) else train_idx
        bg_val = rng.choice(val_idx, size=bg_val_n, replace=False) if bg_val_n < len(val_idx) else val_idx
        bg_idx = np.concatenate([bg_train, bg_val]) if bg_val.size else bg_train
        bg_split = np.concatenate([np.zeros(len(bg_train), dtype=np.int8), np.ones(len(bg_val), dtype=np.int8)]) if bg_val.size else np.zeros(len(bg_train), dtype=np.int8)
        bg = np.asarray(X[bg_idx], dtype=np.float32)[:, [dim_x, dim_y]]

        metric_points: List[Dict[str, Any]] = []
        if metrics:
            train_m_idx = metrics.get("train_idx", np.zeros(0, dtype=np.int64))
            val_m_idx = metrics.get("val_idx", np.zeros(0, dtype=np.int64))
            train_m_score = metrics.get("train_score", np.zeros(0, dtype=np.float32))
            val_m_score = metrics.get("val_score", np.zeros(0, dtype=np.float32))
            pairs = []
            for i, idx in enumerate(train_m_idx):
                pairs.append((int(idx), 0, float(train_m_score[i]), i))
            for i, idx in enumerate(val_m_idx):
                pairs.append((int(idx), 1, float(val_m_score[i]), len(train_m_idx) + i))
            if len(pairs) > sample:
                chosen = rng.choice(len(pairs), size=sample, replace=False)
                pairs = [pairs[int(i)] for i in chosen]
            idx_arr = np.asarray([p[0] for p in pairs], dtype=np.int64)
            vals = np.asarray(X[idx_arr], dtype=np.float32)[:, [dim_x, dim_y]]
            token_arr = np.asarray(tokens[idx_arr])
            for j, (idx, tag, score, row) in enumerate(pairs):
                item = {
                    "idx": int(idx),
                    "split": int(tag),
                    "x": float(vals[j, 0]),
                    "y": float(vals[j, 1]),
                    "token_id": int(token_arr[j]),
                    "token": decode_token(self.tokenizer, int(token_arr[j])),
                    "score": score,
                }
                metric_points.append(item)

        all_xy = np.concatenate([bg, np.asarray([[p["x"], p["y"]] for p in metric_points], dtype=np.float32)], axis=0) if metric_points else bg
        bounds = {
            "x": [float(np.nanmin(all_xy[:, 0])), float(np.nanmax(all_xy[:, 0]))],
            "y": [float(np.nanmin(all_xy[:, 1])), float(np.nanmax(all_xy[:, 1]))],
        } if all_xy.size else {"x": [-1, 1], "y": [-1, 1]}
        return {
            "space": space,
            "layer": int(layer),
            "dim_x": dim_x,
            "dim_y": dim_y,
            "dim": d,
            "background": {
                "x": bg[:, 0].astype(float).tolist(),
                "y": bg[:, 1].astype(float).tolist(),
                "split": bg_split.astype(int).tolist(),
                "n": int(len(bg_idx)),
            },
            "points": metric_points,
            "bounds": bounds,
            "dim_stats": {
                "mean": [float(stats["mean"][dim_x]), float(stats["mean"][dim_y])],
                "std": [float(stats["std"][dim_x]), float(stats["std"][dim_y])],
                "q_low": [float(stats["q_low"][dim_x]), float(stats["q_low"][dim_y])],
                "q_high": [float(stats["q_high"][dim_x]), float(stats["q_high"][dim_y])],
                "min": [float(stats["min"][dim_x]), float(stats["min"][dim_y])],
                "max": [float(stats["max"][dim_x]), float(stats["max"][dim_y])],
            },
            "source": src["name"],
            "source_meta": jsonable(src["meta"]),
            "readiness": self.readiness(),
            "config": jsonable(cfg.to_dict()),
        }

    def token_detail(
        self,
        space: str,
        layer: int,
        index: int,
        mode: Optional[str] = None,
        n_bins: Optional[int] = None,
    ) -> Dict[str, Any]:
        src = self._active_source()
        if src is None:
            raise RuntimeError(self.readiness()["actionable"])
        cfg = src["config"]
        scorer = src["scorer"]
        run_dir = src["run_dir"]
        self._active_spec(src, space, layer)
        mode = mode or cfg.clustering.grid_mode
        n_bins = int(n_bins if n_bins is not None else cfg.clustering.n_bins)
        X = load_activation(cfg, space, layer, mmap_mode="r")
        coords = load_pca_coords(cfg, space, layer, mmap_mode="r")
        stats = load_stats(cfg, space, layer)
        x = np.asarray(X[int(index)], dtype=np.float32)
        x_pca = np.asarray(coords[int(index)], dtype=np.float32)
        cm = scorer.cluster_model(space, layer, mode=mode, n_bins=n_bins)
        score = scorer.score_one(space, layer, x, x_pca=x_pca, cluster_model=cm)
        token_id = int(np.load(Path(run_dir) / "tokens.npy", mmap_mode="r")[int(index)])
        split = int(np.load(Path(run_dir) / "split.npy", mmap_mode="r")[int(index)])
        try:
            paragraph_id = int(np.load(Path(run_dir) / "paragraph_ids.npy", mmap_mode="r")[int(index)])
        except Exception:
            paragraph_id = -1
        n_show = min(32, int(x.size))
        all_specs: Dict[str, Any] = {}
        for spec in src["activation_index"].get("specs", []):
            s_space = str(spec["space"])
            s_layer = int(spec["layer"])
            try:
                sx = np.asarray(load_activation(cfg, s_space, s_layer, mmap_mode="r")[int(index)], dtype=np.float32)
                s_coords = load_pca_coords(cfg, s_space, s_layer, mmap_mode="r")
                sx_pca = np.asarray(s_coords[int(index)], dtype=np.float32)
                s_cm = scorer.cluster_model(s_space, s_layer, mode=mode, n_bins=n_bins)
                all_specs[f"{s_space}:L{s_layer}"] = jsonable(
                    scorer.score_one(s_space, s_layer, sx, x_pca=sx_pca, cluster_model=s_cm)
                )
            except Exception as exc:  # noqa: BLE001
                all_specs[f"{s_space}:L{s_layer}"] = {"error": str(exc)}
        return {
            "space": space,
            "layer": int(layer),
            "index": int(index),
            "token_id": token_id,
            "token": decode_token(self.tokenizer, token_id),
            "split": split,
            "paragraph_id": paragraph_id,
            "score": jsonable(score),
            "all_specs": all_specs,
            "pca": [float(v) for v in x_pca[:3]],
            "values": [float(v) for v in x[:n_show]],
            "dim_stats": {
                name: [float(v) for v in stats[name][:n_show]]
                for name in ["mean", "std", "q_low", "q_high", "min", "max"]
                if name in stats
            },
            "mode": mode,
            "n_bins": n_bins,
            "source": src["name"],
            "source_meta": jsonable(src["meta"]),
            "readiness": self.readiness(),
            "config": jsonable(cfg.to_dict()),
        }

    # ------------------------------------------------------------ generation
    def _extract_vectors(
        self,
        acts: Dict[str, Any],
        logits: torch.Tensor,
        pos: int,
        specs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[Tuple[str, int], np.ndarray]:
        out: Dict[Tuple[str, int], np.ndarray] = {}
        for spec in (specs if specs is not None else self.specs()):
            space, layer = str(spec["space"]), int(spec["layer"])
            if space == "residual":
                arr = acts["residual"][layer]
            elif space == "attention":
                arr = acts["attention"][layer - 1]
            elif space == "mlp":
                arr = acts["mlp"][layer - 1]
            elif space == "logits":
                arr = logits
            else:
                continue
            out[(space, layer)] = arr[0, pos, :].detach().float().cpu().numpy().astype(np.float32)
        return out

    def _logits_meta(self, logits: np.ndarray, temperature: float, top_k: int) -> Dict[str, Any]:
        logits = np.asarray(logits, dtype=np.float64)
        if temperature > 0:
            scaled = logits / temperature
        else:
            scaled = logits
        mx = float(np.max(scaled))
        exp = np.exp(scaled - mx)
        probs = exp / exp.sum()
        order = np.argsort(probs)[::-1][: max(1, min(top_k, 12))]
        entropy = float(-(probs * np.log(np.clip(probs, 1e-12, None))).sum())
        return {
            "entropy": entropy,
            "top1_prob": float(probs[order[0]]) if order.size else 0.0,
            "topk": [
                {"token_id": int(i), "prob": float(probs[i]), "token": decode_token(self.tokenizer, int(i))}
                for i in order
            ],
        }

    @staticmethod
    def _valid_utf8(candidate: bytes, final: bool) -> bool:
        try:
            codecs.getincrementaldecoder("utf-8")().decode(candidate, final=final)
            return True
        except UnicodeDecodeError:
            return False

    def _get_training_text_norm(self) -> str:
        if self._training_text_norm is not None:
            return self._training_text_norm
        path = Path(self.config.data.text_path)
        if path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            paragraphs = read_json(self.run_dir / "paragraphs.json", default=[])
            text = "\n\n".join(paragraphs)
        self._training_text_norm = re.sub(r"\s+", " ", text).strip()
        return self._training_text_norm

    def _get_paragraphs(self) -> List[str]:
        if self._paragraphs is not None:
            return self._paragraphs
        paragraphs = read_json(self.run_dir / "paragraphs.json", default=[])
        if not paragraphs:
            path = Path(self.config.data.text_path)
            if path.exists():
                raw = path.read_text(encoding="utf-8")
            else:
                raw = "\n\n".join(paragraphs)
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        self._paragraphs = [str(p) for p in paragraphs]
        return self._paragraphs

    def _get_full_text(self) -> str:
        if self._full_text is not None:
            return self._full_text
        path = Path(self.config.data.text_path)
        if path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            text = "\n\n".join(self._get_paragraphs())
        self._full_text = text
        return text

    def _get_full_encoding(self):
        if self._full_encoding is None:
            self._full_encoding = self.tokenizer.encode(
                self._get_full_text(), add_special_tokens=False
            )
        return self._full_encoding

    def _paragraph_for_char(self, idx: int) -> int:
        pos = 0
        for pi, paragraph in enumerate(self._get_paragraphs()):
            nxt = pos + len(paragraph)
            if pos <= idx <= nxt:
                return pi
            pos = nxt + 2
        return -1

    def _split_for_paragraph(self, paragraph_index: int) -> str:
        if paragraph_index < 0:
            return "unknown"
        if paragraph_index in self._paragraph_split_cache:
            return self._paragraph_split_cache[paragraph_index]
        token_data = self.token_data or load_token_data(self.config)
        pids = np.asarray(token_data.get("paragraph_ids", []))
        split = np.asarray(token_data.get("split", []))
        result = "unknown"
        if len(pids) == len(split):
            values = split[pids == int(paragraph_index)]
            if values.size:
                result = "train" if np.any(values == 0) else "val"
        self._paragraph_split_cache[paragraph_index] = result
        return result

    def _text_training_context(
        self, prompt: str, min_chars: int, min_tokens: int
    ) -> Dict[str, Any]:
        """Fallback: locate the sentence in the book text and use its text context."""
        variants: List[str] = []
        for cand in [
            prompt,
            " " + prompt,
            re.sub(r"\s+", " ", prompt).strip(),
            " " + re.sub(r"\s+", " ", prompt).strip(),
        ]:
            if cand and cand not in variants:
                variants.append(cand)
        for normalized in (False, True):
            hay = (
                re.sub(r"\s+", " ", self._get_full_text())
                if normalized
                else self._get_full_text()
            )
            for needle in variants:
                needle = re.sub(r"\s+", " ", needle).strip() if normalized else needle
                if len(needle) < min_chars:
                    continue
                idx = hay.find(needle)
                if idx < 0:
                    continue
                if normalized:
                    if self._full_norm_encoding is None:
                        self._full_norm_encoding = self.tokenizer.encode(
                            hay, add_special_tokens=False
                        )
                    encoding = self._full_norm_encoding
                else:
                    encoding = self._get_full_encoding()
                offsets = list(encoding.offsets)
                end_char = idx + len(needle)
                token_idxs = [
                    i
                    for i, (start, stop) in enumerate(offsets)
                    if stop > idx and start < end_char
                ]
                if not token_idxs:
                    continue
                start_tok = min(token_idxs)
                end_tok = max(token_idxs) + 1
                ids = [int(i) for i in encoding.ids]
                prompt_ids = ids[start_tok:end_tok]
                if len(prompt_ids) < min_tokens:
                    continue
                paragraph_index = -1
                for pi, paragraph in enumerate(self._get_paragraphs()):
                    hay_p = re.sub(r"\s+", " ", paragraph) if normalized else paragraph
                    if hay_p.find(needle) >= 0:
                        paragraph_index = pi
                        break
                split = self._split_for_paragraph(paragraph_index)
                return {
                    "found": True,
                    "paragraph_index": int(paragraph_index),
                    "normalized": bool(normalized),
                    "text_context": True,
                    "prompt_tokens": len(prompt_ids),
                    "prefix_tokens": int(start_tok),
                    "prompt_ids": prompt_ids,
                    "start_tok": int(start_tok),
                    "end_tok": int(end_tok),
                    "split": split,
                    "excerpt": hay[max(0, idx - 80) : min(len(hay), end_char + 160)],
                }
        return {"found": False, "reason": "nicht im Trainingstext gefunden"}

    def _training_context(self, prompt: str) -> Dict[str, Any]:
        """Find the prompt in the exact training token sequence."""
        prompt = prompt or ""
        min_chars = int(self.config.data.min_context_chars)
        min_tokens = int(self.config.data.min_context_tokens)
        if len(prompt.strip()) < min_chars:
            return {"found": False, "reason": "prompt zu kurz"}
        token_data = self.token_data or load_token_data(self.config)
        tokens = np.asarray(token_data["tokens"], dtype=np.int64)
        variants: List[List[int]] = []
        for cand in [
            prompt,
            " " + prompt,
            re.sub(r"\s+", " ", prompt).strip(),
            " " + re.sub(r"\s+", " ", prompt).strip(),
        ]:
            ids = [int(i) for i in self.tokenizer.encode(cand, add_special_tokens=False).ids]
            if len(ids) >= min_tokens and ids not in variants:
                variants.append(ids)
        found_start = -1
        found_ids: List[int] = []
        for prompt_ids in variants:
            needle = np.asarray(prompt_ids, dtype=np.int64)
            for pos in np.flatnonzero(tokens == needle[0]):
                pos = int(pos)
                if pos + len(needle) <= len(tokens) and np.array_equal(
                    tokens[pos : pos + len(needle)], needle
                ):
                    found_start = pos
                    found_ids = prompt_ids
                    break
            if found_start >= 0:
                break
        if found_start < 0:
            return self._text_training_context(prompt, min_chars, min_tokens)
        found_end = found_start + len(found_ids)
        split = token_data.get("split")
        split_value = int(split[found_start]) if split is not None else -1
        paragraph_ids = token_data.get("paragraph_ids")
        paragraph_index = -1
        if paragraph_ids is not None:
            for i in range(found_start, found_end):
                pid = int(paragraph_ids[i])
                if pid >= 0:
                    paragraph_index = pid
                    break
        paragraphs = self._get_paragraphs()
        if 0 <= paragraph_index < len(paragraphs):
            excerpt = paragraphs[paragraph_index][:400]
        else:
            excerpt = " ".join(
                decode_token(self.tokenizer, int(t))
                for t in tokens[max(0, found_start - 12) : min(len(tokens), found_end + 24)]
            )
        return {
            "found": True,
            "paragraph_index": int(paragraph_index),
            "normalized": False,
            "prompt_tokens": len(found_ids),
            "prefix_tokens": int(found_start),
            "prompt_ids": found_ids,
            "start_tok": int(found_start),
            "end_tok": int(found_end),
            "split": "train" if split_value == 0 else "val" if split_value == 1 else "unknown",
            "excerpt": excerpt,
        }

    def _stored_prompt_records(
        self,
        context_info: Dict[str, Any],
        all_ids: List[int],
        ctx: int,
        model,
        specs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        token_data = self.token_data or load_token_data(self.config)
        tokens = np.asarray(token_data["tokens"], dtype=np.int64)
        start = int(context_info["start_tok"])
        end = int(context_info["end_tok"])
        logits_spec = None
        for spec in specs:
            if str(spec.get("space")) == "logits":
                if logits_spec is None or int(spec["layer"]) > int(logits_spec["layer"]):
                    logits_spec = spec
        logits_X = None
        if logits_spec is not None:
            key = (str(logits_spec["space"]), int(logits_spec["layer"]))
            if key not in self._activation_arrays:
                self._activation_arrays[key] = load_activation(
                    self.config, key[0], key[1], mmap_mode="r"
                )
            logits_X = self._activation_arrays[key]
        fallback_logits = None
        if logits_X is None:
            window = all_ids[-ctx:]
            x = torch.as_tensor(window, dtype=torch.long, device=self.device).unsqueeze(0)
            with torch.inference_mode():
                fallback_logits = model(x)[0].detach().float().cpu().numpy()
        records: List[Dict[str, Any]] = []
        for offset, global_pos in enumerate(range(start, end)):
            vectors: Dict[Tuple[str, int], np.ndarray] = {}
            for spec in specs:
                key = (str(spec["space"]), int(spec["layer"]))
                if key not in self._activation_arrays:
                    self._activation_arrays[key] = load_activation(
                        self.config, key[0], key[1], mmap_mode="r"
                    )
                vectors[key] = np.asarray(
                    self._activation_arrays[key][global_pos], dtype=np.float32
                )
            token_id = int(tokens[global_pos])
            token_prob = None
            token_logprob = None
            meta: Dict[str, Any] = {}
            row = None
            if logits_X is not None and global_pos > 0:
                row = np.asarray(logits_X[global_pos - 1], dtype=np.float32)
            elif fallback_logits is not None:
                local = global_pos - (len(all_ids) - len(all_ids[-ctx:]))
                if local > 0:
                    row = fallback_logits[0, local - 1]
            if row is not None:
                shifted = row.astype(np.float64)
                shifted -= np.max(shifted)
                probs = np.exp(shifted)
                probs /= probs.sum()
                token_prob = float(probs[token_id])
                token_logprob = float(np.log(max(token_prob, 1e-12)))
                meta = self._logits_meta(row, 1.0, 5)
                next_id = int(tokens[global_pos + 1]) if global_pos + 1 < len(tokens) else None
                if next_id is not None:
                    meta["actual_next_prob"] = float(probs[next_id])
                    meta["actual_next_token_id"] = next_id
                    meta["actual_next_token"] = decode_token(self.tokenizer, next_id)
            records.append(
                {
                    "position": offset + 1,
                    "token_id": token_id,
                    "vectors": vectors,
                    "sampling": meta,
                    "token_prob": token_prob,
                    "token_logprob": token_logprob,
                    "kind": "prompt",
                }
            )
        return records

    def _window_prompt_records(
        self,
        all_ids: List[int],
        start: int,
        end: int,
        ctx: int,
        model,
        specs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Score prompt tokens in a natural context window ending at the prompt."""
        prompt_len = max(0, int(end) - int(start))
        if prompt_len <= 0:
            return []
        window = all_ids[max(0, int(end) - ctx) : int(end)]
        if not window:
            return []
        x = torch.as_tensor(window, dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            logits, acts, _ = model(x, return_activations=True)
        prompt_len = min(prompt_len, len(window))
        offset = len(window) - prompt_len
        records: List[Dict[str, Any]] = []
        for local_pos in range(offset, len(window)):
            global_pos = int(end) - (len(window) - local_pos)
            token_id = int(all_ids[global_pos])
            vectors = self._extract_vectors(acts, logits, local_pos, specs=specs)
            token_prob = None
            token_logprob = None
            meta: Dict[str, Any] = {}
            if local_pos > 0:
                prev = logits[0, local_pos - 1].detach().float().cpu().numpy().astype(np.float64)
                prev -= np.max(prev)
                probs = np.exp(prev)
                probs /= probs.sum()
                token_prob = float(probs[token_id])
                token_logprob = float(np.log(max(token_prob, 1e-12)))
            row = logits[0, local_pos].detach().float().cpu().numpy()
            meta = self._logits_meta(row, 1.0, 5)
            next_id = int(all_ids[global_pos + 1]) if global_pos + 1 < len(all_ids) else None
            if next_id is not None:
                shifted = row.astype(np.float64)
                shifted -= np.max(shifted)
                probs = np.exp(shifted)
                probs /= probs.sum()
                meta["actual_next_prob"] = float(probs[next_id])
                meta["actual_next_token_id"] = next_id
                meta["actual_next_token"] = decode_token(self.tokenizer, next_id)
            records.append(
                {
                    "position": len(records) + 1,
                    "token_id": token_id,
                    "vectors": vectors,
                    "sampling": meta,
                    "token_prob": token_prob,
                    "token_logprob": token_logprob,
                    "kind": "prompt",
                }
            )
        return records

    def _exact_training_match(self, prompt: str) -> Dict[str, Any]:
        needle = re.sub(r"\s+", " ", prompt or "").strip()
        if len(needle) < 4:
            return {"in_training_text": False, "needle": needle}
        text = self._get_training_text_norm()
        idx = text.casefold().find(needle.casefold())
        if idx < 0:
            return {"in_training_text": False, "needle": needle}
        excerpt = text[max(0, idx - 120) : idx + len(needle) + 180]
        return {
            "in_training_text": True,
            "needle": needle,
            "start": int(idx),
            "excerpt": excerpt,
        }

    def _likelihood_calibration(self, model) -> Optional[Dict[str, Any]]:
        vocab = int(self.tokenizer.get_vocab_size()) if self.tokenizer is not None else 0
        ctx = int(self.config.model.context_length)
        key = f"{id(model)}|{self.model_step}|{ctx}|{vocab}"
        if key in self._likelihood_cache:
            return self._likelihood_cache[key]
        token_data = self.token_data or load_token_data(self.config)
        train_ids = np.asarray(token_data.get("train_ids", token_data["tokens"]))
        if len(train_ids) < ctx + 2:
            return None
        n_windows = min(64, max(4, len(train_ids) // max(1, ctx * 2)))
        rng = np.random.default_rng(12345)
        values: List[float] = []
        model.eval()
        with torch.inference_mode():
            for _ in range(n_windows):
                start = int(rng.integers(0, len(train_ids) - ctx - 1))
                x = torch.as_tensor(
                    train_ids[start : start + ctx], dtype=torch.long, device=self.device
                ).unsqueeze(0)
                y = torch.as_tensor(
                    train_ids[start + 1 : start + ctx + 1],
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0)
                logits, _ = model(x)
                log_probs = torch.log_softmax(logits[0], dim=-1)
                lp = log_probs[torch.arange(ctx, device=self.device), y[0]]
                values.append(float(lp.mean().detach().cpu()))
        arr = np.sort(np.asarray(values, dtype=np.float64))
        calib = {
            "key": key,
            "sorted": arr,
            "n_windows": int(arr.size),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
        }
        self._likelihood_cache[key] = calib
        if len(self._likelihood_cache) > 8:
            self._likelihood_cache.pop(next(iter(self._likelihood_cache)))
        self.state.log(f"Likelihood-Kalibrierung: {arr.size} Trainingsfenster.")
        return calib

    def _sentence_segment(
        self, tokens: List[Dict[str, Any]], calibration: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not tokens:
            return {
                "n_tokens": 0,
                "n_scored": 0,
                "n_feature_observations": 0,
                "mean_logprob": None,
                "geo_mean_prob": None,
                "perplexity": None,
                "mean_token_prob": None,
                "min_token_prob": None,
                "novelty_mean": None,
                "novelty_max": None,
                "coverage_fraction": None,
                "p_cell_mean": None,
                "p_global_mean": None,
                "p_knn_mean": None,
                "range_fraction_mean": None,
                "cell_fraction_mean": None,
                "feature_likeness": None,
                "model_likelihood_percentile": None,
            }
        logprobs = [
            float(t["token_logprob"])
            for t in tokens
            if t.get("token_logprob") is not None
        ]
        token_probs = [
            float(t["token_prob"]) for t in tokens if t.get("token_prob") is not None
        ]
        scores: List[float] = []
        cover: List[float] = []
        p_cell: List[float] = []
        p_global: List[float] = []
        p_knn: List[float] = []
        ranges: List[float] = []
        cell_fracs: List[float] = []
        for token in tokens:
            specs = token.get("specs") or {}
            for spec in specs.values():
                score = spec.get("score")
                if score is not None:
                    scores.append(float(score))
                cover.append(1.0 if spec.get("coverage") else 0.0)
                for key, arr in [
                    ("p_cell", p_cell),
                    ("p_global", p_global),
                    ("p_knn", p_knn),
                    ("range_fraction", ranges),
                    ("cell_fraction", cell_fracs),
                ]:
                    value = spec.get(key)
                    if value is not None:
                        arr.append(float(value))
        mean_logprob = float(np.mean(logprobs)) if logprobs else None
        novelty_mean = float(np.mean(scores)) if scores else None
        novelty_max = float(np.max(scores)) if scores else None
        coverage_fraction = float(np.mean(cover)) if cover else None
        feature_likeness = (
            0.5 * (1.0 - novelty_mean) + 0.5 * coverage_fraction
            if novelty_mean is not None and coverage_fraction is not None
            else None
        )
        model_p = None
        if calibration is not None and mean_logprob is not None:
            model_p = float(
                np.searchsorted(calibration["sorted"], mean_logprob, side="right")
                / max(1, calibration["sorted"].size)
            )
        return {
            "n_tokens": len(tokens),
            "n_scored": len(logprobs),
            "n_feature_observations": len(scores),
            "mean_logprob": mean_logprob,
            "geo_mean_prob": float(np.exp(mean_logprob)) if mean_logprob is not None else None,
            "perplexity": float(np.exp(-mean_logprob)) if mean_logprob is not None else None,
            "mean_token_prob": float(np.mean(token_probs)) if token_probs else None,
            "min_token_prob": float(np.min(token_probs)) if token_probs else None,
            "novelty_mean": novelty_mean,
            "novelty_max": novelty_max,
            "coverage_fraction": coverage_fraction,
            "p_cell_mean": float(np.mean(p_cell)) if p_cell else None,
            "p_global_mean": float(np.mean(p_global)) if p_global else None,
            "p_knn_mean": float(np.mean(p_knn)) if p_knn else None,
            "range_fraction_mean": float(np.mean(ranges)) if ranges else None,
            "cell_fraction_mean": float(np.mean(cell_fracs)) if cell_fracs else None,
            "feature_likeness": feature_likeness,
            "model_likelihood_percentile": model_p,
        }

    def _voronoi_sentence_summary(
        self, out_tokens: List[Dict[str, Any]], layers: Dict[str, Any]
    ) -> Dict[str, Any]:
        def segment(tokens: List[Dict[str, Any]]) -> Dict[str, Any]:
            p_nn: List[float] = []
            p_cell: List[float] = []
            d_nn: List[float] = []
            cell_frac: List[float] = []
            n_within: List[float] = []
            seed_knn: List[float] = []
            cov_exact: List[float] = []
            cov_coarse: List[float] = []
            gaps: List[float] = []
            gap_max = 0.0
            per_layer: Dict[str, Any] = {}
            per_space: Dict[str, Dict[str, List[float]]] = {}
            for token in tokens:
                for key, item in (token.get("voronoi") or {}).items():
                    exact = item.get("exact") or {}
                    coarse = item.get("coarse") or {}
                    space = str(item.get("space") or key.split(":")[0])
                    layer = int(item.get("layer") or 0)
                    if exact.get("nn_percentile") is not None:
                        p_nn.append(float(exact["nn_percentile"]))
                    if coarse.get("p_cell") is not None:
                        p_cell.append(float(coarse["p_cell"]))
                    if exact.get("d_nn") is not None:
                        d_nn.append(float(exact["d_nn"]))
                    if coarse.get("cell_fraction") is not None:
                        cell_frac.append(float(coarse["cell_fraction"]))
                    if exact.get("n_within_2d") is not None:
                        n_within.append(float(exact["n_within_2d"]))
                    if exact.get("seed_knn_distance") is not None:
                        seed_knn.append(float(exact["seed_knn_distance"]))
                    if exact.get("covered_exact") is not None:
                        cov_exact.append(1.0 if exact["covered_exact"] else 0.0)
                    if coarse.get("covered_coarse") is not None:
                        cov_coarse.append(1.0 if coarse["covered_coarse"] else 0.0)
                    if exact.get("coverage_ratio") is not None:
                        gap = max(0.0, float(exact["coverage_ratio"]) - 1.0)
                        gaps.append(gap)
                        gap_max = max(gap_max, gap)
                    slot = per_space.setdefault(
                        space,
                        {
                            "coverage_exact": [],
                            "coverage_coarse": [],
                            "gap_ratio": [],
                            "p_nn": [],
                            "p_cell": [],
                        },
                    )
                    if exact.get("covered_exact") is not None:
                        slot["coverage_exact"].append(1.0 if exact["covered_exact"] else 0.0)
                    if coarse.get("covered_coarse") is not None:
                        slot["coverage_coarse"].append(1.0 if coarse["covered_coarse"] else 0.0)
                    if exact.get("coverage_ratio") is not None:
                        slot["gap_ratio"].append(max(0.0, float(exact["coverage_ratio"]) - 1.0))
                    if exact.get("nn_percentile") is not None:
                        slot["p_nn"].append(float(exact["nn_percentile"]))
                    if coarse.get("p_cell") is not None:
                        slot["p_cell"].append(float(coarse["p_cell"]))
                    lkey = f"{space}:L{layer}"
                    lslot = per_layer.setdefault(
                        lkey,
                        {
                            "space": space,
                            "layer": layer,
                            "k": int((layers.get(lkey) or {}).get("k", 0)),
                            "coverage_exact": [],
                            "coverage_coarse": [],
                            "gap_ratio": [],
                            "p_nn": [],
                            "p_cell": [],
                            "hit": set(),
                            "hit_counts": {},
                        },
                    )
                    if exact.get("covered_exact") is not None:
                        lslot["coverage_exact"].append(1.0 if exact["covered_exact"] else 0.0)
                    if coarse.get("covered_coarse") is not None:
                        lslot["coverage_coarse"].append(1.0 if coarse["covered_coarse"] else 0.0)
                    if exact.get("coverage_ratio") is not None:
                        lslot["gap_ratio"].append(max(0.0, float(exact["coverage_ratio"]) - 1.0))
                    if exact.get("nn_percentile") is not None:
                        lslot["p_nn"].append(float(exact["nn_percentile"]))
                    if coarse.get("p_cell") is not None:
                        lslot["p_cell"].append(float(coarse["p_cell"]))
                    cid = int(coarse["cluster_id"])
                    lslot["hit"].add(cid)
                    lslot["hit_counts"][cid] = lslot["hit_counts"].get(cid, 0) + 1
            if not tokens:
                return {"n_tokens": 0, "layers": {}, "train_likeness": None}
            nn_likeness = 1.0 - float(np.mean(p_nn)) if p_nn else None
            coarse_likeness = 1.0 - float(np.mean(p_cell)) if p_cell else None
            if nn_likeness is not None and coarse_likeness is not None:
                train_likeness = 0.6 * nn_likeness + 0.4 * coarse_likeness
            elif nn_likeness is not None:
                train_likeness = nn_likeness
            elif coarse_likeness is not None:
                train_likeness = coarse_likeness
            else:
                train_likeness = None
            for key, layer_info in layers.items():
                k = int(layer_info.get("k", 0))
                lslot = per_layer.get(key) or {
                    "space": layer_info.get("space"),
                    "layer": layer_info.get("layer"),
                    "k": k,
                    "coverage_exact": [],
                    "coverage_coarse": [],
                    "gap_ratio": [],
                    "p_nn": [],
                    "p_cell": [],
                    "hit": set(),
                    "hit_counts": {},
                }
                hit = lslot.pop("hit")
                hit_counts = lslot.pop("hit_counts")
                layer_nn = lslot.get("p_nn") or []
                layer_pcell = lslot.get("p_cell") or []
                layer_cluster = None
                if layer_nn or layer_pcell:
                    layer_cluster = 1.0 - (
                        0.6 * float(np.mean(layer_nn))
                        + 0.4 * float(np.mean(layer_pcell))
                    ) if layer_nn and layer_pcell else (
                        1.0 - float(np.mean(layer_nn))
                        if layer_nn else 1.0 - float(np.mean(layer_pcell))
                    )
                per_layer[key] = {
                    "space": lslot.get("space", layer_info.get("space")),
                    "layer": lslot.get("layer", layer_info.get("layer")),
                    "k": k,
                    "n_hit": len(hit),
                    "n_unhit": max(0, k - len(hit)),
                    "hit_fraction": float(len(hit) / k) if k else 0.0,
                    "coverage_exact": float(np.mean(lslot["coverage_exact"])) if lslot["coverage_exact"] else None,
                    "coverage_coarse": float(np.mean(lslot["coverage_coarse"])) if lslot["coverage_coarse"] else None,
                    "gap_ratio_mean": float(np.mean(lslot["gap_ratio"])) if lslot["gap_ratio"] else None,
                    "nn_percentile_mean": float(np.mean(layer_nn)) if layer_nn else None,
                    "coarse_p_cell_mean": float(np.mean(layer_pcell)) if layer_pcell else None,
                    "cluster_likeness": layer_cluster,
                    "hit_counts": [
                        {"cluster_id": cid, "hit_count": hc}
                        for cid, hc in sorted(hit_counts.items(), key=lambda x: -x[1])
                    ],
                }
            coverage_exact = float(np.mean(cov_exact)) if cov_exact else None
            coverage_coarse = float(np.mean(cov_coarse)) if cov_coarse else None
            gap_ratio_mean = float(np.mean(gaps)) if gaps else None
            feature_risk = None
            if coverage_exact is not None:
                feature_risk = (
                    0.6 * (1.0 - coverage_exact)
                    + 0.4 * min(1.0, gap_ratio_mean or 0.0)
                )
            coverage_by_space = {
                space: {
                    "n": len(slot["coverage_exact"]),
                    "coverage_exact": (
                        float(np.mean(slot["coverage_exact"])) if slot["coverage_exact"] else None
                    ),
                    "coverage_coarse": (
                        float(np.mean(slot["coverage_coarse"])) if slot["coverage_coarse"] else None
                    ),
                    "gap_ratio_mean": (
                        float(np.mean(slot["gap_ratio"])) if slot["gap_ratio"] else None
                    ),
                    "nn_percentile_mean": (
                        float(np.mean(slot["p_nn"])) if slot.get("p_nn") else None
                    ),
                    "coarse_p_cell_mean": (
                        float(np.mean(slot["p_cell"])) if slot.get("p_cell") else None
                    ),
                    "cluster_likeness": (
                        1.0 - (
                            0.6 * float(np.mean(slot["p_nn"]))
                            + 0.4 * float(np.mean(slot["p_cell"]))
                        )
                        if slot.get("p_nn") and slot.get("p_cell")
                        else (
                            1.0 - float(np.mean(slot["p_nn"]))
                            if slot.get("p_nn")
                            else (
                                1.0 - float(np.mean(slot["p_cell"]))
                                if slot.get("p_cell")
                                else None
                            )
                        )
                    ),
                }
                for space, slot in per_space.items()
            }
            return {
                "n_tokens": len(tokens),
                "n_layer_tokens": len(cov_exact),
                "nn_percentile_mean": float(np.mean(p_nn)) if p_nn else None,
                "nn_percentile_max": float(np.max(p_nn)) if p_nn else None,
                "d_nn_mean": float(np.mean(d_nn)) if d_nn else None,
                "d_nn_max": float(np.max(d_nn)) if d_nn else None,
                "coarse_p_cell_mean": float(np.mean(p_cell)) if p_cell else None,
                "coarse_p_cell_max": float(np.max(p_cell)) if p_cell else None,
                "cell_fraction_mean": float(np.mean(cell_frac)) if cell_frac else None,
                "n_within_2d_mean": float(np.mean(n_within)) if n_within else None,
                "seed_knn_distance_mean": float(np.mean(seed_knn)) if seed_knn else None,
                "coverage_exact": coverage_exact,
                "coverage_coarse": coverage_coarse,
                "gap_ratio_mean": gap_ratio_mean,
                "gap_ratio_max": gap_max if gaps else None,
                "feature_risk": feature_risk,
                "coverage_by_space": coverage_by_space,
                "nn_likeness": nn_likeness,
                "coarse_likeness": coarse_likeness,
                "train_likeness": train_likeness,
                "cluster_likeness": train_likeness,
                "layers": per_layer,
            }

        prompt = [t for t in out_tokens if t.get("kind") == "prompt"]
        generated = [t for t in out_tokens if t.get("kind") == "generated"]
        segments = {
            "prompt": segment(prompt),
            "generated": segment(generated),
            "overall": segment(out_tokens),
        }
        selected = "prompt" if prompt else "overall"
        train_likeness = segments[selected].get("train_likeness")
        if train_likeness is None:
            label = "keine Voronoi-Daten"
        elif train_likeness >= 0.85:
            label = "sehr nah an den Trainingsdaten"
        elif train_likeness >= 0.65:
            label = "nah an den Trainingsdaten"
        elif train_likeness >= 0.4:
            label = "teilweise vertraut / unsicher"
        else:
            label = "weit weg von den Trainingsdaten"
        return {
            **segments,
            "train_likeness": train_likeness,
            "train_likeness_label": label,
            "train_likeness_scope": selected,
        }

    def _voronoi_analyze_tokens(
        self, records: List[Dict[str, Any]], out_tokens: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        src = self._active_voronoi()
        if src is None or not records or not out_tokens:
            return {"source": None, "layers": {}, "summary": {}}
        analyzer = src["analyzer"]
        order = {s: i for i, s in enumerate(self.config.voronoi.spaces)}
        specs = sorted(
            [
                s
                for s in analyzer.layers()
                if str(s.get("space")) in self.config.voronoi.spaces
            ],
            key=lambda s: (order.get(str(s.get("space")), 99), int(s.get("layer", 0))),
        )
        layers_out: Dict[str, Any] = {}
        for spec in specs:
            space = str(spec["space"])
            layer = int(spec["layer"])
            key = (space, layer)
            if any(key not in rec.get("vectors", {}) for rec in records):
                continue
            Q = np.stack([rec["vectors"][key] for rec in records], axis=0).astype(np.float32)
            stats = load_stats(analyzer.config, space, layer)
            comps = stats["pca_components"][:, :3]
            pca = ((Q - stats["pca_mean"][None, :]) @ comps).astype(np.float32)
            vl = analyzer.layer(space, layer)
            results = vl.analyze(Q)
            X_train = vl.X_train()
            seed_pca = (
                (X_train - stats["pca_mean"][None, :]) @ stats["pca_components"][:, :3]
            ).astype(np.float32)
            for i, res in enumerate(results):
                res["pca"] = [float(v) for v in pca[i][:3]]
                sp = int(res["exact"]["seed_train_pos"])
                res["exact"]["seed_pca"] = [float(v) for v in seed_pca[sp][:3]]
                out_tokens[i].setdefault("voronoi", {})[f"{space}:L{layer}"] = res
            hit = Counter(int(r["coarse"]["cluster_id"]) for r in results)
            k = int(results[0]["coarse"]["k"]) if results else 0
            coarse = vl.coarse(k)
            counts = coarse["cell_counts"]
            total = float(counts.sum()) if counts.size else 0.0
            hit_clusters = []
            for cid, hc in hit.most_common():
                rows = [r for r in results if int(r["coarse"]["cluster_id"]) == cid]
                p_nn_vals = [
                    float(r["exact"]["nn_percentile"])
                    for r in rows
                    if r["exact"].get("nn_percentile") is not None
                ]
                hit_clusters.append(
                    {
                        "cluster_id": int(cid),
                        "hit_count": int(hc),
                        "training_count": int(counts[cid]) if cid < len(counts) else 0,
                        "cell_fraction": float(counts[cid] / total) if total and cid < len(counts) else 0.0,
                        "mean_distance": float(np.mean([r["coarse"]["distance"] for r in rows])),
                        "mean_p_cell": float(np.mean([r["coarse"]["p_cell"] for r in rows])),
                        "mean_nn_percentile": float(np.mean(p_nn_vals)) if p_nn_vals else None,
                    }
                )
            seed_hits = Counter(int(r["exact"]["seed_token_index"]) for r in results)
            seed_rows = []
            for seed_idx, hc in seed_hits.most_common(20):
                rows = [r for r in results if int(r["exact"]["seed_token_index"]) == seed_idx]
                seed_rows.append(
                    {
                        "seed_token_index": int(seed_idx),
                        "seed_token": rows[0]["exact"].get("seed_token"),
                        "hit_count": int(hc),
                        "seed_knn_distance": rows[0]["exact"].get("seed_knn_distance"),
                        "mean_d_nn": float(np.mean([r["exact"]["d_nn"] for r in rows])),
                    }
                )
            p_nn_vals = [
                float(r["exact"]["nn_percentile"])
                for r in results
                if r["exact"].get("nn_percentile") is not None
            ]
            p_cell_vals = [float(r["coarse"]["p_cell"]) for r in results]
            d_nn_vals = [float(r["exact"]["d_nn"]) for r in results]
            cell_frac_vals = [float(r["coarse"]["cell_fraction"]) for r in results]
            n2_vals = [float(r["exact"]["n_within_2d"]) for r in results]
            seed_knn_vals = [
                float(r["exact"]["seed_knn_distance"])
                for r in results
                if r["exact"].get("seed_knn_distance") is not None
            ]
            cov_exact_vals = [
                1.0 if r["exact"].get("covered_exact") else 0.0 for r in results
            ]
            cov_coarse_vals = [
                1.0 if r["coarse"].get("covered_coarse") else 0.0 for r in results
            ]
            gap_vals = [
                max(0.0, float(r["exact"]["coverage_ratio"]) - 1.0)
                for r in results
                if r["exact"].get("coverage_ratio") is not None
            ]
            layers_out[f"{space}:L{layer}"] = {
                "space": space,
                "layer": layer,
                "k": k,
                "n_hit": len(hit),
                "n_unhit": max(0, k - len(hit)),
                "hit_fraction": float(len(hit) / k) if k else 0.0,
                "hit_clusters": hit_clusters,
                "seed_hits": seed_rows,
                "n_unique_seeds": len(seed_hits),
                "n_tokens": len(results),
                "d_nn_mean": float(np.mean(d_nn_vals)) if d_nn_vals else None,
                "d_nn_max": float(np.max(d_nn_vals)) if d_nn_vals else None,
                "nn_percentile_mean": float(np.mean(p_nn_vals)) if p_nn_vals else None,
                "nn_percentile_max": float(np.max(p_nn_vals)) if p_nn_vals else None,
                "coarse_p_cell_mean": float(np.mean(p_cell_vals)) if p_cell_vals else None,
                "coarse_p_cell_max": float(np.max(p_cell_vals)) if p_cell_vals else None,
                "cell_fraction_mean": float(np.mean(cell_frac_vals)) if cell_frac_vals else None,
                "n_within_2d_mean": float(np.mean(n2_vals)) if n2_vals else None,
                "seed_knn_distance_mean": float(np.mean(seed_knn_vals)) if seed_knn_vals else None,
                "coverage_exact": float(np.mean(cov_exact_vals)) if cov_exact_vals else None,
                "coverage_coarse": float(np.mean(cov_coarse_vals)) if cov_coarse_vals else None,
                "gap_ratio_mean": float(np.mean(gap_vals)) if gap_vals else None,
                "gap_ratio_max": float(np.max(gap_vals)) if gap_vals else None,
            }
        summary = self._voronoi_sentence_summary(out_tokens, layers_out)
        return {
            "source": src["name"],
            "meta": jsonable(src["meta"]),
            "layers": layers_out,
            "summary": summary,
        }

    def _sentence_summary(
        self,
        tokens: List[Dict[str, Any]],
        calibration: Optional[Dict[str, Any]],
        prompt: str,
    ) -> Dict[str, Any]:
        prompt_tokens = [t for t in tokens if t.get("kind") == "prompt"]
        generated_tokens = [t for t in tokens if t.get("kind") == "generated"]
        segments = {
            "prompt": self._sentence_segment(prompt_tokens, calibration),
            "generated": self._sentence_segment(generated_tokens, calibration),
            "overall": self._sentence_segment(tokens, calibration),
        }
        def segment_likeness(seg: Dict[str, Any]) -> Optional[float]:
            feature = seg.get("feature_likeness")
            model_p = seg.get("model_likelihood_percentile")
            if feature is not None and model_p is not None:
                return 0.5 * feature + 0.5 * model_p
            if feature is not None:
                return feature
            if model_p is not None:
                return model_p
            return None

        for seg in segments.values():
            seg["train_likeness"] = segment_likeness(seg)
        if segments["prompt"].get("n_tokens", 0) > 0:
            selected = "prompt"
        else:
            selected = "overall"
        train_likeness = segments[selected].get("train_likeness")
        if train_likeness is None:
            label = "keine Daten"
        elif train_likeness >= 0.85:
            label = "sehr typisch für Trainingsdaten"
        elif train_likeness >= 0.65:
            label = "typisch für Trainingsdaten"
        elif train_likeness >= 0.4:
            label = "unsicher / teilweise vertraut"
        else:
            label = "untypisch / eher OOD"
        calib_meta = None
        if calibration is not None:
            calib_meta = {
                "n_windows": calibration["n_windows"],
                "median_logprob": calibration["median"],
                "mean_logprob": calibration["mean"],
                "p10_logprob": calibration["p10"],
                "p90_logprob": calibration["p90"],
            }
        return {
            **segments,
            "train_likeness": train_likeness,
            "train_likeness_label": label,
            "train_likeness_scope": selected,
            "train_likeness_prompt": segments["prompt"].get("train_likeness"),
            "train_likeness_generated": segments["generated"].get("train_likeness"),
            "train_likeness_overall": segments["overall"].get("train_likeness"),
            "exact_training_match": self._exact_training_match(prompt),
            "likelihood_calibration": calib_meta,
            "weights": {"feature": 0.5, "model": 0.5},
        }

    def _merge_risk(
        self,
        sentence: Dict[str, Any],
        voronoi: Dict[str, Any],
        context_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        summary = voronoi.get("summary") or {}

        def risk_label(risk: Optional[float]) -> str:
            if risk is None:
                return "keine Daten"
            if risk < 0.25:
                return "gut durch Trainingsdaten gedeckt"
            if risk < 0.5:
                return "teilweise gedeckt / leicht untypisch"
            if risk < 0.75:
                return "hohes Risiko / untypisch"
            return "halluzinationsverdächtig"

        if (sentence.get("generated") or {}).get("n_tokens", 0) > 0:
            selected = "generated"
        elif (sentence.get("prompt") or {}).get("n_tokens", 0) > 0:
            selected = "prompt"
        else:
            selected = "overall"
        for seg_name in ("prompt", "generated", "overall"):
            seg = sentence.get(seg_name)
            if not isinstance(seg, dict):
                continue
            vs = summary.get(seg_name) or {}
            cov = vs.get("coverage_exact")
            coarse = vs.get("coverage_coarse")
            gap = vs.get("gap_ratio_mean")
            model_p = seg.get("model_likelihood_percentile")
            coverage_risk = None
            if cov is not None:
                coverage_risk = 0.6 * (1.0 - float(cov)) + 0.4 * min(
                    1.0, float(gap or 0.0)
                )
            model_risk = None if model_p is None else 1.0 - float(model_p)
            no_generated = (sentence.get("generated") or {}).get("n_tokens", 0) == 0
            aligned_prompt = bool(
                context_info
                and context_info.get("found")
                and (seg_name == "prompt" or (seg_name == "overall" and no_generated))
            )
            exact_train = bool(aligned_prompt and context_info and context_info.get("split") == "train")
            if exact_train:
                # Exact training text is not a hallucination, regardless of how
                # much of the run was included in the live Voronoi sample.
                risk = 0.0
            elif aligned_prompt and coverage_risk is not None:
                # In-dataset but held-out/unknown split: use feature coverage.
                risk = coverage_risk
            elif coverage_risk is not None and model_risk is not None:
                risk = 0.5 * coverage_risk + 0.5 * model_risk
            elif coverage_risk is not None:
                risk = coverage_risk
            elif model_risk is not None:
                risk = model_risk
            else:
                risk = None
            per_cluster = vs.get("train_likeness")
            if per_cluster is None:
                per_cluster = vs.get("cluster_likeness")
            merge = {
                "coverage_exact": cov,
                "coverage_coarse": coarse,
                "gap_ratio_mean": gap,
                "gap_ratio_max": vs.get("gap_ratio_max"),
                "coverage_by_space": vs.get("coverage_by_space"),
                "coverage_by_layer": vs.get("layers"),
                "coverage_risk": coverage_risk,
                "model_risk": model_risk,
                "hallucination_risk": risk,
                "risk_label": risk_label(risk),
                "cluster_likeness": per_cluster,
                "train_likeness": per_cluster,
                "risk_based_likeness": None if risk is None else 1.0 - risk,
                "exact_train_context": exact_train,
                "context_split": (context_info or {}).get("split"),
            }
            seg.update(merge)
            vs.update(
                {
                    "model_likelihood_percentile": model_p,
                    **merge,
                }
            )
            summary[seg_name] = vs
        segment_risks = [
            seg.get("hallucination_risk")
            for seg in (sentence.get("prompt"), sentence.get("generated"), sentence.get("overall"))
            if isinstance(seg, dict) and seg.get("hallucination_risk") is not None
        ]
        top_risk = max(float(v) for v in segment_risks) if segment_risks else None
        risk_text = risk_label(top_risk)
        selected_likeness = (sentence.get(selected) or {}).get("train_likeness")
        if selected_likeness is None:
            likeness_label = "keine Cluster-Daten"
        elif selected_likeness >= 0.85:
            likeness_label = "sehr nah an den Trainingsclustern"
        elif selected_likeness >= 0.65:
            likeness_label = "nah an den Trainingsclustern"
        elif selected_likeness >= 0.4:
            likeness_label = "teilweise vertraut / unsicher"
        else:
            likeness_label = "weit weg von den Trainingsclustern"
        coverage = (sentence.get("overall") or {}).get("coverage_exact")
        sentence["feature_coverage_exact"] = coverage
        sentence["exact_train_context"] = bool(
            context_info and context_info.get("found") and context_info.get("split") == "train"
        )
        sentence["hallucination_risk"] = top_risk
        sentence["risk_label"] = risk_text
        sentence["train_likeness"] = selected_likeness
        sentence["cluster_likeness"] = selected_likeness
        sentence["train_likeness_label"] = likeness_label
        sentence["train_likeness_scope"] = selected
        sentence["train_likeness_prompt"] = (sentence.get("prompt") or {}).get(
            "train_likeness"
        )
        sentence["train_likeness_generated"] = (sentence.get("generated") or {}).get(
            "train_likeness"
        )
        sentence["train_likeness_overall"] = (sentence.get("overall") or {}).get(
            "train_likeness"
        )
        sentence["explain"] = {
            "cluster_likeness": "1 - mean(0.6*p_nn + 0.4*p_cell) über alle Tokens/Layer",
            "p_nn": "Perzentil der Distanz zum nächsten Trainings-Seed innerhalb der Kalibrierung",
            "p_cell": "Perzentil der Distanz zum Zentrum der getroffenen Voronoi-Region innerhalb der Region",
            "coverage_risk": "0.6*(1-coverage_exact)+0.4*min(1,gap_ratio_mean)",
            "model_risk": "1-model_likelihood_percentile",
            "hallucination_risk": "0.5*coverage_risk+0.5*model_risk",
            "aggregate": "max(prompt,generated,overall)",
            "prompt_aligned": bool(context_info and context_info.get("found")),
            "prompt_exact_train": bool(context_info and context_info.get("found") and context_info.get("split") == "train"),
        }
        summary["train_likeness"] = sentence["train_likeness"]
        summary["cluster_likeness"] = sentence["train_likeness"]
        summary["train_likeness_label"] = likeness_label
        summary["train_likeness_scope"] = selected
        summary["coverage_exact"] = coverage
        summary["hallucination_risk"] = top_risk
        summary["risk_label"] = risk_text
        summary["exact_train_context"] = bool(
            context_info and context_info.get("found") and context_info.get("split") == "train"
        )
        voronoi["summary"] = summary

    def _sentence_breakdown(self, out_tokens: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Split the prompt+generated text into sentences and score each one.

        The score is the same per-cluster percentile used for the headline:
        each token/layer contributes ``1 - (0.6*p_nn + 0.4*p_cell)`` where
        ``p_nn`` and ``p_cell`` are empirical percentiles inside the training
        data / Voronoi cell.  No binary coverage or exact-train shortcut.
        """
        if not out_tokens:
            return []
        starts: List[int] = []
        ends: List[int] = []
        parts: List[str] = []
        cursor = 0
        for token in out_tokens:
            display = token.get("display")
            if display is None:
                display = token.get("token") or ""
            display = str(display)
            starts.append(cursor)
            cursor += len(display)
            ends.append(cursor)
            parts.append(display)
        text = "".join(parts)
        if not text.strip():
            return []

        spans: List[Tuple[int, int]] = []
        start = 0
        for match in re.finditer(r"(?<=[.!?])\s+|\n+", text):
            end = match.start()
            if text[start:end].strip():
                spans.append((start, end))
            start = match.end()
        if start < len(text) and text[start:].strip():
            spans.append((start, len(text)))
        if not spans:
            spans = [(0, len(text))]

        sentences: List[Dict[str, Any]] = []
        for s_start, s_end in spans:
            token_positions = [
                i
                for i, (t_start, t_end) in enumerate(zip(starts, ends))
                if t_end > s_start and t_start < s_end
            ]
            if not token_positions:
                continue
            layer_acc: Dict[str, Dict[str, Any]] = {}
            token_scores: List[float] = []
            for i in token_positions:
                token = out_tokens[i]
                token_vals: List[float] = []
                for key, item in (token.get("voronoi") or {}).items():
                    exact = item.get("exact") or {}
                    coarse = item.get("coarse") or {}
                    p_nn = exact.get("nn_percentile")
                    p_cell = coarse.get("p_cell")
                    components: List[Tuple[float, float]] = []
                    if p_nn is not None:
                        components.append((0.6, 1.0 - float(p_nn)))
                    if p_cell is not None:
                        components.append((0.4, 1.0 - float(p_cell)))
                    if not components:
                        continue
                    weight = sum(w for w, _ in components)
                    value = sum(w * v for w, v in components) / weight
                    token_vals.append(value)
                    acc = layer_acc.setdefault(
                        key,
                        {
                            "space": item.get("space"),
                            "layer": item.get("layer"),
                            "p_nn": [],
                            "p_cell": [],
                            "clusters": set(),
                            "values": [],
                        },
                    )
                    if p_nn is not None:
                        acc["p_nn"].append(float(p_nn))
                    if p_cell is not None:
                        acc["p_cell"].append(float(p_cell))
                    if coarse.get("cluster_id") is not None:
                        acc["clusters"].add(int(coarse["cluster_id"]))
                    acc["values"].append(value)
                if token_vals:
                    token_scores.append(float(np.mean(token_vals)))
            layers_out: Dict[str, Any] = {}
            for key, acc in layer_acc.items():
                layers_out[key] = {
                    "space": acc["space"],
                    "layer": acc["layer"],
                    "n": len(acc["values"]),
                    "cluster_likeness": float(np.mean(acc["values"])) if acc["values"] else None,
                    "nn_percentile_mean": float(np.mean(acc["p_nn"])) if acc["p_nn"] else None,
                    "coarse_p_cell_mean": float(np.mean(acc["p_cell"])) if acc["p_cell"] else None,
                    "clusters": sorted(acc["clusters"]),
                }
            kinds = [out_tokens[i].get("kind") for i in token_positions]
            if kinds and all(k == "generated" for k in kinds):
                kind = "generated"
            elif kinds and all(k == "prompt" for k in kinds):
                kind = "prompt"
            else:
                kind = "mixed"
            sentences.append(
                {
                    "text": text[s_start:s_end].strip(),
                    "kind": kind,
                    "n_tokens": len(token_positions),
                    "token_index_start": int(token_positions[0]),
                    "token_index_end": int(token_positions[-1] + 1),
                    "char_start": int(s_start),
                    "char_end": int(s_end),
                    "cluster_likeness": float(np.mean(token_scores)) if token_scores else None,
                    "layers": layers_out,
                }
            )
        return sentences

    def _sample_next(
        self,
        logits: np.ndarray,
        temperature: float,
        top_k: int,
        rng: np.random.Generator,
        allowed: Optional[np.ndarray] = None,
        blocked: Optional[set] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        raw = np.asarray(logits, dtype=np.float64)
        raw = raw - np.max(raw)
        raw_exp = np.exp(raw)
        raw_probs = raw_exp / raw_exp.sum()
        logits = np.asarray(logits, dtype=np.float64).copy()
        if allowed is not None:
            logits[~allowed] = -np.inf
        for b in blocked or set():
            if 0 <= b < logits.size:
                logits[b] = -np.inf
        if not np.isfinite(logits).any():
            logits = np.asarray(logits, dtype=np.float64).copy()
            logits[~np.isfinite(logits)] = -1e9
        if temperature <= 0:
            nxt = int(np.argmax(logits))
            scaled = logits
        else:
            scaled = logits / temperature
            if top_k > 0:
                k = min(top_k, scaled.size)
                idx = np.argpartition(scaled, -k)[-k:]
                mask = np.full(scaled.shape, -np.inf)
                mask[idx] = scaled[idx]
                scaled = mask
            nxt = 0
        mx = float(np.max(scaled))
        exp = np.exp(scaled - mx)
        probs = exp / exp.sum()
        if temperature > 0:
            nxt = int(rng.choice(scaled.size, p=probs))
        order = np.argsort(probs)[::-1][: max(1, min(top_k, 12))]
        entropy = float(-(probs * np.log(np.clip(probs, 1e-12, None))).sum())
        model_token_prob = float(raw_probs[nxt])
        model_token_logprob = float(np.log(max(model_token_prob, 1e-12)))
        meta = {
            "entropy": entropy,
            "top1_prob": float(probs[order[0]]) if order.size else 0.0,
            "model_token_prob": model_token_prob,
            "model_token_logprob": model_token_logprob,
            "topk": [
                {
                    "token_id": int(i),
                    "prob": float(probs[i]),
                    "token": decode_token(self.tokenizer, int(i)),
                }
                for i in order
            ],
            "sampled_token_id": int(nxt),
            "sampled_prob": float(probs[nxt]),
        }
        return nxt, meta

    def collect_sequence(
        self,
        ids: List[int],
        context_length: int,
        stream: bool = False,
        model=None,
        specs: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Collect per-token activation vectors and teacher-forced next-token stats."""
        model = model or self.model
        if model is None:
            raise RuntimeError("Modell nicht geladen.")
        if len(ids) == 0:
            return []
        records: List[Dict[str, Any]] = []
        ctx = context_length
        stride = max(1, ctx // 2)
        model.eval()
        with torch.inference_mode():
            block_start = 0
            while block_start < len(ids):
                block_end = min(len(ids), block_start + stride)
                window_start = max(0, block_end - ctx)
                window = ids[window_start:block_end]
                x = torch.as_tensor(window, dtype=torch.long, device=self.device).unsqueeze(0)
                logits, acts, _ = model(x, return_activations=True)
                own_start = block_start - window_start
                own_end = len(window)
                for local_pos in range(own_start, own_end):
                    global_pos = window_start + local_pos
                    if global_pos == 0:
                        continue
                    vecs = self._extract_vectors(acts, logits, local_pos, specs=specs)
                    logits_row = logits[0, local_pos, :].detach().float().cpu().numpy()
                    token_prob = None
                    token_logprob = None
                    prev_local = local_pos - 1
                    if prev_local >= 0:
                        prev = logits[0, prev_local, :].detach().float().cpu().numpy().astype(np.float64)
                        prev = prev - np.max(prev)
                        prev_probs = np.exp(prev)
                        prev_probs = prev_probs / prev_probs.sum()
                        token_prob = float(prev_probs[int(ids[global_pos])])
                        token_logprob = float(np.log(max(token_prob, 1e-12)))
                    next_id = ids[global_pos + 1] if global_pos + 1 < len(ids) else None
                    meta = self._logits_meta(
                        logits_row, 1.0, 5
                    )
                    if next_id is not None:
                        p = np.exp(logits_row - np.max(logits_row))
                        p = p / p.sum()
                        meta["actual_next_prob"] = float(p[int(next_id)])
                        meta["actual_next_token_id"] = int(next_id)
                        meta["actual_next_token"] = decode_token(self.tokenizer, int(next_id))
                    records.append(
                        {
                            "position": int(global_pos),
                            "token_id": int(ids[global_pos]),
                            "vectors": vecs,
                            "sampling": meta,
                            "token_prob": token_prob,
                            "token_logprob": token_logprob,
                        }
                    )
                block_start = block_end
        records.sort(key=lambda r: r["position"])
        return records

    def generate(
        self,
        prompt: str,
        max_tokens: int = 30,
        temperature: float = 0.9,
        top_k: int = 40,
        seed: int = 42,
        evaluate_only: bool = False,
        use_training_context: Optional[bool] = None,
    ) -> Dict[str, Any]:
        self._require_model()
        with self.model_lock:
            model = self.model
        src = self._active_source()
        scoring_available = src is not None
        scorer = src["scorer"] if src is not None else None
        cfg = src["config"] if src is not None else self.config
        specs = self._active_specs(src) if src is not None else []
        rng = np.random.default_rng(int(seed))
        set_seed(int(seed))
        ids_map = special_ids(self.tokenizer)
        bos = int(ids_map["<bos>"])
        eos = int(ids_map["<eos>"])
        use_ctx = (
            bool(self.config.data.use_training_context)
            if use_training_context is None
            else bool(use_training_context)
        )
        context_info: Dict[str, Any] = {"found": False, "disabled": not use_ctx}
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids if prompt else []
        all_ids: List[int] = [bos] + [int(i) for i in prompt_ids]
        ctx = int(self.config.model.context_length)
        if use_ctx and prompt:
            context_info = self._training_context(prompt)
            if context_info.get("found"):
                start_pos = int(context_info["start_tok"])
                end_pos = int(context_info["end_tok"])
                if context_info.get("text_context"):
                    text = self._get_full_text()
                    if context_info.get("normalized"):
                        text = re.sub(r"\s+", " ", text)
                    encoding = self.tokenizer.encode(text, add_special_tokens=False)
                    text_ids = [int(i) for i in encoding.ids]
                    prompt_ids = text_ids[start_pos:end_pos]
                    all_ids = [bos] + text_ids[:end_pos]
                    start_pos += 1
                    end_pos += 1
                else:
                    token_data = self.token_data or load_token_data(self.config)
                    training_tokens = np.asarray(token_data["tokens"], dtype=np.int64)
                    prompt_ids = [int(i) for i in training_tokens[start_pos:end_pos]]
                    all_ids = [int(i) for i in training_tokens[:end_pos]]
                use_stored = bool(
                    scoring_available
                    and src is not None
                    and src.get("name") == "full"
                    and self.ready
                    and not context_info.get("text_context")
                    and str(self.model_source or "").endswith("model_best.pt")
                )
                if use_stored:
                    prompt_records = self._stored_prompt_records(
                        context_info, all_ids, ctx, model, specs
                    )
                else:
                    prompt_records = self._window_prompt_records(
                        all_ids, start_pos, end_pos, ctx, model, specs
                    )
                context_info["used_prompt_tokens"] = len(prompt_records)
                context_info["used_prefix_tokens"] = int(start_pos)
                context_info["context_tokens"] = int(end_pos)
                if not prompt_records:
                    context_info["found"] = False
                    context_info["reason"] = "Kontext-Aktivierungen fehlen"
                    all_ids = [bos] + [int(i) for i in prompt_ids]
                    prompt_records = self.collect_sequence(
                        all_ids, ctx, model=model, specs=specs
                    )
                    for rec in prompt_records:
                        rec["kind"] = "prompt"
            else:
                prompt_records = self.collect_sequence(
                    all_ids, ctx, model=model, specs=specs
                )
                for rec in prompt_records:
                    rec["kind"] = "prompt"
        else:
            prompt_records = self.collect_sequence(all_ids, ctx, model=model, specs=specs)
            for rec in prompt_records:
                rec["kind"] = "prompt"
            if not prompt_ids:
                context_info.setdefault("used_prompt_tokens", 0)
        generated_records: List[Dict[str, Any]] = []
        pending_meta: Optional[Dict[str, Any]] = None
        stop_reason = "max_tokens"
        model.eval()
        ids_map = special_ids(self.tokenizer)
        blocked = {ids_map["<pad>"], ids_map["<bos>"], ids_map["<unk>"]}
        vocab_size = int(self.tokenizer.get_vocab_size())
        tok_key = id(self.tokenizer)
        token_byte_list = self._token_byte_cache.get(tok_key)
        if token_byte_list is None:
            token_byte_list = [token_bytes(self.tokenizer, i) for i in range(vocab_size)]
            self._token_byte_cache[tok_key] = token_byte_list
        for tid, raw in enumerate(token_byte_list):
            if any((b < 0x20 and b not in (0x09, 0x0A)) or b == 0x7F for b in raw):
                blocked.add(tid)
        utf8_pending = b""
        for tid in prompt_ids:
            utf8_pending += token_byte_list[int(tid)]
            if self._valid_utf8(utf8_pending, final=True):
                utf8_pending = b""

        def allowed_mask(pending: bytes, final_token: bool) -> np.ndarray:
            allowed = np.ones(vocab_size, dtype=bool)
            for b in blocked:
                if 0 <= b < vocab_size:
                    allowed[b] = False
            for tid in range(vocab_size):
                if not allowed[tid]:
                    continue
                candidate = pending + token_byte_list[tid]
                final = final_token or tid == eos
                if not self._valid_utf8(candidate, final=final):
                    allowed[tid] = False
            return allowed

        with torch.inference_mode():
            step = 0
            while True:
                window = all_ids[-ctx:]
                x = torch.as_tensor(window, dtype=torch.long, device=self.device).unsqueeze(0)
                logits, acts, _ = model(x, return_activations=True)
                last_logits = logits[0, -1, :].detach().float().cpu().numpy()

                if step > 0:
                    last_id = int(all_ids[-1])
                    vecs = self._extract_vectors(acts, logits, logits.shape[1] - 1, specs=specs)
                    generated_records.append(
                        {
                            "position": len(prompt_records) + len(generated_records),
                            "token_id": last_id,
                            "vectors": vecs,
                            "sampling": pending_meta or {},
                            "kind": "generated",
                        }
                    )
                if evaluate_only and step == 0:
                    stop_reason = "evaluate"
                    break
                if step >= max_tokens:
                    stop_reason = "max_tokens"
                    break
                final_token = step >= max_tokens - 1
                allowed = allowed_mask(utf8_pending, final_token=final_token)
                next_id, meta = self._sample_next(
                    last_logits, temperature, top_k, rng, allowed=allowed, blocked=blocked
                )
                pending_meta = meta
                candidate = utf8_pending + token_byte_list[next_id]
                try:
                    candidate.decode("utf-8")
                    utf8_pending = b""
                except UnicodeDecodeError:
                    utf8_pending = candidate
                all_ids.append(next_id)
                step += 1
                if next_id == eos:
                    stop_reason = "eos"
                    break

        records = prompt_records + generated_records
        spec_results: Dict[Tuple[str, int], Dict[str, Any]] = {}
        if scoring_available and scorer is not None:
            for spec in specs:
                space, layer = str(spec["space"]), int(spec["layer"])
                if not records:
                    continue
                vectors = np.stack([r["vectors"][(space, layer)] for r in records], axis=0)
                cm = scorer.cluster_model(space, layer)
                res = scorer.score_arrays(space, layer, vectors, cluster_model=cm)
                spec_results[(space, layer)] = res

        spec_meta = {
            f"{space}:L{layer}": {
                "space": space,
                "layer": layer,
                "cluster_mode": res["cluster_mode"],
                "n_bins": int(res["cluster_n_bins"]),
                "n_clusters": int(res["cluster_n_clusters"]),
            }
            for (space, layer), res in spec_results.items()
        }

        out_tokens: List[Dict[str, Any]] = []
        for ri, rec in enumerate(records):
            per_spec: Dict[str, Dict[str, Any]] = {}
            for spec in (specs if scoring_available else []):
                space, layer = str(spec["space"]), int(spec["layer"])
                res = spec_results.get((space, layer))
                if res is None:
                    continue
                item = {
                    "space": space,
                    "layer": layer,
                    "score": float(res["score"][ri]),
                    "coverage": bool(res["coverage"][ri] > 0.5),
                    "cluster_id": int(res["cluster_id"][ri]),
                    "p_cell": float(res["p_cell"][ri]),
                    "p_global": float(res["p_global"][ri]),
                    "p_knn": float(res["p_knn"][ri]) if not math.isnan(float(res["p_knn"][ri])) else None,
                    "range_fraction": float(res["range_fraction"][ri]),
                    "d_global": float(res["d_global"][ri]),
                    "d_knn": float(res["d_knn"][ri]) if not math.isnan(float(res["d_knn"][ri])) else None,
                    "dist_cell": float(res["dist_cell"][ri]),
                    "cell_count": int(res["cell_count"][ri]),
                    "cell_fraction": float(res["cell_fraction"][ri]),
                    "cell_key": res["cell_keys"][ri],
                }
                stats = scorer.stats(space, layer)
                x = rec["vectors"][(space, layer)]
                x_pca = ((x - stats["pca_mean"]) @ stats["pca_components"]).astype(np.float32)
                item["pca"] = [float(v) for v in x_pca[:3]]
                per_spec[f"{space}:L{layer}"] = item
            vals = [v["score"] for v in per_spec.values()]
            aggregate = {
                "max": float(max(vals)) if vals else 0.0,
                "mean": float(sum(vals) / len(vals)) if vals else 0.0,
            }
            sampling = dict(rec.get("sampling") or {})
            out_tokens.append(
                {
                    "kind": rec["kind"],
                    "position": int(rec["position"]),
                    "token_id": int(rec["token_id"]),
                    "token": decode_token(self.tokenizer, int(rec["token_id"])),
                    "sampling": jsonable(sampling),
                    "token_prob": (
                        rec.get("token_prob")
                        if rec["kind"] == "prompt"
                        else (sampling.get("model_token_prob") if sampling else None)
                    ),
                    "token_logprob": (
                        rec.get("token_logprob")
                        if rec["kind"] == "prompt"
                        else (sampling.get("model_token_logprob") if sampling else None)
                    ),
                    "aggregate": aggregate,
                    "specs": per_spec,
                }
            )

        display_ids = [int(t["token_id"]) for t in out_tokens]
        displays = decode_token_displays(self.tokenizer, display_ids) if display_ids else []
        for t, disp in zip(out_tokens, displays):
            t["display"] = disp
        prompt_display_ids = [
            int(t["token_id"]) for t in out_tokens if t["kind"] == "prompt"
        ]
        generated_display_ids = [
            int(t["token_id"]) for t in out_tokens if t["kind"] == "generated"
        ]
        prompt_text = decode_ids(self.tokenizer, prompt_display_ids) if prompt_display_ids else ""
        gen_text = decode_ids(self.tokenizer, generated_display_ids) if generated_display_ids else ""
        # Summaries per spec and overall.
        summary_specs: Dict[str, Any] = {}
        for key, meta in spec_meta.items():
            vals = [t["specs"][key]["score"] for t in out_tokens if key in t["specs"]]
            cover = [t["specs"][key]["coverage"] for t in out_tokens if key in t["specs"]]
            summary_specs[key] = {
                **meta,
                "n": len(vals),
                "score_mean": float(np.mean(vals)) if vals else 0.0,
                "score_max": float(np.max(vals)) if vals else 0.0,
                "coverage_rate": float(np.mean(cover)) if cover else 0.0,
            }
        all_scores = [t["aggregate"]["max"] for t in out_tokens]
        voronoi = self._voronoi_analyze_tokens(records, out_tokens)
        calibration = self._likelihood_calibration(model)
        sentence = self._sentence_summary(out_tokens, calibration, prompt)
        self._merge_risk(sentence, voronoi, context_info)
        sentence["sentences"] = self._sentence_breakdown(out_tokens)
        sentence["text"] = prompt_text + gen_text
        sentence["prompt_text"] = prompt_text
        sentence["generated_text"] = gen_text
        return {
            "prompt": prompt,
            "context": jsonable(context_info),
            "evaluate_only": bool(evaluate_only),
            "prompt_text": prompt_text,
            "generated_text": gen_text,
            "text": prompt_text + gen_text,
            "stop_reason": stop_reason,
            "scoring_available": scoring_available,
            "scoring_source": src["name"] if src is not None else None,
            "scoring_meta": jsonable(src["meta"]) if src is not None else {},
            "readiness": self.readiness(),
            "sentence": jsonable(sentence),
            "voronoi": jsonable(voronoi),
            "tokens": out_tokens,
            "spec_summary": summary_specs,
            "overall": {
                "n_tokens": len(out_tokens),
                "score_mean": float(np.mean(all_scores)) if all_scores else 0.0,
                "score_max": float(np.max(all_scores)) if all_scores else 0.0,
                "uncertain_tokens": int(sum(1 for s in all_scores if s >= 0.65)),
            },
            "config": {
                "cluster_mode": cfg.clustering.grid_mode,
                "n_bins": cfg.clustering.n_bins,
                "pca_grid_dims": cfg.clustering.pca_grid_dims,
                "weights": cfg.metrics.weights,
                "knn": {
                    "k": cfg.activations.knn_k,
                    "ref_size": cfg.activations.knn_ref_size,
                    "calib_size": cfg.activations.knn_calib_size,
                },
                "bin_low_q": cfg.clustering.bin_low_q,
                "bin_high_q": cfg.clustering.bin_high_q,
                "aggregate": cfg.metrics.aggregate,
            },
        }


    def ask(
        self,
        question: str,
        max_tokens: int = 80,
        temperature: float = 0.2,
        top_k: int = 40,
        seed: int = 42,
    ) -> Dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ValueError("Frage darf nicht leer sein.")
        self.ensure_model_loaded()
        prompt = format_qa_prompt(question)
        result = self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
            evaluate_only=False,
            use_training_context=False,
        )
        answer = (result.get("generated_text") or "").strip()
        if "\nFrage:" in answer:
            answer = answer.split("\nFrage:", 1)[0].strip()
        result["question"] = question
        result["answer"] = answer
        result["qa_prompt"] = prompt
        return result
