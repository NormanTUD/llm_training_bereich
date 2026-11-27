from __future__ import annotations

import codecs
import copy
import hashlib
import math
import re
import threading
import time
import traceback
from collections import deque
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
from .utils import (
    StopRequested,
    ensure_dir,
    format_bytes,
    get_device,
    jsonable,
    now_iso,
    read_json,
    set_seed,
    write_json,
)


STAGES = ["data", "tokenizer", "training", "activations", "stats", "clusters", "metrics", "ready"]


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
        self.model_ready = False
        self.stop_event = threading.Event()
        self.live_stop_event = threading.Event()
        self.stopped = False
        self.stop_requested = False
        self.device = get_device(config.train.device)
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
        if self.state.error:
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
            title = "Training läuft, Live-Scores starten nach dem ersten Checkpoint."
            detail = (
                "Nach Step 1 wird ein Early-Checkpoint gespeichert und der "
                "Live-Feature-Space auf einer Stichprobe berechnet."
            )
            actionable = "Warte kurz auf den ersten Checkpoint. Der Generator wird dann sofort nutzbar."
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

    def start_pipeline(self, retrain: bool = False, refresh_data: bool = False) -> bool:
        with self.lock:
            if self.is_running():
                return False
            self.ready = False
            self.full_artifacts_valid = False
            self.model_ready = False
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
            self.state.extra = {}
            self.state.live_history.clear()
            self.state.stage_status = {s: "pending" for s in STAGES}
            self.state.stage_progresses = {s: 0.0 for s in STAGES}
            self.pipeline_thread = threading.Thread(
                target=self._pipeline_worker,
                args=(retrain, refresh_data),
                daemon=True,
                name="zarathustra-pipeline",
            )
            self.pipeline_thread.start()
            return True

    def _handle_stopped(self, message: str) -> None:
        self.state.log(message)
        self.ready = False
        self.full_artifacts_valid = False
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

    def _pipeline_worker(self, retrain: bool, refresh_data: bool) -> None:
        try:
            cfg = self.config
            ensure_dir(self.run_dir)
            self.state.log_path = self.run_dir / "pipeline.log"
            cfg.save(self.run_dir / "config.json")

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
            need_train = (
                retrain
                or not model_meta
                or model_meta.get("fingerprint") != model_fp
                or not (self.run_dir / "model_best.pt").exists()
            )
            if need_train:
                self.state.set_stage("training", "Training ...", 0.0)
                set_seed(cfg.train.seed)
                model = build_model(cfg.model, tokenizer.get_vocab_size())
                summary = train_model(
                    cfg,
                    model,
                    token_data["train_ids"],
                    token_data["val_ids"],
                    self.device,
                    state=self.state,
                    on_checkpoint=self._on_checkpoint,
                    stop_event=self.stop_event,
                )
                write_json(
                    self.run_dir / "model_meta.json",
                    {
                        "fingerprint": model_fp,
                        "model_config": cfg.model.__dict__,
                        "vocab_size": tokenizer.get_vocab_size(),
                        "training": summary,
                    },
                )
            else:
                self.state.log("Training: vorhandener Checkpoint passt zur Config.")
                self.state.update(stage="training", stage_progress=1.0, message="Checkpoint geladen")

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
                    full=False,
                    label="sample",
                )

            self.state.set_stage("activations", "Aktivierungen ...", 0.0)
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

            self.state.set_stage("stats", "Statistik, PCA, kNN ...", 0.0)
            self.stats_index = compute_stats(
                cfg,
                token_data,
                stats_fingerprint(cfg),
                state=self.state,
                log=self.state.log,
                stop_event=self.stop_event,
            )

            self.state.set_stage("clusters", "Voronoi-Cluster bauen ...", 0.0)
            self._build_all_clusters(state=self.state)

            self.state.set_stage("metrics", "Novelty-Metriken ...", 0.0)
            self.metrics_index = compute_metrics_artifacts(
                cfg,
                token_data,
                state=self.state,
                log=self.state.log,
                stop_event=self.stop_event,
            )

            write_json(
                self.run_dir / "ready.json",
                {
                    "model": model_fp,
                    "activation": cfg.activation_fingerprint(),
                    "stats": stats_fingerprint(cfg),
                    "cluster": cfg.cluster_fingerprint(),
                    "created_at": now_iso(),
                    "config": cfg.to_dict(),
                },
            )
            self.full_artifacts_valid = True
            self.ensure_loaded(force=True)
            self.state.finish("Bereit.")
            self.state.log("Pipeline abgeschlossen.")
        except StopRequested as exc:
            self._handle_stopped(str(exc) or "Lauf gestoppt.")
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            self._last_error = err
            self.state.fail(err)
            self.state.log("PIPELINE-FEHLER:\n" + err)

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
                for entry in hist.get("history", []):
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
    # -------------------------------------------------------- live / models
    def trigger_live_build(self, full: bool = False) -> Dict[str, Any]:
        if not self.model_ready or self.model is None:
            raise RuntimeError(self.readiness()["actionable"])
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
            model=model, step=self.model_step, full=False, label="checkpoint"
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

            if action in {"train", "retrain", "refresh"}:
                self.ready = False
                self.full_artifacts_valid = False
                self.model_ready = False
                self.scorer = None
                self.cluster_models = {}
                self.start_pipeline(
                    retrain=action == "retrain",
                    refresh_data=action == "refresh",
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
        snap["ready"] = self.ready
        snap["model_ready"] = self.model_ready
        snap["running"] = self.is_running()
        snap["readiness"] = self.readiness()
        snap["live"] = {
            **self.live_state.snapshot(),
            "ready": self.live_ready,
            "meta": dict(self.live_meta),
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

    def _sample_next(
        self,
        logits: np.ndarray,
        temperature: float,
        top_k: int,
        rng: np.random.Generator,
        allowed: Optional[np.ndarray] = None,
        blocked: Optional[set] = None,
    ) -> Tuple[int, Dict[str, Any]]:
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
        meta = {
            "entropy": entropy,
            "top1_prob": float(probs[order[0]]) if order.size else 0.0,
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
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids if prompt else []
        all_ids = [bos] + [int(i) for i in prompt_ids]
        ctx = int(self.config.model.context_length)

        prompt_records = self.collect_sequence(all_ids, ctx, model=model, specs=specs)
        # collect_sequence returns positions relative to all_ids (bos=0).
        for rec in prompt_records:
            rec["kind"] = "prompt"
        generated_records: List[Dict[str, Any]] = []
        pending_meta: Optional[Dict[str, Any]] = None
        stop_reason = "max_tokens"
        model.eval()
        ids_map = special_ids(self.tokenizer)
        blocked = {ids_map["<pad>"], ids_map["<bos>"], ids_map["<unk>"]}
        vocab_size = int(self.tokenizer.get_vocab_size())
        token_byte_list = [token_bytes(self.tokenizer, i) for i in range(vocab_size)]
        for tid, raw in enumerate(token_byte_list):
            if any((b < 0x20 and b not in (0x09, 0x0A)) or b == 0x7F for b in raw):
                blocked.add(tid)
        utf8_pending = b""
        for tid in all_ids[1:]:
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
        return {
            "prompt": prompt,
            "evaluate_only": bool(evaluate_only),
            "prompt_text": prompt_text,
            "generated_text": gen_text,
            "text": prompt_text + gen_text,
            "stop_reason": stop_reason,
            "scoring_available": scoring_available,
            "scoring_source": src["name"] if src is not None else None,
            "scoring_meta": jsonable(src["meta"]) if src is not None else {},
            "readiness": self.readiness(),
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
