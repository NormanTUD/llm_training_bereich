from __future__ import annotations

import base64
import concurrent.futures
import io
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import sys
import socket
import subprocess
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zipfile
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from .clustering import cluster_sweep
from .pipeline import Runtime
from .qa import read_qa_jsonl
from .tokenizer import decode_token_displays, load_token_data
from .utils import jsonable, read_gpu_memory, read_json


ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
_GPU_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_PUBLIC_IP_CACHE: Dict[str, Any] = {"ts": 0.0, "ip": None}


def _looks_public_ip(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(value.strip())
        return bool(ip.is_global)
    except ValueError:
        return False


def get_public_ip(timeout: float = 3.5) -> Optional[str]:
    """Resolve the public IPv4 address with a short timeout and cache."""
    now = time.time()
    cached = _PUBLIC_IP_CACHE.get("ip")
    if cached and now - float(_PUBLIC_IP_CACHE.get("ts", 0.0)) < 600.0:
        return str(cached)
    urls = [
        "https://api.ipify.org",
        "https://ifconfig.me/ip",
        "https://icanhazip.com",
        "https://ipinfo.io/ip",
    ]

    def fetch(url: str) -> Optional[str]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "zarathustra-feature-lab/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read(128).decode("utf-8", errors="replace").strip()
            candidate = body.split()[0] if body else ""
            return candidate if _looks_public_ip(candidate) else None
        except Exception:
            return None

    found: Optional[str] = None
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(urls))
    try:
        futures = [pool.submit(fetch, url) for url in urls]
        for fut in concurrent.futures.as_completed(futures, timeout=timeout + 1.0):
            value = fut.result()
            if value:
                found = value
                break
    except Exception:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if found:
        _PUBLIC_IP_CACHE["ip"] = found
        _PUBLIC_IP_CACHE["ts"] = now
    return found


def _lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        primary = socket.gethostbyname(socket.gethostname())
        if primary and primary not in {"127.0.0.1", "0.0.0.0"}:
            ips.append(primary)
    except OSError:
        pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            addr = sock.getsockname()[0]
            if addr and addr not in ips and addr not in {"127.0.0.1", "0.0.0.0"}:
                ips.append(addr)
        finally:
            sock.close()
    except OSError:
        pass
    return ips


def browser_open_capability() -> tuple[bool, str]:
    """Return (allowed, reason). Never auto-open a browser over SSH/headless."""
    if any(os.environ.get(key) for key in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")):
        return False, "SSH-Sitzung erkannt"
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return False, "kein X11-/Wayland-Display verfügbar"
    return True, ""


def _find_free_port(host: str, preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 25)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, port))
                return port
        except OSError:
            continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class AppHandler(BaseHTTPRequestHandler):
    server_version = "ZarathustraFeatureLab/1.0"
    runtime: Runtime  # assigned on subclass

    # ------------------------------------------------------------------ http
    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep the terminal readable; the pipeline has its own log.
        return

    def _send_json(self, data: Any, status: int = 200) -> None:
        payload = json.dumps(jsonable(data), ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_error_json(self, error: str, status: int = 500) -> None:
        self._send_json({"error": error}, status=status)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _query(self) -> Dict[str, list[str]]:
        parsed = urllib.parse.urlparse(self.path)
        return urllib.parse.parse_qs(parsed.query)

    def _qstr(self, q: Dict[str, list[str]], key: str, default: Optional[str] = None) -> Optional[str]:
        vals = q.get(key)
        return vals[0] if vals else default

    def _qint(self, q: Dict[str, list[str]], key: str, default: int) -> int:
        try:
            return int(self._qstr(q, key, str(default)))
        except Exception:
            return default

    def _api_auth_ok(self, path: str, q: Dict[str, list[str]]) -> bool:
        token = str(getattr(self.runtime.config.server, "auth_token", "") or "")
        if not token or not path.startswith("/api/"):
            return True
        supplied = self.headers.get("X-Auth-Token") or self._qstr(q, "token") or ""
        if supplied == token:
            return True
        self._send_json({"error": "Unauthorized: API-Token fehlt oder ist falsch."}, status=401)
        return False

    # ------------------------------------------------------------------ GET
    def do_GET(self) -> None:  # noqa: N802
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            q = self._query()
            if not self._api_auth_ok(path, q):
                return
            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
                return
            if path == "/explainer":
                self._serve_root_html("explainer.html")
                return
            if path in {"/voronoi-everywhere", "/voronoi_everywhere.html"}:
                self._serve_root_html("voronoi_everywhere.html")
                return
            if path in {"/gta-map", "/gta_map_demo.html"}:
                self._serve_root_html("gta_map_demo.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/") :])
                return
            if path == "/api/status":
                self._send_json(self.runtime.status())
                return
            if path == "/api/config":
                self._send_json(self.runtime.config.to_dict())
                return
            if path == "/api/dataset":
                self._send_json(self._dataset_payload())
                return
            if path == "/api/training":
                self._send_json(self._training_payload())
                return
            if path == "/api/autosave":
                self._send_json(self.runtime.autosave_info())
                return
            if path == "/api/gpu":
                self._send_json(self._gpu_payload())
                return
            if path == "/api/network":
                cfg_srv = self.runtime.config.server
                self._send_json(
                    {
                        "host": cfg_srv.host,
                        "port": cfg_srv.port,
                        "lan_ips": _lan_ips(),
                        "public_ip": get_public_ip(),
                    }
                )
                return
            if path == "/api/runs":
                self._send_json({"runs": self.runtime.run_history()})
                return
            if path == "/api/runs/export":
                include_models = self._qstr(q, "models", "0") in {"1", "true", "yes"}
                payload = self._export_run_zip(include_models=include_models)
                filename = f"zarathustra_run_{int(time.time())}.zip"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            if path == "/api/qa":
                qa_path = Path(self.runtime.config.data.qa_path)
                all_rows = read_qa_jsonl(qa_path)
                query = str(self._qstr(q, "q", "") or "").strip().casefold()
                kind = str(self._qstr(q, "kind", "") or "")
                style = str(self._qstr(q, "style", "") or "")
                limit = max(1, min(500, self._qint(q, "limit", 8)))
                offset = max(0, self._qint(q, "offset", 0))
                filtered = all_rows
                if query:
                    filtered = [
                        r for r in filtered
                        if query in r.get("question", "").casefold()
                        or query in r.get("answer", "").casefold()
                        or query in str(r.get("source", "")).casefold()
                    ]
                if kind:
                    filtered = [r for r in filtered if str(r.get("kind", "")) == kind]
                if style:
                    filtered = [r for r in filtered if str(r.get("question_style", "clean")) == style]
                if query or kind or style:
                    selected = filtered[offset : offset + limit]
                else:
                    selected = []
                    if filtered:
                        step = max(1, len(filtered) // limit)
                        selected = [filtered[(i * step) % len(filtered)] for i in range(min(limit, len(filtered)))]
                samples = [
                    {
                        "id": r.get("id"),
                        "question": r.get("question"),
                        "answer": r.get("answer"),
                        "kind": r.get("kind"),
                        "question_style": r.get("question_style", "clean"),
                        "paragraph_index": r.get("paragraph_index"),
                        "source": r.get("source"),
                    }
                    for r in selected
                ]
                kind_counts: Dict[str, int] = {}
                style_counts: Dict[str, int] = {}
                for r in all_rows:
                    k = str(r.get("kind", "unknown"))
                    kind_counts[k] = kind_counts.get(k, 0) + 1
                    st = str(r.get("question_style", "clean"))
                    style_counts[st] = style_counts.get(st, 0) + 1
                meta = read_json(self.runtime.run_dir / "qa_meta.json", default={})
                self._send_json(
                    {
                        "count": len(all_rows),
                        "filtered": len(filtered),
                        "offset": offset,
                        "limit": limit,
                        "qa_path": str(qa_path),
                        "meta": meta,
                        "kinds": kind_counts,
                        "styles": style_counts,
                        "samples": samples,
                    }
                )
                return
            if path == "/api/spaces":
                self._send_json(self.runtime.space_list())
                return
            if path == "/api/overview":
                self._send_json(self.runtime.overview())
                return
            if path == "/api/space":
                space = self._qstr(q, "space", "residual") or "residual"
                layer = self._qint(q, "layer", 1)
                mode = self._qstr(q, "mode")
                n_bins = self._qint(q, "n_bins", self.runtime.config.clustering.n_bins)
                self._send_json(self.runtime.space_details(space, layer, mode=mode, n_bins=n_bins))
                return
            if path == "/api/space/points":
                space = self._qstr(q, "space", "residual") or "residual"
                layer = self._qint(q, "layer", 1)
                sample = self._qint(q, "sample", 5000)
                mode = self._qstr(q, "mode")
                n_bins = self._qint(q, "n_bins", self.runtime.config.clustering.n_bins)
                self._send_json(
                    self.runtime.space_points(
                        space, layer, sample=sample, mode=mode, n_bins=n_bins
                    )
                )
                return
            if path == "/api/pca/layers":
                space = self._qstr(q, "space") or None
                sample = self._qint(q, "sample", 1200)
                k_raw = self._qstr(q, "k")
                k = int(k_raw) if k_raw not in {None, ""} else None
                token_raw = self._qstr(q, "token")
                token_idx = int(token_raw) if token_raw not in {None, ""} else None
                dims = self._qint(q, "dims", 2)
                include_points = self._qstr(q, "points", "1") not in {"0", "false", "no"}
                max_raw = self._qstr(q, "max_points")
                if max_raw in {"all", "0"}:
                    max_points = None
                elif max_raw in {None, ""}:
                    max_points = 50000
                else:
                    max_points = int(max_raw)
                self._send_json(
                    self.runtime.pca_layer_overview(
                        space=space,
                        sample=sample,
                        k=k,
                        token_idx=token_idx,
                        dims=dims,
                        include_points=include_points,
                        max_points=max_points,
                    )
                )
                return
            if path == "/api/space/raw_points":
                space = self._qstr(q, "space", "residual") or "residual"
                layer = self._qint(q, "layer", 1)
                dim_x = self._qint(q, "dim_x", 0)
                dim_y = self._qint(q, "dim_y", 1)
                sample = self._qint(q, "sample", 5000)
                self._send_json(
                    self.runtime.raw_points(space, layer, dim_x=dim_x, dim_y=dim_y, sample=sample)
                )
                return
            if path == "/api/token":
                space = self._qstr(q, "space", "residual") or "residual"
                layer = self._qint(q, "layer", 1)
                index = self._qint(q, "index", 0)
                mode = self._qstr(q, "mode")
                n_bins = self._qint(q, "n_bins", self.runtime.config.clustering.n_bins)
                self._send_json(
                    self.runtime.token_detail(space, layer, index, mode=mode, n_bins=n_bins)
                )
                return
            if path == "/api/sweep":
                space = self._qstr(q, "space", "residual") or "residual"
                layer = self._qint(q, "layer", 1)
                mode = self._qstr(q, "mode", "pca") or "pca"
                self.runtime.ensure_loaded()
                self._send_json(
                    cluster_sweep(
                        self.runtime.config,
                        self.runtime.stats_index,
                        space,
                        layer,
                        mode=mode,
                        log=self.runtime.state.log,
                    )
                )
                return
            if path == "/api/checkpoints":
                self._send_json({"checkpoints": self.runtime.list_checkpoints()})
                return
            if path == "/api/voronoi/layers":
                k_raw = self._qstr(q, "k")
                k = int(k_raw) if k_raw not in {None, ""} else None
                space = self._qstr(q, "space")
                self._send_json(self.runtime.voronoi_layers(space=space, k=k))
                return
            if path == "/api/voronoi/layer":
                space = self._qstr(q, "space", "residual") or "residual"
                layer = self._qint(q, "layer", 0)
                k_raw = self._qstr(q, "k")
                k = int(k_raw) if k_raw not in {None, ""} else None
                sample = self._qint(q, "sample", 6000)
                pca_dims = self._qint(q, "pca_dims", 3)
                self._send_json(
                    self.runtime.voronoi_layer_payload(
                        space, layer, k=k, sample=sample, pca_dims=pca_dims
                    )
                )
                return
            if path == "/api/model/summary":
                self._send_json(self.runtime.model_summary())
                return
            if path == "/api/artifacts":
                self._send_json(self.runtime.status().get("artifacts", {}))
                return
            if path == "/api/health":
                self._send_json({"ok": True, "ready": self.runtime.ready})
                return
            self._send_error_json("Not found", status=404)
        except RuntimeError as exc:
            self._send_json(
                {"error": str(exc), "readiness": self.runtime.readiness()},
                status=409,
            )
        except Exception:
            self._send_error_json(traceback.format_exc(), status=500)

    # ----------------------------------------------------------------- POST
    def do_POST(self) -> None:  # noqa: N802
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            q = self._query()
            if not self._api_auth_ok(path, q):
                return
            body = self._read_json_body()
            if path == "/api/config/validate":
                result = self.runtime.validate_config(body.get("patch", {}))
                self._send_json(result)
                return
            if path == "/api/config":
                patch = body.get("patch", {})
                action = body.get("action", "clusters")
                result = self.runtime.apply_patch(patch, action=action)
                self._send_json({"ok": True, **result, "status": self.runtime.status()})
                return
            if path == "/api/stop":
                self._send_json(self.runtime.request_stop())
                return
            if path == "/api/start":
                action = body.get("action", "load")
                if action == "train":
                    started = self.runtime.start_pipeline(retrain=False, mode="pretrain")
                elif action == "retrain":
                    started = self.runtime.start_pipeline(retrain=True, mode="pretrain")
                elif action == "pretrain":
                    started = self.runtime.start_pipeline(retrain=True, mode="pretrain")
                elif action == "posttrain":
                    started = self.runtime.start_pipeline(retrain=True, mode="posttrain")
                elif action == "refresh":
                    started = self.runtime.start_pipeline(
                        retrain=False, refresh_data=True, mode="pretrain"
                    )
                elif action == "warmstart":
                    started = self.runtime.start_pipeline(
                        retrain=False,
                        mode=str(body.get("stage", "pretrain")),
                        warm_start=True,
                    )
                elif action == "resume":
                    stage = str(body.get("stage", "pretrain"))
                    if stage not in {"pretrain", "posttrain"}:
                        raise ValueError("Ungültige Autosave-Stage.")
                    extra_steps = max(0, int(body.get("extra_steps", 0) or 0))
                    started = self.runtime.start_pipeline(
                        retrain=False,
                        mode=stage,
                        resume=True,
                        extra_steps=extra_steps,
                        reset_optimizer=bool(body.get("reset_optimizer", False)),
                    )
                else:
                    mode = self.runtime.load_ready_or_idle()
                    self._send_json({"ok": True, "mode": mode, "status": self.runtime.status()})
                    return
                self._send_json({"ok": True, "started": started, "status": self.runtime.status()})
                return
            if path == "/api/autosave/load":
                result = self.runtime.load_autosave_model(str(body.get("stage", "pretrain")))
                self._send_json(result)
                return
            if path == "/api/autosave/clear":
                stage = body.get("stage")
                result = self.runtime.clear_autosaves(str(stage) if stage else None)
                self._send_json(result)
                return
            if path == "/api/model/summary":
                self._send_json(self.runtime.model_summary(body.get("patch")))
                return
            if path == "/api/live/build":
                result = self.runtime.trigger_live_build(full=bool(body.get("full", False)))
                self._send_json(result)
                return
            if path == "/api/analysis/run":
                started = self.runtime.start_full_analysis()
                self._send_json(
                    {
                        "ok": True,
                        "started": bool(started),
                        "message": (
                            "Analyse auf allen Daten gestartet."
                            if started
                            else "Es läuft bereits ein Lauf."
                        ),
                        "status": self.runtime.status(),
                    }
                )
                return
            if path == "/api/checkpoints/save":
                result = self.runtime.save_checkpoint(str(body.get("name", "")))
                self._send_json(result)
                return
            if path == "/api/checkpoints/load":
                result = self.runtime.load_checkpoint(str(body.get("name", "")))
                self._send_json(result)
                return
            if path == "/api/generate":
                prompt = str(body.get("prompt", ""))
                max_tokens = int(body.get("max_tokens", 30))
                temperature = float(body.get("temperature", 0.9))
                top_k = int(body.get("top_k", 40))
                seed = int(body.get("seed", 42))
                evaluate_only = bool(body.get("evaluate_only", False))
                use_ctx = body.get("use_training_context")
                result = self.runtime.generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed,
                    evaluate_only=evaluate_only,
                    use_training_context=None if use_ctx is None else bool(use_ctx),
                )
                self._send_json(result)
                return
            if path == "/api/ask":
                question = str(body.get("question", body.get("frage", "")))
                result = self.runtime.ask(
                    question,
                    max_tokens=int(body.get("max_tokens", 80)),
                    temperature=float(body.get("temperature", 0.2)),
                    top_k=int(body.get("top_k", 40)),
                    seed=int(body.get("seed", 42)),
                )
                self._send_json(result)
                return
            if path == "/api/runs/import":
                encoded = str(body.get("zip_base64", ""))
                if not encoded:
                    raise ValueError("zip_base64 fehlt.")
                if "," in encoded and encoded.startswith("data:"):
                    encoded = encoded.split(",", 1)[1]
                raw = base64.b64decode(encoded)
                result = self._import_run_zip(raw)
                self._send_json(result)
                return
            if path == "/api/shutdown":
                self._send_json({"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            self._send_error_json("Not found", status=404)
        except RuntimeError as exc:
            self._send_json(
                {"error": str(exc), "readiness": self.runtime.readiness()},
                status=503,
            )
        except (ValueError, TypeError) as exc:
            self._send_error_json(f"Ungültige Config: {exc}", status=400)
        except Exception:
            self._send_error_json(traceback.format_exc(), status=500)

    # --------------------------------------------------------------- static
    def _serve_root_html(self, filename: str) -> None:
        target = (ROOT / filename).resolve()
        try:
            target.relative_to(ROOT.resolve())
        except ValueError:
            self._send_error_json("Forbidden", status=403)
            return
        if not target.exists() or not target.is_file():
            self._send_error_json(f"{filename} fehlt.", status=404)
            return
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _serve_static(self, relative: str) -> None:
        relative = urllib.parse.unquote(relative)
        target = (STATIC_DIR / relative).resolve()
        try:
            target.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_error_json("Forbidden", status=403)
            return
        if not target.exists() or not target.is_file():
            self._send_error_json("Not found", status=404)
            return
        mime, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        ctype = mime or "application/octet-stream"
        if ctype.startswith("text/") or "javascript" in ctype or ctype in {"application/json", "application/xml"}:
            ctype += "; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # ------------------------------------------------------------- payloads
    def _export_run_zip(self, include_models: bool = False) -> bytes:
        run_dir = self.runtime.run_dir
        allowed_patterns = [
            "config.json",
            "model_meta.json",
            "training_history.json",
            "qa_training_history.json",
            "run_history.json",
            "dataset.json",
            "token_meta.json",
            "qa_meta.json",
            "autosave_*.json",
            "autosave_*.pt",
        ]
        if include_models:
            allowed_patterns.extend(
                [
                    "model_best.pt",
                    "model_last.pt",
                    "model_stage1_best.pt",
                    "model_stage1_last.pt",
                    "model_stage2_best.pt",
                    "model_stage2_last.pt",
                ]
            )
        files: List[Path] = []
        for pattern in allowed_patterns:
            files.extend(sorted(run_dir.glob(pattern)))
        seen = set()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in files:
                if not path.is_file() or path.name in seen:
                    continue
                seen.add(path.name)
                arcname = (run_dir.name + "/" + path.name) if False else path.name
                zf.write(path, arcname=arcname)
        return buf.getvalue()

    def _import_run_zip(self, raw: bytes) -> Dict[str, Any]:
        run_dir = self.runtime.run_dir
        ensure = Path(run_dir)
        ensure.mkdir(parents=True, exist_ok=True)
        allowed_exact = {
            "config.json", "model_meta.json", "training_history.json",
            "qa_training_history.json", "run_history.json", "dataset.json",
            "token_meta.json", "qa_meta.json",
        }
        imported: List[str] = []
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = Path(info.filename).name
                if "/" in info.filename or "\\" in info.filename:
                    # allow one folder prefix but use basename only
                    pass
                is_allowed = (
                    name in allowed_exact
                    or (name.startswith("autosave_") and name.endswith((".json", ".pt")))
                    or (
                        name.startswith("model_")
                        and name.endswith(".pt")
                        and name in {
                            "model_best.pt", "model_last.pt",
                            "model_stage1_best.pt", "model_stage1_last.pt",
                            "model_stage2_best.pt", "model_stage2_last.pt",
                        }
                    )
                )
                if not is_allowed:
                    continue
                data = zf.read(info)
                (ensure / name).write_bytes(data)
                imported.append(name)
        self.runtime.state.log(f"Run-Import: {len(imported)} Dateien importiert.")
        return {"ok": True, "imported": imported}

    def _gpu_payload(self) -> Dict[str, Any]:
        now = time.time()
        if (
            _GPU_CACHE.get("data") is not None
            and now - float(_GPU_CACHE.get("ts", 0.0)) < 1.0
        ):
            cached = dict(_GPU_CACHE["data"])
            cached["updated_at"] = now
            cached["cached"] = True
            return cached
        fallback_gpu = read_gpu_memory()
        info: Dict[str, Any] = {
            "available": False,
            "source": "nvidia-smi",
            "gpus": [],
            "error": None,
            "updated_at": time.time(),
            "fallback": fallback_gpu,
            "torch_cuda": bool(fallback_gpu.get("torch_cuda")),
            "torch_version": fallback_gpu.get("torch_version", ""),
        }
        exe = shutil.which("nvidia-smi")
        if not exe:
            info["error"] = "nvidia-smi nicht gefunden"
            info["cached"] = False
            _GPU_CACHE["ts"] = now
            _GPU_CACHE["data"] = dict(info)
            return info
        fields = [
            "index", "name", "utilization.gpu", "utilization.memory",
            "memory.used", "memory.total", "temperature.gpu",
            "power.draw", "power.limit", "fan.speed",
        ]
        cmd = [
            exe,
            "--query-gpu=" + ",".join(fields),
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=3, check=False
            )
        except Exception as exc:  # noqa: BLE001
            info["error"] = f"nvidia-smi Fehler: {exc}"
            info["cached"] = False
            _GPU_CACHE["ts"] = now
            _GPU_CACHE["data"] = dict(info)
            return info
        if proc.returncode != 0:
            info["error"] = (proc.stderr or proc.stdout or "nvidia-smi fehlgeschlagen").strip()
            info["cached"] = False
            _GPU_CACHE["ts"] = now
            _GPU_CACHE["data"] = dict(info)
            return info
        raw_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        info["raw"] = "\n".join(raw_lines)
        if not raw_lines:
            info["error"] = "nvidia-smi lieferte keine Daten"
            info["cached"] = False
            _GPU_CACHE["ts"] = now
            _GPU_CACHE["data"] = dict(info)
            return info

        def _num(value: str) -> Optional[float]:
            value = value.strip()
            if value in {"", "[N/A]", "N/A", "[Not Supported]"}:
                return None
            try:
                return float(value)
            except ValueError:
                return None

        gpus = []
        for line in raw_lines:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < len(fields):
                continue
            gpus.append(
                {
                    "index": int(_num(parts[0]) or 0),
                    "name": parts[1],
                    "utilization_gpu": _num(parts[2]),
                    "utilization_memory": _num(parts[3]),
                    "memory_used_mb": _num(parts[4]),
                    "memory_total_mb": _num(parts[5]),
                    "temperature_c": _num(parts[6]),
                    "power_draw_w": _num(parts[7]),
                    "power_limit_w": _num(parts[8]),
                    "fan_percent": _num(parts[9]),
                }
            )
        info["gpus"] = gpus
        info["available"] = bool(gpus)
        info["cached"] = False
        _GPU_CACHE["ts"] = now
        _GPU_CACHE["data"] = dict(info)
        return info

    def _dataset_payload(self) -> Dict[str, Any]:
        run_dir = self.runtime.run_dir
        dataset = read_json(run_dir / "dataset.json", default={})
        token_meta = read_json(run_dir / "token_meta.json", default={})
        paragraphs = read_json(run_dir / "paragraphs.json", default=[])
        tokenizer_info: Dict[str, Any] = {}
        try:
            self.runtime.ensure_loaded()
            sample_text = "Also sprach Zarathustra: Der Mensch ist ein Seil, geknüpft zwischen Tier und Übermensch."
            enc = self.runtime.tokenizer.encode(sample_text, add_special_tokens=False)
            tokenizer_info = {
                "vocab_size": self.runtime.tokenizer.get_vocab_size(),
                "sample_text": sample_text,
                "sample_ids": enc.ids[:80],
                "sample_tokens": decode_token_displays(
                    self.runtime.tokenizer, enc.ids[:80]
                ),
            }
        except Exception:
            tokenizer_info = {}
        return {
            "dataset": jsonable(dataset),
            "tokens": jsonable(token_meta),
            "paragraphs_preview": paragraphs[:8],
            "tokenizer": jsonable(tokenizer_info),
        }

    def _training_payload(self) -> Dict[str, Any]:
        run_dir = self.runtime.run_dir
        names = [
            "model_best.pt",
            "model_last.pt",
            "model_stage1_best.pt",
            "model_stage1_last.pt",
            "model_stage2_best.pt",
            "model_stage2_last.pt",
        ]
        return {
            "history": read_json(run_dir / "training_history.json", default={}),
            "qa_history": read_json(run_dir / "qa_training_history.json", default={}),
            "qa": read_json(run_dir / "qa_meta.json", default={}),
            "model_meta": read_json(run_dir / "model_meta.json", default={}),
            "checkpoints": [
                {"name": name, "size": (run_dir / name).stat().st_size}
                for name in names
                if (run_dir / name).exists()
            ],
        }


def run_server(runtime: Runtime, host: str, port: int, open_browser: bool = True) -> None:
    if open_browser:
        allowed, reason = browser_open_capability()
        if not allowed:
            print(f"[zarathustra] Browser wird nicht automatisch geöffnet ({reason}).", flush=True)
            open_browser = False
    if runtime.device.type == "cpu" and shutil.which("nvidia-smi"):
        print(
            "[zarathustra] WARNUNG: nvidia-smi/GPU gefunden, aber PyTorch nutzt CUDA nicht "
            f"(torch={getattr(runtime, 'torch_version', '?')}). Training läuft auf CPU. "
            "Installiere eine CUDA-PyTorch-Version (z. B. passend zu deiner CUDA-Version).",
            flush=True,
        )
    port = _find_free_port(host, port)
    handler = type("BoundAppHandler", (AppHandler,), {"runtime": runtime})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    if host in {"0.0.0.0", "::"}:
        lines = [f"  Lokal:       http://127.0.0.1:{port}/"]
        for lan_ip in _lan_ips():
            lines.append(f"  Netzwerk:    http://{lan_ip}:{port}/")
        public_ip = get_public_ip()
        if public_ip:
            lines.append(f"  Öffentlich:  http://{public_ip}:{port}/  (IP {public_ip})")
            lines.append(
                "               Hinweis: öffentlicher Zugriff braucht ggf. Portfreigabe/Forwarding im Router."
            )
        else:
            lines.append("  Öffentlich:  nicht ermittelbar (offline/Firewall)")
        print(
            "\n[zarathustra] GUI erreichbar:\n"
            + "\n".join(lines)
            + f"\n  (Bind: {host}:{port})\n",
            flush=True,
        )
        url = f"http://127.0.0.1:{port}/"
    else:
        url = f"http://{host}:{port}/"
        print(f"\n[zarathustra] GUI: {url}\n", flush=True)
    if open_browser:
        def _open() -> None:
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_open, daemon=True).start()
    try:
        httpd.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        print("\n[zarathustra] beende Server ...", flush=True)
    finally:
        httpd.server_close()
