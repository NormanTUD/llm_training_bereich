from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

from .config import CONFIG_REVISION, Config
from .pipeline import Runtime, State
from .server import run_server
from .utils import ensure_dir, read_json, write_json


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zarathustra",
        description=(
            "Mini-LLM auf Zarathustra trainieren und den Feature-Space pro Layer "
            "mit Grid/Voronoi-Clustern und Novelty-Metriken sichtbar machen."
        ),
    )
    p.add_argument("--config", type=str, default=None, help="Pfad zu einer config.json")
    p.add_argument("--run-dir", type=str, default=None, help="Artefaktverzeichnis")
    p.add_argument("--host", type=str, default=None, help="Server-Host (default 0.0.0.0 = im Netzwerk erreichbar)")
    p.add_argument("--port", type=int, default=None, help="Server-Port (default 8765)")
    p.add_argument("--no-browser", action="store_true", help="Browser nicht automatisch oeffnen")
    p.add_argument("--no-server", action="store_true", help="Nur Pipeline ausfuehren, keinen Server starten")
    p.add_argument("--train", action="store_true", help="Pre-Training (Text) direkt beim Start beginnen")
    p.add_argument("--pretrain", action="store_true", help="Pre-Training (Text) starten/neu trainieren")
    p.add_argument("--posttrain", action="store_true", help="Post-Training (Fragen/Antworten) manuell starten")
    p.add_argument("--no-train", action="store_true", help="Nur vorhandene Artefakte laden, nicht trainieren")
    p.add_argument("--retrain", action="store_true", help="Pre-Training neu trainieren (impliziert --train)")
    p.add_argument("--refresh-data", action="store_true", help="Text erneut herunterladen/bereinigen")
    p.add_argument("--quick", action="store_true", help="Kleiner Smoke-Test-Modus")
    p.add_argument("--max-chars", type=int, default=None, help="Text auf N Zeichen begrenzen (0=alles)")
    p.add_argument("--val-fraction", type=float, default=None, help="Validierungsanteil, z.B. 0.08")
    p.add_argument("--split-mode", choices=["contiguous", "random", "none"], default=None)
    p.add_argument("--steps", type=int, default=None, help="Trainingsschritte Stufe 1 (Text)")
    p.add_argument("--qa-steps", type=int, default=None, help="Trainingsschritte Stufe 2 (Fragen/Antworten)")
    p.add_argument("--ask", nargs="?", const="__interactive__", default=None, help="Frage an das trainierte Modell stellen (ohne Text: interaktiv)")
    p.add_argument("--ask-max-tokens", type=int, default=80, help="Maximale Antwort-Tokens bei --ask")
    p.add_argument("--ask-temperature", type=float, default=0.2, help="Temperatur bei --ask")
    p.add_argument("--batch-size", type=int, default=None, help="Trainings-Batchsize")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default=None)
    p.add_argument("--context-length", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--n-bins", type=int, default=None, help="Grid-Bins pro Dimension / Cluster-Parameter")
    p.add_argument("--grid-mode", choices=["full", "pca", "pq", "kmeans"], default=None)
    p.add_argument("--spaces", type=str, default=None, help="z.B. residual,attention,mlp,logits")
    p.add_argument("--print-config", action="store_true", help="aufgeloeste Config ausgeben und beenden")
    return p


def apply_args(config: Config, args: argparse.Namespace) -> Config:
    if args.run_dir is not None:
        config.data.run_dir = args.run_dir
    if args.quick:
        config.apply_quick()
    if args.host is not None:
        config.server.host = args.host
    if args.port is not None:
        config.server.port = args.port
    if args.no_browser:
        config.server.open_browser = False
    if args.max_chars is not None:
        config.data.max_chars = args.max_chars
    if args.val_fraction is not None:
        config.data.val_fraction = args.val_fraction
    if args.split_mode is not None:
        config.data.split_mode = args.split_mode
    if args.steps is not None:
        config.train.max_steps = args.steps
    if args.qa_steps is not None:
        config.train.qa_max_steps = args.qa_steps
    if args.batch_size is not None:
        config.train.batch_size = args.batch_size
    if args.device is not None:
        config.train.device = args.device
    if args.context_length is not None:
        config.model.context_length = args.context_length
    if args.d_model is not None:
        config.model.d_model = args.d_model
    if args.n_layers is not None:
        config.model.n_layers = args.n_layers
    if args.n_heads is not None:
        config.model.n_heads = args.n_heads
    if args.vocab_size is not None:
        config.tokenizer.vocab_size = args.vocab_size
    if args.n_bins is not None:
        config.clustering.n_bins = args.n_bins
    if args.grid_mode is not None:
        config.clustering.grid_mode = args.grid_mode
    if args.spaces is not None:
        config.activations.spaces = [s.strip() for s in args.spaces.split(",") if s.strip()]
    return config.validate()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.config:
        config = Config.load(args.config)
    else:
        base = Config()
        run_dir = Path(args.run_dir) if args.run_dir else Path(base.data.run_dir)
        cfg_path = run_dir / "config.json"
        config = base
        if cfg_path.exists():
            raw = read_json(cfg_path, default={})
            if raw.get("_revision") == CONFIG_REVISION:
                config = Config.load(cfg_path)
            else:
                print(
                    "[zarathustra] Vorhandene config.json hat eine aeltere Revision; "
                    "nutze die neuen Defaults. Alte Einstellungen ggf. per --config laden."
                )
    config = apply_args(config, args)
    ensure_dir(config.data.run_dir)
    config.save(Path(config.data.run_dir) / "config.json")

    if args.print_config:
        print(json.dumps(config.to_dict(), indent=2, ensure_ascii=False))
        return 0

    state = State()
    state.log_path = Path(config.data.run_dir) / "pipeline.log"
    runtime = Runtime(config, state)

    print(
        "\n"
        "  Zarathustra Feature Space Lab\n"
        "  -----------------------------\n"
        f"  Run-Dir: {config.data.run_dir}\n"
        f"  Device:  {runtime.device}\n"
        f"  Modell:  {config.model.n_layers} Layer, d_model={config.model.d_model}, "
        f"ctx={config.model.context_length}\n"
        f"  Cluster: {config.clustering.grid_mode}, n_bins={config.clustering.n_bins}\n"
        f"  Val:     {config.data.val_fraction:.1%} ({config.data.split_mode})\n"
        "\n",
        flush=True,
    )

    if args.ask is not None:
        try:
            runtime.ensure_model_loaded()

            def _ask_one(question: str) -> None:
                res = runtime.ask(
                    question,
                    max_tokens=args.ask_max_tokens,
                    temperature=args.ask_temperature,
                )
                print(f"\nFrage: {res['question']}\nAntwort: {res['answer']}\n", flush=True)

            if args.ask == "__interactive__":
                print("Fragen an das Modell (exit/quit beendet):", flush=True)
                while True:
                    try:
                        question = input("Frage> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print()
                        break
                    if not question:
                        continue
                    if question.lower() in {"exit", "quit", "q"}:
                        break
                    try:
                        _ask_one(question)
                    except Exception as exc:  # noqa: BLE001
                        print(f"Fehler: {exc}", file=sys.stderr, flush=True)
            else:
                _ask_one(str(args.ask))
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"[zarathustra] Frage fehlgeschlagen: {exc}", file=sys.stderr)
            return 1

    started_training = False
    if args.no_train:
        mode = runtime.load_ready_or_idle()
        print(f"[zarathustra] Kein Training gestartet (Modus: {mode}).")
    elif args.posttrain:
        runtime.start_pipeline(retrain=True, mode="posttrain")
        started_training = True
        print("[zarathustra] Post-Training (Fragen/Antworten) gestartet.")
    elif args.train or args.retrain or args.pretrain:
        runtime.start_pipeline(
            retrain=args.retrain or args.pretrain,
            refresh_data=args.refresh_data,
            mode="pretrain",
        )
        started_training = True
        print("[zarathustra] Pre-Training (Text) gestartet (explizit per CLI).")
    else:
        mode = runtime.load_ready_or_idle()
        print(
            f"[zarathustra] Kein Auto-Training (Modus: {mode}). "
            "Starte das Training in der GUI über „Training starten“."
        )

    if args.no_server:
        if not started_training:
            print("[zarathustra] Bereit (kein Training gestartet).")
            return 0
        while runtime.is_running() or (not runtime.ready and state.error is None):
            time.sleep(0.5)
        if state.error:
            print(state.error, file=sys.stderr)
            return 1
        print("[zarathustra] Pipeline fertig.")
        return 0

    run_server(
        runtime,
        config.server.host,
        config.server.port,
        open_browser=config.server.open_browser and not args.no_browser,
    )
    return 0
