#!/usr/bin/env python3
"""Erzeugt 20000 Fragen/Antworten aus zufälligen Nietzsche-Absätzen."""

from __future__ import annotations

import argparse
from pathlib import Path

from zarathustra_lab.config import Config
from zarathustra_lab.data import build_combined_corpus
from zarathustra_lab.qa import generate_qa_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default=None, help="Textdatei (default: alle Nietzsche-Werke kombiniert)")
    parser.add_argument("--out", default="data/qa.jsonl")
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.text:
        text_path = Path(args.text)
    else:
        cfg = Config()
        primary = Path(cfg.data.text_path).read_text(encoding="utf-8")
        combined = build_combined_corpus(cfg, primary)
        text_path = Path(cfg.data.combined_text_path)
        text_path.write_text(combined, encoding="utf-8")
    meta = generate_qa_dataset(
        text_path,
        Path(args.out),
        count=args.count,
        seed=args.seed,
    )
    print(meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
