#!/usr/bin/env python3
"""Erzeugt 10000 Fragen/Antworten aus zufälligen Zarathustra-Absätzen."""

from __future__ import annotations

import argparse
from pathlib import Path

from zarathustra_lab.qa import generate_qa_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="data/zarathustra.txt")
    parser.add_argument("--out", default="data/qa.jsonl")
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    meta = generate_qa_dataset(
        Path(args.text),
        Path(args.out),
        count=args.count,
        seed=args.seed,
    )
    print(meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
