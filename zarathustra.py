#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "torch>=2.4,<3",
#   "numpy>=1.26,<3",
#   "tokenizers>=0.15,<1",
# ]
# ///
"""Zarathustra Feature Space Lab.

Run with plain Python 3:

    python3 zarathustra.py

The script re-executes itself through ``uv run`` so that the inline
dependencies above are installed into an isolated, cached environment.
Set ``ZARA_NO_BOOTSTRAP=1`` to stay in the current interpreter.
"""

from __future__ import annotations

import os
import shutil
import sys


def _bootstrap() -> None:
    if os.environ.get("ZARA_UV") == "1":
        return
    if os.environ.get("ZARA_NO_BOOTSTRAP") == "1":
        return
    if "--no-bootstrap" in sys.argv:
        sys.argv.remove("--no-bootstrap")
        return

    uv = shutil.which("uv")
    if not uv:
        sys.stderr.write(
            "\n[zarathustra] 'uv' wurde nicht gefunden.\n"
            "Installiere uv mit:\n"
            "  curl -LsSf https://astral.sh/uv/install.sh | sh\n"
            "oder starte mit: ZARA_NO_BOOTSTRAP=1 python3 zarathustra.py "
            "(dann muessen torch, numpy und tokenizers bereits installiert sein).\n\n"
        )
        raise SystemExit(1)

    env = os.environ.copy()
    env["ZARA_UV"] = "1"
    if "UV_TORCH_BACKEND" not in env:
        env["UV_TORCH_BACKEND"] = os.environ.get(
            "ZARA_TORCH_BACKEND",
            "auto" if shutil.which("nvidia-smi") else "cpu",
        )

    script = os.path.abspath(__file__)
    cmd = [uv, "run", "--python", "3.12", "--no-project", script, *sys.argv[1:]]
    os.execvpe(uv, cmd, env)


if __name__ == "__main__":
    _bootstrap()
    from zarathustra_lab.cli import main

    main()
