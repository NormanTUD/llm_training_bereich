#!/usr/bin/env python3
"""Build a standalone, wordless explainer from a running Zarathustra Lab.

Example:
    python3 make_explainer.py --base-url http://127.0.0.1:8765 \
        --out explainer_real.html
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "zarathustra-explainer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_json(url: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "zarathustra-explainer/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--prompt", default="Der Mensch ist ein Seil,")
    parser.add_argument("--max-tokens", type=int, default=18)
    parser.add_argument("--sample", type=int, default=1600)
    parser.add_argument("--points", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="explainer_real.html")
    parser.add_argument("--template", default="explainer_template.html")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    layers_resp = get_json(f"{base}/api/voronoi/layers")
    layer_metas = layers_resp.get("layers") or []
    if not layer_metas:
        raise SystemExit(
            "Keine Voronoi-Layer. Trainiere zuerst einen Lauf mit Voronoi oder "
            "starte einen Live-Build."
        )
    k = int(layer_metas[0].get("k", 64))
    layers_resp = get_json(f"{base}/api/voronoi/layers?k={k}")
    layer_metas = layers_resp.get("layers") or layer_metas

    gen = post_json(
        f"{base}/api/generate",
        {
            "prompt": args.prompt,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "seed": args.seed,
        },
    )
    if not gen.get("voronoi", {}).get("layers"):
        raise SystemExit(
            "Die Generierung enthält keine Voronoi-Daten. Prüfe, ob der aktive "
            "Lauf Voronoi-Kerne besitzt."
        )

    rng = random.Random(args.seed)
    layers_data = []
    for meta in layer_metas:
        layer = int(meta["layer"])
        payload = get_json(
            f"{base}/api/voronoi/layer?layer={layer}&k={k}&sample={args.sample}&pca_dims=2"
        )
        points = payload.get("points") or []
        if len(points) > args.points:
            points = rng.sample(points, args.points)
        layers_data.append(
            {
                "layer": layer,
                "k": int(payload.get("k", k)),
                "points": [
                    {
                        "x": float(p["x"]),
                        "y": float(p["y"]),
                        "cluster_id": int(p.get("cluster_id", 0)),
                        "cell_fraction": float(p.get("cell_fraction", 0.0)),
                        "token": p.get("token", ""),
                    }
                    for p in points
                ],
                "cells": [
                    {
                        "cluster_id": int(c["cluster_id"]),
                        "center": [float(c["center"][0]), float(c["center"][1])],
                        "count": int(c.get("count", 0)),
                        "fraction": float(c.get("fraction", 0.0)),
                        "radius_q95": float(c.get("radius_q95", 0.0)),
                    }
                    for c in payload.get("cells", [])
                ],
                "explained": payload.get("pca_explained", []),
                "exact": payload.get("exact_calibration", {}),
            }
        )

    trajectory = []
    for token in gen.get("tokens", []):
        per_layer = {}
        for meta in layer_metas:
            layer = int(meta["layer"])
            item = token.get("voronoi", {}).get(f"residual:L{layer}")
            if not item:
                continue
            exact = item.get("exact") or {}
            coarse = item.get("coarse") or {}
            pca = item.get("pca") or [0.0, 0.0]
            seed_pca = exact.get("seed_pca") or [0.0, 0.0]
            per_layer[str(layer)] = {
                "x": float(pca[0]),
                "y": float(pca[1]),
                "p_nn": exact.get("nn_percentile"),
                "d_nn": exact.get("d_nn"),
                "cluster": coarse.get("cluster_id"),
                "cell_fraction": coarse.get("cell_fraction"),
                "seed_x": float(seed_pca[0]),
                "seed_y": float(seed_pca[1]),
            }
        trajectory.append(
            {
                "token": token.get("display") or token.get("token") or "",
                "kind": token.get("kind") or "",
                "perLayer": per_layer,
            }
        )

    data = {
        "prompt": args.prompt,
        "source": gen.get("scoring_source") or layers_resp.get("source") or "?",
        "k": k,
        "layers": layers_data,
        "trajectory": trajectory,
    }
    template = Path(args.template).read_text(encoding="utf-8")
    html = template.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    out = Path(args.out)
    out.write_text(html, encoding="utf-8")
    print(
        f"Explainer geschrieben: {out} "
        f"({out.stat().st_size / 1024:.1f} KiB, {len(layers_data)} Layer, "
        f"{len(trajectory)} Tokens)."
    )


if __name__ == "__main__":
    main()
