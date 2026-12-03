#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


TENSOR_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "ffn1", "ffn2"]
PREC_ORDER = [
    "w4",
    "w8",
    "fp4",
    "fp8",
    "fp16",
    "fp32",
]


def _read_policy(path: Path) -> Dict[str, Dict[str, Dict[str, str]]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _to_matrix(policy: Dict[str, Dict[str, Dict[str, str]]]) -> (np.ndarray, List[str]):
    layers = sorted(policy.keys(), key=lambda s: (len(s), s))
    mat = np.full((len(layers), len(TENSOR_ORDER)), fill_value=-1, dtype=int)
    for i, layer in enumerate(layers):
        ops = policy.get(layer, {}) or {}
        for j, t in enumerate(TENSOR_ORDER):
            ent = ops.get(t) or {}
            w = (ent.get("w") or ent.get("weight_prec") or "").lower()
            try:
                mat[i, j] = PREC_ORDER.index(w)
            except ValueError:
                mat[i, j] = -1
    return mat, layers


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot policy heatmap (layer x tensor)")
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", type=str, default=None)
    args = ap.parse_args()

    pol = _read_policy(args.policy)
    mat, layers = _to_matrix(pol)
    # Build colormap and tick labels
    cmap = plt.get_cmap("viridis", len(PREC_ORDER) + 1)
    display = np.copy(mat)
    display[display < 0] = len(PREC_ORDER)  # map unknown to last color

    plt.figure(figsize=(max(6, len(TENSOR_ORDER) * 0.8), max(6, len(layers) * 0.18)))
    im = plt.imshow(display, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=len(PREC_ORDER))
    plt.yticks(range(len(layers)), layers, fontsize=6)
    plt.xticks(range(len(TENSOR_ORDER)), [t.upper().replace("_", "") for t in TENSOR_ORDER], rotation=0)
    plt.colorbar(im, ticks=range(len(PREC_ORDER) + 1), fraction=0.025, pad=0.02)
    cbar = plt.gcf().axes[-1]
    cbar.set_yticklabels(PREC_ORDER + ["unknown"])
    if args.title:
        plt.title(args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=250)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

