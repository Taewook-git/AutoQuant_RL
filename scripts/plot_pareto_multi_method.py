#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def _read_table(table: Path, backend: str, model_filter: str | None = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with table.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if backend and row.get("backend") != backend:
                continue
            if model_filter and model_filter not in row.get("model", ""):
                continue
            rows.append(row)
    return rows


def _to_float(s: str) -> float | None:
    try:
        return float(s)
    except Exception:
        return None


def _pareto(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    pts = sorted(points, key=lambda p: p[0])  # by latency
    best = -1e18
    out: List[Tuple[float, float]] = []
    for lat, acc in pts:
        if acc >= best:
            out.append((lat, acc))
            best = acc
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot multi-method Pareto curves from paper_main_table.csv")
    ap.add_argument("--table", type=Path, default=Path("outputs/paper_main_table.csv"))
    ap.add_argument("--backend", type=str, choices=["gpu", "cpu"], required=True)
    ap.add_argument("--out", type=Path, default=Path("LaTeX/figs/pareto_multi_method.png"))
    ap.add_argument("--model-filter", type=str, default=None, help="Substring to filter models (optional)")
    args = ap.parse_args()

    rows = _read_table(args.table, backend=args.backend, model_filter=args.model_filter)
    if not rows:
        print("No rows to plot.")
        return

    # Group by method
    by_method: Dict[str, List[Tuple[float, float, str]]] = {}
    for r in rows:
        m = r.get("method", "unknown")
        lat = _to_float(r.get("latency_ms", ""))
        acc = _to_float(r.get("top1_pct", ""))
        if lat is None or acc is None:
            continue
        by_method.setdefault(m, []).append((lat, acc, r.get("model", "")))

    # Color map for consistent styling
    palette = {
        "AutoQuant": "tab:orange",
        "HAWQ-V2": "tab:blue",
        "SmoothQuant": "tab:green",
        "AWQ": "tab:purple",
        "Uniform": "tab:red",
    }

    plt.figure(figsize=(6.5, 4.2))
    for method, pts in sorted(by_method.items(), key=lambda kv: kv[0]):
        color = palette.get(method, None)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        plt.scatter(xs, ys, s=16, alpha=0.85, label=method, color=color)
        pr = _pareto([(p[0], p[1]) for p in pts])
        if len(pr) >= 2:
            px, py = zip(*pr)
            plt.plot(px, py, "-o", ms=3.2, lw=1.0, color=color)

    plt.xlabel("Latency (ms)")
    plt.ylabel("ImageNet-1k Top-1 (%)")
    title = f"{args.backend.upper()} Pareto"
    if args.model_filter:
        title += f" — {args.model_filter}"
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=250)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
