#!/usr/bin/env python3
"""Aggregate the shipped experiment artifacts into the tables/figures used in the report.

Inputs (all included in this repository, no GPU needed):
  results/search_logs/*.log        REINFORCE search logs (24 models x 2 backends)
  results/paper_main_table.csv     zero-shot ImageNet-1k results of 240 (model, backend, policy) runs
  results/policy_metrics.csv       measured/predicted latency, BitOps and size per policy
  outputs/policies/**              learned AutoQuant policies and baseline policies

Outputs:
  results/summary/search_curves.csv          per-update reward trace of every search run
  results/summary/search_summary.csv         per-run summary (first/last-10 reward, Top-K winner)
  results/summary/delta_top1_by_method.csv   median dTop-1 vs FP32 with bootstrap 95% CI (over models)
  results/summary/policy_composition.csv     share of each weight precision in the learned policies
  results/summary/lut_precision_ratio.csv    operator LUT latency of each precision relative to FP32
  results/summary/model_overview.csv         FP32 scale of the model zoo per family
  report/figures/learning_curve_clip_vit_b16.png
  report/figures/delta_top1_ci.png

Usage:  python scripts/analyze_results.py
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "search_logs"
SUMMARY_DIR = ROOT / "results" / "summary"
FIG_DIR = ROOT / "report" / "figures"

METHOD_LABEL = {
    "fp32": "Full-Precision",
    "smoothquant": "Uniform-W8",
    "awq": "Uniform-W4",
    "hawq": "Evolutionary",
    "autoquant": "AutoQuant",
}
# Fixed categorical colors (entity -> color); validated with the dataviz palette checker.
METHOD_COLOR = {"AutoQuant": "#257de0", "Evolutionary": "#f47230", "Uniform-W8": "#00b894", "Uniform-W4": "#f2a600"}

WINDOW_RE = re.compile(
    r"Window (\d+) \[.*?\]: reward=(-?[\d.]+), acc=([\d.]+), latency=([\d.]+)ms, "
    r"acc_diff=([\d.]+), latency_ratio=([\d.]+), bitops_ratio=([\d.]+)"
)
WINNER_RE = re.compile(r"Top-K winner: reward=(-?[\d.]+) \| acc=([\d.]+) .*?bitops_ratio=([\d.]+)")
CAND_RE = re.compile(r"Top-K\[uniq .*?\] reward=(-?[\d.]+)")


def parse_search_logs():
    curves, summary = [], []
    for path in sorted(LOG_DIR.glob("*.log")):
        stem = path.stem  # <family>_<model>_<backend>
        backend = stem.rsplit("_", 1)[1]
        run = stem.rsplit("_", 1)[0]
        text = path.read_text(encoding="utf-8", errors="replace")
        rows = [(int(m[1]), float(m[2]), float(m[3]), float(m[6]), float(m[7])) for m in WINDOW_RE.finditer(text)]
        if not rows:
            continue
        for update, reward, acc, lat_ratio, bitops_ratio in rows:
            curves.append([run, backend, update, reward, acc, lat_ratio, bitops_ratio])
        rewards = np.array([r[1] for r in rows])
        winner = WINNER_RE.search(text)
        cands = [float(m[1]) for m in CAND_RE.finditer(text)]
        summary.append(
            {
                "run": run,
                "backend": backend,
                "updates": len(rows),
                "reward_first10": float(rewards[:10].mean()),
                "reward_last10": float(rewards[-10:].mean()),
                "reward_gain": float(rewards[-10:].mean() - rewards[:10].mean()),
                "topk_candidates": len(cands),
                "topk_mean_reward": float(np.mean(cands)) if cands else float("nan"),
                "topk_winner_reward": float(winner[1]) if winner else float("nan"),
                "topk_winner_acc": float(winner[2]) if winner else float("nan"),
                "topk_winner_bitops_ratio": float(winner[3]) if winner else float("nan"),
            }
        )
    return curves, summary


def bootstrap_ci(values, stat=np.median, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = stat(values[idx], axis=1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def delta_top1_table():
    top1 = {}
    with (ROOT / "results" / "paper_main_table.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = re.match(r"(.+)_(cpu|gpu)_(\w+)$", row["model"])
            value = row.get("evaluation_summary.zero_shot.imagenet1k.top1", "")
            if m and value not in ("", None):
                top1[(m[1], m[2], m[3])] = float(value)
    metrics = {}
    with (ROOT / "results" / "policy_metrics.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            metrics[(f"{row['family']}_{row['model']}", row["backend"], row["method"])] = row

    scale = 100.0 if max(top1.values()) <= 1.0 else 1.0
    per_method = defaultdict(lambda: defaultdict(list))
    for (model, backend, method), value in top1.items():
        base = top1.get((model, backend, "fp32"))
        if method == "fp32" or base is None:
            continue
        row = metrics.get((model, backend, method))
        base_row = metrics.get((model, backend, "fp32"))
        bucket = per_method[(backend, method)]
        bucket["delta_top1"].append((value - base) * scale)
        if row and base_row:
            try:
                bucket["bitops_ratio"].append(float(row["bitops"]) / float(base_row["bitops"]))
                bucket["size_ratio"].append(float(row["model_size_mb"]) / float(base_row["model_size_mb"]))
                bucket["speedup"].append(
                    float(base_row["measured_latency_ms_total"]) / float(row["measured_latency_ms_total"])
                )
            except (ValueError, ZeroDivisionError, KeyError):
                pass
    out = []
    for backend in ("gpu", "cpu"):
        for method in ("autoquant", "hawq", "smoothquant", "awq"):
            bucket = per_method[(backend, method)]
            deltas = bucket["delta_top1"]
            lo, hi = bootstrap_ci(deltas)
            out.append(
                {
                    "backend": backend,
                    "method": METHOD_LABEL[method],
                    "n_models": len(deltas),
                    "median_delta_top1": float(np.median(deltas)),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "mean_delta_top1": float(np.mean(deltas)),
                    "worst_delta_top1": float(np.min(deltas)),
                    "median_speedup": float(np.median(bucket["speedup"])) if bucket["speedup"] else float("nan"),
                    "median_size_ratio": float(np.median(bucket["size_ratio"])) if bucket["size_ratio"] else float("nan"),
                    "median_bitops_ratio": (
                        float(np.median(bucket["bitops_ratio"])) if bucket["bitops_ratio"] else float("nan")
                    ),
                }
            )
    return out


def policy_composition():
    rows = []
    for path in sorted((ROOT / "outputs" / "policies").glob("*/*/*_autoquant.json")):
        backend = path.stem.split("_")[0]
        policy = json.loads(path.read_text(encoding="utf-8"))
        counts = Counter(entry["w"] for modules in policy.values() for entry in modules.values())
        total = sum(counts.values())
        row = {"family": path.parts[-3], "model": path.parts[-2], "backend": backend, "tensors": total}
        for prec in ("fp32", "fp16", "fp8", "fp4", "w8", "w4"):
            row[f"frac_{prec}"] = counts.get(prec, 0) / total
        rows.append(row)
    return rows


def _load_eval_tables():
    """Return (top1, retrieval, metrics) keyed by (family_model, backend, method)."""
    top1, extra = {}, {}
    with (ROOT / "results" / "paper_main_table.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = re.match(r"(.+)_(cpu|gpu)_(\w+)$", row["model"])
            if not m:
                continue
            key = (m[1], m[2], m[3])
            value = row.get("evaluation_summary.zero_shot.imagenet1k.top1", "")
            if value not in ("", None):
                top1[key] = float(value)
            extra[key] = row
    metrics = {}
    with (ROOT / "results" / "policy_metrics.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            metrics[(f"{row['family']}_{row['model']}", row["backend"], row["method"])] = row
    return top1, extra, metrics


def per_model_table(search_summary):
    """One row per (model, backend): FP32 Top-1, per-method deltas / speedups / ratios, search summary."""
    top1, _extra, metrics = _load_eval_tables()
    scale = 100.0 if max(top1.values()) <= 1.0 else 1.0
    search = {(s["run"], s["backend"]): s for s in search_summary}
    family_order = {"clip": 0, "siglip": 1, "siglip2": 2}
    models = sorted(
        {(row["family"], row["model"]) for row in metrics.values()}, key=lambda fm: (family_order.get(fm[0], 9), fm[1])
    )
    rows = []
    for family, model in models:
        name = f"{family}_{model}"
        for backend in ("gpu", "cpu"):
            base = metrics.get((name, backend, "fp32"))
            base_top1 = top1.get((name, backend, "fp32"))
            if base is None or base_top1 is None:
                continue
            row = {
                "family": family,
                "model": model,
                "backend": backend,
                "fp32_top1": base_top1 * scale,
                "fp32_latency_ms": float(base["measured_latency_ms_total"]),
                "fp32_size_mb": float(base["model_size_mb"]),
            }
            for method in ("smoothquant", "awq", "hawq", "autoquant"):
                met = metrics.get((name, backend, method))
                value = top1.get((name, backend, method))
                tag = {"smoothquant": "w8", "awq": "w4", "hawq": "evo", "autoquant": "aq"}[method]
                row[f"dtop1_{tag}"] = (value - base_top1) * scale if value is not None else float("nan")
                if met:
                    row[f"speedup_{tag}"] = float(base["measured_latency_ms_total"]) / float(met["measured_latency_ms_total"])
                    row[f"bitops_{tag}"] = float(met["bitops"]) / float(base["bitops"])
                    row[f"size_{tag}"] = float(met["model_size_mb"]) / float(base["model_size_mb"])
            s = search.get((f"{family}_{name}", backend))
            if s:
                row.update(
                    {
                        "search_updates": s["updates"],
                        "search_reward_first10": s["reward_first10"],
                        "search_reward_last10": s["reward_last10"],
                        "search_topk_winner_reward": s["topk_winner_reward"],
                        "search_topk_winner_acc": s["topk_winner_acc"],
                        "search_topk_winner_bitops": s["topk_winner_bitops_ratio"],
                    }
                )
            rows.append(row)
    return rows


def predictor_and_tower_stats():
    """LUT-predicted vs measured latency agreement and measured text-tower share."""
    _top1, _extra, metrics = _load_eval_tables()
    pred_rows, tower_rows = [], []
    for backend in ("gpu", "cpu"):
        rows = [r for (_, be, _), r in metrics.items() if be == backend]
        pred = np.array([float(r["pred_latency_ms_total"]) for r in rows])
        meas = np.array([float(r["measured_latency_ms_total"]) for r in rows])
        pred_rows.append(
            {
                "backend": backend,
                "n": len(rows),
                "pearson_r": float(np.corrcoef(pred, meas)[0, 1]),
                "median_measured_over_predicted": float(np.median(meas / pred)),
            }
        )
        for method in ("fp32", "smoothquant", "awq", "hawq", "autoquant"):
            sel = [r for (_, be, me), r in metrics.items() if be == backend and me == method]
            text = np.array([float(r["measured_latency_ms_text"]) for r in sel])
            image = np.array([float(r["measured_latency_ms_image"]) for r in sel])
            share = text / (text + image)
            base = {n: r for (n, be, me), r in metrics.items() if be == backend and me == "fp32"}
            names = [n for (n, be, me) in metrics if be == backend and me == method]
            text_sp = [float(base[n]["measured_latency_ms_text"]) / float(metrics[(n, backend, method)]["measured_latency_ms_text"]) for n in names]
            image_sp = [float(base[n]["measured_latency_ms_image"]) / float(metrics[(n, backend, method)]["measured_latency_ms_image"]) for n in names]
            tower_rows.append(
                {
                    "backend": backend,
                    "method": METHOD_LABEL[method],
                    "n": len(sel),
                    "text_share_mean": float(share.mean()),
                    "text_share_median": float(np.median(share)),
                    "text_share_max": float(share.max()),
                    "text_speedup_median": float(np.median(text_sp)),
                    "image_speedup_median": float(np.median(image_sp)),
                }
            )
    return pred_rows, tower_rows


_BITS = {"fp32": 32, "fp16": 16, "fp8": 8, "fp4": 4, "w8": 8, "w4": 4}


def policy_bits_breakdown():
    """Average weight bits of the learned AutoQuant policies by module, tower and depth third."""
    acc = defaultdict(list)
    for path in sorted((ROOT / "outputs" / "policies").glob("*/*/*_autoquant.json")):
        backend = path.stem.split("_")[0]
        policy = json.loads(path.read_text(encoding="utf-8"))
        depth = defaultdict(int)
        for layer in policy:
            tower, idx = layer.rsplit("_layer_", 1)
            depth[tower] = max(depth[tower], int(idx) + 1)
        for layer, modules in policy.items():
            tower, idx = layer.rsplit("_layer_", 1)
            third = ("front", "middle", "back")[min(2, int(3 * int(idx) / depth[tower]))]
            for module, entry in modules.items():
                bits = _BITS[entry["w"]]
                acc[(backend, "module", module)].append(bits)
                acc[(backend, "tower", tower)].append(bits)
                acc[(backend, "depth", f"{tower}_{third}")].append(bits)
                acc[(backend, "all", "all")].append(bits)
    return [
        {"backend": be, "group_type": gt, "group": g, "avg_bits": float(np.mean(v)), "tensors": len(v)}
        for (be, gt, g), v in sorted(acc.items())
    ]


def lut_precision_ratios():
    """Operator-level LUT latency of each menu precision relative to FP32 (same op, shape and activation)."""
    rows = []
    for backend, name, menu in (
        ("gpu", "gpu_bnb.json", ("fp16", "fp8", "fp4")),
        ("cpu", "cpu_openvino.json", ("w8", "w4")),
    ):
        lut = json.loads((ROOT / "latency_lut" / "luts" / name).read_text(encoding="utf-8"))
        groups = defaultdict(dict)
        for entry in lut["entries"]:
            key = (entry["op"], tuple(entry["shape"]), tuple(entry["gemm"]), entry["a_prec"])
            groups[key][entry["w_prec"]] = float(entry["latency_ms"])
        for prec in menu:
            ratio = np.array([g[prec] / g["fp32"] for g in groups.values() if prec in g and "fp32" in g])
            rows.append(
                {
                    "backend": backend,
                    "precision": prec,
                    "bits_ratio": _BITS[prec] / 32.0,
                    "n_shapes": int(len(ratio)),
                    "median_latency_ratio": float(np.median(ratio)),
                    "p10_latency_ratio": float(np.percentile(ratio, 10)),
                    "p90_latency_ratio": float(np.percentile(ratio, 90)),
                    "frac_faster_than_fp32": float(np.mean(ratio < 1.0)),
                }
            )
    return rows


def model_overview(per_model, comp):
    """FP32 scale of the model zoo per family: searched tensors, weight size, measured latency, Top-1."""
    tensors = {(c["family"], c["model"]): c["tensors"] for c in comp}
    rows = []
    for family in ("clip", "siglip", "siglip2", "all"):
        sel = [r for r in per_model if family in ("all", r["family"])]
        gpu = [r for r in sel if r["backend"] == "gpu"]
        cpu = [r for r in sel if r["backend"] == "cpu"]
        count = [tensors[(r["family"], r["model"])] for r in gpu]
        row = {"family": family, "n_models": len(gpu), "tensors_min": min(count), "tensors_max": max(count)}
        for tag, group, key in (
            ("fp32_size_mb", gpu, "fp32_size_mb"),
            ("gpu_latency_ms", gpu, "fp32_latency_ms"),
            ("cpu_latency_ms", cpu, "fp32_latency_ms"),
            ("fp32_top1", gpu, "fp32_top1"),
        ):
            values = [float(r[key]) for r in group]
            row[f"{tag}_min"], row[f"{tag}_max"] = min(values), max(values)
        rows.append(row)
    return rows


def make_scatter_figures():
    """Top-1 vs measured latency / BitOps and predicted vs measured latency, from the shipped CSVs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401  (NullFormatter for log-axis minor ticks)

    top1, _extra, metrics = _load_eval_tables()
    scale = 100.0 if max(top1.values()) <= 1.0 else 1.0
    colors = dict(METHOD_COLOR, **{"Full-Precision": "#7f7f7f"})
    order = ["fp32", "smoothquant", "hawq", "autoquant", "awq"]
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for col, backend in enumerate(("gpu", "cpu")):
        for row, (xkey, xlabel) in enumerate((("measured_latency_ms_total", "measured latency (ms, log)"), ("bitops", "BitOps (log)"))):
            ax = axes[row][col]
            for method in order:
                xs, ys = [], []
                for (name, be, me), r in metrics.items():
                    if be == backend and me == method and (name, be, me) in top1:
                        xs.append(float(r[xkey]))
                        ys.append(top1[(name, be, me)] * scale)
                ax.scatter(xs, ys, s=26, color=colors[METHOD_LABEL[method]], edgecolors="white", linewidths=0.6, label=METHOD_LABEL[method])
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{backend.upper()}: Top-1 vs {'latency' if row == 0 else 'BitOps'}", loc="left", color=ink, fontsize=11)
            ax.set_xlabel(xlabel, color=muted)
            ax.set_ylabel("ImageNet-1k Top-1 (%)", color=muted)
            ax.grid(color=grid, linewidth=0.7)
            ax.tick_params(colors=muted)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "scatter_top1_vs_latency_bitops.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, backend in zip(axes, ("gpu", "cpu")):
        lo, hi = float("inf"), 0.0
        for method in order:
            xs = [float(r["pred_latency_ms_total"]) for (n, be, me), r in metrics.items() if be == backend and me == method]
            ys = [float(r["measured_latency_ms_total"]) for (n, be, me), r in metrics.items() if be == backend and me == method]
            lo, hi = min(lo, *xs, *ys), max(hi, *xs, *ys)
            ax.scatter(xs, ys, s=26, color=colors[METHOD_LABEL[method]], edgecolors="white", linewidths=0.6, label=METHOD_LABEL[method])
        ax.plot([lo, hi], [lo, hi], color=muted, linewidth=1.0, linestyle="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"{backend.upper()}: LUT-predicted vs measured latency", loc="left", color=ink, fontsize=11)
        ax.set_xlabel("predicted (ms, log)", color=muted)
        ax.set_ylabel("measured (ms, log)", color=muted)
        ax.grid(color=grid, linewidth=0.7)
        ax.tick_params(colors=muted)
        if backend == "gpu":
            ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "predictor_scatter.png", dpi=200)
    plt.close(fig)


def retrieval_table():
    """Median retrieval R@1 deltas vs FP32 (legacy evaluation runs; see README caveat)."""
    top1, extra, _metrics = _load_eval_tables()
    cols = {
        "coco_i2t_r1": "evaluation_summary.retrieval.coco_retrieval.i2t@1",
        "coco_t2i_r1": "evaluation_summary.retrieval.coco_retrieval.t2i@1",
        "flickr_i2t_r1": "evaluation_summary.retrieval.flickr30k_retrieval.i2t@1",
        "flickr_t2i_r1": "evaluation_summary.retrieval.flickr30k_retrieval.t2i@1",
    }
    out = []
    for backend in ("gpu", "cpu"):
        for method in ("fp32", "autoquant", "hawq", "smoothquant", "awq"):
            row = {"backend": backend, "method": METHOD_LABEL[method]}
            for short, col in cols.items():
                values, deltas = [], []
                for (name, be, me), r in extra.items():
                    if be != backend or me != method or r.get(col) in ("", None):
                        continue
                    base = extra.get((name, backend, "fp32"), {}).get(col)
                    value = float(r[col])
                    values.append(value)
                    if base not in ("", None):
                        deltas.append(value - float(base))
                scale = 100.0 if values and max(values) <= 1.0 else 1.0
                row[f"{short}_median"] = float(np.median(values)) * scale if values else float("nan")
                row[f"{short}_delta_median"] = float(np.median(deltas)) * scale if deltas else float("nan")
                row[f"{short}_n"] = len(values)
            out.append(row)
    return out


def write_csv(path: Path, rows, header=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        if rows and isinstance(rows[0], dict):
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        else:
            writer = csv.writer(f)
            if header:
                writer.writerow(header)
            writer.writerows(rows)


def moving_average(values, k=10):
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    for i in range(len(values)):
        out[i] = values[max(0, i - k + 1) : i + 1].mean()
    return out


def make_figures(curves, delta_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"

    # 1) learning curve (one panel per backend: separate reward scales, no dual axis)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, backend in zip(axes, ("cpu", "gpu")):
        rows = [c for c in curves if c[0] == "clip_clip_vit_b16" and c[1] == backend]
        x = [r[2] for r in rows]
        y = [r[3] for r in rows]
        ax.plot(x, y, color="#9fc5f0", linewidth=1.0, label="per-update reward")
        ax.plot(x, moving_average(y), color="#257de0", linewidth=2.0, label="moving average (10)")
        ax.set_title(f"CLIP ViT-B/16, {backend.upper()} backend", loc="left", color=ink, fontsize=12)
        ax.set_xlabel("policy update (training window)", color=muted)
        ax.set_ylabel("reward", color=muted)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.tick_params(colors=muted)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve_clip_vit_b16.png", dpi=200)
    plt.close(fig)

    # 2) median dTop-1 with bootstrap 95% CI
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, backend in zip(axes, ("gpu", "cpu")):
        rows = [r for r in delta_rows if r["backend"] == backend]
        names = [r["method"] for r in rows]
        med = np.array([r["median_delta_top1"] for r in rows])
        err = np.array([[m - r["ci95_low"], r["ci95_high"] - m] for m, r in zip(med, rows)]).T
        ypos = np.arange(len(rows))[::-1]
        ax.barh(ypos, med, height=0.55, color=[METHOD_COLOR[n] for n in names])
        ax.errorbar(med, ypos, xerr=err, fmt="none", ecolor=ink, elinewidth=1.2, capsize=3)
        ax.set_yticks(ypos, names)
        ax.axvline(0, color=muted, linewidth=0.8)
        for y, m, r in zip(ypos, med, rows):
            ax.text(r["ci95_low"], y, f"{m:+.2f}  ", va="center", ha="right", color=ink, fontsize=10)
        ax.set_xlim(min(r["ci95_low"] for r in rows) * 1.35 - 0.3, 0.6)
        n_models = rows[0]["n_models"]
        ax.set_title(f"{backend.upper()} backend (n={n_models} models)", loc="left", color=ink, fontsize=12)
        ax.set_xlabel("median ΔTop-1 vs FP32 (pt), bootstrap 95% CI", color=muted)
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.tick_params(colors=muted)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "delta_top1_ci.png", dpi=200)
    plt.close(fig)


def main() -> None:
    curves, summary = parse_search_logs()
    write_csv(
        SUMMARY_DIR / "search_curves.csv",
        curves,
        header=["run", "backend", "update", "reward", "accuracy", "latency_ratio", "bitops_ratio"],
    )
    write_csv(SUMMARY_DIR / "search_summary.csv", summary)
    delta_rows = delta_top1_table()
    write_csv(SUMMARY_DIR / "delta_top1_by_method.csv", delta_rows)
    comp = policy_composition()
    write_csv(SUMMARY_DIR / "policy_composition.csv", comp)
    per_model = per_model_table(summary)
    keys = sorted({k for row in per_model for k in row}, key=lambda k: (k not in ("family", "model", "backend"), k))
    write_csv(SUMMARY_DIR / "per_model_results.csv", [{k: row.get(k, "") for k in keys} for row in per_model])
    pred_rows, tower_rows = predictor_and_tower_stats()
    write_csv(SUMMARY_DIR / "predictor_validation.csv", pred_rows)
    write_csv(SUMMARY_DIR / "tower_share.csv", tower_rows)
    retrieval_rows = retrieval_table()
    write_csv(SUMMARY_DIR / "retrieval_summary.csv", retrieval_rows)
    bits_rows = policy_bits_breakdown()
    write_csv(SUMMARY_DIR / "policy_bits_breakdown.csv", bits_rows)
    lut_rows = lut_precision_ratios()
    write_csv(SUMMARY_DIR / "lut_precision_ratio.csv", lut_rows)
    write_csv(SUMMARY_DIR / "model_overview.csv", model_overview(per_model, comp))
    for row in lut_rows:
        print(
            f"  lut {row['backend']} {row['precision']:<4} latency/fp32 median={row['median_latency_ratio']:.3f} "
            f"[p10 {row['p10_latency_ratio']:.3f}, p90 {row['p90_latency_ratio']:.3f}] n={row['n_shapes']}"
        )
    make_figures(curves, delta_rows)
    make_scatter_figures()
    for row in bits_rows:
        print(f"  bits {row['backend']} {row['group_type']:<6} {row['group']:<14} {row['avg_bits']:.2f}")
    for row in pred_rows:
        print(f"  predictor {row['backend']}: n={row['n']} r={row['pearson_r']:.3f} median(meas/pred)={row['median_measured_over_predicted']:.3f}")
    for row in tower_rows:
        print(f"  tower {row['backend']} {row['method']:<14} text share mean={row['text_share_mean']:.3f} max={row['text_share_max']:.3f}")
    for row in retrieval_rows:
        print(f"  retrieval {row['backend']} {row['method']:<14} " + " ".join(f"{k[:-7]}={row[k]:.2f}({row[k.replace('_median', '_delta_median')]:+.2f})" for k in row if k.endswith("_median") and "delta" not in k))

    print(f"search runs parsed: {len(summary)}")
    for backend in ("cpu", "gpu"):
        rows = [s for s in summary if s["backend"] == backend]
        print(
            f"  {backend}: updates median={np.median([s['updates'] for s in rows]):.0f}, "
            f"reward first10={np.mean([s['reward_first10'] for s in rows]):.4f} -> "
            f"last10={np.mean([s['reward_last10'] for s in rows]):.4f}, "
            f"Top-K winner={np.nanmean([s['topk_winner_reward'] for s in rows]):.4f}"
        )
    for row in delta_rows:
        print(
            f"  {row['backend']} {row['method']:<13} median dTop-1={row['median_delta_top1']:+.3f} "
            f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}]  speedup={row['median_speedup']:.3f} "
            f"size={row['median_size_ratio']:.3f} bitops={row['median_bitops_ratio']:.3f}"
        )
    for backend in ("cpu", "gpu"):
        rows = [c for c in comp if c["backend"] == backend]
        keys = [k for k in rows[0] if k.startswith("frac_")]
        print(f"  policy mix {backend}: " + ", ".join(f"{k[5:]}={np.mean([r[k] for r in rows]):.3f}" for k in keys))


if __name__ == "__main__":
    main()
