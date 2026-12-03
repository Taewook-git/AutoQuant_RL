#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure repo root on sys.path so the script also works as `python scripts/<name>.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from utils.retrieval_evaluator import (
    CLIPRetrievalEvaluator,
    RetrievalEvaluatorConfig,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate CLIP retrieval (R@K) for a saved policy")
    ap.add_argument("--bank", type=Path, required=True, help="Path to preprocessed retrieval bank .pt (Karpathy split)")
    ap.add_argument("--policy", type=Path, required=True, help="Path to layer_bits.json policy")
    ap.add_argument("--scope", type=str, default="joint", choices=["text_only", "image_only", "joint"], help="Which tower(s) are quantized")
    ap.add_argument("--cache_dir", type=Path, default=Path("outputs/retrieval_cache"), help="Directory to cache teacher features")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--topk", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--out", type=Path, required=True, help="Path to write metrics.json")
    args = ap.parse_args()

    cfg = RetrievalEvaluatorConfig(
        dataset_path=args.bank,
        cache_dir=args.cache_dir,
        scope=args.scope,  # type: ignore[arg-type]
        batch_size=max(1, int(args.batch_size)),
        device=args.device,
        topk=list(args.topk),
    )
    evaluator = CLIPRetrievalEvaluator(cfg)
    policy: Dict[str, Dict[str, Dict[str, str]]] = json.loads(args.policy.read_text(encoding="utf-8"))
    metrics = evaluator.evaluate_policy(policy)
    # Add latency estimate (optional)
    try:
        ms = float(evaluator.measure_latency_ms(policy, warmup=1, runs=3))
        metrics["latency_ms"] = ms
    except Exception:
        pass
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote metrics to {args.out}")


if __name__ == "__main__":
    main()

