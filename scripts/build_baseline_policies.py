#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

# Ensure repo root on sys.path to import local modules
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train_search import _read_yaml  # type: ignore
from scripts.generate_uniform_policy import build_uniform_policy  # type: ignore
from scripts.build_hawq_style_policy import (  # type: ignore
    build_hawq_style_policy,
    _build_specs,
    _metadata_from_specs,
    _initial_policy,
)
from latency_predictor import LatencyPredictor, PredictorConfig  # type: ignore


def iter_model_configs(root: Path, families: Iterable[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for fam in families:
        d = root / fam
        if not d.exists():
            continue
        for p in sorted(d.glob("*.yaml")):
            out.append((fam, p))
    return out


def write_policy(out_path: Path, payload: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(__import__("json").dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build baseline layer_bits.json policies for all models")
    ap.add_argument("--families", nargs="*", default=["clip", "siglip", "siglip2"], help="Model families to include")
    ap.add_argument("--backends", nargs="*", default=["gpu", "cpu"], choices=["gpu", "cpu"], help="Backends to include")
    ap.add_argument("--config-root", type=Path, default=Path("config/model_zoo"))
    ap.add_argument("--out-root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="*", default=None, help="Optional exact model names/config stems to include")
    ap.add_argument("--skip-existing", action="store_true", help="Keep existing layer_bits.json files")
    ap.add_argument("--include-fp8-weight", action="store_true", help="Also build FP8 weight-only GPU baselines (if allowed)")
    args = ap.parse_args()

    items = iter_model_configs(args.config_root, args.families)
    if not items:
        raise SystemExit("No model configs found.")

    for fam, cfg_path in items:
        cfg = _read_yaml(cfg_path)
        model = cfg.get("model_name") or cfg_path.stem
        if args.models and model not in args.models and cfg_path.stem not in args.models:
            continue
        for backend in args.backends:
            # FP32 Uniform
            out = args.out_root / f"{fam}_{model}_{backend}_fp32" / "layer_bits.json"
            if args.skip_existing and out.is_file():
                print(f"Skipping existing {out}")
            else:
                pol_fp32 = build_uniform_policy(cfg_path, backend, weight_prec="fp32")
                write_policy(out, pol_fp32)

            # SmoothQuant-style: GPU=FP8(+A16), CPU=W8(+A32)
            sq_prec = "fp8" if backend == "gpu" else "w8"
            out = args.out_root / f"{fam}_{model}_{backend}_smoothquant" / "layer_bits.json"
            if args.skip_existing and out.is_file():
                print(f"Skipping existing {out}")
            else:
                pol_sq = build_uniform_policy(cfg_path, backend, weight_prec=sq_prec)
                write_policy(out, pol_sq)

            # AWQ-style: W4 weight-only
            out = args.out_root / f"{fam}_{model}_{backend}_awq" / "layer_bits.json"
            if args.skip_existing and out.is_file():
                print(f"Skipping existing {out}")
            else:
                pol_w4 = build_uniform_policy(cfg_path, backend, weight_prec="w4")
                write_policy(out, pol_w4)

            # HAWQ-style: sensitivity-aware mixed precision
            out = args.out_root / f"{fam}_{model}_{backend}_hawq" / "layer_bits.json"
            if args.skip_existing and out.is_file():
                print(f"Skipping existing {out}")
                continue
            prefer = "fp" if backend == "gpu" else "int"
            # Compute default latency target: 60% of FP32 predicted latency
            hawq_cfg = _read_yaml(cfg_path)
            specs = _build_specs(hawq_cfg, backend)
            meta = _metadata_from_specs(specs)
            lut_file = Path("latency_lut/luts/gpu_bnb.json" if backend == "gpu" else "latency_lut/luts/cpu_openvino.json")
            lat_pred = LatencyPredictor(PredictorConfig(backend=backend, lut_path=lut_file, strict_missing=False))
            base_pol = _initial_policy(specs, backend=backend, prefer=prefer)
            for ly in base_pol:
                for op in base_pol[ly]:
                    base_pol[ly][op]["w"] = "fp32"
            base_lat = float(lat_pred.predict_latency_ms(base_pol, metadata=meta))
            target_lat = base_lat * 0.6

            pol_hawq = build_hawq_style_policy(
                cfg=hawq_cfg,
                backend=backend,
                target_latency_ms=target_lat,
                target_size_mb=None,
                prefer=prefer,
                lut_path=None,
                strict_lut=False,
            )
            write_policy(out, pol_hawq)

            # FP8 uses SmoothQuant naming on GPU; no separate 'fp8' variant emitted.


if __name__ == "__main__":
    main()
