#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sys

# Ensure repo root on sys.path so the script also works as `python scripts/<name>.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Avoid importing train_search (which pulls in torch) to stay macOS-friendly.
try:
    import yaml  # type: ignore
except Exception:
    yaml = None  # type: ignore

def _read_yaml(path: Path) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required: pip install pyyaml")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

def _expand_layers(layer_key: str, mappings: Dict[str, Any]) -> List[str]:
    mapping = mappings.get(layer_key)
    if mapping is None:
        return [layer_key]
    if isinstance(mapping, list):
        return [str(x) for x in mapping]
    if isinstance(mapping, dict):
        prefix = mapping.get("prefix")
        count = int(mapping.get("count", 0))
        start = int(mapping.get("start", 0))
        names: List[str] = []
        if not prefix:
            prefix = layer_key if layer_key.endswith("_") else f"{layer_key}_"
        for i in range(start, start + max(count, 0)):
            names.append(f"{prefix}{i}")
        return names or [layer_key]
    return [layer_key]

def _build_specs(cfg: Dict[str, Any], backend: str) -> List[Dict[str, Any]]:
    action = (cfg.get("action_space", {}) or {}).get(backend)
    if not action:
        raise ValueError(f"No action space defined for backend {backend}")
    bw = set(action.get("weights", []) or [])
    ba = set(action.get("activations", []) or [])
    lm = cfg.get("layer_mappings", {}) or {}
    out: List[Dict[str, Any]] = []
    for entry in cfg.get("tensor_specs", []) or []:
        weights = [w for w in (entry.get("weights", []) or []) if w in bw]
        acts_cfg = entry.get("activations")
        activations = [a for a in (acts_cfg or ba) if a in ba] if acts_cfg is not None else list(ba)
        if not weights or not activations:
            continue
        for layer_name in _expand_layers(str(entry["layer"]), lm):
            out.append(
                {
                    "layer": layer_name,
                    "module": entry["module"],
                    "op": entry.get("op", entry["module"]),
                    "shape": entry.get("shape", []) or [],
                    "gemm": entry.get("gemm", []) or [],
                    "weights": weights,
                    "activations": activations,
                }
            )
    if not out:
        raise ValueError("No tensor specs after backend filtering")
    return out
from latency_predictor import LatencyPredictor, PredictorConfig
from memory_predictor import WeightSizeConfig, WeightSizePredictor


# -----------------------------
# Types and helpers
# -----------------------------


WeightChoicesGPU = ["fp32", "fp16", "fp8", "fp4", "w8", "w4"]
WeightChoicesCPU = ["fp32", "w8", "w4"]


def _default_act(backend: str) -> str:
    return "a16" if backend == "gpu" else "a32"


def _allowed_for_backend(backend: str, allowed: List[str], prefer: str) -> List[str]:
    allowed_l = [a.lower() for a in allowed]
    if backend == "gpu":
        order = ["fp32", "fp16"] + (["fp8", "w8"] if prefer != "int" else ["w8", "fp8"]) + (
            ["fp4", "w4"] if prefer != "int" else ["w4", "fp4"]
        )
    else:
        order = ["fp32", "w8", "w4"]
    return [x for x in order if x in allowed_l]


def _metadata_from_specs(specs) -> Dict[str, Dict[str, Dict[str, Any]]]:
    meta: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ts in specs:
        layer = str(ts["layer"]) if isinstance(ts, dict) else str(ts.layer)
        module = str(ts["module"]) if isinstance(ts, dict) else str(ts.module)
        meta.setdefault(layer, {})[module] = {
            "op": (ts.get("op") if isinstance(ts, dict) else getattr(ts, "op", module)) or module,
            "shape": list((ts.get("shape") if isinstance(ts, dict) else getattr(ts, "shape", [])) or []),
            "gemm": list((ts.get("gemm") if isinstance(ts, dict) else getattr(ts, "gemm", [])) or []),
        }
    return meta


def _initial_policy(specs, backend: str, prefer: str) -> Dict[str, Dict[str, Dict[str, str]]]:
    pol: Dict[str, Dict[str, Dict[str, str]]] = {}
    a = _default_act(backend)
    for ts in specs:
        layer = str(ts["layer"]) if isinstance(ts, dict) else str(ts.layer)
        module = str(ts["module"]) if isinstance(ts, dict) else str(ts.module)
        choices = ts["weights"] if isinstance(ts, dict) else ts.weight_choices
        allowed = _allowed_for_backend(backend, [str(x) for x in choices], prefer)
        start = allowed[0] if allowed else "fp32"
        pol.setdefault(layer, {})[module] = {"w": start, "a": a}
    return pol


@dataclass
class Sensitivity:
    # Sensitivity cost per tensor for a downward step (higher -> lower precision)
    # Map: (layer, module, from_prec, to_prec) -> cost
    costs: Dict[Tuple[str, str, str, str], float]


def _heuristic_sensitivity(specs, prefer: str) -> Sensitivity:
    # Simple structure-aware heuristic: O-proj and FFN2 highest, then FFN1, then Q/K/V
    costs: Dict[Tuple[str, str, str, str], float] = {}
    for ts in specs:
        layer = str(ts["layer"]) if isinstance(ts, dict) else str(ts.layer)
        module = str(ts["module"]) if isinstance(ts, dict) else str(ts.module)
        mod = module.lower()
        if mod in {"o_proj", "ffn2"}:
            base = 3.0
        elif mod in {"ffn1"}:
            base = 2.0
        else:  # q/k/v
            base = 1.0
        choices = ts["weights"] if isinstance(ts, dict) else ts.weight_choices
        allowed = [str(x).lower() for x in choices]
        order = ["fp32", "fp16", "fp8", "w8", "fp4", "w4"] if prefer != "int" else ["fp32", "fp16", "w8", "fp8", "w4", "fp4"]
        seq = [x for x in order if x in allowed]
        for i in range(len(seq) - 1):
            u, v = seq[i], seq[i + 1]
            # Penalize larger drops more
            drop = 16 if (u, v) in {("fp32", "fp16") } else 8 if (v.endswith("8")) else 4
            costs[(layer, module, u, v)] = base * (32.0 / max(drop, 1))
    return Sensitivity(costs=costs)


def _policy_latency(lat_pred: LatencyPredictor, policy: Dict[str, Dict[str, Dict[str, str]]], meta: Dict[str, Dict[str, Dict[str, Any]]]) -> float:
    return float(lat_pred.predict_latency_ms(policy, metadata=meta))


def _policy_size(size_pred: WeightSizePredictor, policy: Dict[str, Dict[str, Dict[str, str]]], meta: Dict[str, Dict[str, Dict[str, Any]]]) -> float:
    return float(size_pred.predict_size_bytes(policy, metadata=meta)) / (1024.0 * 1024.0)


def _neighbors(allowed_seq: List[str], current: str) -> Optional[Tuple[str, str]]:
    # Return (from,current->next_lower) step if possible
    if current not in allowed_seq:
        return None
    idx = allowed_seq.index(current)
    if idx + 1 < len(allowed_seq):
        return current, allowed_seq[idx + 1]
    return None


def _apply_step(policy: Dict[str, Dict[str, Dict[str, str]]], layer: str, module: str, to_prec: str) -> None:
    policy[layer][module]["w"] = to_prec


def build_hawq_style_policy(
    cfg: Dict[str, Any],
    backend: str,
    target_latency_ms: Optional[float],
    target_size_mb: Optional[float],
    prefer: str,
    lut_path: Optional[Path],
    strict_lut: bool,
) -> Dict[str, Dict[str, Dict[str, str]]]:
    specs = _build_specs(cfg, backend)
    meta = _metadata_from_specs(specs)
    policy = _initial_policy(specs, backend=backend, prefer=prefer)

    # Predictors
    if lut_path is None:
        # Best-effort default path
        default_lut = Path("latency_lut/luts/gpu_bnb.json" if backend == "gpu" else "latency_lut/luts/cpu_openvino.json")
        lut_path = default_lut
    lat_pred = LatencyPredictor(PredictorConfig(backend=backend, lut_path=lut_path, strict_missing=strict_lut))
    size_pred = WeightSizePredictor(WeightSizeConfig())

    # Sensitivity (heuristic by default)
    sens = _heuristic_sensitivity(specs, prefer=prefer)

    # Allowed sequences per tensor
    allowed_map: Dict[Tuple[str, str], List[str]] = {}
    for ts in specs:
        layer = str(ts["layer"]) if isinstance(ts, dict) else str(ts.layer)
        module = str(ts["module"]) if isinstance(ts, dict) else str(ts.module)
        choices = ts["weights"] if isinstance(ts, dict) else ts.weight_choices
        allowed_map[(layer, module)] = _allowed_for_backend(backend, [str(x) for x in choices], prefer)

    # Greedy descent: start from high precision, lower the least-cost step per latency/size gain
    base_lat = _policy_latency(lat_pred, policy, meta)
    base_size = _policy_size(size_pred, policy, meta)

    # Targets
    need_lat = target_latency_ms is not None
    need_size = target_size_mb is not None

    # Iterate until constraints satisfied or no more steps
    max_iters = sum(max(0, len(seq) - 1) for seq in allowed_map.values())
    for _ in range(max_iters):
        # Check
        cur_lat = _policy_latency(lat_pred, policy, meta)
        cur_size = _policy_size(size_pred, policy, meta)
        if (not need_lat or (cur_lat <= float(target_latency_ms))) and (not need_size or (cur_size <= float(target_size_mb))):
            break

        best_key: Optional[Tuple[str, str, str, str]] = None
        best_score = -1e18
        best_delta_lat = 0.0
        best_delta_size = 0.0

        # Consider all one-step drops
        for (layer, module), seq in allowed_map.items():
            cur_prec = policy[layer][module]["w"]
            step = _neighbors(seq, cur_prec)
            if not step:
                continue
            frm, to = step
            # Temporarily apply
            old = cur_prec
            _apply_step(policy, layer, module, to)
            lat_new = _policy_latency(lat_pred, policy, meta)
            size_new = _policy_size(size_pred, policy, meta)
            # Revert
            _apply_step(policy, layer, module, old)

            dlat = cur_lat - lat_new
            dsize = cur_size - size_new
            cost = sens.costs.get((layer, module, frm, to), 1.0)

            # Score: gain per unit cost (combine latency and size if both targets present)
            gain = 0.0
            if need_lat:
                gain += dlat
            if need_size:
                gain += max(dsize, 0.0)  # prefer smaller model if requested
            score = gain / max(cost, 1e-6)
            if score > best_score and (dlat > 1e-6 or dsize > 1e-6):
                best_score = score
                best_key = (layer, module, frm, to)
                best_delta_lat = dlat
                best_delta_size = dsize

        if best_key is None:
            # No more profitable steps
            break
        # Apply the best step
        _, _, _, to = best_key
        _apply_step(policy, best_key[0], best_key[1], to)

    return policy


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build a HAWQ-V2 style mixed-precision policy via sensitivity-aware greedy allocation")
    ap.add_argument("--config", type=Path, required=True, help="Model config (config/model_zoo/*/*.yaml)")
    ap.add_argument("--backend", type=str, choices=["gpu", "cpu"], required=True)
    ap.add_argument("--out", type=Path, required=True, help="Destination layer_bits.json")
    ap.add_argument("--target-latency-ms", type=float, default=None)
    ap.add_argument("--target-size-mb", type=float, default=None)
    ap.add_argument("--prefer", type=str, choices=["auto", "fp", "int"], default="auto", help="Prefer FP or INT kernels for 4/8 when both exist")
    ap.add_argument("--lut", type=Path, default=None, help="Optional LUT path override (defaults per backend)")
    ap.add_argument("--strict-lut", action="store_true", help="Error on any LUT miss")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = _read_yaml(args.config)
    if args.target_latency_ms is None and args.target_size_mb is None:
        # Provide a mild default latency target: 60% of FP32 estimated
        specs = _build_specs(cfg, args.backend)
        meta = _metadata_from_specs(specs)
        lat_pred = LatencyPredictor(
            PredictorConfig(
                backend=args.backend,
                lut_path=args.lut or Path("latency_lut/luts/gpu_bnb.json" if args.backend == "gpu" else "latency_lut/luts/cpu_openvino.json"),
                strict_missing=False,
            )
        )
        base_pol = _initial_policy(specs, backend=args.backend, prefer=args.prefer)
        # Force FP32 start for baseline estimation
        for ly in base_pol:
            for op in base_pol[ly]:
                base_pol[ly][op]["w"] = "fp32"
        base_lat = lat_pred.predict_latency_ms(base_pol, metadata=meta)
        args.target_latency_ms = float(base_lat * 0.6)

    policy = build_hawq_style_policy(
        cfg=cfg,
        backend=args.backend,
        target_latency_ms=args.target_latency_ms,
        target_size_mb=args.target_size_mb,
        prefer=args.prefer,
        lut_path=args.lut,
        strict_lut=bool(args.strict_lut),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    print(f"Wrote HAWQ-style policy to {args.out}")


if __name__ == "__main__":
    main()
