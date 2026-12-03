#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import sys

# Ensure repo root on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os


def _load_json(p: Path) -> Dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _save_json(p: Path, obj: Dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"Wrote {p}")


def _derive_uniform(ref: Dict, w_token: str) -> Dict:
    out: Dict[str, Dict[str, Dict[str, str]]] = {}
    for layer, ops in ref.items():
        out[layer] = {}
        for op, cfg in (ops or {}).items():
            a = str((cfg or {}).get("a", "a16"))
            out[layer][op] = {"w": w_token, "a": a}
    return out

def _derive_uniform_backend(ref: Dict, backend: str, variant: str) -> Optional[Dict]:
    """Map baseline variant to a backend-appropriate uniform token and derive.

    Rules:
    - GPU: smoothquant -> fp8, awq -> fp4, fp8 -> fp8, fp32 -> fp32
    - CPU: smoothquant -> w8, awq -> w4, fp8 -> (unsupported; leave as fp8 for consistency), fp32 -> fp32
    """
    vt = variant.lower()
    if backend == "gpu":
        if vt == "smoothquant":
            # GPU SmoothQuant baseline = FP8 weight-only (+A16 naming kept by caller).
            tok = "fp8"
        elif vt == "fp8":
            # Prefer naming 'smoothquant' for the FP8 baseline on GPU; skip explicit fp8 variant.
            return None
        elif vt == "awq":
            tok = "fp4"
        elif vt in {"fp8", "fp32"}:
            tok = vt
        else:
            tok = vt
    else:  # cpu
        if vt == "smoothquant":
            tok = "w8"
        elif vt == "awq":
            tok = "w4"
        elif vt == "fp8":
            # CPU does not support fp8 policies; skip generation for this variant.
            return None
        elif vt == "fp32":
            tok = vt
        else:
            tok = vt
    return _derive_uniform(ref, tok)


def _family_model_from_ref_path(ref_path: Path) -> Tuple[str, str]:
    # outputs/policies/<family>/<model>/<backend>_autoquant.json
    parts = ref_path.parts
    # find 'policies' index
    try:
        idx = parts.index("policies")
        fam = parts[idx + 1]
        model = parts[idx + 2]
        return fam, model
    except Exception:
        # Fallback: parse parent directories
        return ref_path.parent.parent.name, ref_path.parent.name


def _config_for(family: str, model: str) -> Optional[Path]:
    # Expect config/model_zoo/<family>/<family>_<model>.yaml
    cand = ROOT / "config" / "model_zoo" / family / f"{family}_{model}.yaml"
    return cand if cand.exists() else None


def _derive_hawq(ref: Dict, backend: str, cfg_path: Optional[Path]) -> Dict:
    # If a full builder is requested via env, try dynamic import to avoid heavy imports by default
    if cfg_path is not None:
        try:
            from scripts.build_hawq_style_policy import build_hawq_style_policy  # type: ignore
            try:
                import yaml  # type: ignore
            except Exception:
                yaml = None  # type: ignore
            if yaml is None:
                raise RuntimeError("PyYAML is required for HAWQ builder")
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            policy = build_hawq_style_policy(
                cfg=cfg,
                backend=backend,
                target_latency_ms=None,
                target_size_mb=None,
                prefer=("fp" if backend == "gpu" else "int"),
                lut_path=None,
                strict_lut=False,
            )
            out: Dict[str, Dict[str, Dict[str, str]]] = {}
            for layer, ops in ref.items():
                out[layer] = {}
                for op, cfg_ref in (ops or {}).items():
                    a = str((cfg_ref or {}).get("a", "a16"))
                    w = str(policy.get(layer, {}).get(op, {}).get("w", "w8" if backend == "cpu" else "fp8"))
                    out[layer][op] = {"w": w, "a": a}
            return out
        except Exception:
            pass

    # Fallback heuristic: include FP16 on CPU.
    out: Dict[str, Dict[str, Dict[str, str]]] = {}
    for layer, ops in ref.items():
        out[layer] = {}
        for op, cfg in (ops or {}).items():
            a = str((cfg or {}).get("a", "a16"))
            op_l = op.lower()
            if backend == "gpu":
                if op_l in {"o_proj", "ffn2"}:
                    w = "fp16"
                elif op_l in {"ffn1"}:
                    w = "fp8"
                else:
                    w = "fp4"
            else:  # cpu
                if op_l in {"o_proj", "ffn2"}:
                    w = "fp32"
                elif op_l in {"ffn1"}:
                    w = "fp16"
                else:
                    w = "w8" if op_l in {"q_proj","k_proj","v_proj"} else "w4"
            out[layer][op] = {"w": w, "a": a}
    return out


def derive_from_autoquant(ref_path: Path, variants: List[str]) -> List[Path]:
    # ref_path: outputs/policies/<family>/<model>/<backend>_autoquant.json
    backend = "gpu" if ref_path.stem.startswith("gpu_") else "cpu"
    ref = _load_json(ref_path)
    out_paths: List[Path] = []
    family, model = _family_model_from_ref_path(ref_path)
    cfg_path = _config_for(family, model)
    for v in variants:
        if v in {"fp32", "awq", "smoothquant", "fp8"}:
            pol = _derive_uniform_backend(ref, backend=backend, variant=v)
            if pol is None:
                # Unsupported variant for this backend (e.g., cpu+fp8); skip.
                continue
        elif v == "hawq":
            pol = _derive_hawq(ref, backend=backend, cfg_path=cfg_path)
        else:
            continue
        out = ref_path.with_name(f"{backend}_{v}.json")
        _save_json(out, pol)
        out_paths.append(out)
    return out_paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Derive baseline policies from autoquant reference policies")
    ap.add_argument("--policies-root", type=Path, default=ROOT / "outputs" / "policies")
    ap.add_argument("--families", nargs="*", default=["clip", "siglip", "siglip2"])
    ap.add_argument("--variants", nargs="*", default=["fp32", "awq", "smoothquant", "hawq", "fp8"])
    args = ap.parse_args()

    root = args.policies_root
    count = 0
    for fam in args.families:
        fam_dir = root / fam
        if not fam_dir.exists():
            continue
        for model_dir in sorted([p for p in fam_dir.iterdir() if p.is_dir()]):
            for backend in ["cpu", "gpu"]:
                ref = model_dir / f"{backend}_autoquant.json"
                if ref.exists():
                    outs = derive_from_autoquant(ref, variants=args.variants)
                    count += len(outs)
    print(f"Derived {count} baseline policies from autoquant references.")


if __name__ == "__main__":
    main()
