from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def _read_yaml(path: Path) -> Dict[str, Any]:
    import yaml  # type: ignore

    return yaml.safe_load(path.read_text())


def _write_yaml(path: Path, obj: Dict[str, Any]) -> None:
    import yaml  # type: ignore

    path.write_text(yaml.safe_dump(obj, sort_keys=False))


def _lut_keys(lut: Dict[str, Any]) -> set[Tuple[str, Tuple[int, ...], str, str]]:
    keys: set[Tuple[str, Tuple[int, ...], str, str]] = set()
    for e in lut.get("entries", []):
        op = e.get("op")
        shape = tuple(int(v) for v in e.get("shape", []))
        w = e.get("w_prec")
        a = e.get("a_prec")
        if op and shape and w and a:
            keys.add((str(op), shape, str(w), str(a)))
    return keys


def _desired_from_config(
    cfg: Dict[str, Any],
    backend: str,
    allowed_weights: set[str] | None = None,
    allowed_activations: set[str] | None = None,
) -> Tuple[List[Dict[str, Any]], set[Tuple[str, Tuple[int, ...], str, str]]]:
    action = cfg.get("action_space", {}).get(backend, {}) if isinstance(cfg, dict) else {}
    weights: Sequence[str] = action.get("weights", [])
    if allowed_weights is not None:
        weights = [w for w in weights if w in allowed_weights]
    if backend == "cpu":
        # CPU LUTs use a32 activations for measurement
        activations: Sequence[str] = ["a32"]
    else:
        activations = action.get("activations", [])
        if allowed_activations is not None:
            activations = [a for a in activations if a in allowed_activations]

    specs_cfg = cfg.get("tensor_specs", []) if isinstance(cfg, dict) else []
    # Build union of (op, shape, w, a) across tensor_specs
    desired: set[Tuple[str, Tuple[int, ...], str, str]] = set()
    # Deduplicate spec entries by (op, shape, gemm)
    uniq_specs: Dict[Tuple[str, Tuple[int, ...], Tuple[int, ...]], Dict[str, Any]] = {}
    for entry in specs_cfg:
        op = entry.get("op", entry.get("module"))
        shape = tuple(int(v) for v in entry.get("shape", []) if isinstance(v, (int, float)))
        gemm = tuple(int(v) for v in entry.get("gemm", []) if isinstance(v, (int, float)))
        if not (op and shape and gemm):
            continue
        uniq_specs.setdefault((str(op), shape, gemm), entry)
        for w in weights:
            for a in activations:
                desired.add((str(op), shape, str(w), str(a)))
    return list(uniq_specs.values()), desired


def _subset_config(cfg: Dict[str, Any], backend: str, specs: List[Dict[str, Any]], weights: set[str], activations: set[str]) -> Dict[str, Any]:
    sub = dict(cfg)
    # Keep only relevant tensor_specs
    sub["tensor_specs"] = specs
    # Restrict action_space to only needed weights/acts
    sub.setdefault("action_space", {})
    sub["action_space"][backend] = {"weights": sorted(weights), "activations": sorted(activations)}
    return sub


def _run(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stdout.write(proc.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill missing LUT entries by measuring only unseen (op,shape,w,a) pairs")
    parser.add_argument("--backend", choices=["gpu", "cpu"], required=True)
    parser.add_argument("--lut", type=Path, required=True, help="Path to existing LUT JSON (will be updated)")
    parser.add_argument("--config", type=Path, default=Path("config/autoq_config.yaml"))
    parser.add_argument("--out-measure", type=Path, default=Path("outputs/measure_fill.json"))
    parser.add_argument("--prefer", choices=["measure", "base"], default="measure")
    parser.add_argument("--device", type=str, default="cuda:0", help="GPU device for measurement (gpu backend)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    lut = json.loads(args.lut.read_text()) if args.lut.exists() else {"entries": []}
    existing = _lut_keys(lut)
    cfg = _read_yaml(args.config)
    # Detect backend capabilities to avoid requesting unsupported measurements
    allowed_weights: set[str] | None = None
    allowed_acts: set[str] | None = None
    if args.backend == "gpu":
        # fp32/fp16 always measurable; fp8/fp4 require TE or BNB
        allowed_weights = {"fp32", "fp16"}
        try:
            import transformer_engine.pytorch as _te  # type: ignore

            if hasattr(_te, "fp8_autocast"):
                allowed_weights.add("fp8")
            if hasattr(_te, "fp4_autocast"):
                allowed_weights.add("fp4")
        except Exception:
            pass
        try:
            import bitsandbytes as _bnb  # type: ignore

            allowed_weights.add("fp8")
            allowed_weights.add("fp4")
        except Exception:
            pass
        # Activations: use whatever config provides; measurement path tolerates a16/a32 inputs
        allowed_acts = None
    else:
        # CPU requires OpenVINO
        try:
            import openvino as _ov  # type: ignore  # noqa: F401

        except Exception:
            print("OpenVINO not available: cannot fill CPU LUT. Install 'openvino' and retry.")
            return
        allowed_weights = None  # use config weights (w4/w8/fp16/fp32)
        allowed_acts = {"a32"}

    all_specs, desired = _desired_from_config(cfg, args.backend, allowed_weights, allowed_acts)

    missing = desired - existing
    if not missing:
        print("No missing LUT entries for current config and backend.")
        return

    # Group missing by (op, shape) to decide which specs to keep; also collect needed weights/acts
    missing_by_op_shape: Dict[Tuple[str, Tuple[int, ...]], List[Tuple[str, str]]] = defaultdict(list)
    need_w: set[str] = set()
    need_a: set[str] = set()
    for op, shape, w, a in sorted(missing):
        missing_by_op_shape[(op, shape)].append((w, a))
        need_w.add(w)
        need_a.add(a)

    # Filter specs to those whose (op, shape) are missing
    wanted_specs: List[Dict[str, Any]] = []
    seen_specs: set[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = set()
    for spec in all_specs:
        op = spec.get("op", spec.get("module"))
        shape = tuple(int(v) for v in spec.get("shape", []))
        gemm = tuple(int(v) for v in spec.get("gemm", []))
        if (op, shape) in missing_by_op_shape and (op, shape, gemm) not in seen_specs:
            wanted_specs.append(spec)
            seen_specs.add((op, shape, gemm))

    # Build temporary config subset
    sub_cfg = _subset_config(cfg, args.backend, wanted_specs, need_w, need_a if args.backend == "gpu" else {"a32"})

    with tempfile.TemporaryDirectory() as td:
        tmp_cfg = Path(td) / "fill_cfg.yaml"
        _write_yaml(tmp_cfg, sub_cfg)
        args.out_measure.parent.mkdir(parents=True, exist_ok=True)
        # Measure only the missing subset via the standard measurement scripts
        if args.backend == "gpu":
            _run([
                sys.executable,
                str(Path("latency_lut/measure_gpu.py")),
                "--config",
                str(tmp_cfg),
                "--out",
                str(args.out_measure),
                "--device",
                args.device,
                "--warmup",
                str(args.warmup),
                "--repeats",
                str(args.repeats),
            ])
        else:
            _run([
                sys.executable,
                str(Path("latency_lut/measure_cpu_openvino.py")),
                "--config",
                str(tmp_cfg),
                "--out",
                str(args.out_measure),
                "--warmup",
                str(max(args.warmup, 10)),
                "--repeats",
                str(max(args.repeats, 50)),
            ])

    # Merge into LUT
    _run([
        sys.executable,
        str(Path("latency_lut/merge_lut.py")),
        "--base",
        str(args.lut),
        "--measure",
        str(args.out_measure),
        "--out",
        str(args.lut),
        "--prefer",
        str(args.prefer),
    ])


if __name__ == "__main__":
    main()
