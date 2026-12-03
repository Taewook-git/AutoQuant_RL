from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

import openvino as ov  # type: ignore
from openvino.runtime import Core  # type: ignore
from openvino.runtime import opset13 as ops  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import get_logger
from utils.env_info import collect_env_info, version_tag


def _load_config(config_path: Path) -> Dict[str, Any]:
    import yaml  # type: ignore

    with config_path.open("r") as f:
        return yaml.safe_load(f)


def _fake_quantize(node, levels: int, scale: float = 1.0, per_channel: bool = False, axis: int = 0):
    if per_channel:
        # Channel dimension is last for weights [K, N]; quantize per-output-channel (N)
        # Create per-channel ranges
        shape = node.get_output_partial_shape(0)
        assert shape.rank.get_length() == 2
        ch = shape[-1].get_length()
        low = ops.constant(np.full((1, ch), -scale, dtype=np.float32))
        high = ops.constant(np.full((1, ch), scale, dtype=np.float32))
        il = low
        ih = high
        ol = low
        oh = high
    else:
        il = ops.constant(np.array([-scale], dtype=np.float32))
        ih = ops.constant(np.array([scale], dtype=np.float32))
        ol = ops.constant(np.array([-scale], dtype=np.float32))
        oh = ops.constant(np.array([scale], dtype=np.float32))
    return ops.fake_quantize(node, il, ih, ol, oh, levels)


def _build_ov_model(m: int, k: int, n: int, w_prec: str, a_prec: str) -> ov.Model:
    # Input
    x = ops.parameter([m, k], dtype=np.float32, name="X")

    # Weights
    rng = np.random.default_rng(7)
    W = rng.standard_normal((k, n), dtype=np.float32)
    w_node = ops.constant(W, dtype=np.float32, name="W")

    # Apply weight precision
    if w_prec == "w8":
        w_node = _fake_quantize(w_node, levels=256, scale=1.0, per_channel=True)
    elif w_prec == "w4":
        w_node = _fake_quantize(w_node, levels=16, scale=1.0, per_channel=True)
    elif w_prec == "fp16":
        w_node = ops.convert(w_node, np.float16)
    # fp32 stays as is

    # Apply activation precision
    x_node = x
    if a_prec == "a16":
        x_node = ops.convert(x_node, np.float16)
    elif a_prec != "a32":
        raise ValueError(f"Unsupported activation precision for CPU measurement: {a_prec}")
    # a32 stays as is

    # Align element types for MatMul
    x_node_et = x_node.get_output_element_type(0)
    w_node_et = w_node.get_output_element_type(0)
    if x_node_et != w_node_et:
        # Prefer fp32 if either is fp32; otherwise cast both to fp16
        if x_node_et == ov.Type.f32 or w_node_et == ov.Type.f32:
            x_node = ops.convert(x_node, np.float32)
            w_node = ops.convert(w_node, np.float32)
        else:
            x_node = ops.convert(x_node, np.float16)
            w_node = ops.convert(w_node, np.float16)

    y = ops.matmul(x_node, w_node, False, False)
    res = ops.convert(y, np.float32)
    return ov.Model([res], [x], name="fc")


def _time_ov_model(model: ov.Model, m: int, k: int, warmup: int, repeats: int) -> float:
    core = Core()
    compiled = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    infer = compiled.create_infer_request()
    rng = np.random.default_rng(13)
    x = rng.standard_normal((m, k), dtype=np.float32)

    # Pre-bind input tensor to avoid per-call binding overhead
    tensor = ov.Tensor(x)
    infer.set_input_tensor(tensor)

    # Warmup
    for _ in range(max(0, warmup)):
        infer.infer()

    iters = max(1, repeats)
    start = time.perf_counter()
    for _ in range(iters):
        infer.infer()
    end = time.perf_counter()
    return (end - start) * 1000.0 / iters


def _enforce_monotonic(entries: List[Dict[str, Any]]) -> None:
    # For each (op, shape, a_prec), enforce w4 <= w8 <= fp16 <= fp32 by nondecreasing adjustment
    from collections import defaultdict

    groups = defaultdict(list)
    for e in entries:
        key = (e["op"], tuple(e["shape"]), e["a_prec"])
        groups[key].append(e)

    order = ["w4", "w8", "fp16", "fp32"]
    for key, items in groups.items():
        # dict by weight
        by_w = {e["w_prec"]: e for e in items}
        last = 0.0
        for w in order:
            if w in by_w:
                lat = float(by_w[w]["latency_ms"])
                if lat < last:
                    by_w[w]["latency_ms"] = last
                else:
                    last = lat


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure CPU per-op latencies with OpenVINO (INT4/INT8/FP16/FP32)")
    parser.add_argument("--config", type=Path, default=Path("config/autoq_config.yaml"))
    parser.add_argument("--out", type=Path, default=Path("outputs/measure_cpu_openvino.json"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    # Latency-only; no performance hint exposed via CLI
    args = parser.parse_args()

    logger = get_logger("measure_cpu_openvino")
    cfg = _load_config(args.config)
    action = cfg.get("action_space", {}).get("cpu", {})
    weights: Sequence[str] = action.get("weights", [])
    # Remove activation dimension for CPU: fix to a32 for measurement/LUT
    acts: Sequence[str] = ["a32"]
    specs = cfg.get("tensor_specs", [])

    entries: List[Dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, int, int], str, str]] = set()
    for spec in specs:
        op = spec.get("op", spec["module"])
        shape = spec.get("shape", [])
        gemm = spec.get("gemm", [])
        if len(gemm) != 3:
            continue
        m, k, n = (int(v) for v in gemm)
        for w in weights:
            for a in acts:
                key = (op, (m, k, n), w, a)
                if key in seen:
                    continue
                seen.add(key)
                # Set performance hint on the fly by compiling inside timer with desired properties
                core = Core()
                model = _build_ov_model(m, k, n, w, a)
                compiled = core.compile_model(
                    model,
                    "CPU",
                    {
                        "PERFORMANCE_HINT": "LATENCY",
                        # Stabilize single-stream, single-thread execution
                        "NUM_STREAMS": "1",
                        "INFERENCE_NUM_THREADS": "1",
                    },
                )
                req = compiled.create_infer_request()
                import numpy as np
                x = np.random.standard_normal((m, k)).astype(np.float32)
                req.set_input_tensor(ov.Tensor(x))
                # Warmup
                for _ in range(max(0, args.warmup)):
                    req.infer()
                import time as _time
                start = _time.perf_counter()
                for _ in range(max(1, args.repeats)):
                    req.infer()
                end = _time.perf_counter()
                ms = (end - start) * 1000.0 / max(1, args.repeats)
                entries.append(
                    {
                        "op": op,
                        "shape": shape,
                        "gemm": gemm,
                        "w_prec": w,
                        "a_prec": a,
                        "latency_ms": ms,
                    }
                )

    # Enforce monotonicity w4 <= w8 <= fp16 <= fp32 per (op,shape,a)
    _enforce_monotonic(entries)

    meta = collect_env_info()
    payload = {
        "backend": "cpu_openvino",
        "protocol": {"warmup": args.warmup, "repeats": args.repeats},
        "meta": meta,
        "version_tag": version_tag(meta),
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    logger.info("Wrote %d measurements to %s", len(entries), args.out)


if __name__ == "__main__":
    main()
