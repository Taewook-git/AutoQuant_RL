from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import get_logger
from utils.env_info import collect_env_info, version_tag
from precision_modes import GPU_PAIRED_MODE_KEYS, get_precision_mode
from quant_wrappers import (
    assert_paired_precision_routes,
    configure_paired_precision_math,
    make_precision_linear,
)

PAIRED_MAXIMUM_NORMALIZED_RMSE = {
    "fp32_a32": 2.0e-4,
    "fp16_a16": 2.0e-2,
    "fp8_a8": 2.5e-1,
    "fp4_a4": 6.5e-1,
}
PAIRED_MEASUREMENT_SEED = 20260731

# Optional bitsandbytes for 8-bit and 4-bit quantized linears (fallback)
try:  # pragma: no cover - optional dependency
    import bitsandbytes as bnb  # type: ignore
    from bitsandbytes.nn import Linear8bitLt as BNBLinear8bitLt  # type: ignore
    from bitsandbytes.nn import Linear4bit as BNBLinear4bit  # type: ignore
    _HAS_BNB = True
    _HAS_BNB_8BIT = True
    _HAS_BNB_4BIT = True
except Exception:  # noqa: BLE001
    BNBLinear8bitLt = None  # type: ignore
    BNBLinear4bit = None  # type: ignore
    _HAS_BNB = False
    _HAS_BNB_8BIT = False
    _HAS_BNB_4BIT = False

# Optional Transformer Engine for FP8 autocast
try:  # pragma: no cover - optional dependency
    import transformer_engine.pytorch as te  # type: ignore

    _HAS_TE = True
except Exception:  # noqa: BLE001
    te = None  # type: ignore
    _HAS_TE = False


def _make_gpu_layer(k: int, n: int, device: torch.device, dtype: torch.dtype) -> nn.Module:
    """Construct a Linear with the requested dtype."""
    mod = nn.Linear(k, n, bias=True).to(device=device, dtype=dtype)
    return mod


def _prepare_input(x: torch.Tensor, a_prec: str, target_dtype: torch.dtype) -> torch.Tensor:
    """Cast input according to activation precision, matching compute dtype."""
    if a_prec == "a16":
        return x.to(torch.float16)
    # a32 default
    return x.to(target_dtype)


def _time_linear(
    m: int,
    k: int,
    n: int,
    w_prec: str,
    a_prec: str,
    device: torch.device,
    warmup: int,
    repeats: int,
    timing: str = "events",
) -> float:
    # FP32: true FP32 (disable TF32), FP16: tensor-core half, FP8: TE autocast (if available)
    if w_prec == "fp32":
        # True FP32 matmul
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                torch.backends.cuda.matmul.fp32_precision = 'ieee'
        except Exception:
            pass
        layer = _make_gpu_layer(k, n, device, torch.float32)
        x = torch.randn(m, k, device=device, dtype=torch.float32)
        x = _prepare_input(x, a_prec, torch.float32)

        def _run(inp: torch.Tensor) -> torch.Tensor:
            return layer(inp.to(layer.weight.dtype)).to(torch.float32)

    elif w_prec == "fp16":
        # Half precision path — enable fast tensor core usage implicitly via dtype
        try:
            torch.backends.cuda.matmul.allow_tf32 = True  # doesn't affect fp16
        except Exception:
            pass
        layer = _make_gpu_layer(k, n, device, torch.float16)
        x = torch.randn(m, k, device=device, dtype=torch.float16)
        x = _prepare_input(x, a_prec, torch.float16)

        def _run(inp: torch.Tensor) -> torch.Tensor:
            return layer(inp.to(layer.weight.dtype)).to(torch.float32)

    elif w_prec == "fp8":
        # Measure both TE FP8 and BNB 8bit if available; take best-of
        candidates: List[float] = []

        # TE FP8 variant
        if _HAS_TE and hasattr(te, "fp8_autocast"):
            supports_fp8 = (m % 8 == 0) and (k % 16 == 0)
            if supports_fp8:
                layer_te = te.Linear(k, n, bias=True, params_dtype=torch.float16).to(device)  # type: ignore[name-defined]
                x_te = torch.randn(m, k, device=device, dtype=torch.float16)
                x_te = _prepare_input(x_te, a_prec, torch.float16)

                def _run_te(inp: torch.Tensor) -> torch.Tensor:
                    with te.fp8_autocast(enabled=True):  # type: ignore[name-defined]
                        return layer_te(inp.to(torch.float16)).to(torch.float32)

                # time TE
                with torch.no_grad():
                    for _ in range(max(0, warmup)):
                        _ = _run_te(x_te)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    iters = max(1, repeats)
                    if device.type == "cuda" and timing == "events":
                        s_evt = torch.cuda.Event(enable_timing=True)
                        e_evt = torch.cuda.Event(enable_timing=True)
                        s_evt.record()
                        for _ in range(iters):
                            _ = _run_te(x_te)
                        e_evt.record()
                        torch.cuda.synchronize(device)
                        candidates.append(float(s_evt.elapsed_time(e_evt)) / iters)
                    else:
                        t0 = time.perf_counter()
                        for _ in range(iters):
                            _ = _run_te(x_te)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t1 = time.perf_counter()
                        candidates.append((t1 - t0) * 1000.0 / iters)

        # BNB 8-bit variant
        if _HAS_BNB_8BIT and BNBLinear8bitLt is not None:  # type: ignore[truthy-bool]
            layer_bnb8 = BNBLinear8bitLt(k, n, bias=True).to(device)
            x_bnb8 = torch.randn(m, k, device=device, dtype=torch.float32)
            x_bnb8 = _prepare_input(x_bnb8, a_prec, torch.float32)

            def _run_bnb8(inp: torch.Tensor) -> torch.Tensor:
                return layer_bnb8(inp.to(torch.float32)).to(torch.float32)

            with torch.no_grad():
                for _ in range(max(0, warmup)):
                    _ = _run_bnb8(x_bnb8)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                iters = max(1, repeats)
                if device.type == "cuda" and timing == "events":
                    s_evt = torch.cuda.Event(enable_timing=True)
                    e_evt = torch.cuda.Event(enable_timing=True)
                    s_evt.record()
                    for _ in range(iters):
                        _ = _run_bnb8(x_bnb8)
                    e_evt.record()
                    torch.cuda.synchronize(device)
                    candidates.append(float(s_evt.elapsed_time(e_evt)) / iters)
                else:
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = _run_bnb8(x_bnb8)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t1 = time.perf_counter()
                    candidates.append((t1 - t0) * 1000.0 / iters)

        if not candidates:
            raise RuntimeError("Neither TE FP8 nor bitsandbytes 8-bit available for fp8 timing")
        return min(candidates)

    elif w_prec == "fp4":
        # Measure both TE FP4 and BNB 4bit if available; take best-of
        candidates: List[float] = []

        # TE FP4 variant
        if _HAS_TE and hasattr(te, "fp4_autocast"):
            layer_te4 = te.Linear(k, n, bias=True, params_dtype=torch.float16).to(device)  # type: ignore[name-defined]
            x_te4 = torch.randn(m, k, device=device, dtype=torch.float16)
            x_te4 = _prepare_input(x_te4, a_prec, torch.float16)

            def _run_te4(inp: torch.Tensor) -> torch.Tensor:
                with te.fp4_autocast(enabled=True):  # type: ignore[name-defined]
                    return layer_te4(inp.to(torch.float16)).to(torch.float32)

            with torch.no_grad():
                for _ in range(max(0, warmup)):
                    _ = _run_te4(x_te4)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                iters = max(1, repeats)
                if device.type == "cuda" and timing == "events":
                    s_evt = torch.cuda.Event(enable_timing=True)
                    e_evt = torch.cuda.Event(enable_timing=True)
                    s_evt.record()
                    for _ in range(iters):
                        _ = _run_te4(x_te4)
                    e_evt.record()
                    torch.cuda.synchronize(device)
                    candidates.append(float(s_evt.elapsed_time(e_evt)) / iters)
                else:
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = _run_te4(x_te4)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t1 = time.perf_counter()
                    candidates.append((t1 - t0) * 1000.0 / iters)

        # BNB 4-bit variant
        if _HAS_BNB_4BIT and BNBLinear4bit is not None:  # type: ignore[truthy-bool]
            layer_bnb4 = BNBLinear4bit(k, n, bias=True, quant_type="nf4").to(device)
            x_bnb4 = torch.randn(m, k, device=device, dtype=torch.float32)
            x_bnb4 = _prepare_input(x_bnb4, a_prec, torch.float32)

            def _run_bnb4(inp: torch.Tensor) -> torch.Tensor:
                return layer_bnb4(inp.to(torch.float32)).to(torch.float32)

            with torch.no_grad():
                for _ in range(max(0, warmup)):
                    _ = _run_bnb4(x_bnb4)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                iters = max(1, repeats)
                if device.type == "cuda" and timing == "events":
                    s_evt = torch.cuda.Event(enable_timing=True)
                    e_evt = torch.cuda.Event(enable_timing=True)
                    s_evt.record()
                    for _ in range(iters):
                        _ = _run_bnb4(x_bnb4)
                    e_evt.record()
                    torch.cuda.synchronize(device)
                    candidates.append(float(s_evt.elapsed_time(e_evt)) / iters)
                else:
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = _run_bnb4(x_bnb4)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t1 = time.perf_counter()
                    candidates.append((t1 - t0) * 1000.0 / iters)

        if not candidates:
            raise RuntimeError("Neither TE FP4 nor bitsandbytes 4-bit available for fp4 timing")
        return min(candidates)

    else:
        # Fallback
        layer = _make_gpu_layer(k, n, device, torch.float32)
        x = torch.randn(m, k, device=device, dtype=torch.float32)
        x = _prepare_input(x, a_prec, torch.float32)
        def _run(inp: torch.Tensor) -> torch.Tensor:
            return layer(inp.to(layer.weight.dtype)).to(torch.float32)

    with torch.no_grad():
        # Warmup
        for _ in range(max(0, warmup)):
            _ = _run(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        iters = max(1, repeats)
        if device.type == "cuda" and timing == "events":
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
            for _ in range(iters):
                _ = _run(x)
            end_evt.record()
            torch.cuda.synchronize(device)
            elapsed_ms = start_evt.elapsed_time(end_evt)
            return float(elapsed_ms) / iters
        else:
            start = time.perf_counter()
            for _ in range(iters):
                _ = _run(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            end = time.perf_counter()
            return (end - start) * 1000.0 / iters


def _time_paired_linear(
    m: int,
    k: int,
    n: int,
    mode_key: str,
    device: torch.device,
    warmup: int,
    repeats: int,
    timing: str = "events",
) -> Tuple[float, Dict[str, Any]]:
    """Measure the exact fail-closed wrapper used by paired model evaluation."""

    mode = get_precision_mode(mode_key)
    torch.manual_seed(PAIRED_MEASUREMENT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(PAIRED_MEASUREMENT_SEED)
    configure_paired_precision_math()

    base = _make_gpu_layer(k, n, device, torch.float32)
    layer = make_precision_linear(
        base,
        weight_precision=mode.weight,
        act_precision=mode.activation,
        backend="gpu",
        paired_study=True,
    ).to(device)
    layer.eval()
    x = torch.randn(m, k, device=device, dtype=torch.float32)

    with torch.no_grad():
        reference = base(x).to(torch.float32)
        if device.type == "cuda" and timing == "events":
            first_start = torch.cuda.Event(enable_timing=True)
            first_end = torch.cuda.Event(enable_timing=True)
            first_start.record()
            observed = layer(x)
            first_end.record()
            first_end.synchronize()
            first_launch_ms = float(first_start.elapsed_time(first_end))
        else:
            first_started = time.perf_counter()
            observed = layer(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            first_launch_ms = (time.perf_counter() - first_started) * 1000.0

        observed_float = observed.to(torch.float32)
        difference = observed_float - reference
        rmse = float(torch.sqrt(torch.mean(difference * difference)).item())
        reference_rms = float(torch.sqrt(torch.mean(reference * reference)).item())
        normalized_rmse = rmse / max(reference_rms, 1.0e-12)
        finite = bool(torch.isfinite(observed_float).all().item())
        maximum_normalized_rmse = PAIRED_MAXIMUM_NORMALIZED_RMSE[mode.key]
        numerical_pass = bool(
            finite and normalized_rmse <= maximum_normalized_rmse
        )
        numerical_validation = {
            "status": "pass" if numerical_pass else "fail",
            "finite": finite,
            "rmse": rmse,
            "reference_rms": reference_rms,
            "normalized_rmse": normalized_rmse,
            "maximum_normalized_rmse": maximum_normalized_rmse,
        }
        if not numerical_pass:
            raise RuntimeError(
                f"{mode.key} numerical validation failed: "
                f"normalized_rmse={normalized_rmse:.6f} > "
                f"{maximum_normalized_rmse:.6f}"
            )

        for _ in range(max(0, warmup)):
            _ = layer(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        iters = max(1, repeats)
        if device.type == "cuda" and timing == "events":
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
            for _ in range(iters):
                _ = layer(x)
            end_evt.record()
            torch.cuda.synchronize(device)
            latency_ms = float(start_evt.elapsed_time(end_evt)) / iters
        else:
            start = time.perf_counter()
            for _ in range(iters):
                _ = layer(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency_ms = (time.perf_counter() - start) * 1000.0 / iters

    route_report = assert_paired_precision_routes(layer)
    route_report["seed"] = PAIRED_MEASUREMENT_SEED
    route_report["first_launch_ms"] = first_launch_ms
    route_report["steady_state_latency_ms"] = latency_ms
    route_report["numerical_validation"] = numerical_validation
    return latency_ms, route_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure GPU per-op latencies and emit measurement JSON")
    parser.add_argument("--config", type=Path, default=Path("config/autoq_config.yaml"))
    parser.add_argument("--out", type=Path, default=Path("outputs/measure_gpu.json"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--timing", type=str, default="events", choices=["events", "wall"], help="Use CUDA events (GPU-only) or wall-clock timing")
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Measure only native FP32/A32, FP16/A16, FP8/A8 and NVFP4/A4 paired modes",
    )
    parser.add_argument(
        "--route-audit-out",
        type=Path,
        default=None,
        help="Optional JSON file containing native-route telemetry for every paired measurement",
    )
    args = parser.parse_args()

    logger = get_logger("measure_gpu")
    import yaml  # type: ignore

    cfg = yaml.safe_load(args.config.read_text())
    action = cfg.get("action_space", {}).get("gpu", {})
    weights: Sequence[str] = action.get("weights", [])
    acts: Sequence[str] = action.get("activations", [])
    raw_configured_modes = action.get("paired_modes", [])
    if raw_configured_modes is True or str(raw_configured_modes).strip().lower() == "all":
        configured_modes: Sequence[str] = GPU_PAIRED_MODE_KEYS
    elif isinstance(raw_configured_modes, str):
        configured_modes = [raw_configured_modes]
    elif isinstance(raw_configured_modes, (list, tuple)):
        configured_modes = [str(value) for value in raw_configured_modes]
    else:
        raise ValueError("action_space.gpu.paired_modes must be a list, a mode string, or 'all'")
    paired = bool(args.paired or configured_modes)
    paired_modes: Sequence[str] = configured_modes or GPU_PAIRED_MODE_KEYS
    specs = cfg.get("tensor_specs", [])
    spark_cfg = cfg.get("spark_7point", {}) if isinstance(cfg, dict) else {}
    latency_protocol = (
        spark_cfg.get("latency_protocol", {})
        if isinstance(spark_cfg, dict)
        else {}
    )
    if not isinstance(latency_protocol, dict):
        latency_protocol = {}

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but not available.")

    entries: List[Dict[str, Any]] = []
    route_audits: List[Dict[str, Any]] = []
    seen = set()
    for spec in specs:
        op = spec.get("op", spec["module"])
        shape = spec.get("shape", [])
        gemm = spec.get("gemm", [])
        if len(gemm) != 3:
            continue
        m, k, n = (int(v) for v in gemm)
        if paired:
            for mode_name in paired_modes:
                mode = get_precision_mode(mode_name)
                dedup_key = (
                    str(op),
                    tuple(shape),
                    tuple(gemm),
                    mode.weight,
                    mode.activation,
                )
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                ms, route_report = _time_paired_linear(
                    m,
                    k,
                    n,
                    mode.key,
                    device,
                    args.warmup,
                    args.repeats,
                    args.timing,
                )
                entries.append(
                    {
                        "op": op,
                        "shape": shape,
                        "gemm": gemm,
                        "w_prec": mode.weight,
                        "a_prec": mode.activation,
                        "precision_mode": mode.key,
                        "runtime_format": mode.runtime_format,
                        "latency_ms": ms,
                        "first_launch_ms": route_report["first_launch_ms"],
                        "numerical_validation": route_report[
                            "numerical_validation"
                        ],
                    }
                )
                route_audits.append(
                    {
                        "op": op,
                        "shape": shape,
                        "gemm": gemm,
                        "precision_mode": mode.key,
                        "status": route_report["status"],
                        "runtime_route_counts": route_report["runtime_route_counts"],
                        "wrappers": route_report["wrappers"],
                        "seed": route_report["seed"],
                        "first_launch_ms": route_report["first_launch_ms"],
                        "steady_state_latency_ms": route_report[
                            "steady_state_latency_ms"
                        ],
                        "numerical_validation": route_report[
                            "numerical_validation"
                        ],
                        "errors": route_report["errors"],
                    }
                )
            continue

        for w in weights:
            for a in acts:
                ms = _time_linear(m, k, n, w, a, device, args.warmup, args.repeats, args.timing)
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

    meta = collect_env_info()
    payload = {
        "backend": "gpu",
        "device": str(device),
        "protocol": {
            "warmup": args.warmup,
            "repeats": args.repeats,
            "timing": args.timing,
            "paired_precision": paired,
            "tf32": False if paired else None,
            "runtime_backend": "pytorch_transformer_engine" if paired else "legacy_best_of",
            "qdq_cost_model": "per_op_wrapper_inclusive" if paired else None,
            "batch_size": latency_protocol.get("batch_size"),
        },
        "meta": meta,
        "version_tag": version_tag(meta),
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    if args.route_audit_out is not None:
        route_audit_pass = bool(route_audits) and all(
            item["status"] == "pass" for item in route_audits
        )
        audit_payload = {
            "schema": "autoquant.spark_te_lut_route_audit.v1",
            "status": "pass" if route_audit_pass else "fail",
            "runtime_backend": "pytorch_transformer_engine" if paired else "legacy_best_of",
            "protocol": payload["protocol"],
            "measurements": route_audits,
        }
        args.route_audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.route_audit_out.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    logger.info("Wrote %d measurements to %s", len(entries), args.out)


if __name__ == "__main__":
    main()
