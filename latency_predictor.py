"""
Latency predictor (LUT-backed) utilities.

Loads backend-specific LUT files and aggregates latency for a given quantization
policy. The LUT schema is expected to contain entries with keys:

    {
        "op": "q_proj",
        "shape": [batch, seq, hidden, out],
        "w_prec": "w8",
        "a_prec": "a16",
        "latency_ms": 0.123
    }

Shape can be simplified to [m, n, k] or any fixed-length signature; the predictor
will normalize to tuples. Missing entries are tracked to help identify where LUT
coverage needs to be extended.

TODO checklist
- [x] Load per-backend LUTs (GPU/CPU) and aggregate per-policy latency
- [ ] Implement shape-aware interpolation for unseen shapes
- [ ] Provide simple calibrations or correction factors if biased
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from precision_modes import GPU_PAIRED_MODE_KEYS, get_precision_mode_for_pair

MODE_SCALE_CALIBRATION_METHOD = "spark_uniform_modewise_linear_4point"

WEIGHT_BITS = {"fp32": 32, "fp16": 16, "fp8": 8, "fp4": 4, "w8": 8, "w4": 4}
ACT_BITS = {"a32": 32, "a16": 16, "a8": 8, "a4": 4}
BACKEND_THROUGHPUT = {  # approximate matrix multiply throughput in ops per millisecond
    "gpu": 4e6,
    "cpu": 6e5,
}


def estimate_latency_from_gemm(backend: str, gemm: Sequence[int], w_prec: str, a_prec: str) -> float:
    if len(gemm) != 3:
        return 0.0
    m, k, n = (max(int(v), 1) for v in gemm)
    ops = 2.0 * m * k * n
    weight_bits = WEIGHT_BITS.get(w_prec, 32)
    act_bits = ACT_BITS.get(a_prec, 32)
    precision_scale = (32.0 / weight_bits + 32.0 / act_bits) / 2.0
    base_throughput = BACKEND_THROUGHPUT.get(backend, 1e9)
    throughput = base_throughput * precision_scale
    return ops / max(throughput, 1.0)


def _rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    y_true_l = list(y_true)
    y_pred_l = list(y_pred)
    n = max(1, min(len(y_true_l), len(y_pred_l)))
    sse = sum((y_true_l[i] - y_pred_l[i]) ** 2 for i in range(n))
    return (sse / n) ** 0.5


def _r2(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    y_true_l = list(y_true)
    y_pred_l = list(y_pred)
    n = max(1, min(len(y_true_l), len(y_pred_l)))
    y_bar = sum(y_true_l[:n]) / n
    ss_tot = sum((y_true_l[i] - y_bar) ** 2 for i in range(n)) or 1e-9
    ss_res = sum((y_true_l[i] - y_pred_l[i]) ** 2 for i in range(n))
    return 1.0 - ss_res / ss_tot


@dataclass
class PredictorConfig:
    backend: str  # "gpu" | "cpu"
    lut_path: Path
    strict_missing: bool = False  # if True, error on any LUT miss (no fallback)
    # Optional latency calibration (measured ≈ a*pred + b)
    calibration_enabled: bool = False
    calibration_source_csv: Optional[Path] = None
    calibration_method_label: Optional[str] = None  # e.g., "autoquant"
    calibration_a: Optional[float] = None
    calibration_b: Optional[float] = None
    calibration_mode_scales: Optional[Mapping[str, float]] = None
    # Optional joint action constraint. ``None`` preserves the legacy
    # independent W/A predictor behavior.
    legal_precision_pairs: Optional[Sequence[Tuple[str, str]]] = None


class LatencyPredictor:
    def __init__(self, cfg: PredictorConfig) -> None:
        self.backend = cfg.backend
        self.lut_path = cfg.lut_path
        self.strict_missing = bool(getattr(cfg, "strict_missing", False))
        # Calibration state
        self._calibration_enabled: bool = bool(getattr(cfg, "calibration_enabled", False))
        self._calibration_method: Optional[str] = getattr(cfg, "calibration_method_label", None)
        self._calibration_a: float = float(getattr(cfg, "calibration_a", 1.0) or 1.0)
        self._calibration_b: float = float(getattr(cfg, "calibration_b", 0.0) or 0.0)
        self._calibration_loaded: bool = False
        self._calibration_csv: Optional[Path] = getattr(cfg, "calibration_source_csv", None)
        configured_mode_scales = getattr(cfg, "calibration_mode_scales", None)
        self._calibration_mode_scales: Optional[Dict[str, float]] = None
        if configured_mode_scales is not None:
            if self._calibration_method != MODE_SCALE_CALIBRATION_METHOD:
                raise ValueError(
                    "calibration_mode_scales requires calibration_method_label="
                    f"{MODE_SCALE_CALIBRATION_METHOD!r}"
                )
            self._calibration_mode_scales = self._validate_mode_scales(
                configured_mode_scales
            )
        if self._calibration_enabled and self._calibration_method == MODE_SCALE_CALIBRATION_METHOD:
            if self._calibration_csv is not None:
                raise ValueError(
                    f"{MODE_SCALE_CALIBRATION_METHOD} does not support calibration_source_csv"
                )
            if self._calibration_mode_scales is None:
                raise ValueError(
                    f"{MODE_SCALE_CALIBRATION_METHOD} requires calibration_mode_scales"
                )
        configured_pairs = getattr(cfg, "legal_precision_pairs", None)
        self._legal_precision_pairs: Optional[set[Tuple[str, str]]] = None
        if configured_pairs is not None:
            normalized_pairs: set[Tuple[str, str]] = set()
            for weight, activation in configured_pairs:
                mode = get_precision_mode_for_pair(str(weight), str(activation))
                normalized_pairs.add(mode.pair)
            if not normalized_pairs:
                raise ValueError("legal_precision_pairs must be non-empty when paired precision mode is enabled")
            self._legal_precision_pairs = normalized_pairs
        self.lut: Dict[str, Any] = {}
        self._index: Dict[
            Tuple[str, Tuple[int, ...], Tuple[int, ...], str, str],
            float,
        ] = {}
        self._shape_index: Dict[
            Tuple[str, Tuple[int, ...], str, str],
            Dict[Tuple[int, ...], float],
        ] = {}
        self._missing: List[Tuple[str, Tuple[int, ...], str, str]] = []
        self._load_lut()

    @staticmethod
    def _validate_mode_scales(values: Mapping[str, float]) -> Dict[str, float]:
        if not isinstance(values, Mapping):
            raise TypeError("calibration_mode_scales must be a mapping")
        if any(not isinstance(key, str) for key in values):
            raise TypeError("calibration_mode_scales keys must be strings")
        expected = set(GPU_PAIRED_MODE_KEYS)
        observed = set(values)
        if observed != expected:
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            raise ValueError(
                "calibration_mode_scales coverage mismatch: "
                f"missing={missing}, extra={extra}"
            )

        normalized: Dict[str, float] = {}
        for mode in GPU_PAIRED_MODE_KEYS:
            raw_value = values[mode]
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                raise TypeError(
                    f"calibration_mode_scales[{mode!r}] must be a positive finite number"
                )
            value = float(raw_value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"calibration_mode_scales[{mode!r}] must be a positive finite number"
                )
            normalized[mode] = value
        return normalized

    def _try_load_calibration(self) -> None:
        if self._calibration_loaded or not self._calibration_enabled:
            return
        p = self._calibration_csv
        if not p or not isinstance(p, Path) or not p.exists():
            # Keep defaults
            self._calibration_loaded = True
            return
        try:
            import csv  # local import

            with p.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                best_row = None
                for row in reader:
                    if str(row.get("backend", "")).strip().lower() != str(self.backend).lower():
                        continue
                    if self._calibration_method is not None:
                        if str(row.get("method", "")).strip().lower() != str(self._calibration_method).lower():
                            continue
                    # Pick the first matching row (CSV expected to be unique per (backend,method))
                    best_row = row
                    break
                if best_row is not None:
                    # Prefer linear fit if available
                    a_str = best_row.get("lin_slope_a") or best_row.get("ratio_mean_measured_over_pred")
                    b_str = best_row.get("lin_intercept_b_ms") or "0.0"
                    try:
                        a = float(a_str) if a_str not in (None, "") else 1.0
                        b = float(b_str) if b_str not in (None, "") else 0.0
                        self._calibration_a = a
                        self._calibration_b = b
                    except Exception:
                        # Keep defaults on parse failure
                        pass
        except Exception:
            # Ignore CSV errors silently; defaults remain
            pass
        finally:
            self._calibration_loaded = True

    def _load_lut(self) -> None:
        if self.lut_path.exists():
            try:
                self.lut = json.loads(self.lut_path.read_text())
            except Exception:  # noqa: BLE001
                self.lut = {}
        entries = self.lut.get("entries", []) if isinstance(self.lut, dict) else []
        for entry in entries:
            op = entry.get("op")
            shape = tuple(int(v) for v in entry.get("shape", []) if isinstance(v, (int, float)))
            gemm = tuple(int(v) for v in entry.get("gemm", []) if isinstance(v, (int, float)))
            w_prec = entry.get("w_prec")
            a_prec = entry.get("a_prec")
            latency = entry.get("latency_ms")
            if op and shape and w_prec and a_prec and isinstance(latency, (int, float)):
                shape_key = (op, shape, w_prec, a_prec)
                bucket = self._shape_index.setdefault(shape_key, {})
                if gemm in bucket and bucket[gemm] != float(latency):
                    raise ValueError(
                        f"Conflicting LUT entries for {shape_key} with GEMM {gemm}"
                    )
                bucket[gemm] = float(latency)
                if gemm:
                    exact_key = (op, shape, gemm, w_prec, a_prec)
                    self._index[exact_key] = float(latency)

    def _get_latency(
        self,
        op: str,
        shape: Tuple[int, ...],
        gemm: Tuple[int, ...],
        w_prec: str,
        a_prec: str,
    ) -> float:
        # If FP8/FP4 requested but GEMM shape is not friendly for TE kernels, downgrade to safer precision
        # Heuristic: m % 8 == 0 and k % 16 == 0 for FP8-friendly. For FP4, use same-or-stricter gates.
        if self._legal_precision_pairs is None and gemm and isinstance(gemm, tuple) and len(gemm) == 3:
            m, k, n = (int(max(v, 1)) for v in gemm)
            fp8_ok = (m % 8 == 0) and (k % 16 == 0)
            fp4_ok = fp8_ok  # conservative default
            if w_prec == "fp8" and not fp8_ok:
                w_prec = "fp16"
            elif w_prec == "fp4" and not fp4_ok:
                # Prefer fp16 as conservative fallback; BNB 4-bit may exist but semantics differ
                w_prec = "fp16"
        shape_key = (op, shape, w_prec, a_prec)
        bucket = self._shape_index.get(shape_key, {})
        if gemm:
            exact_key = (op, shape, gemm, w_prec, a_prec)
            if exact_key in self._index:
                return self._index[exact_key]
            if set(bucket) == {()}:
                return bucket[()]
        elif len(bucket) == 1:
            return next(iter(bucket.values()))
        elif len(bucket) > 1:
            raise KeyError(
                f"Ambiguous LUT entries for {shape_key}; GEMM {gemm or 'missing'} "
                "does not select exactly one entry"
            )
        # LUT miss handling
        self._missing.append(shape_key)
        if self.strict_missing:
            raise KeyError(f"Missing LUT entry for {shape_key} with GEMM {gemm}")
        if gemm:
            latency = estimate_latency_from_gemm(self.backend, gemm, w_prec, a_prec)
            exact_key = (op, shape, gemm, w_prec, a_prec)
            self._index[exact_key] = latency
            self._shape_index.setdefault(shape_key, {})[gemm] = latency
            return latency
        return 0.0

    def predict_latency_ms(
        self,
        policy: Dict[str, Dict[str, Dict[str, str]]],
        metadata: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    ) -> float:
        """Aggregate latency for a given per-tensor precision policy.

        Args:
            policy: mapping layer -> module -> {"w": str, "a": str}
            metadata: optional mapping layer -> module -> {"shape": [...], "op": str}
        """

        self._missing.clear()
        total_latency = 0.0
        mode_scale_calibration = (
            self._calibration_enabled
            and self._calibration_method == MODE_SCALE_CALIBRATION_METHOD
        )
        for layer, modules in policy.items():
            for module_name, cfg in modules.items():
                w_prec = cfg.get("w")
                a_prec = cfg.get("a")
                precision_mode = None
                if self._legal_precision_pairs is not None:
                    precision_mode = get_precision_mode_for_pair(str(w_prec), str(a_prec))
                    if precision_mode.pair not in self._legal_precision_pairs:
                        legal = ", ".join(
                            f"{weight}/{activation}"
                            for weight, activation in sorted(self._legal_precision_pairs)
                        )
                        raise ValueError(
                            f"Precision pair {w_prec}/{a_prec} is not enabled for "
                            f"{layer}/{module_name}; allowed pairs: {legal}"
                        )
                meta = (metadata or {}).get(layer, {}).get(module_name, {})
                op = meta.get("op", module_name)
                shape_list = meta.get("shape", [])
                gemm_list = meta.get("gemm", [])
                shape = tuple(int(v) for v in shape_list) if shape_list else tuple()
                gemm = tuple(int(v) for v in gemm_list) if gemm_list else tuple()
                latency = self._get_latency(op, shape, gemm, w_prec, a_prec)
                if mode_scale_calibration:
                    if precision_mode is None:
                        precision_mode = get_precision_mode_for_pair(
                            str(w_prec), str(a_prec)
                        )
                    assert self._calibration_mode_scales is not None
                    latency *= self._calibration_mode_scales[precision_mode.key]
                total_latency += latency
        # Apply optional calibration at the aggregate level
        if self._calibration_enabled and not mode_scale_calibration:
            self._try_load_calibration()
            return float(self._calibration_a) * float(total_latency) + float(self._calibration_b)
        return total_latency

    def missing_entries(self) -> List[Tuple[str, Tuple[int, ...], str, str]]:
        return list(self._missing)

    def validate(self, measured: Iterable[float], predicted: Iterable[float]) -> Tuple[float, float]:
        rmse = _rmse(measured, predicted)
        r2 = _r2(measured, predicted)
        return rmse, r2
