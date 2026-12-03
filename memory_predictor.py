"""
Backend-agnostic weight file size predictor.

Computes a simple, deterministic estimate of on-disk model size based on
per-tensor precision and a small set of quantization overhead knobs. This is
used as an RL reward factor (constraint) alongside latency.

Assumptions
- We only consider parameter tensors (weights). No KV-cache or activations.
- Parameter count per tensor is derived from metadata[gemm] as K*N when
  available, otherwise falls back to product of `shape`.
- Overheads for low-precision (<16 bits) quantization are modeled as a uniform
  per-group cost with a flat grouping over elements; this keeps the predictor
  backend-agnostic and fast.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, Dict, Optional


BITS_PER_WEIGHT: Dict[str, int] = {
    "fp32": 32,
    "fp16": 16,
    "fp8": 8,
    "fp4": 4,
    # Common PTQ choices
    "w8": 8,
    "w4": 4,
}


@dataclass
class WeightSizeConfig:
    group_size: int = 128
    scale_dtype_bytes: int = 2  # fp16 scale
    zp_dtype_bytes: int = 0  # symmetric by default
    scales_per_group: int = 1
    zps_per_group: int = 0
    pack_overhead_bytes_per_group: int = 0
    header_bytes_per_tensor: int = 0
    align_to: int = 1  # bytes; 1 disables alignment
    strict_missing: bool = True  # raise if tensor meta missing


class WeightSizePredictor:
    def __init__(self, cfg: Optional[WeightSizeConfig] = None) -> None:
        self.cfg = cfg or WeightSizeConfig()
        self._missing: list[tuple[str, str]] = []

    @staticmethod
    def _weight_bits(prec: str) -> int:
        if prec not in BITS_PER_WEIGHT:
            raise KeyError(f"Unknown weight precision: {prec}")
        return BITS_PER_WEIGHT[prec]

    @staticmethod
    def _tensor_elems(meta: Dict[str, Any]) -> int:
        gemm = meta.get("gemm")
        if isinstance(gemm, (list, tuple)) and len(gemm) >= 3:
            # Treat params as K*N for linear-like ops
            k = int(gemm[1])
            n = int(gemm[2])
            return max(k, 0) * max(n, 0)
        shape = meta.get("shape") or []
        elems = 1
        for d in shape:
            try:
                elems *= int(d)
            except Exception:
                continue
        return max(elems, 0)

    def _per_tensor_bytes(self, n_elems: int, weight_bits: int) -> int:
        # Core payload
        weight_bytes = ceil(n_elems * weight_bits / 8.0)
        overhead = 0
        if weight_bits < 16:
            # Simple flat grouping across elements
            g = max(self.cfg.group_size, 1)
            n_groups = ceil(n_elems / g)
            overhead_per_group = (
                self.cfg.scales_per_group * self.cfg.scale_dtype_bytes
                + self.cfg.zps_per_group * self.cfg.zp_dtype_bytes
                + self.cfg.pack_overhead_bytes_per_group
            )
            overhead = n_groups * overhead_per_group + self.cfg.header_bytes_per_tensor
        total = weight_bytes + overhead
        if self.cfg.align_to and self.cfg.align_to > 1:
            a = self.cfg.align_to
            total = int(ceil(total / a) * a)
        return total

    def predict_size_bytes(
        self,
        policy: Dict[str, Dict[str, Dict[str, str]]],
        metadata: Dict[str, Dict[str, Dict[str, Any]]],
    ) -> int:
        total = 0
        self._missing.clear()
        for layer, modules in policy.items():
            meta_layer = metadata.get(layer, {})
            for module, choices in modules.items():
                meta = meta_layer.get(module)
                if meta is None:
                    # Track and enforce according to strict_missing
                    self._missing.append((layer, module))
                    if self.cfg.strict_missing:
                        raise KeyError(f"Missing metadata for tensor {layer}/{module}")
                    else:
                        continue
                w_prec = choices.get("w", "fp32")
                bits = self._weight_bits(w_prec)
                n_elems = self._tensor_elems(meta)
                total += self._per_tensor_bytes(n_elems=n_elems, weight_bits=bits)
        return total

    def missing_entries(self) -> list[tuple[str, str]]:
        return list(self._missing)
