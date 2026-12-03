"""
Activation calibration utilities.

Currently provides simple per-tensor observers for min-max, percentile, and MSE
clipping tailored for symmetric INT8 fake quantization. This is sufficient for PTQ
evaluation and can be extended to per-channel observers if required.

TODO checklist
- [x] Implement min-max observer
- [x] Implement percentile observer
- [x] Implement MSE observer
- [ ] Provide calibration dataset loaders and reproducible seeds
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


INT8_QMAX = 2 ** 7 - 1


@dataclass
class CalibrationConfig:
    method: str  # "minmax"|"percentile"|"mse"
    percentile: float = 99.9


def _to_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Expected torch.Tensor for calibration")
    return tensor.detach().flatten().to(torch.float32)


def compute_minmax_scales(tensor: torch.Tensor) -> Dict[str, float]:
    data = _to_tensor(tensor)
    min_val = data.min().item()
    max_val = data.max().item()
    max_abs = max(abs(min_val), abs(max_val))
    scale = max_abs / max(INT8_QMAX, 1)
    scale = float(max(scale, 1e-8))
    return {"min": min_val, "max": max_val, "scale": scale}


def compute_percentile_scales(tensor: torch.Tensor, pct: float) -> Dict[str, float]:
    if not (0 < pct <= 100):
        raise ValueError("Percentile must be between 0 and 100")

    data = _to_tensor(tensor)
    lower = (100.0 - pct) / 2.0 / 100.0
    upper = 1.0 - lower
    min_val = torch.quantile(data, lower).item()
    max_val = torch.quantile(data, upper).item()
    max_abs = max(abs(min_val), abs(max_val))
    scale = max_abs / max(INT8_QMAX, 1)
    scale = float(max(scale, 1e-8))
    return {"min": min_val, "max": max_val, "scale": scale, "percentile": pct}


def compute_mse_scales(tensor: torch.Tensor, steps: int = 80) -> Dict[str, float]:
    data = _to_tensor(tensor)
    max_abs = data.abs().max().item()
    if max_abs == 0.0:
        return {"min": 0.0, "max": 0.0, "scale": 1e-8}

    candidates = torch.linspace(0.2, 1.0, steps=steps) * max_abs
    best_scale = max_abs / max(INT8_QMAX, 1)
    best_err = float("inf")

    for clip in candidates:
        scale = float(max(clip / max(INT8_QMAX, 1), 1e-8))
        q = torch.clamp((data / scale).round(), min=-INT8_QMAX, max=INT8_QMAX) * scale
        err = torch.mean((data - q) ** 2).item()
        if err < best_err:
            best_err = err
            best_scale = scale

    return {"min": -candidates[-1].item(), "max": candidates[-1].item(), "scale": best_scale, "mse": best_err}
