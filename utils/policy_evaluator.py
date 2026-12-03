"""Quantization-aware policy evaluation utilities.

This module provides a lightweight synthetic workload used to score quantized
policies without relying on external datasets. The synthetic transformer layer
mirrors the naming conventions expected by the RL search (`layer_0.q_proj`,
etc.), letting the quantization wrappers plug in directly.
"""

from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from calibration import (
    CalibrationConfig,
    compute_minmax_scales,
    compute_mse_scales,
    compute_percentile_scales,
)
from quant_wrappers import apply_policy_to_model


class ToyTransformerLayer(nn.Module):
    """Single transformer-style block with attention and FFN."""

    def __init__(self, hidden_size: int, ffn_hidden: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        self.ffn1 = nn.Linear(hidden_size, ffn_hidden)
        self.ffn2 = nn.Linear(ffn_hidden, hidden_size)
        self.dropout = nn.Dropout(p=0.0)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x).to(torch.float32)
        k = self.k_proj(x).to(torch.float32)
        v = self.v_proj(x).to(torch.float32)
        scale = 1.0 / math.sqrt(q.shape[-1])
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_probs = torch.softmax(attn_scores, dim=-1)
        context = torch.matmul(attn_probs, v)
        attn_out = self.o_proj(context).to(torch.float32)
        ffn_out = self.ffn2(self.activation(self.ffn1(attn_out)))
        return self.dropout(attn_out + ffn_out)


class ToyTransformer(nn.Module):
    """Tiny encoder + classifier used for policy evaluation."""

    def __init__(self, hidden_size: int = 768, ffn_hidden: int = 3072, num_classes: int = 16) -> None:
        super().__init__()
        self.layer_0 = ToyTransformerLayer(hidden_size=hidden_size, ffn_hidden=ffn_hidden)
        self.norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_0(x)
        x = self.norm(x)
        pooled = x.mean(dim=1)
        return self.classifier(pooled)


def _generate_synthetic_dataset(
    model: nn.Module,
    num_samples: int,
    seq_len: int,
    hidden_size: int,
    seed: int,
) -> TensorDataset:
    torch.manual_seed(seed)
    with torch.no_grad():
        inputs = torch.randn(num_samples, seq_len, hidden_size)
        logits = model(inputs)
        labels = logits.argmax(dim=-1)
    return TensorDataset(inputs, labels)


def _merge_tensors(items: Iterable[torch.Tensor]) -> torch.Tensor:
    flat = [t.reshape(-1) for t in items if t.numel() > 0]
    return torch.cat(flat) if flat else torch.zeros(1)


def _compute_scale(tensor: torch.Tensor, cfg: CalibrationConfig) -> float:
    if cfg.method == "minmax":
        info = compute_minmax_scales(tensor)
    elif cfg.method == "percentile":
        info = compute_percentile_scales(tensor, cfg.percentile)
    elif cfg.method == "mse":
        info = compute_mse_scales(tensor)
    else:
        raise ValueError(f"Unsupported calibration method: {cfg.method}")
    return float(info["scale"])


@dataclass
class EvaluationSettings:
    hidden_size: int = 768
    ffn_hidden: int = 3072
    num_classes: int = 16
    seq_len: int = 128
    calibration_samples: int = 64
    eval_samples: int = 128
    seed: int = 7
    calibration: CalibrationConfig = field(
        default_factory=lambda: CalibrationConfig(method="percentile", percentile=99.9)
    )


class PolicyEvaluator:
    """Evaluate quantization policies on a synthetic workload."""

    def __init__(self, settings: EvaluationSettings) -> None:
        self.settings = settings
        torch.manual_seed(settings.seed)
        self._base_model = ToyTransformer(
            hidden_size=settings.hidden_size,
            ffn_hidden=settings.ffn_hidden,
            num_classes=settings.num_classes,
        )
        self._base_state = copy.deepcopy(self._base_model.state_dict())
        self._generator = torch.Generator().manual_seed(settings.seed)
        full_dataset = _generate_synthetic_dataset(
            self._base_model,
            num_samples=settings.calibration_samples + settings.eval_samples,
            seq_len=settings.seq_len,
            hidden_size=settings.hidden_size,
            seed=settings.seed,
        )
        inputs, labels = full_dataset.tensors
        total = int(settings.calibration_samples + settings.eval_samples)
        calib_n = int(settings.calibration_samples)
        eval_n = int(settings.eval_samples)
        # Seeded random split for calibration/eval subsets
        perm = torch.randperm(total, generator=self._generator)
        calib_idx = perm[:calib_n]
        eval_idx = perm[calib_n : calib_n + eval_n]
        calib_inputs = inputs.index_select(0, calib_idx)
        calib_labels = labels.index_select(0, calib_idx)
        eval_inputs = inputs.index_select(0, eval_idx)
        eval_labels = labels.index_select(0, eval_idx)

        self._calibration_dataset = TensorDataset(calib_inputs, calib_labels)
        self._evaluation_dataset = TensorDataset(eval_inputs, eval_labels)

        self._calibration_loader = DataLoader(self._calibration_dataset, batch_size=16, shuffle=False)
        self._evaluation_loader = DataLoader(self._evaluation_dataset, batch_size=32, shuffle=False)

    def _clone_base_model(self) -> ToyTransformer:
        model = ToyTransformer(
            hidden_size=self.settings.hidden_size,
            ffn_hidden=self.settings.ffn_hidden,
            num_classes=self.settings.num_classes,
        )
        model.load_state_dict(self._base_state)
        return model

    def _collect_activation_scales(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        activations: Dict[str, List[torch.Tensor]] = defaultdict(list)
        hooks = []

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                def capture(module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor, key=name) -> None:
                    activations[key].append(output.detach().cpu())

                hooks.append(module.register_forward_hook(capture))

        model.eval()
        with torch.no_grad():
            for batch, _ in self._calibration_loader:
                model(batch)

        for hook in hooks:
            hook.remove()

        scales: Dict[str, torch.Tensor] = {}
        for name, tensors in activations.items():
            merged = _merge_tensors(tensors)
            if merged.numel() > 1_000_000:
                idx = torch.randperm(merged.numel(), generator=self._generator)[:1_000_000]
                merged = merged[idx]
            scale_value = _compute_scale(merged, self.settings.calibration)
            scales[name] = torch.tensor(scale_value, dtype=torch.float32)
        return scales

    def _prepare_quantized_model(
        self,
        policy: Dict[str, Dict[str, Dict[str, str]]],
        backend: str,
    ) -> nn.Module:
        model = self._clone_base_model()
        act_scales = self._collect_activation_scales(model)
        apply_policy_to_model(model, policy=policy, backend=backend, act_scales=act_scales)
        model.eval()
        return model

    def evaluate_accuracy(self, policy: Dict[str, Dict[str, Dict[str, str]]], backend: str) -> float:
        model = self._prepare_quantized_model(policy, backend)
        correct = 0
        total = 0
        with torch.no_grad():
            for batch, labels in self._evaluation_loader:
                logits = model(batch)
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.numel()
        return correct / max(total, 1)

    def measure_latency_ms(
        self,
        policy: Dict[str, Dict[str, Dict[str, str]]],
        backend: str,
        warmup: int = 2,
        runs: int = 5,
    ) -> float:
        model = self._prepare_quantized_model(policy, backend)
        batches = list(self._evaluation_loader)
        if not batches:
            return 0.0

        with torch.no_grad():
            for _ in range(warmup):
                for batch, _ in batches:
                    model(batch)

            start = time.perf_counter()
            for _ in range(runs):
                for batch, _ in batches:
                    model(batch)
            end = time.perf_counter()

        total_batches = len(batches) * runs
        return (end - start) * 1000.0 / max(total_batches, 1)
