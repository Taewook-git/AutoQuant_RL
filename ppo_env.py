"""
PPO environment for mixed-precision PTQ.

Implements per-tensor action sequencing with backend-aware device masks and
latency-aware rewards. Observations are emitted as dense feature vectors suitable
for PPO-style policies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from latency_predictor import LatencyPredictor
from memory_predictor import WeightSizePredictor
from precision_modes import get_precision_mode_for_pair


WEIGHT_TO_IDX = {"fp32": 0, "fp16": 1, "fp8": 2, "fp4": 3, "w8": 4, "w4": 5}
ACT_TO_IDX = {"a32": 0, "a16": 1, "a8": 2, "a4": 3}
_WEIGHT_BITS = {"fp32": 32, "fp16": 16, "fp8": 8, "fp4": 4, "w8": 8, "w4": 4}
_ACT_BITS = {"a32": 32, "a16": 16, "a8": 8, "a4": 4}


@dataclass
class TensorSpec:
    layer: str
    module: str
    op: str
    shape: Sequence[int]
    gemm: Sequence[int]
    weight_choices: Sequence[str]
    act_choices: Sequence[str]
    # ``None`` preserves the legacy independent W/A action space.  A non-empty
    # sequence enables joint paired-precision sampling and validation.
    precision_pairs: Optional[Sequence[Tuple[str, str]]] = None

    def feature_vector(self, total_steps: int, idx: int, op_id: int) -> torch.Tensor:
        layer_ratio = idx / max(total_steps - 1, 1)
        if self.gemm:
            dims = [float(v) for v in self.gemm[:3]]
        else:
            dims = [float(v) for v in self.shape[:3]]
        while len(dims) < 3:
            dims.append(1.0)
        log_dims = [torch.log(torch.tensor(max(d, 1.0))).item() for d in dims]
        return torch.tensor([layer_ratio, log_dims[0], log_dims[1], log_dims[2], op_id], dtype=torch.float32)


@dataclass
class EnvConfig:
    backend: str
    baseline_accuracy: float
    lat_weight: float = 1.0
    acc_weight: float = 10.0
    bops_weight: float = 1.0
    weight_penalty: float = 0.0
    target_latency_ms: Optional[float] = None
    tolerance_ratio: float = 0.02
    violation_penalty: float = 100.0
    # Historical searches tolerate evaluator failures and retain the baseline
    # accuracy.  Production Spark searches must not turn a failed native model
    # evaluation into an apparently valid candidate.
    fail_on_evaluator_error: bool = False

    def __post_init__(self) -> None:
        if self.target_latency_ms is not None and float(self.target_latency_ms) <= 0.0:
            raise ValueError("target_latency_ms must be positive when latency budgeting is enabled")
        if float(self.tolerance_ratio) < 0.0:
            raise ValueError("tolerance_ratio must be non-negative")
        if float(self.violation_penalty) < 0.0:
            raise ValueError("violation_penalty must be non-negative")


EvalFn = Callable[[Dict[str, Dict[str, Dict[str, str]]]], Dict[str, float]]


class PPOEnv:
    def __init__(
        self,
        tensor_specs: Sequence[TensorSpec],
        latency_predictor: LatencyPredictor,
        cfg: EnvConfig,
        eval_policy_fn: Optional[EvalFn] = None,
        size_predictor: Optional[WeightSizePredictor] = None,
    ) -> None:
        if not tensor_specs:
            raise ValueError("tensor_specs must be non-empty")
        self.tensor_specs = list(tensor_specs)
        self._spec_by_key = {(spec.layer, spec.module): spec for spec in self.tensor_specs}
        self.latency_predictor = latency_predictor
        self.cfg = cfg
        self.eval_policy_fn = eval_policy_fn
        self.size_predictor = size_predictor

        # Latency term multiplier
        self.lat_weight = 1.0
        self._step_idx = 0
        self._actions: List[Tuple[str, str, str, Dict[str, str]]] = []
        self._metadata: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._last_metrics: Dict[str, float] = {
            "accuracy": cfg.baseline_accuracy,
            "latency_ms": 0.0,
            "weight_size_bytes": 0.0,
        }
        self._baseline_latency_ms: float = 0.0
        self._baseline_weight_size_bytes: float = 0.0
        self._op_to_id: Dict[str, float] = {}

        # Precompute FLOPs per spec and FP32 BitOps baseline
        self._flops: Dict[Tuple[str, str], float] = {}
        self._bitops_baseline: float = 0.0

        # Precompute metadata structure for latency predictor
        for spec in self.tensor_specs:
            if spec.op not in self._op_to_id:
                self._op_to_id[spec.op] = float(len(self._op_to_id))
            self._metadata.setdefault(spec.layer, {})[spec.module] = {
                "op": spec.op,
                "shape": list(spec.shape),
                "gemm": list(spec.gemm),
            }
            mkn = spec.gemm[:3] if spec.gemm else spec.shape[:3]
            m = float(mkn[0]) if len(mkn) > 0 else 1.0
            k = float(mkn[1]) if len(mkn) > 1 else 1.0
            n = float(mkn[2]) if len(mkn) > 2 else 1.0
            flops = 2.0 * max(m, 1.0) * max(k, 1.0) * max(n, 1.0)
            self._flops[(spec.layer, spec.module)] = flops
            # The baseline follows the study contract:
            # paired GPU=W32A32, legacy GPU=W32A16, CPU=W32A32.
            baseline_act_bits = (
                32.0
                if spec.precision_pairs is not None or self.cfg.backend != "gpu"
                else 16.0
            )
            self._bitops_baseline += flops * 32.0 * baseline_act_bits

        # Normalize op embeddings to 0-1 range
        denom = max(len(self._op_to_id) - 1, 1)
        for op, idx in self._op_to_id.items():
            self._op_to_id[op] = idx / denom if denom else 0.0

        # Precompute baseline FP32 policy latency/size for diff-based rewards
        try:
            baseline_policy: Dict[str, Dict[str, Dict[str, str]]] = {}
            for spec in self.tensor_specs:
                # Joint GPU studies use an actual W32A32 reference.  Legacy GPU
                # configs remain W32A16 for backward compatibility.
                default_a = (
                    "a32"
                    if spec.precision_pairs is not None
                    else ("a16" if self.cfg.backend == "gpu" else "a32")
                )
                baseline_policy.setdefault(spec.layer, {})[spec.module] = {"w": "fp32", "a": default_a}
            self._baseline_latency_ms = float(
                self.latency_predictor.predict_latency_ms(baseline_policy, metadata=self._metadata)
            )
            if self.size_predictor is not None:
                self._baseline_weight_size_bytes = float(
                    self.size_predictor.predict_size_bytes(baseline_policy, metadata=self._metadata)
                )
        except Exception:
            self._baseline_latency_ms = 0.0
            self._baseline_weight_size_bytes = 0.0


    def set_lat_weight(self, value: float) -> None:
        self.lat_weight = max(float(value), 1.0)

    def current_spec(self) -> TensorSpec:
        idx = max(0, min(self._step_idx, len(self.tensor_specs) - 1))
        return self.tensor_specs[idx]

    def last_metrics(self) -> Dict[str, float]:
        return dict(self._last_metrics)

    @property
    def action_space(self) -> Dict[str, Sequence[Any]]:
        # Assumes uniform menu per tensor spec (backend already filtered upstream)
        space: Dict[str, Sequence[Any]] = {
            "weights": list(WEIGHT_TO_IDX.keys()),
            "activations": list(ACT_TO_IDX.keys()),
        }
        paired = {
            (str(weight).lower(), str(activation).lower())
            for spec in self.tensor_specs
            for weight, activation in (spec.precision_pairs or ())
        }
        if paired:
            space["precision_pairs"] = sorted(paired)
        return space

    def reset(self) -> torch.Tensor:
        self._step_idx = 0
        self._actions.clear()
        self._last_metrics = {"accuracy": self.cfg.baseline_accuracy, "latency_ms": 0.0, "weight_size_bytes": 0.0}
        return self._build_observation(prev_action=None)

    def partial_policy(self) -> Dict[str, Dict[str, Dict[str, str]]]:
        """Return the policy composed of actions taken so far in the current episode."""
        policy: Dict[str, Dict[str, Dict[str, str]]] = {}
        for layer, module, _op, action in self._actions:
            policy.setdefault(layer, {})[module] = dict(action)
        return policy

    def progress_so_far(self) -> Tuple[float, float]:
        """Return cumulative predicted latency(ms) and size(bytes) for actions taken so far.

        Latency is aggregated from the LUT; size uses the optional size predictor.
        Returns (latency_ms_so_far, size_bytes_so_far).
        """
        pol = self.partial_policy()
        latency = 0.0
        size_b = 0.0
        if pol:
            try:
                latency = float(self.latency_predictor.predict_latency_ms(pol, metadata=self._metadata))
            except Exception:
                latency = 0.0
            if self.size_predictor is not None:
                try:
                    size_b = float(self.size_predictor.predict_size_bytes(pol, metadata=self._metadata))
                except Exception:
                    size_b = 0.0
        return latency, size_b

    def progress_ratios_so_far(self) -> Tuple[float, float]:
        """Return normalized progress ratios vs FP32 totals for latency and size.

        latency_ratio = L_so_far / L_fp32_total
        size_ratio    = S_so_far / S_fp32_total  (0 if size predictor absent or fp32 total==0)
        """
        lat_so_far, size_so_far = self.progress_so_far()
        base_lat = max(self._baseline_latency_ms, 1e-6)
        lat_ratio = float(lat_so_far) / base_lat
        base_size = max(self._baseline_weight_size_bytes, 0.0)
        if base_size <= 0.0:
            size_ratio = 0.0
        else:
            size_ratio = float(size_so_far) / max(base_size, 1e-6)
        # Clip to a stable range to avoid outliers dominating training dynamics
        lat_ratio = max(0.0, min(lat_ratio, 1.2))
        size_ratio = max(0.0, min(size_ratio, 1.2))
        return lat_ratio, size_ratio

    def _build_observation(
        self,
        prev_action: Optional[Tuple[str, str]] = None,
        index_override: Optional[int] = None,
    ) -> torch.Tensor:
        idx = self._step_idx if index_override is None else index_override
        idx = max(0, min(idx, len(self.tensor_specs) - 1))
        spec = self.tensor_specs[idx]
        total_steps = len(self.tensor_specs)
        op_id = self._op_to_id.get(spec.op, 0.0)
        base_vec = spec.feature_vector(total_steps=total_steps, idx=idx, op_id=op_id)
        last_w = WEIGHT_TO_IDX.get(prev_action[0], 0) if prev_action else 0
        last_a = ACT_TO_IDX.get(prev_action[1], 0) if prev_action else 0
        metrics = torch.tensor([
            self._last_metrics.get("accuracy", self.cfg.baseline_accuracy),
            self._last_metrics.get("latency_ms", 0.0),
            float(getattr(self.cfg, "lat_weight", self.lat_weight)),
            self._last_metrics.get("weight_size_bytes", 0.0) / 1e6,
        ], dtype=torch.float32)
        action_enc = torch.tensor([last_w / 3.0, last_a / 3.0], dtype=torch.float32)
        return torch.cat([base_vec, metrics, action_enc])

    def _validate_action(self, spec: TensorSpec, action: Dict[str, str]) -> Tuple[str, str]:
        w = action.get("w")
        a = action.get("a")
        if w not in spec.weight_choices:
            raise ValueError(f"Invalid weight precision {w} for {spec.op} ({spec.weight_choices})")
        if a not in spec.act_choices:
            raise ValueError(f"Invalid activation precision {a} for {spec.op} ({spec.act_choices})")
        if spec.precision_pairs is not None:
            # Validate against the canonical Spark study modes first so that a
            # typo or unsupported cross-pair fails with a precise diagnostic.
            get_precision_mode_for_pair(str(w), str(a))
            allowed_pairs = {
                (str(weight).lower(), str(activation).lower())
                for weight, activation in spec.precision_pairs
            }
            pair = (str(w).lower(), str(a).lower())
            if pair not in allowed_pairs:
                legal = ", ".join(f"{weight}/{activation}" for weight, activation in sorted(allowed_pairs))
                raise ValueError(f"Invalid paired precision {w}/{a} for {spec.op}; allowed pairs: {legal}")
        return w, a

    def _finalize_policy(self) -> Dict[str, Dict[str, Dict[str, str]]]:
        policy: Dict[str, Dict[str, Dict[str, str]]] = {}
        for layer, module, _, action in self._actions:
            policy.setdefault(layer, {})[module] = action
        return policy

    def _evaluate_policy(self, policy: Dict[str, Dict[str, Dict[str, str]]]) -> Dict[str, float]:
        for layer, modules in policy.items():
            for module, action in modules.items():
                spec = self._spec_by_key.get((layer, module))
                if spec is not None:
                    self._validate_action(spec, action)

        # Latency from LUT (ms)
        latency_ms = float(self.latency_predictor.predict_latency_ms(policy, metadata=self._metadata))

        # Optional weight-size prediction (bytes)
        weight_size_bytes = 0.0
        if self.size_predictor is not None:
            try:
                weight_size_bytes = float(self.size_predictor.predict_size_bytes(policy, metadata=self._metadata))
            except Exception:
                weight_size_bytes = 0.0

        # Accuracy from evaluator (if provided); otherwise use baseline for deltas only
        accuracy = float(self.cfg.baseline_accuracy)
        if self.eval_policy_fn is not None:
            try:
                metrics = self.eval_policy_fn(policy) or {}
                if not isinstance(metrics, Mapping):
                    raise TypeError("policy evaluator must return a metrics mapping")
                if self.cfg.fail_on_evaluator_error and "accuracy" not in metrics:
                    raise KeyError("policy evaluator metrics must contain accuracy")
                accuracy = float(metrics.get("accuracy", accuracy))
                if not math.isfinite(accuracy):
                    raise ValueError("policy evaluator returned a non-finite accuracy")
            except Exception as exc:
                if self.cfg.fail_on_evaluator_error:
                    raise RuntimeError("policy evaluator failed in fail-closed mode") from exc
                metrics = {}
                accuracy = float(self.cfg.baseline_accuracy)
        else:
            metrics = {}

        # Baseline and ratios
        baseline_ms = max(float(self._baseline_latency_ms), 1e-6)
        latency_delta_ms = float(latency_ms) - baseline_ms
        latency_ratio = float(latency_ms) / baseline_ms  # vs FP32 baseline
        latency_delta_ratio = latency_ratio - 1.0

        target_latency_ms = (
            float(self.cfg.target_latency_ms)
            if self.cfg.target_latency_ms is not None
            else 0.0
        )
        budget_enabled = self.cfg.target_latency_ms is not None
        budget_limit_ms = (
            target_latency_ms * (1.0 + float(self.cfg.tolerance_ratio))
            if budget_enabled
            else 0.0
        )
        budget_violation_ms = (
            max(0.0, float(latency_ms) - budget_limit_ms)
            if budget_enabled
            else 0.0
        )
        budget_violation_ratio = (
            budget_violation_ms / max(target_latency_ms, 1e-6)
            if budget_enabled
            else 0.0
        )
        budget_feasible = (not budget_enabled) or budget_violation_ms <= 0.0
        budget_penalty = (
            float(self.cfg.violation_penalty) * budget_violation_ratio
            if budget_enabled
            else 0.0
        )

        # BitOps: sum(flops * weight_bits * activation_bits), normalized by
        # the study baseline (paired/CPU=W32A32, legacy GPU=W32A16).
        bitops_total = 0.0
        for (layer, mods) in policy.items():
            for mod, act in mods.items():
                fl = float(self._flops.get((layer, mod), 0.0))
                wb = _WEIGHT_BITS.get(str(act.get("w", "fp32")), 32)
                ab = _ACT_BITS.get(str(act.get("a", "a32")), 32)
                bitops_total += fl * float(wb) * float(ab)
        bitops_ratio = (bitops_total / max(self._bitops_baseline, 1e-6)) if self._bitops_baseline > 0 else 1.0

        # No size constraint; keep size for logging only

        # Accuracy delta vs FP32 baseline
        acc_diff = max(0.0, float(self.cfg.baseline_accuracy) - float(accuracy))


        # Total reward
        reward = (
            - float(getattr(self.cfg, "acc_weight", 10.0)) * acc_diff
            - float(getattr(self.cfg, "lat_weight", self.lat_weight)) * float(latency_ratio)
            - float(getattr(self.cfg, "bops_weight", 1.0)) * (bitops_ratio - 1.0)
            - float(self.cfg.weight_penalty) * float(len(policy))
            - float(budget_penalty)
        )

        extra_metrics = {k: float(v) for k, v in metrics.items() if k not in {"accuracy"}}

        self._last_metrics = {
            "accuracy": float(accuracy),
            "latency_ms": float(latency_ms),
            "acc_diff": float(acc_diff),
            "reward": float(reward),
            "weight_size_bytes": float(weight_size_bytes),
            "baseline_latency_ms": float(baseline_ms),
            "latency_delta_ms": float(latency_delta_ms),
            "latency_delta_ratio": float(latency_delta_ratio),
            "latency_ratio": float(latency_ratio),
            "latency_budget_enabled": float(budget_enabled),
            "latency_budget_target_ms": float(target_latency_ms),
            "latency_budget_limit_ms": float(budget_limit_ms),
            "latency_budget_tolerance_ratio": float(self.cfg.tolerance_ratio),
            "latency_budget_feasible": float(budget_feasible),
            "latency_budget_violation_ms": float(budget_violation_ms),
            "latency_budget_violation_ratio": float(budget_violation_ratio),
            "latency_budget_penalty": float(budget_penalty),
            "bitops_total": float(bitops_total),
            "bitops_ratio": float(bitops_ratio),
        }
        # Two-anchor and acc_norm logging removed
        self._last_metrics.update(extra_metrics)
        return {
            "reward": float(reward),
            "accuracy": float(accuracy),
            "latency_ms": float(latency_ms),
            "weight_size_bytes": float(weight_size_bytes),
            "baseline_latency_ms": float(baseline_ms),
            "latency_delta_ms": float(latency_delta_ms),
            "latency_delta_ratio": float(latency_delta_ratio),
            "latency_ratio": float(latency_ratio),
            "latency_budget_enabled": float(budget_enabled),
            "latency_budget_target_ms": float(target_latency_ms),
            "latency_budget_limit_ms": float(budget_limit_ms),
            "latency_budget_tolerance_ratio": float(self.cfg.tolerance_ratio),
            "latency_budget_feasible": float(budget_feasible),
            "latency_budget_violation_ms": float(budget_violation_ms),
            "latency_budget_violation_ratio": float(budget_violation_ratio),
            "latency_budget_penalty": float(budget_penalty),
            "bitops_total": float(bitops_total),
            "bitops_ratio": float(bitops_ratio),
            "accuracy_diff": float(acc_diff),
            "acc_norm": float(self._last_metrics.get("acc_norm", 0.0)),
            "lat_norm": float(self._last_metrics.get("lat_norm", 0.0)),
            **extra_metrics,
        }

    def step(self, action: Dict[str, str]) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        spec = self.tensor_specs[self._step_idx]
        w_prec, a_prec = self._validate_action(spec, action)

        self._actions.append((spec.layer, spec.module, spec.op, {"w": w_prec, "a": a_prec}))
        prev_action = (w_prec, a_prec)
        self._step_idx += 1

        done = self._step_idx >= len(self.tensor_specs)
        reward = 0.0
        info: Dict[str, Any] = {}

        if done:
            policy = self._finalize_policy()
            metrics = self._evaluate_policy(policy)
            reward = metrics["reward"]
            info = {
                "policy": policy,
                "metrics": metrics,
                "missing_lut": self.latency_predictor.missing_entries(),
                "missing_size": (self.size_predictor.missing_entries() if self.size_predictor is not None else []),
            }
            next_obs = self._build_observation(prev_action=prev_action, index_override=len(self.tensor_specs) - 1)
        else:
            next_obs = self._build_observation(prev_action=prev_action)

        return next_obs, reward, done, info

    # Public evaluation helper (no stepping): compute metrics and reward for a full policy
    def evaluate_policy_metrics(self, policy: Dict[str, Dict[str, Dict[str, str]]]) -> Dict[str, float]:
        return self._evaluate_policy(policy)

    def set_baseline_accuracy(self, value: float) -> None:
        try:
            self.cfg.baseline_accuracy = float(value)
        except Exception:
            pass

    # Legacy anchor metrics removed
