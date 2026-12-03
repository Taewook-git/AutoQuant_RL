from __future__ import annotations

import json

import pytest

from latency_predictor import LatencyPredictor, PredictorConfig
from ppo_env import EnvConfig, PPOEnv, TensorSpec
from precision_modes import GPU_PAIRED_PRECISION_PAIRS
from train_search import (
    SPARK_BUDGET_TOLERANCE_RATIO,
    SPARK_BUDGET_VIOLATION_PENALTY,
    _build_tensor_specs,
    _parse_spark_7point_budget,
    _select_top_k_candidate,
)


def _base_config(*, paired: bool) -> dict:
    gpu_space = {
        "weights": ["fp32", "fp16", "fp8", "fp4"],
        # Deliberately legacy A16-only: paired_modes must be authoritative.
        "activations": ["a16"],
    }
    if paired:
        gpu_space["paired_modes"] = "all"
    return {
        "action_space": {
            "gpu": gpu_space,
            "cpu": {
                "weights": ["fp32", "w8", "w4"],
                "activations": ["a32"],
            },
        },
        "tensor_specs": [
            {
                "layer": "layer_0",
                "module": "q_proj",
                "op": "q_proj",
                "shape": [1, 77, 16],
                "gemm": [77, 16, 16],
                "weights": ["fp32", "fp16", "fp8", "fp4", "w8", "w4"],
                "activations": ["a16", "a32"],
            }
        ],
    }


def test_legacy_gpu_and_cpu_specs_remain_independent() -> None:
    cfg = _base_config(paired=False)

    gpu_spec = _build_tensor_specs(cfg, "gpu")[0]
    assert gpu_spec.precision_pairs is None
    assert gpu_spec.weight_choices == ["fp32", "fp16", "fp8", "fp4"]
    assert gpu_spec.act_choices == ["a16"]

    cpu_spec = _build_tensor_specs(cfg, "cpu")[0]
    assert cpu_spec.precision_pairs is None
    assert cpu_spec.weight_choices == ["fp32", "w8", "w4"]
    assert cpu_spec.act_choices == ["a32"]


def test_joint_gpu_specs_expose_only_the_four_canonical_pairs() -> None:
    spec = _build_tensor_specs(_base_config(paired=True), "gpu")[0]

    assert tuple(spec.precision_pairs or ()) == GPU_PAIRED_PRECISION_PAIRS
    assert spec.weight_choices == ["fp32", "fp16", "fp8", "fp4"]
    assert spec.act_choices == ["a32", "a16", "a8", "a4"]


def test_joint_gpu_config_requires_all_four_modes() -> None:
    cfg = _base_config(paired=True)
    cfg["action_space"]["gpu"]["paired_modes"] = ["fp32_a32", "fp16_a16"]

    with pytest.raises(ValueError, match="requires all four"):
        _build_tensor_specs(cfg, "gpu")


class _ConstantPredictor:
    def __init__(self, latency_ms: float = 1.0) -> None:
        self.latency_ms = latency_ms

    def predict_latency_ms(self, policy: dict, metadata: dict | None = None) -> float:
        return self.latency_ms

    def missing_entries(self) -> list:
        return []


def _joint_env() -> PPOEnv:
    spec = TensorSpec(
        layer="layer_0",
        module="q_proj",
        op="q_proj",
        shape=[1, 1, 1],
        gemm=[1, 1, 1],
        weight_choices=["fp32", "fp16", "fp8", "fp4"],
        act_choices=["a32", "a16", "a8", "a4"],
        precision_pairs=GPU_PAIRED_PRECISION_PAIRS,
    )
    cfg = EnvConfig(backend="gpu", baseline_accuracy=1.0)
    return PPOEnv([spec], _ConstantPredictor(), cfg)


@pytest.mark.parametrize(
    ("weight", "activation", "expected_ratio"),
    [
        ("fp32", "a32", 1.0),
        ("fp16", "a16", 0.25),
        ("fp8", "a8", 0.0625),
        ("fp4", "a4", 0.015625),
    ],
)
def test_joint_bitops_accounts_for_both_operands(
    weight: str,
    activation: str,
    expected_ratio: float,
) -> None:
    env = _joint_env()
    policy = {"layer_0": {"q_proj": {"w": weight, "a": activation}}}

    metrics = env.evaluate_policy_metrics(policy)

    assert metrics["bitops_ratio"] == pytest.approx(expected_ratio)


def test_joint_env_rejects_illegal_cross_pair() -> None:
    env = _joint_env()
    policy = {"layer_0": {"q_proj": {"w": "fp32", "a": "a16"}}}

    with pytest.raises(ValueError, match="Illegal GPU precision pair"):
        env.evaluate_policy_metrics(policy)


def test_cpu_a32_bitops_ratio_is_preserved() -> None:
    spec = TensorSpec(
        layer="layer_0",
        module="q_proj",
        op="q_proj",
        shape=[1, 1, 1],
        gemm=[1, 1, 1],
        weight_choices=["fp32", "w8"],
        act_choices=["a32"],
    )
    cfg = EnvConfig(backend="cpu", baseline_accuracy=1.0)
    env = PPOEnv([spec], _ConstantPredictor(), cfg)

    metrics = env.evaluate_policy_metrics(
        {"layer_0": {"q_proj": {"w": "w8", "a": "a32"}}}
    )

    assert metrics["bitops_ratio"] == pytest.approx(0.25)


def test_legacy_gpu_bitops_uses_w32a16_baseline() -> None:
    spec = TensorSpec(
        layer="layer_0",
        module="q_proj",
        op="q_proj",
        shape=[1, 1, 1],
        gemm=[1, 1, 1],
        weight_choices=["fp32", "fp16"],
        act_choices=["a16"],
    )
    env = PPOEnv(
        [spec],
        _ConstantPredictor(),
        EnvConfig(backend="gpu", baseline_accuracy=1.0),
    )

    metrics = env.evaluate_policy_metrics(
        {"layer_0": {"q_proj": {"w": "fp16", "a": "a16"}}}
    )

    assert metrics["bitops_ratio"] == pytest.approx(0.5)


def test_budget_penalty_and_violation_metrics_preserve_legacy_reward() -> None:
    spec = TensorSpec(
        layer="layer_0",
        module="q_proj",
        op="q_proj",
        shape=[1, 1, 1],
        gemm=[1, 1, 1],
        weight_choices=["fp32"],
        act_choices=["a32"],
    )
    policy = {"layer_0": {"q_proj": {"w": "fp32", "a": "a32"}}}
    predictor = _ConstantPredictor(latency_ms=12.0)
    legacy = PPOEnv(
        [spec],
        predictor,
        EnvConfig(backend="gpu", baseline_accuracy=1.0),
    ).evaluate_policy_metrics(policy)
    budgeted = PPOEnv(
        [spec],
        predictor,
        EnvConfig(
            backend="gpu",
            baseline_accuracy=1.0,
            target_latency_ms=10.0,
            tolerance_ratio=0.02,
            violation_penalty=100.0,
        ),
    ).evaluate_policy_metrics(policy)

    assert legacy["latency_budget_enabled"] == 0.0
    assert legacy["latency_budget_penalty"] == 0.0
    assert budgeted["latency_budget_limit_ms"] == pytest.approx(10.2)
    assert budgeted["latency_budget_feasible"] == 0.0
    assert budgeted["latency_budget_violation_ms"] == pytest.approx(1.8)
    assert budgeted["latency_budget_violation_ratio"] == pytest.approx(0.18)
    assert budgeted["latency_budget_penalty"] == pytest.approx(18.0)
    assert budgeted["reward"] == pytest.approx(legacy["reward"] - 18.0)


def test_budget_tolerance_boundary_is_feasible() -> None:
    spec = TensorSpec(
        layer="layer_0",
        module="q_proj",
        op="q_proj",
        shape=[1, 1, 1],
        gemm=[1, 1, 1],
        weight_choices=["fp32"],
        act_choices=["a32"],
    )
    metrics = PPOEnv(
        [spec],
        _ConstantPredictor(latency_ms=10.2),
        EnvConfig(
            backend="gpu",
            baseline_accuracy=1.0,
            target_latency_ms=10.0,
            tolerance_ratio=0.02,
        ),
    ).evaluate_policy_metrics(
        {"layer_0": {"q_proj": {"w": "fp32", "a": "a32"}}}
    )

    assert metrics["latency_budget_feasible"] == 1.0
    assert metrics["latency_budget_violation_ms"] == pytest.approx(0.0)


def test_spark_budget_parser_ignores_historical_top_level_target() -> None:
    parsed = _parse_spark_7point_budget({"target_latency_ms": 7.5})

    assert parsed == (
        None,
        SPARK_BUDGET_TOLERANCE_RATIO,
        SPARK_BUDGET_VIOLATION_PENALTY,
    )


def test_spark_budget_parser_uses_nested_contract_and_defaults() -> None:
    assert _parse_spark_7point_budget(
        {"spark_7point": {"budget": {"target_latency_ms": 7.5}}}
    ) == (
        7.5,
        SPARK_BUDGET_TOLERANCE_RATIO,
        SPARK_BUDGET_VIOLATION_PENALTY,
    )
    assert _parse_spark_7point_budget(
        {
            "spark_7point": {
                "budget": {
                    "target_latency_ms": 8.0,
                    "tolerance_ratio": 0.05,
                    "violation_penalty": 25.0,
                }
            }
        }
    ) == (8.0, 0.05, 25.0)


@pytest.mark.parametrize(
    "budget",
    [
        {"target_latency_ms": 0.0},
        {"target_latency_ms": 1.0, "tolerance_ratio": -0.1},
        {"target_latency_ms": 1.0, "violation_penalty": -1.0},
    ],
)
def test_spark_budget_parser_rejects_invalid_values(budget: dict) -> None:
    with pytest.raises(ValueError):
        _parse_spark_7point_budget({"spark_7point": {"budget": budget}})


def _candidate(
    name: str,
    reward: float,
    accuracy: float,
    latency_ms: float,
) -> tuple[dict, float, dict[str, float]]:
    return (
        {"layer": {"module": {"w": name, "a": "a32"}}},
        reward,
        {"accuracy": accuracy, "latency_ms": latency_ms},
    )


def test_top_k_without_budget_preserves_reward_ordering() -> None:
    low_reward = _candidate("low", 1.0, 0.99, 1.0)
    high_reward = _candidate("high", 2.0, 0.50, 20.0)

    selected = _select_top_k_candidate(
        [low_reward, high_reward],
        target_latency_ms=None,
        tolerance_ratio=0.02,
    )

    assert selected is high_reward


def test_top_k_budget_selects_highest_accuracy_feasible_candidate() -> None:
    fastest = _candidate("fastest", 10.0, 0.70, 8.0)
    accurate = _candidate("accurate", 1.0, 0.90, 10.2)
    infeasible = _candidate("infeasible", 100.0, 0.99, 10.21)

    selected = _select_top_k_candidate(
        [fastest, accurate, infeasible],
        target_latency_ms=10.0,
        tolerance_ratio=0.02,
    )

    assert selected is accurate


def test_top_k_budget_falls_back_to_smallest_violation_then_accuracy() -> None:
    more_accurate = _candidate("more_accurate", 1.0, 0.90, 10.3)
    less_accurate = _candidate("less_accurate", 100.0, 0.80, 10.3)
    larger_violation = _candidate("larger_violation", 1000.0, 0.99, 10.4)

    selected = _select_top_k_candidate(
        [larger_violation, less_accurate, more_accurate],
        target_latency_ms=10.0,
        tolerance_ratio=0.02,
    )

    assert selected is more_accurate


def test_joint_predictor_keeps_exact_pair_instead_of_legacy_shape_fallback(tmp_path) -> None:
    lut_path = tmp_path / "paired_lut.json"
    lut_path.write_text(
        json.dumps(
            {
                "backend": "gpu",
                "entries": [
                    {
                        "op": "q_proj",
                        "shape": [1, 77, 16],
                        "w_prec": "fp8",
                        "a_prec": "a8",
                        "latency_ms": 1.25,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    predictor = LatencyPredictor(
        PredictorConfig(
            backend="gpu",
            lut_path=lut_path,
            strict_missing=True,
            legal_precision_pairs=GPU_PAIRED_PRECISION_PAIRS,
        )
    )
    policy = {"layer_0": {"q_proj": {"w": "fp8", "a": "a8"}}}
    metadata = {
        "layer_0": {
            "q_proj": {
                "op": "q_proj",
                "shape": [1, 77, 16],
                # M=77 is deliberately incompatible with the legacy heuristic.
                "gemm": [77, 16, 16],
            }
        }
    }

    assert predictor.predict_latency_ms(policy, metadata=metadata) == pytest.approx(1.25)


def test_joint_predictor_rejects_cross_pair_before_lut_lookup(tmp_path) -> None:
    lut_path = tmp_path / "empty_lut.json"
    lut_path.write_text(json.dumps({"backend": "gpu", "entries": []}), encoding="utf-8")
    predictor = LatencyPredictor(
        PredictorConfig(
            backend="gpu",
            lut_path=lut_path,
            strict_missing=False,
            legal_precision_pairs=GPU_PAIRED_PRECISION_PAIRS,
        )
    )

    with pytest.raises(ValueError, match="Illegal GPU precision pair"):
        predictor.predict_latency_ms(
            {"layer_0": {"q_proj": {"w": "fp16", "a": "a8"}}},
            metadata={"layer_0": {"q_proj": {"gemm": [8, 16, 16]}}},
        )
