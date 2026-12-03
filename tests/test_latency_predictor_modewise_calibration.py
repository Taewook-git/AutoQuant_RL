import json
import math
from pathlib import Path

import pytest

from latency_predictor import (
    MODE_SCALE_CALIBRATION_METHOD,
    LatencyPredictor,
    PredictorConfig,
)
from precision_modes import GPU_PAIRED_MODES, GPU_PAIRED_PRECISION_PAIRS


def _write_lut(path: Path) -> None:
    entries = []
    for index, mode in enumerate(GPU_PAIRED_MODES.values(), start=1):
        entries.append(
            {
                "op": f"op_{mode.key}",
                "shape": [1, 1, index],
                "gemm": [8, 16, 8 * index],
                "w_prec": mode.weight,
                "a_prec": mode.activation,
                "latency_ms": float(index),
            }
        )
    path.write_text(json.dumps({"entries": entries}), encoding="utf-8")


def _mixed_policy() -> tuple[dict, dict]:
    policy = {"layer": {}}
    metadata = {"layer": {}}
    for index, mode in enumerate(GPU_PAIRED_MODES.values(), start=1):
        module = f"module_{mode.key}"
        policy["layer"][module] = mode.policy_entry()
        metadata["layer"][module] = {
            "op": f"op_{mode.key}",
            "shape": [1, 1, index],
            "gemm": [8, 16, 8 * index],
        }
    return policy, metadata


def test_modewise_calibration_scales_each_raw_mode_contribution(tmp_path: Path) -> None:
    lut_path = tmp_path / "lut.json"
    _write_lut(lut_path)
    scales = {
        "fp32_a32": 2.0,
        "fp16_a16": 3.0,
        "fp8_a8": 4.0,
        "fp4_a4": 5.0,
    }
    predictor = LatencyPredictor(
        PredictorConfig(
            backend="gpu",
            lut_path=lut_path,
            strict_missing=True,
            calibration_enabled=True,
            calibration_method_label=MODE_SCALE_CALIBRATION_METHOD,
            calibration_mode_scales=scales,
            legal_precision_pairs=GPU_PAIRED_PRECISION_PAIRS,
        )
    )

    policy, metadata = _mixed_policy()

    assert predictor.predict_latency_ms(policy, metadata) == pytest.approx(
        1.0 * 2.0 + 2.0 * 3.0 + 3.0 * 4.0 + 4.0 * 5.0
    )


def test_legacy_affine_calibration_remains_aggregate_level(tmp_path: Path) -> None:
    lut_path = tmp_path / "lut.json"
    _write_lut(lut_path)
    predictor = LatencyPredictor(
        PredictorConfig(
            backend="gpu",
            lut_path=lut_path,
            strict_missing=True,
            calibration_enabled=True,
            calibration_method_label="legacy_test",
            calibration_a=2.0,
            calibration_b=0.75,
            legal_precision_pairs=GPU_PAIRED_PRECISION_PAIRS,
        )
    )

    policy, metadata = _mixed_policy()

    assert predictor.predict_latency_ms(policy, metadata) == pytest.approx(
        2.0 * (1.0 + 2.0 + 3.0 + 4.0) + 0.75
    )


@pytest.mark.parametrize(
    "scales",
    [
        {"fp32_a32": 1.0, "fp16_a16": 1.0, "fp8_a8": 1.0},
        {
            "fp32_a32": 1.0,
            "fp16_a16": 1.0,
            "fp8_a8": 1.0,
            "fp4_a4": 1.0,
            "unexpected": 1.0,
        },
        {
            "fp32_a32": 1.0,
            "fp16_a16": 1.0,
            "fp8_a8": 1.0,
            "fp4_a4": 0.0,
        },
        {
            "fp32_a32": 1.0,
            "fp16_a16": 1.0,
            "fp8_a8": math.inf,
            "fp4_a4": 1.0,
        },
        {
            "fp32_a32": 1.0,
            "fp16_a16": True,
            "fp8_a8": 1.0,
            "fp4_a4": 1.0,
        },
    ],
)
def test_modewise_calibration_rejects_invalid_scales(
    tmp_path: Path,
    scales: dict[str, float],
) -> None:
    lut_path = tmp_path / "lut.json"
    _write_lut(lut_path)

    with pytest.raises((TypeError, ValueError), match="calibration_mode_scales"):
        LatencyPredictor(
            PredictorConfig(
                backend="gpu",
                lut_path=lut_path,
                calibration_enabled=True,
                calibration_method_label=MODE_SCALE_CALIBRATION_METHOD,
                calibration_mode_scales=scales,
            )
        )


def test_enabled_modewise_calibration_requires_scales(tmp_path: Path) -> None:
    lut_path = tmp_path / "lut.json"
    _write_lut(lut_path)

    with pytest.raises(ValueError, match="requires calibration_mode_scales"):
        LatencyPredictor(
            PredictorConfig(
                backend="gpu",
                lut_path=lut_path,
                calibration_enabled=True,
                calibration_method_label=MODE_SCALE_CALIBRATION_METHOD,
            )
        )
