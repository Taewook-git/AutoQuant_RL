from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import evaluate_latency
from precision_modes import GPU_PAIRED_PRECISION_PAIRS


class _FakePredictor:
    configs: list[Any] = []
    calls = 0

    def __init__(self, config: Any) -> None:
        self.configs.append(config)

    def predict_latency_ms(self, policy: dict[str, Any], metadata: dict[str, Any]) -> float:
        assert policy
        assert metadata == {"layer": {"q_proj": {"shape": [1, 2, 3]}}}
        type(self).calls += 1
        return 7.25


class _FakeEvaluator:
    evaluate_accuracy_calls = 0
    init_environment: dict[str, str | None] = {}
    last_cfg: Any = None
    route_status = "pass"
    route_errors: list[str] = []
    components = {"text_ms": 2.0, "image_ms": 3.0, "joint_ms": 5.0}
    batch_sizes = {"text": 16, "image": 16}

    def __init__(self, backend: str, cfg: Any) -> None:
        self.backend = backend
        self.cfg = cfg
        self.model_name = cfg.model_name or "example/model"
        self.workload = cfg.workload
        self.device = "cuda:0"
        type(self).last_cfg = cfg
        type(self).init_environment = {
            name: os.environ.get(name)
            for name in (
                "AUTOQ_PAIRED_PRECISION",
                "AUTOQ_MIN_COVERAGE",
                "AUTOQ_FORCE_BNB",
                "AUTOQ_REAL_BATCH",
                "NVIDIA_TF32_OVERRIDE",
            )
        }

    def metadata(self) -> dict[str, Any]:
        return {"layer": {"q_proj": {"shape": [1, 2, 3]}}}

    def evaluate_accuracy(self, policy: dict[str, Any]) -> float:
        type(self).evaluate_accuracy_calls += 1
        return 0.875

    def measure_latency_components_ms(
        self,
        policy: dict[str, Any],
        warmup: int,
        runs: int,
    ) -> dict[str, float]:
        assert policy
        assert warmup >= 0
        assert runs > 0
        return dict(type(self).components)

    def latency_profile_batch_sizes(self) -> dict[str, int]:
        return dict(type(self).batch_sizes)

    def latency_route_audit(self) -> dict[str, Any]:
        return {
            "status": type(self).route_status,
            "errors": list(type(self).route_errors),
            "wrappers": {"layer.q_proj": {"runtime_routes": {"native_fp16": 9}}},
        }


@pytest.fixture(autouse=True)
def _reset_fakes() -> None:
    _FakePredictor.configs = []
    _FakePredictor.calls = 0
    _FakeEvaluator.evaluate_accuracy_calls = 0
    _FakeEvaluator.init_environment = {}
    _FakeEvaluator.last_cfg = None
    _FakeEvaluator.route_status = "pass"
    _FakeEvaluator.route_errors = []
    _FakeEvaluator.components = {"text_ms": 2.0, "image_ms": 3.0, "joint_ms": 5.0}
    _FakeEvaluator.batch_sizes = {"text": 16, "image": 16}


def _write_inputs(tmp_path: Path, policy: dict[str, Any]) -> tuple[Path, Path, Path]:
    policy_path = tmp_path / "layer_bits.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "latency:\n  strict_missing: true\nevaluation:\n  seed: 9\n",
        encoding="utf-8",
    )
    lut_path = tmp_path / "lut.json"
    lut_path.write_text('{"entries": []}', encoding="utf-8")
    return policy_path, config_path, lut_path


def _install_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate_latency, "LatencyPredictor", _FakePredictor)
    monkeypatch.setattr(
        evaluate_latency,
        "_load_real_evaluator_types",
        lambda: (lambda **kwargs: SimpleNamespace(**kwargs), _FakeEvaluator),
    )
    monkeypatch.setattr(
        evaluate_latency,
        "configure_paired_precision_math",
        lambda: {
            "fp32_semantics": "ieee",
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
        },
    )


def test_precision_mode_summary_infers_uniform_and_mixed() -> None:
    uniform = {
        "layer_0": {
            "q_proj": {"w": "fp16", "a": "a16"},
            "k_proj": {"w": "fp16", "a": "a16"},
        }
    }
    mixed = {
        "layer_0": {
            "q_proj": {"w": "fp16", "a": "a16"},
            "k_proj": {"w": "fp8", "a": "a8"},
        }
    }

    assert evaluate_latency._precision_mode_summary(
        uniform,
        paired_precision=True,
    ) == {
        "mode": "fp16_a16",
        "kind": "uniform",
        "counts": {"fp16_a16": 2},
    }
    summary = evaluate_latency._precision_mode_summary(mixed, paired_precision=True)
    assert summary["mode"] == "mixed"
    assert summary["kind"] == "mixed"
    assert summary["counts"] == {"fp16_a16": 1, "fp8_a8": 1}


def test_latency_components_require_joint_sum() -> None:
    assert evaluate_latency._normalize_latency_components(
        {"text_ms": 1.25, "image_ms": 2.75, "joint_ms": 4.0}
    ) == {"text": 1.25, "image": 2.75, "joint": 4.0}

    with pytest.raises(RuntimeError, match="joint_ms must equal"):
        evaluate_latency._normalize_latency_components(
            {"text_ms": 1.0, "image_ms": 2.0, "joint_ms": 4.0}
        )


def test_paired_profile_sets_exact_environment_skips_accuracy_and_writes_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch)
    for name in (
        "AUTOQ_PAIRED_PRECISION",
        "AUTOQ_MIN_COVERAGE",
        "NVIDIA_TF32_OVERRIDE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUTOQ_FORCE_BNB", "1")

    policy = {
        "layer_0": {
            "q_proj": {"w": "fp16", "a": "a16"},
            "k_proj": {"w": "fp16", "a": "a16"},
        }
    }
    policy_path, config_path, lut_path = _write_inputs(tmp_path, policy)
    json_out = tmp_path / "profiles" / "latency.json"

    evaluate_latency.main(
        [
            "--policy",
            str(policy_path),
            "--config",
            str(config_path),
            "--lut",
            str(lut_path),
            "--mode",
            "profile",
            "--workload",
            "clip_joint",
            "--model-name",
            "example/clip",
            "--warmup",
            "3",
            "--repeats",
            "9",
            "--paired-precision",
            "--json-out",
            str(json_out),
        ]
    )

    assert _FakeEvaluator.evaluate_accuracy_calls == 0
    assert _FakeEvaluator.last_cfg.batch_size == 16
    assert _FakeEvaluator.last_cfg.amp is False
    assert _FakePredictor.calls == 1
    assert _FakeEvaluator.init_environment == {
        "AUTOQ_PAIRED_PRECISION": "1",
        "AUTOQ_MIN_COVERAGE": "1.0",
        "AUTOQ_FORCE_BNB": "0",
        "AUTOQ_REAL_BATCH": "16",
        "NVIDIA_TF32_OVERRIDE": "0",
    }
    assert tuple(_FakePredictor.configs[-1].legal_precision_pairs) == tuple(
        GPU_PAIRED_PRECISION_PAIRS
    )

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    expected_hash = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    assert payload["schema"] == evaluate_latency.LATENCY_PROFILE_SCHEMA
    assert payload["mode"] == "profile"
    assert payload["model"] == {
        "name": "example/clip",
        "workload": "clip_joint",
        "backend": "gpu",
        "device": "cuda:0",
    }
    assert payload["policy_sha256"] == expected_hash
    assert payload["policy"]["sha256"] == expected_hash
    assert payload["precision_mode"] == "fp16_a16"
    assert payload["precision_mode_kind"] == "uniform"
    assert payload["predicted_latency_ms"] == 7.25
    assert payload["latency_ms"] == {"text": 2.0, "image": 3.0, "joint": 5.0}
    assert payload["joint_latency_ms"] == 5.0
    assert payload["fixed_batch_size"] == {"text": 16, "image": 16}
    assert payload["warmup"] == 3
    assert payload["repeats"] == 9
    assert payload["route_audit"]["status"] == "pass"
    assert "accuracy" not in payload


def test_compare_mode_retains_accuracy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch)
    _FakeEvaluator.components = {"text_ms": 2.5, "joint_ms": 2.5}
    _FakeEvaluator.batch_sizes = {"text": 8}
    policy_path, config_path, lut_path = _write_inputs(
        tmp_path,
        {"layer_0": {"q_proj": {"w": "fp16", "a": "a16"}}},
    )
    json_out = tmp_path / "compare.json"

    evaluate_latency.main(
        [
            "--policy",
            str(policy_path),
            "--config",
            str(config_path),
            "--lut",
            str(lut_path),
            "--mode",
            "compare",
            "--json-out",
            str(json_out),
        ]
    )

    assert _FakeEvaluator.evaluate_accuracy_calls == 1
    assert json.loads(json_out.read_text(encoding="utf-8"))["accuracy"] == 0.875


def test_generated_evaluation_config_is_inherited_with_cli_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch)
    policy_path, _, lut_path = _write_inputs(
        tmp_path,
        {"layer_0": {"q_proj": {"w": "fp16", "a": "a16"}}},
    )
    config_path = tmp_path / "model.yaml"
    config_path.write_text(
        json.dumps(
            {
                "latency_lut": {"gpu": str(lut_path)},
                "evaluation": {
                    "workload": "clip_joint",
                    "model_name": "config/model",
                    "device": "cuda:1",
                    "dataset_type": "karpathy",
                    "dataset_karpathy_json": "data/coco.json",
                    "dataset_images_root": "data/images",
                    "dataset_split": "val",
                    "text_field": "caption",
                    "seq_len": 64,
                    "batch_size": 4096,
                    "calibration_samples": 32,
                    "eval_samples": 64,
                    "amp": True,
                    "text_max_length": 64,
                    "image_size": 384,
                    "image_resize": 400,
                    "image_center_crop": 384,
                }
            }
        ),
        encoding="utf-8",
    )

    evaluate_latency.main(
        [
            "--policy",
            str(policy_path),
            "--config",
            str(config_path),
            "--mode",
            "profile",
            "--paired-precision",
            "--model-name",
            "cli/model",
            "--seq-len",
            "77",
            "--dataset-split",
            "test",
            "--dataset-images-root",
            "cli/images",
            "--image-resize",
            "390",
        ]
    )

    real_cfg = _FakeEvaluator.last_cfg
    assert real_cfg.workload == "clip_joint"
    assert real_cfg.model_name == "cli/model"
    assert real_cfg.device_override == "cuda:1"
    assert real_cfg.batch_size == 16
    assert real_cfg.seq_len == 77
    assert real_cfg.image_size == 384
    assert real_cfg.calibration_samples == 32
    assert real_cfg.eval_samples == 64
    assert real_cfg.dataset_type == "karpathy"
    assert real_cfg.dataset_karpathy_json == Path("data/coco.json")
    assert real_cfg.dataset_images_root == Path("cli/images")
    assert real_cfg.dataset_split == "test"
    assert real_cfg.text_field == "caption"
    assert real_cfg.text_max_length == 64
    assert real_cfg.image_resize == 390
    assert real_cfg.image_center_crop == 384
    assert real_cfg.amp is False
    assert _FakePredictor.configs[-1].lut_path == lut_path
    assert _FakePredictor.configs[-1].strict_missing is True


def test_paired_profile_fails_closed_on_timed_model_route_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch)
    _FakeEvaluator.route_status = "fail"
    _FakeEvaluator.route_errors = ["layer.q_proj used bnb_nf4"]
    policy_path, config_path, lut_path = _write_inputs(
        tmp_path,
        {"layer_0": {"q_proj": {"w": "fp4", "a": "a4"}}},
    )
    json_out = tmp_path / "must-not-exist.json"

    with pytest.raises(RuntimeError, match="bnb_nf4"):
        evaluate_latency.main(
            [
                "--policy",
                str(policy_path),
                "--config",
                str(config_path),
                "--lut",
                str(lut_path),
                "--mode",
                "profile",
                "--paired-precision",
                "--json-out",
                str(json_out),
            ]
        )
    assert not json_out.exists()


def test_paired_profile_rejects_non_protocol_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch)
    policy_path, config_path, lut_path = _write_inputs(
        tmp_path,
        {"layer_0": {"q_proj": {"w": "fp16", "a": "a16"}}},
    )

    with pytest.raises(SystemExit) as exc_info:
        evaluate_latency.main(
            [
                "--policy",
                str(policy_path),
                "--config",
                str(config_path),
                "--lut",
                str(lut_path),
                "--mode",
                "profile",
                "--batch-size",
                "8",
                "--paired-precision",
            ]
        )
    assert exc_info.value.code == 2
