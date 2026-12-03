from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn as nn

if importlib.util.find_spec("transformers") is None:
    transformers_stub = types.ModuleType("transformers")
    transformers_stub.__path__ = []  # type: ignore[attr-defined]
    for name in (
        "AutoModel",
        "AutoModelForSequenceClassification",
        "CLIPImageProcessor",
        "CLIPModel",
        "CLIPTokenizer",
        "SiglipModel",
        "SiglipProcessor",
        "ViTForImageClassification",
    ):
        setattr(transformers_stub, name, object)
    transformers_utils_stub = types.ModuleType("transformers.utils")
    transformers_utils_stub.logging = types.SimpleNamespace(
        set_verbosity_error=lambda: None
    )
    sys.modules["transformers"] = transformers_stub
    sys.modules["transformers.utils"] = transformers_utils_stub

import utils.real_model_evaluator as evaluator_module
import utils.retrieval_evaluator as retrieval_module
from utils.real_model_evaluator import RealModelEvaluator


class _CountingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.text_calls = 0
        self.image_calls = 0

    def text(self, value: torch.Tensor) -> torch.Tensor:
        self.text_calls += 1
        return value + 1

    def image(self, value: torch.Tensor) -> torch.Tensor:
        self.image_calls += 1
        return value + 2


class _RecordingFeatureModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.text_batch: dict[str, torch.Tensor] | None = None
        self.image_batch: dict[str, torch.Tensor] | None = None

    @staticmethod
    def _record(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value.detach().clone() for key, value in batch.items()}

    def get_text_features(self, **batch: torch.Tensor) -> torch.Tensor:
        self.text_batch = self._record(batch)
        return batch["input_ids"][:, :2].to(torch.float32)

    def get_image_features(self, **batch: torch.Tensor) -> torch.Tensor:
        self.image_batch = self._record(batch)
        pixels = batch["pixel_values"]
        return pixels.reshape(pixels.shape[0], -1)[:, :2].to(torch.float32)


def _feature_evaluator() -> RealModelEvaluator:
    evaluator = RealModelEvaluator.__new__(RealModelEvaluator)
    evaluator.cfg = SimpleNamespace(amp=False)
    evaluator.device = torch.device("cpu")
    return evaluator


def _load_eval_suite_for_feature_test(
    monkeypatch: pytest.MonkeyPatch,
) -> types.ModuleType:
    torchvision_stub = types.ModuleType("torchvision")
    torchvision_stub.__path__ = []  # type: ignore[attr-defined]
    torchvision_datasets_stub = types.ModuleType("torchvision.datasets")
    torchvision_stub.datasets = torchvision_datasets_stub
    monkeypatch.setitem(sys.modules, "torchvision", torchvision_stub)
    monkeypatch.setitem(
        sys.modules,
        "torchvision.datasets",
        torchvision_datasets_stub,
    )

    module_name = "_paired_precision_eval_suite_test"
    module_path = Path(__file__).resolve().parents[1] / "utils" / "eval_suite.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def _joint_evaluator(model: _CountingModel) -> RealModelEvaluator:
    evaluator = RealModelEvaluator.__new__(RealModelEvaluator)
    evaluator.device = torch.device("cpu")
    evaluator.workload = "clip_joint"
    evaluator._evaluation_batches = []
    evaluator._evaluation_batches_text = [{"value": torch.ones(3, 2)}]
    evaluator._evaluation_batches_image = [{"value": torch.ones(2, 4)}]
    evaluator._last_latency_route_audit = {}
    evaluator._last_latency_profile_batch_sizes = {}
    evaluator._prepare_quantized_model = MethodType(
        lambda self, policy: model,
        evaluator,
    )
    evaluator._forward_text = MethodType(
        lambda self, timed_model, batch: timed_model.text(batch["value"]),
        evaluator,
    )
    evaluator._forward_image = MethodType(
        lambda self, timed_model, batch: timed_model.image(batch["value"]),
        evaluator,
    )
    return evaluator


@pytest.mark.parametrize(
    ("model_type", "expected_tokens"),
    [("clip_vision_model", 197), ("siglip_vision_model", 196)],
)
def test_joint_metadata_uses_architecture_specific_vision_tokens(
    model_type: str,
    expected_tokens: int,
) -> None:
    evaluator = RealModelEvaluator.__new__(RealModelEvaluator)
    evaluator.workload = "clip_joint"
    evaluator._is_siglip = model_type == "siglip_vision_model"
    evaluator.cfg = SimpleNamespace(seq_len=64, image_size=224, batch_size=16)
    text_config = SimpleNamespace(
        num_hidden_layers=12,
        hidden_size=768,
        intermediate_size=3072,
    )
    vision_config = SimpleNamespace(
        model_type=model_type,
        num_hidden_layers=12,
        hidden_size=768,
        intermediate_size=3072,
        image_size=224,
        patch_size=16,
    )
    evaluator._base_model = SimpleNamespace(
        text_model=SimpleNamespace(config=text_config),
        vision_model=SimpleNamespace(config=vision_config),
    )

    metadata = evaluator.metadata()

    vision_q = metadata["vision_layer_0"]["q_proj"]
    assert vision_q["shape"] == [16, expected_tokens, 768]
    assert vision_q["gemm"] == [16 * expected_tokens, 768, 768]
    assert metadata["text_layer_0"]["q_proj"]["shape"] == [16, 64, 768]


def test_joint_metadata_rejects_siglip2_naflex_contract() -> None:
    evaluator = RealModelEvaluator.__new__(RealModelEvaluator)
    evaluator.workload = "clip_joint"
    evaluator._is_siglip = True
    evaluator.cfg = SimpleNamespace(seq_len=64, image_size=224, batch_size=16)
    text_config = SimpleNamespace(
        num_hidden_layers=12,
        hidden_size=768,
        intermediate_size=3072,
    )
    vision_config = SimpleNamespace(
        model_type="siglip2_vision_model",
        num_hidden_layers=12,
        hidden_size=768,
        intermediate_size=3072,
        image_size=224,
        patch_size=16,
        num_patches=256,
    )
    evaluator._base_model = SimpleNamespace(
        text_model=SimpleNamespace(config=text_config),
        vision_model=SimpleNamespace(config=vision_config),
    )

    with pytest.raises(ValueError, match="NaFlex"):
        evaluator.metadata()


def test_gpu_sample_count_preserves_declared_protocol_without_override() -> None:
    assert evaluator_module._effective_sample_count(
        4096,
        backend="gpu",
        environment_value=None,
        cpu_default_cap=1024,
    ) == 4096


def test_sample_count_keeps_cpu_guard_and_explicit_gpu_override() -> None:
    assert evaluator_module._effective_sample_count(
        4096,
        backend="cpu",
        environment_value=None,
        cpu_default_cap=1024,
    ) == 1024
    assert evaluator_module._effective_sample_count(
        4096,
        backend="gpu",
        environment_value="16",
        cpu_default_cap=1024,
    ) == 16


def test_paired_precision_batch_padding_repeats_last_sample_without_drop() -> None:
    batch = {
        "input_ids": torch.arange(60).reshape(15, 4),
        "attention_mask": torch.arange(45).reshape(15, 3),
    }

    padded, original_batch_size, executed_batch_size = (
        evaluator_module._pad_paired_precision_batch(batch)
    )

    assert original_batch_size == 15
    assert executed_batch_size == 16
    assert padded is not batch
    for key, value in batch.items():
        assert padded[key].shape[0] == 16
        assert torch.equal(padded[key][:15], value)
        assert torch.equal(padded[key][-1], value[-1])
        assert padded[key].dtype == value.dtype
        assert padded[key].device == value.device


def test_paired_precision_batch_padding_is_identity_for_aligned_batch() -> None:
    batch = {"input_ids": torch.ones(16, 4)}
    features = torch.ones(16, 8)

    padded, original_batch_size, executed_batch_size = (
        evaluator_module._pad_paired_precision_batch(batch)
    )
    restored = evaluator_module._restore_paired_precision_features(
        features,
        original_batch_size=original_batch_size,
        executed_batch_size=executed_batch_size,
        context="test_features",
    )

    assert padded is batch
    assert original_batch_size == executed_batch_size == 16
    assert restored is features


def test_paired_precision_feature_forward_pads_single_prompt_and_omits_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    input_ids = torch.arange(77).reshape(1, 77)
    observed: dict[str, torch.Tensor] = {}

    def forward(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        observed.update(batch)
        return batch["input_ids"][:, :2].to(torch.float32)

    features = evaluator_module._forward_paired_precision_features(
        forward,
        {"input_ids": input_ids, "attention_mask": None},
        output_to_tensor=lambda output: output,
        context="single_prompt",
    )

    assert set(observed) == {"input_ids"}
    assert observed["input_ids"].shape == (16, 77)
    assert torch.equal(observed["input_ids"][0], input_ids[0])
    assert torch.equal(observed["input_ids"][-1], input_ids[0])
    assert features.shape == (1, 2)
    assert torch.equal(features, input_ids[:, :2].to(torch.float32))


@pytest.mark.parametrize(
    ("paired_precision", "executed_batch_size"),
    [(True, 16), (False, 1)],
)
def test_eval_suite_single_prompt_uses_shared_paired_precision_forward(
    monkeypatch: pytest.MonkeyPatch,
    paired_precision: bool,
    executed_batch_size: int,
) -> None:
    if paired_precision:
        monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    else:
        monkeypatch.delenv("AUTOQ_PAIRED_PRECISION", raising=False)
    eval_suite = _load_eval_suite_for_feature_test(monkeypatch)

    class Tokenizer:
        def __call__(self, prompts: list[str], **_kwargs: object):
            assert len(prompts) == 1
            return {
                "input_ids": torch.arange(77).reshape(1, 77),
                "attention_mask": torch.ones(1, 77, dtype=torch.long),
            }

    class Model(nn.Module):
        config = SimpleNamespace(model_type="clip")

        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []

        def get_text_features(self, **batch: torch.Tensor) -> torch.Tensor:
            self.batch_sizes.append(int(batch["input_ids"].shape[0]))
            return batch["input_ids"][:, :2].to(torch.float32) + 1.0

    model = Model()
    evaluator = eval_suite.ZeroShotEvaluator(
        model,
        processor=object(),
        tokenizer=Tokenizer(),
        device=torch.device("cpu"),
    )

    features = evaluator._build_text_features(["cat"], ["a photo of a {}"])

    assert model.batch_sizes == [executed_batch_size]
    assert features.shape == (1, 2)


@pytest.mark.parametrize("tower", ["text", "image"])
@pytest.mark.parametrize(
    ("paired_precision", "expected_batch_sizes"),
    [(True, [16, 16]), (False, [16, 8])],
)
def test_retrieval_tail_uses_shared_paired_precision_forward(
    monkeypatch: pytest.MonkeyPatch,
    tower: str,
    paired_precision: bool,
    expected_batch_sizes: list[int],
) -> None:
    if paired_precision:
        monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    else:
        monkeypatch.delenv("AUTOQ_PAIRED_PRECISION", raising=False)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []
            self.text_keys: list[set[str]] = []

        def get_text_features(self, **batch: torch.Tensor) -> torch.Tensor:
            self.batch_sizes.append(int(batch["input_ids"].shape[0]))
            self.text_keys.append(set(batch))
            return batch["input_ids"][:, :2].to(torch.float32)

        def get_image_features(self, **batch: torch.Tensor) -> torch.Tensor:
            pixels = batch["pixel_values"]
            self.batch_sizes.append(int(pixels.shape[0]))
            return pixels.reshape(pixels.shape[0], -1)[:, :2].to(torch.float32)

    evaluator = object.__new__(retrieval_module.CLIPRetrievalEvaluator)
    evaluator.device = torch.device("cpu")
    evaluator.cfg = SimpleNamespace(normalize=False)
    model = Model()

    if tower == "text":
        values = torch.arange(96).reshape(24, 4)
        features = evaluator._compute_text_features(
            model,
            values,
            attention_mask=None,
            batch_size=16,
        )
        expected = values[:, :2].to(torch.float32)
        assert model.text_keys == [{"input_ids"}, {"input_ids"}]
    else:
        values = torch.arange(288).reshape(24, 3, 2, 2)
        features = evaluator._compute_image_features(model, values, batch_size=16)
        expected = values.reshape(24, -1)[:, :2].to(torch.float32)

    assert model.batch_sizes == expected_batch_sizes
    assert features.shape == (24, 2)
    assert torch.equal(features, expected)


@pytest.mark.parametrize(
    ("batch", "error_type", "message"),
    [
        ({}, ValueError, "non-empty"),
        ({"input_ids": torch.empty(0, 4)}, ValueError, "at least one sample"),
        ({"input_ids": torch.tensor(1)}, ValueError, "batch dimension"),
        (
            {
                "input_ids": torch.ones(15, 4),
                "attention_mask": torch.ones(14, 4),
            },
            ValueError,
            "mismatched leading dimensions",
        ),
        ({"input_ids": [1, 2, 3]}, TypeError, "must be a tensor"),
    ],
)
def test_paired_precision_batch_padding_rejects_invalid_batches(
    batch: object,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        evaluator_module._pad_paired_precision_batch(batch)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("forward_name", "record_name", "batch"),
    [
        (
            "_forward_text",
            "text_batch",
            {
                "input_ids": torch.arange(60).reshape(15, 4),
                "attention_mask": torch.ones(15, 4, dtype=torch.long),
            },
        ),
        (
            "_forward_image",
            "image_batch",
            {
                "pixel_values": torch.arange(180, dtype=torch.float32).reshape(
                    15, 3, 2, 2
                ),
                "pixel_attention_mask": torch.ones(15, 2, 2, dtype=torch.long),
            },
        ),
    ],
)
def test_paired_precision_tower_forward_pads_and_restores_partial_batch(
    monkeypatch: pytest.MonkeyPatch,
    forward_name: str,
    record_name: str,
    batch: dict[str, torch.Tensor],
) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    evaluator = _feature_evaluator()
    model = _RecordingFeatureModel()

    features = getattr(evaluator, forward_name)(model, batch)
    recorded = getattr(model, record_name)

    assert recorded is not None
    for key, value in batch.items():
        assert recorded[key].shape[0] == 16
        assert torch.equal(recorded[key][:15], value)
        assert torch.equal(recorded[key][-1], value[-1])
    expected = next(iter(batch.values())).reshape(15, -1)[:, :2].to(torch.float32)
    assert features.shape == (15, 2)
    assert torch.equal(features, expected)


def test_tower_forward_keeps_partial_batch_when_paired_precision_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AUTOQ_PAIRED_PRECISION", raising=False)
    evaluator = _feature_evaluator()
    model = _RecordingFeatureModel()
    batch = {"input_ids": torch.arange(60).reshape(15, 4)}

    features = evaluator._forward_text(model, batch)

    assert model.text_batch is not None
    assert model.text_batch["input_ids"].shape[0] == 15
    assert features.shape == (15, 2)


@pytest.mark.parametrize(
    ("workload", "batch", "record_name"),
    [
        (
            "clip_text",
            {"input_ids": torch.arange(32).reshape(8, 4)},
            "text_batch",
        ),
        (
            "clip_vision",
            {"pixel_values": torch.arange(96).reshape(8, 3, 2, 2)},
            "image_batch",
        ),
    ],
)
def test_non_joint_clip_forward_uses_paired_precision_padding(
    monkeypatch: pytest.MonkeyPatch,
    workload: str,
    batch: dict[str, torch.Tensor],
    record_name: str,
) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    evaluator = _feature_evaluator()
    evaluator.workload = workload
    model = _RecordingFeatureModel()

    features = evaluator._forward(model, batch)
    recorded = getattr(model, record_name)

    assert recorded is not None
    assert next(iter(recorded.values())).shape[0] == 16
    assert features.shape == (8, 2)


def test_paired_precision_tower_forward_rejects_incomplete_feature_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ShortFeatureModel(nn.Module):
        def get_text_features(self, **batch: torch.Tensor) -> torch.Tensor:
            return torch.zeros(batch["input_ids"].shape[0] - 1, 2)

    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "true")
    evaluator = _feature_evaluator()

    with pytest.raises(RuntimeError, match="expected executed batch size 16"):
        evaluator._forward_text(
            _ShortFeatureModel(),
            {"input_ids": torch.ones(15, 4, dtype=torch.long)},
        )


def test_joint_component_profiler_uses_first_fixed_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AUTOQ_PAIRED_PRECISION", raising=False)
    model = _CountingModel()
    evaluator = _joint_evaluator(model)

    profile = evaluator.measure_latency_components_ms({}, warmup=2, runs=3)

    assert profile["text_ms"] > 0.0
    assert profile["image_ms"] > 0.0
    assert profile["joint_ms"] == pytest.approx(
        profile["text_ms"] + profile["image_ms"]
    )
    assert evaluator.latency_profile_batch_sizes() == {"text": 3, "image": 2}
    assert evaluator.latency_route_audit()["status"] == "not_requested"
    assert model.text_calls == 5
    assert model.image_calls == 5


def test_single_tower_profiler_reports_component_as_joint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AUTOQ_PAIRED_PRECISION", raising=False)
    model = _CountingModel()
    evaluator = RealModelEvaluator.__new__(RealModelEvaluator)
    evaluator.device = torch.device("cpu")
    evaluator.workload = "clip_text"
    evaluator._evaluation_batches = [{"value": torch.ones(4, 2)}]
    evaluator._last_latency_route_audit = {}
    evaluator._last_latency_profile_batch_sizes = {}
    evaluator._prepare_quantized_model = MethodType(
        lambda self, policy: model,
        evaluator,
    )
    evaluator._forward = MethodType(
        lambda self, timed_model, batch: timed_model.text(batch["value"]),
        evaluator,
    )

    profile = evaluator.measure_latency_components_ms({}, warmup=1, runs=2)

    assert profile["joint_ms"] == profile["text_ms"]
    assert "image_ms" not in profile
    assert evaluator.latency_profile_batch_sizes() == {"text": 4}
    assert model.text_calls == 3


def test_lut_metadata_uses_actual_protocol_batch() -> None:
    evaluator = RealModelEvaluator.__new__(RealModelEvaluator)
    evaluator.cfg = SimpleNamespace(batch_size=16)

    metadata = evaluator._metadata_layers(
        num_layers=1,
        hidden_size=768,
        intermediate=3072,
        seq_len=77,
        prefix="text_layer",
    )

    q_proj = metadata["text_layer_0"]["q_proj"]
    ffn1 = metadata["text_layer_0"]["ffn1"]
    assert q_proj["shape"] == [16, 77, 768]
    assert q_proj["gemm"] == [16 * 77, 768, 768]
    assert ffn1["shape"] == [16, 77, 3072]
    assert ffn1["gemm"] == [16 * 77, 768, 3072]


def test_paired_component_profiler_audits_exact_timed_model_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    model = _CountingModel()
    evaluator = _joint_evaluator(model)
    audited_models: list[nn.Module] = []

    def fail_audit(timed_model: nn.Module, *, require_forward: bool) -> dict:
        audited_models.append(timed_model)
        assert require_forward is True
        return {"status": "fail", "errors": ["fallback observed"]}

    monkeypatch.setattr(
        evaluator_module,
        "audit_paired_precision_routes",
        fail_audit,
    )

    with pytest.raises(RuntimeError, match="fallback observed"):
        evaluator.measure_latency_components_ms({}, warmup=0, runs=1)

    assert audited_models == [model]
    assert evaluator.latency_route_audit()["status"] == "fail"


@pytest.mark.parametrize(("warmup", "runs"), [(-1, 1), (0, 0)])
def test_component_profiler_validates_iteration_counts(
    warmup: int,
    runs: int,
) -> None:
    evaluator = _joint_evaluator(_CountingModel())

    with pytest.raises(ValueError):
        evaluator.measure_latency_components_ms({}, warmup=warmup, runs=runs)
