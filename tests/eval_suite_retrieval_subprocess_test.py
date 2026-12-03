from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


def _load_eval_suite(monkeypatch):
    real_model_evaluator = ModuleType("utils.real_model_evaluator")
    real_model_evaluator.RealModelConfig = object
    real_model_evaluator.RealModelEvaluator = object
    monkeypatch.setitem(sys.modules, "utils.real_model_evaluator", real_model_evaluator)

    retrieval_evaluator = ModuleType("utils.retrieval_evaluator")
    retrieval_evaluator.CLIPRetrievalEvaluator = object
    retrieval_evaluator.RetrievalEvaluatorConfig = object
    monkeypatch.setitem(sys.modules, "utils.retrieval_evaluator", retrieval_evaluator)

    transformers = ModuleType("transformers")
    transformers.CLIPImageProcessor = object
    transformers.CLIPTokenizer = object
    transformers_utils = ModuleType("transformers.utils")
    transformers_utils.logging = SimpleNamespace(set_verbosity_error=lambda: None)
    transformers.utils = transformers_utils
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.utils", transformers_utils)

    module_name = "_eval_suite_retrieval_subprocess_test"
    module_path = Path(__file__).resolve().parents[1] / "utils/eval_suite.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def test_retrieval_bank_builder_uses_current_interpreter(monkeypatch, tmp_path: Path) -> None:
    eval_suite = _load_eval_suite(monkeypatch)
    suite = object.__new__(eval_suite.EvaluationSuite)
    suite.logger = SimpleNamespace(info=lambda *args, **kwargs: None)
    suite.real_evaluator = SimpleNamespace(model_name="openai/clip-vit-base-patch32")
    dataset = eval_suite.DatasetConfig(
        name="coco_retrieval",
        kind="retrieval",
        root=Path("."),
        splits={},
        extra={
            "karpathy_json": "data/eval/coco/karpathy/dataset_coco.json",
            "images_root": "data/eval/coco/val2014",
            "split": "val",
        },
    )
    calls: list[tuple[list[str], bool]] = []

    def fake_run(cmd: list[str], *, check: bool) -> None:
        calls.append((cmd, check))

    monkeypatch.setattr(eval_suite.subprocess, "run", fake_run)

    suite._build_retrieval_bank(dataset, tmp_path / "coco_bank.pt")

    assert len(calls) == 1
    command, check = calls[0]
    assert command[:2] == [sys.executable, "scripts/build_retrieval_bank.py"]
    assert check is True


def test_evaluation_suite_reuses_injected_evaluator_and_model(monkeypatch, tmp_path: Path) -> None:
    eval_suite = _load_eval_suite(monkeypatch)

    class PreparedModel:
        config = SimpleNamespace(model_type="clip")

        def __init__(self) -> None:
            self.eval_calls = 0

        def eval(self):
            self.eval_calls += 1
            return self

    def unexpected_prepare(_policy):
        raise AssertionError("injected quantized model must not be prepared again")

    prepared_evaluator = SimpleNamespace(
        backend="gpu",
        device=SimpleNamespace(type="cuda"),
        model_name="openai/clip-vit-base-patch16",
        _text_tokenizer=object(),
        _image_processor=object(),
        prepare_quantized_model=unexpected_prepare,
    )
    prepared_model = PreparedModel()

    suite = eval_suite.EvaluationSuite(
        policy={},
        backend="gpu",
        real_cfg=object(),
        suite_cfg=eval_suite.EvalSuiteConfig(defaults={}, datasets=[]),
        cache_dir=tmp_path / "cache",
        prepared_evaluator=prepared_evaluator,
        quantized_model=prepared_model,
    )

    assert suite.real_evaluator is prepared_evaluator
    assert suite.quantized_model is prepared_model
    assert prepared_model.eval_calls == 1


def test_retrieval_uses_the_suite_quantized_model(monkeypatch, tmp_path: Path) -> None:
    eval_suite = _load_eval_suite(monkeypatch)
    prepared_model = object()
    observed: list[object] = []

    class FakeRetrievalEvaluator:
        def __init__(self, _cfg) -> None:
            pass

        def evaluate_prepared_model(self, model):
            observed.append(model)
            return {"i2t@1": 0.5, "t2i@1": 0.4, "num_images": 5_000, "num_texts": 25_000}

    monkeypatch.setattr(eval_suite, "CLIPRetrievalEvaluator", FakeRetrievalEvaluator)
    monkeypatch.setattr(
        eval_suite,
        "RetrievalEvaluatorConfig",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )

    suite = object.__new__(eval_suite.EvaluationSuite)
    suite.backend = "gpu"
    suite.cache_dir = tmp_path / "cache"
    suite.cache_dir.mkdir()
    suite.device = SimpleNamespace(type="cuda")
    suite.quantized_model = prepared_model
    suite.real_evaluator = SimpleNamespace(model_name="openai/clip-vit-base-patch16")
    suite.logger = SimpleNamespace(info=lambda *args, **kwargs: None)

    configured_bank = tmp_path / "retrieval" / "coco.pt"
    materialized_bank = (
        configured_bank.parent
        / "gpu"
        / "openai__clip-vit-base-patch16"
        / configured_bank.name
    )
    materialized_bank.parent.mkdir(parents=True)
    materialized_bank.write_bytes(b"bank")
    dataset = eval_suite.DatasetConfig(
        name="coco_retrieval",
        kind="retrieval",
        root=Path("."),
        splits={},
        extra={"dataset_path": str(configured_bank), "topk": [1]},
    )

    metrics, topk = suite._run_retrieval(dataset, batch_size=16)

    assert observed == [prepared_model]
    assert metrics["num_images"] == 5_000
    assert topk == (1,)


def test_retrieval_teacher_cache_uses_persistent_model_dataset_root(
    monkeypatch,
    tmp_path: Path,
) -> None:
    eval_suite = _load_eval_suite(monkeypatch)
    observed_configs = []

    class FakeRetrievalEvaluator:
        def __init__(self, cfg) -> None:
            observed_configs.append(cfg)

        def evaluate_prepared_model(self, _model):
            return {
                "i2t@1": 0.5,
                "t2i@1": 0.4,
                "num_images": 5_000,
                "num_texts": 25_000,
            }

    monkeypatch.setattr(eval_suite, "CLIPRetrievalEvaluator", FakeRetrievalEvaluator)
    monkeypatch.setattr(
        eval_suite,
        "RetrievalEvaluatorConfig",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )
    persistent_root = tmp_path / "persistent_teacher_cache"
    monkeypatch.setenv("AUTOQ_RETRIEVAL_CACHE_ROOT", str(persistent_root))

    suite = object.__new__(eval_suite.EvaluationSuite)
    suite.backend = "gpu"
    suite.cache_dir = tmp_path / "attempt_local_cache"
    suite.cache_dir.mkdir()
    suite.device = SimpleNamespace(type="cuda")
    suite.quantized_model = object()
    suite.real_evaluator = SimpleNamespace(
        model_name="openai/clip-vit-base-patch16"
    )
    suite.logger = SimpleNamespace(info=lambda *args, **kwargs: None)

    configured_bank = tmp_path / "retrieval" / "coco.pt"
    materialized_bank = (
        configured_bank.parent
        / "gpu"
        / "openai__clip-vit-base-patch16"
        / configured_bank.name
    )
    materialized_bank.parent.mkdir(parents=True)
    materialized_bank.write_bytes(b"bank")
    dataset = eval_suite.DatasetConfig(
        name="coco_retrieval",
        kind="retrieval",
        root=Path("."),
        splits={},
        extra={"dataset_path": str(configured_bank), "topk": [1]},
    )

    suite._run_retrieval(dataset, batch_size=16)

    assert len(observed_configs) == 1
    assert observed_configs[0].cache_dir == (
        persistent_root
        / "gpu"
        / "openai__clip-vit-base-patch16"
        / "coco_retrieval"
    )
