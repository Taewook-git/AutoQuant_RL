from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch


def _load_retrieval_evaluator(monkeypatch):
    transformers = ModuleType("transformers")
    transformers.AutoModel = object
    transformers.CLIPModel = object
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    module_name = "_retrieval_prepared_model_test"
    module_path = Path(__file__).resolve().parents[1] / "utils/retrieval_evaluator.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def test_prepared_model_is_reused_and_dataset_counts_are_reported(monkeypatch) -> None:
    retrieval = _load_retrieval_evaluator(monkeypatch)
    evaluator = object.__new__(retrieval.CLIPRetrievalEvaluator)
    evaluator.scope = "joint"
    evaluator.cfg = SimpleNamespace(batch_size=2)
    evaluator.dataset = retrieval.RetrievalBank(
        pixel_values=torch.zeros(2, 3, 4, 4),
        input_ids=torch.zeros(3, 4, dtype=torch.long),
        attention_mask=torch.ones(3, 4, dtype=torch.long),
        image_to_text=[[0, 1], [2]],
        text_to_image=[0, 0, 1],
    )
    evaluator.teacher_image_features = torch.zeros(2, 4)
    evaluator.teacher_text_features = torch.zeros(3, 4)

    observed: list[object] = []

    def image_features(model, _pixels, batch_size):
        observed.append(model)
        assert batch_size == 2
        return torch.ones(2, 4)

    def text_features(model, _ids, _mask, batch_size):
        observed.append(model)
        assert batch_size == 2
        return torch.ones(3, 4)

    evaluator._compute_image_features = image_features
    evaluator._compute_text_features = text_features
    evaluator._compute_joint_metrics = lambda *_args: {"i2t@1": 0.5, "t2i@1": 0.5}

    class PreparedModel(torch.nn.Module):
        pass

    prepared_model = PreparedModel()
    metrics = evaluator.evaluate_prepared_model(prepared_model)

    assert observed == [prepared_model, prepared_model]
    assert metrics["num_images"] == 2
    assert metrics["num_texts"] == 3
