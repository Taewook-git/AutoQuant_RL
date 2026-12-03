"""
Evaluation suite for quantized CLIP policies.

This module orchestrates zero-shot, few-shot, retrieval, and robustness
benchmarks described in Evaluation.md. It relies on the dataset layout
specified in `config/eval_suite.yaml` and reuses the real-model evaluator to
obtain quantized CLIP backbones with cached activation statistics.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from utils.real_model_evaluator import RealModelConfig, RealModelEvaluator

# Suppress HF image processor slow/fast warning globally in the suite
warnings.filterwarnings(
    "ignore",
    message=r"Using a slow image processor as `use_fast` is unset.*",
    category=UserWarning,
)
from utils.logger import get_logger
from utils.retrieval_evaluator import (
    CLIPRetrievalEvaluator,
    RetrievalEvaluatorConfig,
)

try:
    import yaml  # type: ignore
except Exception as exc:  # pragma: no cover - dependency guard
    raise RuntimeError("PyYAML is required for eval suite. Install via `pip install pyyaml`.") from exc

try:
    import torchvision.datasets  # type: ignore
except Exception as exc:  # pragma: no cover - dependency guard
    raise RuntimeError("torchvision is required for eval suite. Install via `pip install torchvision`.") from exc

try:
    from transformers import CLIPImageProcessor, CLIPTokenizer  # type: ignore
    # Silence HF warnings globally for the suite
    try:
        from transformers.utils import logging as _hf_logging  # type: ignore

        _hf_logging.set_verbosity_error()
    except Exception:
        pass
except Exception as exc:  # pragma: no cover - dependency guard
    raise RuntimeError("transformers is required for eval suite. Install via `pip install transformers`.") from exc


# --------------------------------------------------------------------------- #
# Configuration dataclasses
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DatasetSplitConfig:
    name: str
    path: str


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    kind: str
    root: Path
    splits: Dict[str, str]
    prompt_template: Optional[str] = None
    prompt_templates: Optional[List[str]] = None
    batch_size: Optional[int] = None
    num_workers: Optional[int] = None
    shots: Optional[int] = None
    extra: Dict[str, str] = field(default_factory=dict)
    tasks: List[str] = field(default_factory=list)
    missing_ok: Set[str] = field(default_factory=set)


@dataclass
class EvalSuiteConfig:
    defaults: Dict[str, str]
    datasets: List[DatasetConfig]

    @classmethod
    def from_yaml(cls, path: Path) -> "EvalSuiteConfig":
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        defaults = payload.get("defaults", {}) or {}
        entries: List[DatasetConfig] = []
        for dataset in payload.get("datasets", []):
            extra_fields = {
                key: value
                for key, value in dataset.items()
                if key
                not in {
                    "name",
                    "kind",
                    "root",
                    "splits",
                    "prompt_template",
                    "prompt_templates",
                    "batch_size",
                    "num_workers",
                    "shots",
                    "tasks",
                    "missing_ok",
                }
            }
            root_value = dataset.get("root", ".")
            entries.append(
                DatasetConfig(
                    name=dataset["name"],
                    kind=str(dataset["kind"]),
                    root=Path(root_value),
                    splits={k: str(v) for k, v in (dataset.get("splits") or {}).items()},
                    prompt_template=dataset.get("prompt_template"),
                    prompt_templates=dataset.get("prompt_templates"),
                    batch_size=dataset.get("batch_size"),
                    num_workers=dataset.get("num_workers"),
                    shots=dataset.get("shots"),
                    extra=extra_fields,
                    tasks=list(dataset.get("tasks", [])),
                    missing_ok={str(item) for item in dataset.get("missing_ok", [])},
                )
            )
        return cls(defaults=defaults, datasets=entries)


# --------------------------------------------------------------------------- #
# Dataset loader helpers
# --------------------------------------------------------------------------- #


class DatasetUnavailableError(RuntimeError):
    """Raised when an optional dataset split is unavailable."""


def _hf_from_pretrained(factory, model_name: str):
    # Prefer fast variants when supported to avoid deprecation warnings
    try:
        return factory.from_pretrained(model_name, local_files_only=True, use_fast=True)  # type: ignore[call-arg]
    except TypeError:
        # Factory may not support use_fast (e.g., some CLIPImageProcessor versions)
        if factory.__name__ == "CLIPImageProcessor":  # type: ignore[attr-defined]
            try:
                # Try AutoImageProcessor with fast path
                from transformers import AutoImageProcessor  # type: ignore

                return AutoImageProcessor.from_pretrained(model_name, local_files_only=True, use_fast=True)
            except Exception:  # noqa: BLE001
                pass
        try:
            return factory.from_pretrained(model_name, local_files_only=True)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    try:
        return factory.from_pretrained(model_name, use_fast=True)  # type: ignore[call-arg]
    except TypeError:
        if factory.__name__ == "CLIPImageProcessor":  # type: ignore[attr-defined]
            try:
                from transformers import AutoImageProcessor  # type: ignore

                return AutoImageProcessor.from_pretrained(model_name, use_fast=True)
            except Exception:  # noqa: BLE001
                pass
        return factory.from_pretrained(model_name)


def _normalize_split_key(value: str) -> str:
    return value.lower().strip()


def _is_optional_split(cfg: DatasetConfig, split_key: str, resolved_split: str) -> bool:
    if not cfg.missing_ok:
        return False
    normalized = {_normalize_split_key(item) for item in cfg.missing_ok}
    return _normalize_split_key(split_key) in normalized or _normalize_split_key(resolved_split) in normalized


def _image_folder_base_roots(root: Path) -> List[Path]:
    bases = [root]
    name = root.name
    if name.endswith("_processed"):
        raw = name[: -len("_processed")] or name
        bases.append(root.parent / raw)
        bases.append(root.parent / raw / raw)
    return bases


def _split_path_variants(split_name: str) -> List[str]:
    if not split_name:
        return [""]
    variants = {split_name}
    if "-" in split_name:
        variants.add(split_name.replace("-", "_"))
    if "_" in split_name:
        variants.add(split_name.replace("_", "-"))
    return list(variants)


def _iter_image_folder_candidates(root: Path, split_path: str, optional: bool) -> List[Path]:
    candidates: List[Path] = []
    variants = [variant for variant in _split_path_variants(split_path) if variant]
    base_roots = _image_folder_base_roots(root)
    for base in base_roots:
        if not base.exists():
            continue
        if variants:
            for variant in variants:
                combo_paths = [
                    base / variant,
                    base / base.name / variant,
                    base / variant / variant,
                    base / base.name / variant / variant,
                ]
                for candidate in combo_paths:
                    candidates.append(candidate)
            if not optional:
                candidates.append(base)
        else:
            candidates.append(base)
    # Preserve order but drop duplicates
    seen: Set[Path] = set()
    unique: List[Path] = []
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        unique.append(candidate)
    return unique


def _try_image_folder(root: Path, split_key: str, visited: Optional[Set[Path]] = None):
    resolved = root
    if visited is None:
        visited = set()
    if resolved in visited:
        raise FileNotFoundError(f"ImageFolder recursion detected at {resolved}")
    visited.add(resolved)

    dataset = torchvision.datasets.ImageFolder(resolved)
    if not dataset.samples:
        raise FileNotFoundError(f"No samples found under {resolved}")

    def _sample_ok() -> bool:
        for path, _ in dataset.samples[: min(len(dataset.samples), 32)]:
            p = Path(path)
            if p.exists():
                return True
        return False

    if not _sample_ok():
        # Handle nested split directories (e.g., .../test/test/<class>)
        if len(dataset.classes) == 1:
            single = dataset.classes[0]
            if _normalize_split_key(single) == _normalize_split_key(split_key):
                nested_root = resolved / single
                if nested_root.exists():
                    return _try_image_folder(nested_root, split_key, visited)
        raise FileNotFoundError(f"Samples under {resolved} are not readable (broken symlinks?)")

    if len(dataset.classes) == 1:
        single = dataset.classes[0]
        if _normalize_split_key(single) == _normalize_split_key(split_key):
            nested_root = resolved / single
            if nested_root.exists():
                return _try_image_folder(nested_root, split_key, visited)
        nested_root = resolved / single
        if nested_root.exists() and nested_root.is_dir() and nested_root not in visited:
            try:
                nested_dataset = _try_image_folder(nested_root, split_key, visited)
                if len(getattr(nested_dataset, "classes", [])) > 1:
                    return nested_dataset
                return nested_dataset
            except FileNotFoundError:
                pass
    return dataset


class HFDiskImageDataset(Dataset[Tuple[torch.Tensor, int]]):
    """Wrap a Hugging Face dataset on disk to emit PIL images."""

    def __init__(self, path: Path, split: str) -> None:
        try:
            from datasets import load_from_disk  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency guard
            raise RuntimeError(
                "datasets is required only for hf_disk evaluation datasets. "
                "Install it before selecting an hf_disk suite entry."
            ) from exc
        self.path = path
        self.dataset = load_from_disk(str(path / split))
        self.features = self.dataset.features
        self._label_field: Optional[str] = None
        self._class_to_idx: Dict[str, int] = {}
        if "label" in self.dataset.column_names and "label" in self.features:
            self._label_field = "label"
            names = getattr(self.features["label"], "names", None)
            if not names:
                raise ValueError(f"HuggingFace dataset at {path} lacks label names.")
            self._class_names = [str(name) for name in names]
        elif "class_name" in self.dataset.column_names:
            self._label_field = "class_name"
            names = sorted({str(name) for name in self.dataset.unique("class_name")})
            self._class_names = names
            self._class_to_idx = {name: idx for idx, name in enumerate(names)}
        else:
            raise ValueError(f"HuggingFace dataset at {path} does not expose label or class_name fields.")

    def __len__(self) -> int:
        return len(self.dataset)

    @property
    def classes(self) -> Sequence[str]:
        return list(self._class_names)

    def __getitem__(self, index: int) -> Tuple[object, int]:
        sample = self.dataset[int(index)]
        image = sample["image"]
        if self._label_field == "label":
            label = int(sample["label"])
        else:
            assert self._label_field == "class_name"
            label_name = str(sample["class_name"])
            label = self._class_to_idx[label_name]
        if hasattr(image, "convert"):
            pil_image = image.convert("RGB")
        else:
            from PIL import Image  # type: ignore

            pil_image = Image.fromarray(image).convert("RGB")
        return pil_image, label


def build_dataset(cfg: DatasetConfig, split_key: str):
    root = cfg.root
    split_path = cfg.splits.get(split_key, split_key)
    if cfg.kind == "image_folder":
        optional_split = _is_optional_split(cfg, split_key, split_path)
        candidates = _iter_image_folder_candidates(root, split_path, optional_split)
        seen: Set[Path] = set()
        errors: List[str] = []
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            if not candidate.exists() or not candidate.is_dir():
                continue
            try:
                dataset = _try_image_folder(candidate, split_path, set())
                return dataset
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{candidate}: {exc}")
        missing_optional = _is_optional_split(cfg, split_key, split_path)
        message = (
            f"ImageFolder split missing: {root / split_path}"
            if not errors
            else f"ImageFolder candidates exhausted ({'; '.join(errors)})"
        )
        if missing_optional:
            raise DatasetUnavailableError(message)
        raise FileNotFoundError(message)
    if cfg.kind == "torchvision":
        dataset_name = cfg.extra.get("dataset_cls") or cfg.extra.get("class")
        if not dataset_name:
            raise ValueError(f"torchvision dataset requires `dataset_cls` field: {cfg.name}")
        dataset_cls = getattr(torchvision.datasets, dataset_name, None)
        if dataset_cls is None:
            raise ValueError(f"Torchvision dataset class not found for {cfg.name}")
        kwargs = dict(root=str(root))
        if "download" in dataset_cls.__init__.__code__.co_varnames:
            kwargs["download"] = False
        params = dataset_cls.__init__.__code__.co_varnames
        if "split" in params:
            kwargs["split"] = split_path
        elif "train" in params:
            train_flags = {"train", "trainval", "training"}
            kwargs["train"] = split_path.lower() in train_flags
        dataset = dataset_cls(**kwargs)
        return dataset
    if cfg.kind == "hf_disk":
        return HFDiskImageDataset(root, split_path)
    raise ValueError(f"Unsupported dataset kind: {cfg.kind}")


# --------------------------------------------------------------------------- #
# Zero-shot evaluation
# --------------------------------------------------------------------------- #


def _normalize(z: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(z, dim=-1)


def _feature_output_to_tensor(output: Any) -> torch.Tensor:
    """Normalize HF feature outputs (tensor or output container) to float tensor."""
    if isinstance(output, torch.Tensor):
        return output.to(torch.float32)

    for attr in ("pooler_output", "text_embeds", "image_embeds"):
        value = getattr(output, attr, None)
        if isinstance(value, torch.Tensor):
            return value.to(torch.float32)

    if isinstance(output, dict):
        for key in ("pooler_output", "text_embeds", "image_embeds"):
            value = output.get(key)
            if isinstance(value, torch.Tensor):
                return value.to(torch.float32)

    hidden = getattr(output, "last_hidden_state", None)
    if isinstance(hidden, torch.Tensor):
        if hidden.ndim >= 3:
            return hidden[:, 0, :].to(torch.float32)
        return hidden.to(torch.float32)

    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        first = output[0]
        if first.ndim >= 3:
            return first[:, 0, :].to(torch.float32)
        return first.to(torch.float32)

    raise TypeError(f"Unsupported feature output type: {type(output)!r}")


def _forward_model_features(
    model: Any,
    batch: dict[str, torch.Tensor | None],
    *,
    tower: str,
) -> torch.Tensor:
    """Forward one CLIP tower with the shared paired-precision batch contract."""

    from utils.real_model_evaluator import _forward_paired_precision_features

    if tower == "text":
        feature_method = model.get_text_features
        context = "get_text_features"
    elif tower == "image":
        feature_method = model.get_image_features
        context = "get_image_features"
    else:
        raise ValueError(f"unsupported feature tower: {tower!r}")

    def forward(values: dict[str, torch.Tensor]) -> Any:
        return feature_method(**values)

    return _forward_paired_precision_features(
        forward,
        batch,
        output_to_tensor=_feature_output_to_tensor,
        context=context,
    )


def _dataset_class_names(dataset) -> List[str]:
    if hasattr(dataset, "classes"):
        classes = [str(c) for c in dataset.classes]
        return _maybe_map_imagenet_synsets(classes)
    if hasattr(dataset, "class_to_idx"):
        items = sorted(dataset.class_to_idx.items(), key=lambda x: x[1])
        return _maybe_map_imagenet_synsets([name for name, _ in items])
    raise ValueError("Dataset does not expose class names.")


def _format_class_name(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").strip()


_IMAGENET_SYNSET_PATTERN = re.compile(r"^n\d{8}$")
_IMAGENET_SYNSET_TO_NAME: Optional[Dict[str, str]] = None
_IMAGENET_SIMPLE_LABELS: Optional[List[str]] = None


def _load_imagenet_synset_map() -> Dict[str, str]:
    global _IMAGENET_SYNSET_TO_NAME, _IMAGENET_SIMPLE_LABELS
    if _IMAGENET_SYNSET_TO_NAME is not None:
        return _IMAGENET_SYNSET_TO_NAME

    config_dir = Path(__file__).resolve().parent.parent / "config"
    index_path = config_dir / "imagenet_class_index.json"
    simple_path = config_dir / "imagenet_simple_labels.json"
    mapping: Dict[str, str] = {}
    simple_labels: Optional[List[str]] = None
    try:
        if index_path.exists():
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            if simple_path.exists():
                try:
                    simple_labels = json.loads(simple_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    simple_labels = None
            for idx_str, value in payload.items():
                if not isinstance(value, (list, tuple)) or len(value) < 2:  # defensive
                    continue
                synset = str(value[0])
                label = str(value[1])
                best_label = label
                if simple_labels is not None:
                    try:
                        best_label = str(simple_labels[int(idx_str)])
                    except (IndexError, ValueError):
                        best_label = label
                mapping[synset] = best_label
    except Exception:
        mapping = {}
        simple_labels = None
    _IMAGENET_SYNSET_TO_NAME = mapping
    _IMAGENET_SIMPLE_LABELS = simple_labels
    return _IMAGENET_SYNSET_TO_NAME


def _imagenet_simple_labels() -> List[str]:
    if _IMAGENET_SIMPLE_LABELS is None:
        _load_imagenet_synset_map()
    return list(_IMAGENET_SIMPLE_LABELS or [])


def _maybe_map_imagenet_synsets(classes: Sequence[str]) -> List[str]:
    if not classes:
        return list(classes)
    if all(_IMAGENET_SYNSET_PATTERN.match(cls) for cls in classes):
        mapping = _load_imagenet_synset_map()
        if not mapping:
            return list(classes)
        return [mapping.get(cls, cls) for cls in classes]
    digits_only = all(cls.isdigit() for cls in classes)
    if digits_only:
        labels = _imagenet_simple_labels()
        if labels:
            mapped: List[str] = []
            for cls in classes:
                idx = int(cls)
                if 0 <= idx < len(labels):
                    mapped.append(labels[idx])
                else:
                    mapped.append(cls)
            return mapped
    return list(classes)


def _get_prompt_templates(cfg: DatasetConfig, defaults: Dict[str, str]) -> List[str]:
    if cfg.prompt_templates:
        return list(cfg.prompt_templates)
    if cfg.prompt_template:
        return [cfg.prompt_template]
    tmpl = defaults.get("prompt_template") or defaults.get("prompt_templates")
    if tmpl is None:
        return ["a photo of a {}"]
    if isinstance(tmpl, str):
        return [tmpl]
    return list(tmpl)


def _collate_pils(batch: List[Tuple[object, int]]) -> Tuple[List[object], torch.Tensor]:
    images, labels = zip(*batch)
    return list(images), torch.tensor(labels, dtype=torch.long)


class CalibrationStats:
    def __init__(self, num_bins: int = 15) -> None:
        self.num_bins = num_bins
        self.bin_counts = np.zeros(num_bins, dtype=np.int64)
        self.bin_correct = np.zeros(num_bins, dtype=np.float64)
        self.bin_confidence = np.zeros(num_bins, dtype=np.float64)
        self.total = 0
        self.nll = 0.0
        self.brier = 0.0

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        if logits.numel() == 0:
            return
        probs = torch.softmax(logits, dim=-1)
        conf, preds = probs.max(dim=-1)
        correct = preds.eq(labels)

        batch_size = labels.size(0)
        self.total += batch_size

        self.nll += F.cross_entropy(logits, labels, reduction="sum").item()
        target_one_hot = F.one_hot(labels, num_classes=probs.shape[-1]).to(probs.dtype)
        self.brier += torch.sum((probs - target_one_hot) ** 2).item()

        conf_np = conf.detach().cpu().numpy()
        correct_np = correct.detach().cpu().numpy().astype(np.float64)
        bin_indices = np.minimum((conf_np * self.num_bins).astype(np.int64), self.num_bins - 1)
        np.add.at(self.bin_counts, bin_indices, 1)
        np.add.at(self.bin_correct, bin_indices, correct_np)
        np.add.at(self.bin_confidence, bin_indices, conf_np)

    def compute(self) -> Dict[str, float]:
        if self.total == 0:
            return {}
        ece = 0.0
        for idx in range(self.num_bins):
            count = self.bin_counts[idx]
            if count == 0:
                continue
            avg_conf = self.bin_confidence[idx] / count
            acc = self.bin_correct[idx] / count
            ece += abs(acc - avg_conf) * (count / self.total)
        return {
            "ece": float(ece),
            "nll": float(self.nll / self.total),
            "brier": float(self.brier / self.total),
            "avg_confidence": float(self.bin_confidence.sum() / self.total),
        }


class ZeroShotEvaluator:
    def __init__(
        self,
        clip_model,
        processor,  # may be CLIPImageProcessor or SiglipProcessor.image_processor
        tokenizer,  # may be CLIPTokenizer or SigLIP tokenizer (sentencepiece)
        device: torch.device,
        logger=None,
    ) -> None:
        self.model = clip_model
        self.processor = processor
        self.tokenizer = tokenizer
        self.device = device
        self.logger = logger
        try:
            self._is_siglip = str(getattr(getattr(self.model, "config", object()), "model_type", "")).lower() == "siglip"
            if self._is_siglip:
                # cache max length from config (SigLIP trains with fixed 64)
                txt_cfg = getattr(self.model.config, "text_config", None)
                self._siglip_max_len = int(getattr(txt_cfg, "max_position_embeddings", 64)) if txt_cfg is not None else 64
            else:
                self._siglip_max_len = None
        except Exception:
            self._is_siglip = False
            self._siglip_max_len = None

    def run(
        self,
        dataset_cfg: DatasetConfig,
        defaults: Dict[str, str],
        split_key: str = "val",
        batch_size: Optional[int] = None,
        num_workers: Optional[int] = None,
    ) -> Dict[str, float]:
        dataset = build_dataset(dataset_cfg, split_key)
        classes = _dataset_class_names(dataset)
        templates = _get_prompt_templates(dataset_cfg, defaults)
        text_features = self._build_text_features(classes, templates)

        debug_source = dataset_cfg.extra.get("debug_samples")
        if debug_source is None:
            debug_source = defaults.get("debug_samples", 0)
        env_debug = os.getenv("AUTOQUANT_DEBUG_SAMPLES")
        if debug_source in (None, 0, "0", "") and env_debug is not None:
            debug_source = env_debug
        try:
            debug_samples = int(debug_source)
        except (TypeError, ValueError):
            debug_samples = 0
        if debug_samples < 0:
            debug_samples = 0
        if debug_samples and self.logger is not None:
            class_preview = ", ".join(classes[: min(len(classes), 5)])
            if classes and templates:
                prompt_preview = ", ".join(
                    tmpl.format(_format_class_name(classes[0])) for tmpl in templates[: min(len(templates), 3)]
                )
            else:
                prompt_preview = ""
            self.logger.info(
                "Zero-shot debug -> dataset=%s split=%s samples=%d | classes=[%s] | example_prompts=[%s]",
                dataset_cfg.name,
                split_key,
                debug_samples,
                class_preview,
                prompt_preview,
            )
        else:
            debug_samples = 0

        # Worker policy: force no worker processes for stability
        workers = 0
        loader = DataLoader(
            dataset,
            batch_size=batch_size or int(dataset_cfg.batch_size or defaults.get("batch_size", 32)),
            shuffle=False,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
            collate_fn=_collate_pils,
        )
        total = 0
        top1 = 0
        top5 = 0
        total_samples = len(dataset)
        processed = 0
        logged_debug = 0
        next_progress = 0.1
        progress_enabled = total_samples > 0 and self.logger is not None
        calib_stats = CalibrationStats()
        with torch.no_grad():
            for images, batch_labels in loader:
                batch_inputs = self.processor(images=images, return_tensors="pt")
                pixel_values = batch_inputs["pixel_values"].to(self.device)
                feats = _normalize(
                    _forward_model_features(
                        self.model,
                        {"pixel_values": pixel_values},
                        tower="image",
                    )
                )
                logits = feats @ text_features.T
                probs = torch.softmax(logits, dim=-1)
                prob_topk, idx_topk = probs.topk(5, dim=-1)
                prob_topk_cpu = prob_topk.cpu()
                idx_topk_cpu = idx_topk.cpu()
                label_matrix = batch_labels.view(-1, 1)
                top1 += (idx_topk_cpu[:, :1] == label_matrix).sum().item()
                top5 += (idx_topk_cpu == label_matrix).any(dim=-1).sum().item()
                total += label_matrix.shape[0]

                if debug_samples and logged_debug < debug_samples and self.logger is not None:
                    limit = min(label_matrix.shape[0], debug_samples - logged_debug)
                    for offset in range(limit):
                        sample_index = processed + offset
                        label_idx = int(batch_labels[offset].item())
                        if 0 <= label_idx < len(classes):
                            true_label = classes[label_idx]
                        else:
                            true_label = f"<idx {label_idx}>"
                        preds: List[str] = []
                        for cls_idx, prob in zip(idx_topk_cpu[offset].tolist(), prob_topk_cpu[offset].tolist()):
                            name = classes[cls_idx] if 0 <= cls_idx < len(classes) else f"<idx {cls_idx}>"
                            preds.append(f"{name}:{prob:.4f}")
                        self.logger.info(
                            "Zero-shot debug sample %d [%s:%s] true=%s | top5=%s",
                            sample_index,
                            dataset_cfg.name,
                            split_key,
                            true_label,
                            ", ".join(preds),
                        )
                        logged_debug += 1
                        if logged_debug >= debug_samples:
                            break

                calib_stats.update(logits.cpu(), label_matrix.squeeze(1).cpu())
                processed += label_matrix.shape[0]
                if progress_enabled:
                    fraction = processed / total_samples
                    while fraction >= next_progress:
                        self.logger.info(
                            "Zero-shot progress [%s:%s]: %.0f%% (%d/%d)",
                            dataset_cfg.name,
                            split_key,
                            next_progress * 100,
                            processed,
                            total_samples,
                        )
                        next_progress += 0.1

        metrics = {
            "top1": top1 / max(total, 1),
            "top5": top5 / max(total, 1),
            "total_samples": total,
        }
        metrics.update(calib_stats.compute())
        return metrics

    def _build_text_features(self, classes: Sequence[str], templates: Sequence[str]) -> torch.Tensor:
        embeddings: List[torch.Tensor] = []
        with torch.no_grad():
            for cls in classes:
                prompts = [tmpl.format(_format_class_name(cls)) for tmpl in templates]
                if getattr(self, "_is_siglip", False):
                    max_len = int(getattr(self, "_siglip_max_len", 64) or 64)
                    tokens = self.tokenizer(
                        prompts,
                        return_tensors="pt",
                        padding="max_length",
                        truncation=True,
                        max_length=max_len,
                    )
                else:
                    tokens = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
                tokens = {k: v.to(self.device) for k, v in tokens.items()}
                text_feats = _normalize(
                    _forward_model_features(
                        self.model,
                        tokens,
                        tower="text",
                    )
                )
                embeddings.append(_normalize(text_feats.mean(dim=0, keepdim=True)))
        return torch.cat(embeddings, dim=0)


# --------------------------------------------------------------------------- #
# Few-shot (prototype) evaluation
# --------------------------------------------------------------------------- #


class FewShotPrototypeEvaluator:
    """
    Few-shot evaluator that samples K examples per class to build a prototype
    (class mean embedding) and classifies the remaining validation samples via
    cosine similarity.
    """

    def __init__(self, clip_model, processor: CLIPImageProcessor, device: torch.device, logger=None) -> None:
        self.model = clip_model
        self.processor = processor
        self.device = device
        self.logger = logger

    def run(
        self,
        dataset_cfg: DatasetConfig,
        defaults: Dict[str, str],
        shots: int,
        train_split: str = "train",
        val_split: str = "val",
    ) -> Dict[str, float]:
        train_ds = build_dataset(dataset_cfg, train_split)
        val_ds = build_dataset(dataset_cfg, val_split)
        class_names = _dataset_class_names(train_ds)
        class_to_indices: Dict[int, List[int]] = {idx: [] for idx in range(len(class_names))}
        for idx in range(len(train_ds)):
            _, label = train_ds[idx]
            class_to_indices[int(label)].append(idx)

        prototypes: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for idx, indices in class_to_indices.items():
                selected = indices[:shots]
                if not selected:
                    continue
                images = [train_ds[id_][0] for id_ in selected]
                pixel_values = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
                feats = _forward_model_features(
                    self.model,
                    {"pixel_values": pixel_values},
                    tower="image",
                )
                prototypes[idx] = _normalize(feats).mean(dim=0)
        if not prototypes:
            raise RuntimeError("Failed to compute prototypes (insufficient class coverage).")

        loader = DataLoader(
            val_ds,
            batch_size=int(dataset_cfg.batch_size or defaults.get("batch_size", 64)),
            shuffle=False,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
            collate_fn=_collate_pils,
        )
        proto_matrix = torch.stack([_normalize(p) for _, p in sorted(prototypes.items())], dim=0)
        proto_labels = torch.tensor(sorted(prototypes.keys()), dtype=torch.long)
        total = 0
        correct = 0
        total_samples = len(val_ds)
        processed = 0
        next_progress = 0.1
        progress_enabled = total_samples > 0 and self.logger is not None
        with torch.no_grad():
            for images, labels in loader:
                pixel_values = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
                feats = _normalize(
                    _forward_model_features(
                        self.model,
                        {"pixel_values": pixel_values},
                        tower="image",
                    )
                )
                logits = feats @ proto_matrix.T
                preds = proto_labels[logits.argmax(dim=-1)].cpu()
                correct += (preds == labels).sum().item()
                total += labels.numel()
                processed += labels.numel()
                if progress_enabled:
                    fraction = processed / total_samples
                    while fraction >= next_progress:
                        self.logger.info(
                            "Few-shot progress [%s]: %.0f%% (%d/%d)",
                            dataset_cfg.name,
                            next_progress * 100,
                            processed,
                            total_samples,
                        )
                        next_progress += 0.1
        return {"shots": shots, "accuracy": correct / max(total, 1), "total_samples": total}


# --------------------------------------------------------------------------- #
# Evaluation Orchestrator
# --------------------------------------------------------------------------- #


@dataclass
class EvalResults:
    zero_shot: Dict[str, Dict[str, float]] = field(default_factory=dict)
    few_shot: Dict[str, Dict[str, float]] = field(default_factory=dict)
    retrieval: Dict[str, Dict[str, float]] = field(default_factory=dict)
    robustness: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        return {
            "zero_shot": self.zero_shot,
            "few_shot": self.few_shot,
            "retrieval": self.retrieval,
            "robustness": self.robustness,
        }


class EvaluationSuite:
    """Main entry point to run Evaluation.md experiments on a policy."""

    def __init__(
        self,
        policy: Dict[str, Dict[str, Dict[str, str]]],
        backend: str,
        real_cfg: RealModelConfig,
        suite_cfg: EvalSuiteConfig,
        cache_dir: Path,
        *,
        prepared_evaluator: Optional[RealModelEvaluator] = None,
        quantized_model: Optional[torch.nn.Module] = None,
    ) -> None:
        self.policy = policy
        self.backend = backend
        self.suite_cfg = suite_cfg
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger("evaluation_suite")
        if quantized_model is not None and prepared_evaluator is None:
            raise ValueError(
                "quantized_model requires prepared_evaluator so model metadata and processors remain bound"
            )
        if prepared_evaluator is None:
            self.real_evaluator = RealModelEvaluator(backend=backend, cfg=real_cfg)
        else:
            evaluator_backend = str(getattr(prepared_evaluator, "backend", ""))
            if evaluator_backend and evaluator_backend != backend:
                raise ValueError(
                    "prepared_evaluator backend does not match EvaluationSuite backend: "
                    f"{evaluator_backend!r} != {backend!r}"
                )
            self.real_evaluator = prepared_evaluator
        self.quantized_model = (
            quantized_model
            if quantized_model is not None
            else self.real_evaluator.prepare_quantized_model(policy)
        )
        self.quantized_model.eval()
        self.device = self.real_evaluator.device

        # Choose processor/tokenizer based on model family (CLIP vs SigLIP)
        model_name_lc = self.real_evaluator.model_name.lower()
        is_siglip = "siglip" in model_name_lc
        self._is_siglip = is_siglip

        # Reuse preloaded tokenizer/processor from RealModelEvaluator when available
        reused_tok = getattr(self.real_evaluator, "_text_tokenizer", None)
        reused_proc = getattr(self.real_evaluator, "_image_processor", None)
        if reused_tok is not None and reused_proc is not None:
            self.tokenizer = reused_tok
            self.processor = reused_proc
        elif is_siglip:
            # Use SiglipProcessor bundle to ensure exact preprocessing/tokenization
            try:
                from transformers import SiglipProcessor  # type: ignore

                proc = _hf_from_pretrained(SiglipProcessor, self.real_evaluator.model_name)
                # SiglipProcessor exposes both tokenizer and image_processor
                self.processor = getattr(proc, "image_processor", None) or getattr(proc, "processor", proc)
                self.tokenizer = getattr(proc, "tokenizer", None)
                if self.tokenizer is None:
                    raise RuntimeError("SiglipProcessor did not provide a tokenizer.")
            except Exception as exc:
                # Last-resort: fall back to CLIP path to avoid crashing, but warn via logger
                try:
                    self.logger.warning("Falling back to CLIP processors for SigLIP due to: %s", exc)
                except Exception:
                    pass
                self.processor = _hf_from_pretrained(CLIPImageProcessor, self.real_evaluator.model_name)
                self.tokenizer = _hf_from_pretrained(CLIPTokenizer, self.real_evaluator.model_name)
        else:
            # Standard CLIP path
            self.processor = _hf_from_pretrained(CLIPImageProcessor, self.real_evaluator.model_name)
            self.tokenizer = _hf_from_pretrained(CLIPTokenizer, self.real_evaluator.model_name)
        self.zero_shot_eval = ZeroShotEvaluator(
            self.quantized_model,
            self.processor,
            self.tokenizer,
            self.device,
            logger=self.logger,
        )
        self.few_shot_eval = FewShotPrototypeEvaluator(
            self.quantized_model,
            self.processor,
            self.device,
            logger=self.logger,
        )

    def run(self, outputs_dir: Path) -> EvalResults:
        results = EvalResults()
        defaults = self.suite_cfg.defaults

        zero_shot_batch_cap: Optional[int] = None
        zero_shot_batch_env = os.getenv("AUTOQ_ZERO_SHOT_BATCH")
        if zero_shot_batch_env is not None:
            try:
                zero_shot_batch_cap = int(zero_shot_batch_env)
            except ValueError as exc:
                raise ValueError(
                    f"AUTOQ_ZERO_SHOT_BATCH must be a positive integer, got {zero_shot_batch_env!r}"
                ) from exc
            if zero_shot_batch_cap < 1:
                raise ValueError(
                    f"AUTOQ_ZERO_SHOT_BATCH must be a positive integer, got {zero_shot_batch_cap}"
                )

        self.logger.info("Starting evaluation suite across %d datasets.", len(self.suite_cfg.datasets))

        for cfg in self.suite_cfg.datasets:
            name = cfg.name
            batch_size = int(cfg.batch_size or defaults.get("batch_size", 32))
            zero_shot_batch_size = (
                min(batch_size, zero_shot_batch_cap)
                if zero_shot_batch_cap is not None
                else batch_size
            )
            num_workers = int(cfg.num_workers or defaults.get("num_workers", 4))
            tasks = set(cfg.tasks or ["zero_shot"])

            if "zero_shot" in tasks:
                zero_shot_splits = self._zero_shot_splits(cfg)
                for split_key in zero_shot_splits:
                    metric_key = f"{name}:{split_key}" if len(zero_shot_splits) > 1 else name
                    try:
                        self.logger.info("Zero-shot -> dataset=%s split=%s", name, split_key)
                        metrics = self.zero_shot_eval.run(
                            cfg,
                            defaults,
                            split_key=split_key,
                            batch_size=zero_shot_batch_size,
                            num_workers=num_workers,
                        )
                        results.zero_shot[metric_key] = metrics
                        self.logger.info(
                            "Zero-shot <- dataset=%s split=%s top1=%.4f top5=%.4f ece=%.4f samples=%d",
                            name,
                            split_key,
                            float(metrics.get("top1", 0.0)),
                            float(metrics.get("top5", 0.0)),
                            float(metrics.get("ece", 0.0)),
                            int(metrics.get("total_samples", 0)),
                        )
                    except DatasetUnavailableError as exc:
                        self.logger.warning(
                            "Zero-shot ~~ dataset=%s split=%s skipped: %s", name, split_key, exc
                        )
                        results.zero_shot[metric_key] = {"skipped": str(exc)}
                    except Exception as exc:
                        self.logger.error("Zero-shot !! dataset=%s split=%s error=%s", name, split_key, exc)
                        results.zero_shot[metric_key] = {"error": str(exc)}

            if "few_shot" in tasks:
                shots = cfg.shots or int(defaults.get("shots", 16))
                if cfg.kind == "image_folder" and shots > 0 and self._has_train_and_val(cfg):
                    try:
                        self.logger.info("Few-shot -> dataset=%s shots=%d", name, shots)
                        fs_metrics = self.few_shot_eval.run(
                            cfg,
                            defaults,
                            shots=shots,
                            train_split=self._preferred_split(cfg, purpose="train"),
                            val_split=self._preferred_split(cfg, purpose="val"),
                        )
                        results.few_shot[name] = fs_metrics
                        self.logger.info(
                            "Few-shot <- dataset=%s shots=%d accuracy=%.4f samples=%d",
                            name,
                            shots,
                            float(fs_metrics.get("accuracy", 0.0)),
                            int(fs_metrics.get("total_samples", 0)),
                        )
                    except DatasetUnavailableError as exc:
                        self.logger.warning("Few-shot ~~ dataset=%s skipped: %s", name, exc)
                        results.few_shot[name] = {"skipped": str(exc)}
                    except Exception as exc:
                        self.logger.error("Few-shot !! dataset=%s error=%s", name, exc)
                        results.few_shot[name] = {"error": str(exc)}

            if "retrieval" in tasks:
                try:
                    self.logger.info("Retrieval -> dataset=%s", name)
                    metrics, topk_used = self._run_retrieval(cfg, batch_size=batch_size)
                    results.retrieval[name] = metrics
                    log_tokens: List[str] = []
                    for k in topk_used:
                        topk_val = int(k)
                        i2t = float(metrics.get(f"student_i2t@{topk_val}", metrics.get(f"i2t@{topk_val}", 0.0)))
                        t2i = float(metrics.get(f"student_t2i@{topk_val}", metrics.get(f"t2i@{topk_val}", 0.0)))
                        log_tokens.append(f"i2t@{topk_val}={i2t:.4f}")
                        log_tokens.append(f"t2i@{topk_val}={t2i:.4f}")
                    summary = " ".join(log_tokens) if log_tokens else "no metrics"
                    self.logger.info("Retrieval <- dataset=%s %s", name, summary)
                except Exception as exc:
                    self.logger.error("Retrieval !! dataset=%s error=%s", name, exc)
                    results.retrieval[name] = {"error": str(exc)}

            # Release per-dataset memory to avoid fragmentation/segfaults on long runs
            try:
                import gc
                if self.device.type == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                gc.collect()
            except Exception:
                pass

        self._compute_robustness(results)
        self._persist(outputs_dir, results)
        self.logger.info("Evaluation suite finished. Summary saved to %s", outputs_dir / "evaluation_summary.json")
        return results

    def _preferred_split(self, cfg: DatasetConfig, purpose: str) -> str:
        if purpose == "train":
            return cfg.splits.get("train", next(iter(cfg.splits.keys()), "train"))
        if purpose == "val":
            if "val" in cfg.splits:
                return cfg.splits["val"]
            if "test" in cfg.splits:
                return cfg.splits["test"]
            if "validation" in cfg.splits:
                return cfg.splits["validation"]
            return next(iter(cfg.splits.keys()), "val")
        return next(iter(cfg.splits.keys()), purpose)

    def _zero_shot_splits(self, cfg: DatasetConfig) -> List[str]:
        keys = list(cfg.splits.keys()) or ["val"]
        filtered = [k for k in keys if not k.lower().startswith("train")]
        return filtered or keys

    def _has_train_and_val(self, cfg: DatasetConfig) -> bool:
        return any(k.lower().startswith("train") for k in cfg.splits) and len(cfg.splits) > 1

    def _run_retrieval(self, cfg: DatasetConfig, batch_size: int) -> Tuple[Dict[str, float], Tuple[int, ...]]:
        dataset_path_cfg = Path(cfg.extra.get("dataset_path", ""))
        if str(dataset_path_cfg).strip() == "":
            raise ValueError(f"Retrieval dataset_path missing for {cfg.name}")
        dataset_path_cfg = dataset_path_cfg.expanduser()
        dataset_path_cfg.parent.mkdir(parents=True, exist_ok=True)

        # Optionally force rebuild via env var or per-dataset config extra field 'rebuild'
        force_rebuild_env = os.environ.get("AUTOQ_RETRIEVAL_REBUILD", "0").strip().lower() in {"1", "true", "yes", "on"}
        force_rebuild_cfg = str(cfg.extra.get("rebuild", "false")).strip().lower() in {"1", "true", "yes", "on"}

        def _safe_model_id(model_id: str) -> str:
            return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "__" for ch in model_id)

        persistent_cache_root = os.environ.get("AUTOQ_RETRIEVAL_CACHE_ROOT", "").strip()
        if persistent_cache_root:
            retrieval_cache_dir = (
                Path(persistent_cache_root).expanduser()
                / self.backend
                / _safe_model_id(self.real_evaluator.model_name)
                / cfg.name
            )
        else:
            retrieval_cache_dir = self.cache_dir / f"{cfg.name}_cache"

        # Route bank into backend/model-specific subdir
        # (outputs/retrieval/<backend>/<model>/...). Pixel tensors depend on
        # each model's processor/image size, so sharing one bank across models
        # can make different models evaluate against the same preprocessed input.
        backend_dir = dataset_path_cfg.parent / self.backend / _safe_model_id(self.real_evaluator.model_name)
        backend_dir.mkdir(parents=True, exist_ok=True)
        dataset_path = backend_dir / dataset_path_cfg.name

        if force_rebuild_env or force_rebuild_cfg or (not dataset_path.exists()):
            reason = (
                "forced by env AUTOQ_RETRIEVAL_REBUILD"
                if force_rebuild_env
                else ("forced by config 'rebuild'" if force_rebuild_cfg else "missing bank")
            )
            self.logger.info("Retrieval bank (%s) -> rebuilding: %s", cfg.name, reason)
            self._build_retrieval_bank(cfg, dataset_path)
            self.logger.info("Retrieval bank built for %s -> %s", cfg.name, dataset_path)
        topk_values = cfg.extra.get("topk")
        if topk_values is None:
            topk_tuple: Tuple[int, ...] = (1, 5)
        elif isinstance(topk_values, (list, tuple, set)):
            uniq = sorted({int(k) for k in topk_values})
            topk_tuple = tuple(uniq)
        else:
            topk_tuple = (int(topk_values),)

        # Allow overriding retrieval compute parameters via env to 
        # sidestep UCX/NCCL instability and reduce memory pressure.
        device_override = os.environ.get("AUTOQ_RETRIEVAL_DEVICE")
        try:
            env_batch = int(os.environ.get("AUTOQ_RETRIEVAL_BATCH", "0"))
        except Exception:
            env_batch = 0
        eff_batch = env_batch if env_batch > 0 else batch_size
        evaluator_cfg = RetrievalEvaluatorConfig(
            dataset_path=dataset_path,
            cache_dir=retrieval_cache_dir,
            scope=cfg.extra.get("scope", "joint"),
            model_id=self.real_evaluator.model_name,
            batch_size=eff_batch,
            device=(device_override if device_override else str(self.device)),
            topk=topk_tuple,
        )
        evaluator = CLIPRetrievalEvaluator(evaluator_cfg)
        metrics = evaluator.evaluate_prepared_model(self.quantized_model)
        return metrics, topk_tuple

    def _build_retrieval_bank(self, cfg: DatasetConfig, out_path: Path) -> None:
        karpathy_json = cfg.extra.get("karpathy_json")
        images_root = cfg.extra.get("images_root")
        split = cfg.extra.get("split", "val")
        if not karpathy_json or not images_root:
            raise FileNotFoundError(
                f"Retrieval dataset {cfg.name} missing karpathy_json/images_root to build bank."
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger.info(
            "Building retrieval bank: dataset=%s split=%s json=%s images=%s",
            cfg.name,
            split,
            karpathy_json,
            images_root,
        )
        cmd = [
            sys.executable,
            "scripts/build_retrieval_bank.py",
            "--karpathy_json",
            karpathy_json,
            "--images_root",
            images_root,
            "--split",
            split,
            "--model_id",
            self.real_evaluator.model_name,
            "--out",
            str(out_path),
        ]
        # Optional limits to keep the bank small
        max_images = cfg.extra.get("max_images") or os.environ.get("AUTOQ_RETRIEVAL_MAX_IMAGES")
        max_texts = cfg.extra.get("max_texts") or os.environ.get("AUTOQ_RETRIEVAL_MAX_TEXTS")
        build_bs = cfg.extra.get("build_batch_size") or os.environ.get("AUTOQ_RETRIEVAL_BUILD_BATCH")
        build_dev = cfg.extra.get("build_device") or os.environ.get("AUTOQ_RETRIEVAL_BUILD_DEVICE")
        if max_images is not None and str(max_images).strip() != "":
            cmd += ["--max_images", str(max_images)]
        if max_texts is not None and str(max_texts).strip() != "":
            cmd += ["--max_texts", str(max_texts)]
        if build_bs is not None and str(build_bs).strip() != "":
            cmd += ["--batch_size", str(build_bs)]
        if build_dev is not None and str(build_dev).strip() != "":
            cmd += ["--device", str(build_dev)]
        subprocess.run(cmd, check=True)

    def _compute_robustness(self, results: EvalResults) -> None:
        baseline_candidates = {k: v for k, v in results.zero_shot.items() if k.startswith("imagenet1k")}
        if not baseline_candidates:
            return
        baseline = next(iter(baseline_candidates.values()))
        base_top1 = baseline.get("top1")
        if not isinstance(base_top1, (int, float)):
            return
        self.logger.info("Robustness baseline (ImageNet-1k) top1=%.4f", float(base_top1))
        for name, cfg in ((cfg.name, cfg) for cfg in self.suite_cfg.datasets if "robustness" in (cfg.tasks or [])):
            for split_key in self._zero_shot_splits(cfg):
                metric_key = f"{name}:{split_key}" if len(self._zero_shot_splits(cfg)) > 1 else name
                metrics = results.zero_shot.get(metric_key)
                if not metrics or "top1" not in metrics:
                    continue
                shift_top1 = metrics["top1"]
                delta = float(shift_top1) - float(base_top1)
                results.robustness[metric_key] = {
                    "top1": float(shift_top1),
                    "delta_top1": delta,
                    "baseline_top1": float(base_top1),
                }
                self.logger.info(
                    "Robustness <- dataset=%s top1=%.4f delta=%.4f",
                    metric_key,
                    float(shift_top1),
                    delta,
                )

    def _persist(self, outputs_dir: Path, results: EvalResults) -> None:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        summary_path = outputs_dir / "evaluation_summary.json"
        summary_path.write_text(json.dumps(results.to_dict(), indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Convenience entry point
# --------------------------------------------------------------------------- #


_DEFAULT_CALIBRATION_SAMPLES = 2048
_DEFAULT_EVAL_SAMPLES = 16384
_DEFAULT_KARPATHY_JSON = Path("data/eval/coco/karpathy/dataset_coco.json")
_DEFAULT_IMAGES_ROOT = Path("data/eval/coco/")
_DEFAULT_DATASET_SPLIT = "train"


def _infer_workload_from_family(model_family: str, family_cfg: Dict[str, Any]) -> str:
    workload = family_cfg.get("workload")
    if isinstance(workload, str) and workload:
        return workload
    mapping = {
        "clip": "clip_joint",
        "siglip": "clip_joint",
        "siglip2": "clip_joint",
    }
    if model_family in mapping:
        return mapping[model_family]
    raise ValueError(f"Unsupported model family for evaluation: {model_family}")


def _default_real_model_config() -> RealModelConfig:
    return RealModelConfig(
        workload="clip_joint",
        model_name="openai/clip-vit-base-patch16",
        batch_size=4096,
        calibration_samples=_DEFAULT_CALIBRATION_SAMPLES,
        eval_samples=_DEFAULT_EVAL_SAMPLES,
        dataset_type="karpathy",
        dataset_karpathy_json=_DEFAULT_KARPATHY_JSON,
        dataset_images_root=_DEFAULT_IMAGES_ROOT,
        dataset_split=_DEFAULT_DATASET_SPLIT,
    )


def _build_real_model_config(
    model_family: Optional[str],
    model_id: Optional[str],
    registry_path: Optional[Path],
) -> RealModelConfig:
    if not model_family or not model_id:
        return _default_real_model_config()

    registry_file = registry_path or Path("config/model_registry.yaml")
    if not registry_file.exists():
        raise FileNotFoundError(f"Model registry not found: {registry_file}")

    payload = yaml.safe_load(registry_file.read_text(encoding="utf-8")) or {}
    families = payload.get("families", {})
    family_cfg = families.get(model_family)
    if not isinstance(family_cfg, dict):
        raise KeyError(f"Model family '{model_family}' not present in registry {registry_file}.")

    models = family_cfg.get("models", [])
    matched: Optional[Dict[str, Any]] = None
    for entry in models:
        if entry.get("id") == model_id:
            matched = entry
            break
    if matched is None:
        raise KeyError(f"Model '{model_family}/{model_id}' not present in registry {registry_file}.")

    hub_id = matched.get("hf_hub_id")
    if not isinstance(hub_id, str) or not hub_id:
        raise ValueError(f"Model '{model_family}/{model_id}' missing hf_hub_id in registry {registry_file}.")

    batch_size = int(matched.get("eval_batch_size") or 1024)
    image_size = int(matched.get("image_size") or 224)
    seq_len = int(family_cfg.get("text_seq_len") or 77)
    workload = _infer_workload_from_family(model_family, family_cfg)

    return RealModelConfig(
        workload=workload,
        model_name=hub_id,
        batch_size=batch_size,
        seq_len=seq_len,
        image_size=image_size,
        calibration_samples=_DEFAULT_CALIBRATION_SAMPLES,
        eval_samples=_DEFAULT_EVAL_SAMPLES,
        dataset_type="karpathy",
        dataset_karpathy_json=_DEFAULT_KARPATHY_JSON,
        dataset_images_root=_DEFAULT_IMAGES_ROOT,
        dataset_split=_DEFAULT_DATASET_SPLIT,
    )


def _select_calibration_image_root(suite_cfg: EvalSuiteConfig) -> Optional[Path]:
    image_datasets = [cfg for cfg in suite_cfg.datasets if str(cfg.kind).lower() == "image_folder"]
    if not image_datasets:
        return None

    def _priority(cfg: DatasetConfig) -> Tuple[int, str]:
        name = cfg.name.lower()
        if "imagenet1k" in name:
            return (0, name)
        if "imagenet" in name:
            return (1, name)
        return (2, name)

    image_datasets.sort(key=_priority)
    for cfg in image_datasets:
        split_key = "val" if "val" in cfg.splits else next(iter(cfg.splits.keys()), "")
        split_path = cfg.splits.get(split_key, split_key) if split_key else ""
        root = cfg.root
        if split_path:
            candidate = root / split_path
            if candidate.exists():
                return candidate
        if root.exists():
            return root
    return None


def run_suite(
    policy_path: Path,
    suite_path: Path,
    outputs_dir: Path,
    backend: str = "gpu",
    model_family: Optional[str] = None,
    model_id: Optional[str] = None,
    registry_path: Optional[Path] = None,
    *,
    prepared_evaluator: Optional[RealModelEvaluator] = None,
    quantized_model: Optional[torch.nn.Module] = None,
) -> EvalResults:
    policy = json.loads(policy_path.read_text())
    suite_cfg = EvalSuiteConfig.from_yaml(suite_path)
    evaluator_cfg = (
        prepared_evaluator.cfg
        if prepared_evaluator is not None
        else _build_real_model_config(
            model_family=model_family,
            model_id=model_id,
            registry_path=registry_path,
        )
    )
    if prepared_evaluator is None and evaluator_cfg.workload == "clip_joint":
        karpathy_missing = False
        if evaluator_cfg.dataset_type and str(evaluator_cfg.dataset_type).lower() == "karpathy":
            kj = evaluator_cfg.dataset_karpathy_json
            ir = evaluator_cfg.dataset_images_root
            if kj is None or ir is None:
                karpathy_missing = True
            else:
                karpathy_missing = (not Path(kj).exists()) or (not Path(ir).exists())
        if karpathy_missing:
            img_root = _select_calibration_image_root(suite_cfg)
            evaluator_cfg.dataset_type = None
            evaluator_cfg.dataset_karpathy_json = None
            evaluator_cfg.dataset_images_root = None
            evaluator_cfg.dataset_type_text = None
            evaluator_cfg.dataset_path_text = None
            if img_root is not None:
                evaluator_cfg.dataset_type_image = "image_folder"
                evaluator_cfg.dataset_path_image = img_root
    suite = EvaluationSuite(
        policy,
        backend,
        evaluator_cfg,
        suite_cfg,
        cache_dir=outputs_dir / "cache",
        prepared_evaluator=prepared_evaluator,
        quantized_model=quantized_model,
    )
    results = suite.run(outputs_dir=outputs_dir)
    paired_precision = os.environ.get("AUTOQ_PAIRED_PRECISION", "").strip().lower()
    if paired_precision in {"1", "true", "yes", "on"}:
        from quant_wrappers import audit_paired_precision_routes

        route_report = audit_paired_precision_routes(
            suite.quantized_model,
            require_forward=True,
        )
        route_report["backend"] = "pytorch_transformer_engine"
        route_report["paper_latency_backend_approved"] = False
        import hashlib

        route_report["policy_sha256"] = hashlib.sha256(policy_path.read_bytes()).hexdigest()
        route_report["model_family"] = model_family
        route_report["model_id"] = model_id
        route_report["note"] = (
            "This proves the PyTorch/Transformer Engine accuracy route only. "
            "Paper latency still requires a passing TensorRT engine audit."
        )
        route_path = outputs_dir / "paired_precision_route_audit.json"
        route_path.write_text(json.dumps(route_report, indent=2), encoding="utf-8")
        if route_report["status"] != "pass":
            details = "; ".join(str(error) for error in route_report["errors"][:8])
            raise RuntimeError(f"Paired precision route audit failed: {details}")
    return results
