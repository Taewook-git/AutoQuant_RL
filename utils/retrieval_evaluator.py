"""Retrieval-aware evaluation utilities for CLIP quantization search.

This module provides a helper that caches teacher (full-precision) embeddings
for a fixed retrieval bank and evaluates candidate quantized policies on
image-to-text and text-to-image retrieval metrics. It supports both
text-only and image-only search regimes by reusing cached features for the
fixed tower and recomputing features for the quantized tower on demand.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from quant_wrappers import apply_policy_to_model
from utils.logger import get_logger

try:  # pragma: no cover - optional dependency
    from transformers import AutoModel, CLIPModel
except Exception as exc:  # noqa: BLE001
    raise RuntimeError("transformers package is required for retrieval evaluation") from exc


Scope = Literal["text_only", "image_only", "joint"]
MODEL_ID = "openai/clip-vit-base-patch16"


@dataclass
class RetrievalBank:
    """Container for preprocessed retrieval data and metadata."""

    pixel_values: Optional[torch.Tensor]
    input_ids: Optional[torch.Tensor]
    attention_mask: Optional[torch.Tensor]
    image_to_text: List[List[int]]
    text_to_image: List[int]

    @property
    def num_images(self) -> int:
        return 0 if self.pixel_values is None else int(self.pixel_values.shape[0])

    @property
    def num_texts(self) -> int:
        return 0 if self.input_ids is None else int(self.input_ids.shape[0])


@dataclass
class RetrievalCachePaths:
    image_features: Path
    text_features: Path


@dataclass
class RetrievalEvaluatorConfig:
    dataset_path: Path
    cache_dir: Path
    scope: Scope
    model_id: str = MODEL_ID
    batch_size: int = 32
    device: Optional[str] = None
    normalize: bool = True
    topk: Sequence[int] = (1, 5)


def _load_retrieval_dataset(path: Path) -> RetrievalBank:
    if not path.exists():
        raise FileNotFoundError(f"Retrieval dataset file not found: {path}")
    payload = torch.load(path, map_location="cpu")
    required_keys = ("image_to_text", "text_to_image")
    for key in required_keys:
        if key not in payload:
            raise KeyError(f"Retrieval dataset is missing mandatory key: {key}")
    pixel_values = payload.get("pixel_values")
    input_ids = payload.get("input_ids")
    attention_mask = payload.get("attention_mask")
    if input_ids is not None and attention_mask is None:
        raise KeyError("Retrieval dataset provided input_ids without attention_mask")
    image_to_text = [list(indices) for indices in payload["image_to_text"]]
    text_to_image = [int(idx) for idx in payload["text_to_image"]]
    return RetrievalBank(
        pixel_values=pixel_values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        image_to_text=image_to_text,
        text_to_image=text_to_image,
    )


def _split_batches(tensor: torch.Tensor, batch_size: int) -> Iterable[torch.Tensor]:
    total = tensor.shape[0]
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        yield tensor[start:end]


def _normalize(feats: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(feats, dim=-1)


def _as_feature_tensor(outputs: object) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return outputs
    pooler_output = getattr(outputs, "pooler_output", None)
    if isinstance(pooler_output, torch.Tensor):
        return pooler_output
    last_hidden_state = getattr(outputs, "last_hidden_state", None)
    if isinstance(last_hidden_state, torch.Tensor):
        return last_hidden_state[:, 0]
    raise TypeError(f"Expected tensor-like feature output, got {type(outputs).__name__}")


def _forward_model_features(
    model: nn.Module,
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

    def forward(values: dict[str, torch.Tensor]) -> object:
        return feature_method(**values)

    return _forward_paired_precision_features(
        forward,
        batch,
        output_to_tensor=_as_feature_tensor,
        context=context,
    )


def _compute_recall_at_k(similarity: torch.Tensor, ground_truth: List[Iterable[int]], topk: Sequence[int]) -> Dict[int, float]:
    """Compute Recall@K given a similarity matrix.

    Args:
        similarity: [N, M] similarity matrix where rows are anchors and columns are candidates.
        ground_truth: list of ground-truth index iterable per anchor.
        topk: sequence of K values.

    Returns:
        dict mapping K -> recall@K in [0, 1].
    """

    if similarity.dim() != 2:
        raise ValueError("similarity matrix must be 2-D")
    num_anchors = similarity.shape[0]
    device = similarity.device
    topk_scores: Dict[int, float] = {}
    max_k = max(topk)
    topk_indices = similarity.topk(k=max_k, dim=1).indices.cpu()
    for k in topk:
        hits = 0
        for anchor_idx in range(num_anchors):
            gt = set(int(idx) for idx in ground_truth[anchor_idx])
            if not gt:
                continue
            retrieved = topk_indices[anchor_idx, :k].tolist()
            if any(item in gt for item in retrieved):
                hits += 1
        topk_scores[k] = hits / max(num_anchors, 1)
    del topk_indices
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return topk_scores


def _kl_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return (p * (torch.log(p) - torch.log(q))).sum(dim=-1)


class CLIPRetrievalEvaluator:
    """Evaluate quantized CLIP policies on retrieval metrics with caching."""

    def __init__(self, cfg: RetrievalEvaluatorConfig) -> None:
        self.cfg = cfg
        self.logger = get_logger("retrieval_evaluator")
        self.device = torch.device(cfg.device) if cfg.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scope = cfg.scope
        self.dataset = _load_retrieval_dataset(cfg.dataset_path)
        if self.scope in {"text_only", "joint"} and self.dataset.input_ids is None:
            raise ValueError(f"{self.scope} search requires input_ids in retrieval dataset")
        if self.scope in {"image_only", "joint"} and self.dataset.pixel_values is None:
            raise ValueError(f"{self.scope} search requires pixel_values in retrieval dataset")
        self.cache_dir = cfg.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_paths = RetrievalCachePaths(
            image_features=self.cache_dir / "teacher_image_features.pt",
            text_features=self.cache_dir / "teacher_text_features.pt",
        )

        self.model = _load_clip_model(cfg.model_id).eval()
        self.model.to(self.device)
        self.logit_scale = _get_logit_scale(self.model)

        self.teacher_image_features: Optional[torch.Tensor] = None
        self.teacher_text_features: Optional[torch.Tensor] = None
        self._ensure_teacher_cache()

    # ------------------------------------------------------------------
    # Caching utilities
    # ------------------------------------------------------------------
    def _ensure_teacher_cache(self) -> None:
        need_save = False
        expected_images = self.dataset.num_images
        expected_texts = self.dataset.num_texts

        if self.cache_paths.image_features.exists():
            cached = torch.load(self.cache_paths.image_features, map_location="cpu")
            if expected_images and cached.shape[0] != expected_images:
                self.logger.info(
                    "Teacher image cache size mismatch (%d != %d). Recomputing features.",
                    cached.shape[0],
                    expected_images,
                )
                cached = None
            else:
                self.teacher_image_features = cached
        else:
            cached = None

        if self.teacher_image_features is None:
            if self.dataset.pixel_values is None:
                raise ValueError("Retrieval dataset missing pixel_values; cannot compute teacher image features")
            feats = self._compute_image_features(self.model, self.dataset.pixel_values, batch_size=self.cfg.batch_size)
            self.teacher_image_features = feats.cpu()
            need_save = True

        if self.cache_paths.text_features.exists():
            cached = torch.load(self.cache_paths.text_features, map_location="cpu")
            if expected_texts and cached.shape[0] != expected_texts:
                self.logger.info(
                    "Teacher text cache size mismatch (%d != %d). Recomputing features.",
                    cached.shape[0],
                    expected_texts,
                )
                cached = None
            else:
                self.teacher_text_features = cached
        else:
            cached = None

        if self.teacher_text_features is None:
            if self.dataset.input_ids is None or self.dataset.attention_mask is None:
                raise ValueError("Retrieval dataset missing text tensors; cannot compute teacher text features")
            feats = self._compute_text_features(
                self.model,
                self.dataset.input_ids,
                self.dataset.attention_mask,
                batch_size=self.cfg.batch_size,
            )
            self.teacher_text_features = feats.cpu()
            need_save = True

        if need_save:
            if self.teacher_image_features is not None:
                torch.save(self.teacher_image_features, self.cache_paths.image_features)
            if self.teacher_text_features is not None:
                torch.save(self.teacher_text_features, self.cache_paths.text_features)

        if self.teacher_image_features is None or self.teacher_text_features is None:
            raise RuntimeError("Failed to load teacher feature caches")

    # ------------------------------------------------------------------
    # Feature extraction helpers
    # ------------------------------------------------------------------
    def _compute_text_features(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        batch_size: int,
    ) -> torch.Tensor:
        features: List[torch.Tensor] = []
        model = model.to(self.device)
        with torch.no_grad():
            total = input_ids.shape[0]
            device_ids = input_ids.to(self.device)
            if device_ids.dtype != torch.long:
                device_ids = device_ids.to(torch.long)
            device_mask = attention_mask.to(self.device) if attention_mask is not None else None
            if device_mask is not None and device_mask.dtype != torch.long:
                device_mask = device_mask.to(torch.long)
            for start in range(0, total, batch_size):
                end = min(start + batch_size, total)
                batch_ids = device_ids[start:end]
                mask = device_mask[start:end] if device_mask is not None else None
                feats = _forward_model_features(
                    model,
                    {"input_ids": batch_ids, "attention_mask": mask},
                    tower="text",
                ).to(torch.float32)
                if self.cfg.normalize:
                    feats = _normalize(feats)
                features.append(feats.cpu())
        return torch.cat(features, dim=0)

    def _compute_image_features(
        self,
        model: nn.Module,
        pixel_values: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        features: List[torch.Tensor] = []
        model = model.to(self.device)
        with torch.no_grad():
            for batch_pixels in _split_batches(pixel_values, batch_size):
                device_pixels = batch_pixels.to(self.device)
                if device_pixels.dtype != torch.float32:
                    device_pixels = device_pixels.to(torch.float32)
                feats = _forward_model_features(
                    model,
                    {"pixel_values": device_pixels},
                    tower="image",
                ).to(torch.float32)
                if self.cfg.normalize:
                    feats = _normalize(feats)
                features.append(feats.cpu())
        return torch.cat(features, dim=0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def evaluate_policy(
        self,
        policy: Dict[str, Dict[str, Dict[str, str]]],
        activation_scales: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, float | int]:
        """Evaluate retrieval metrics and KD proxies for a candidate policy."""

        student_model = self._prepare_quantized_model(policy, activation_scales)
        return self.evaluate_prepared_model(student_model)

    def evaluate_prepared_model(self, student_model: nn.Module) -> Dict[str, float | int]:
        """Evaluate an already-quantized model without loading or wrapping it again.

        ``EvaluationSuite`` prepares one policy-bound model for all canonical
        benchmarks.  Reusing that exact object keeps retrieval accuracy tied to
        the same wrappers and route counters used by zero-shot evaluation.
        """

        student_model.eval()

        if self.scope == "text_only":
            assert self.dataset.input_ids is not None and self.dataset.attention_mask is not None
            student_text = self._compute_text_features(
                student_model,
                self.dataset.input_ids,
                self.dataset.attention_mask,
                batch_size=self.cfg.batch_size,
            )
            teacher_image = self.teacher_image_features
            teacher_text = self.teacher_text_features
            if teacher_image is None or teacher_text is None:
                raise RuntimeError("Teacher feature cache not initialised")
            metrics = self._compute_metrics(teacher_image, student_text, teacher_text, mode="text")
        elif self.scope == "image_only":
            assert self.dataset.pixel_values is not None
            student_image = self._compute_image_features(
                student_model,
                self.dataset.pixel_values,
                batch_size=self.cfg.batch_size,
            )
            teacher_image = self.teacher_image_features
            teacher_text = self.teacher_text_features
            if teacher_image is None or teacher_text is None:
                raise RuntimeError("Teacher feature cache not initialised")
            metrics = self._compute_metrics(student_image, teacher_text, teacher_image, mode="image")
        else:  # joint search
            assert self.dataset.pixel_values is not None
            assert self.dataset.input_ids is not None and self.dataset.attention_mask is not None
            student_image = self._compute_image_features(
                student_model,
                self.dataset.pixel_values,
                batch_size=self.cfg.batch_size,
            )
            student_text = self._compute_text_features(
                student_model,
                self.dataset.input_ids,
                self.dataset.attention_mask,
                batch_size=self.cfg.batch_size,
            )
            teacher_image = self.teacher_image_features
            teacher_text = self.teacher_text_features
            if teacher_image is None or teacher_text is None:
                raise RuntimeError("Teacher feature cache not initialised")
            metrics = self._compute_joint_metrics(student_image, student_text, teacher_image, teacher_text)

        metrics["num_images"] = self.dataset.num_images
        metrics["num_texts"] = self.dataset.num_texts
        return metrics

    def measure_latency_ms(self, policy: Dict[str, Dict[str, Dict[str, str]]], warmup: int = 2, runs: int = 5) -> float:
        """Measure latency (ms) for the quantized tower corresponding to the active scope.

        For text_only: measures text path latency against cached images.
        For image_only: measures image path latency against cached texts.
        For joint: measures both image and text forward paths (averaged per batch).
        """
        model = self._prepare_quantized_model(policy, activation_scales=None)
        device = self.device
        total_iters = 0
        def _sync() -> None:
            if device.type == "cuda":
                torch.cuda.synchronize()
        with torch.no_grad():
            # Warmup
            for _ in range(max(0, int(warmup))):
                if self.scope in {"image_only", "joint"} and self.dataset.pixel_values is not None:
                    for batch_pixels in _split_batches(self.dataset.pixel_values.to(device), self.cfg.batch_size):
                        _ = _forward_model_features(
                            model,
                            {"pixel_values": batch_pixels},
                            tower="image",
                        )
                if self.scope in {"text_only", "joint"} and self.dataset.input_ids is not None:
                    total = self.dataset.input_ids.shape[0]
                    ids = self.dataset.input_ids.to(device)
                    mask = self.dataset.attention_mask.to(device) if self.dataset.attention_mask is not None else None
                    for start in range(0, total, self.cfg.batch_size):
                        end = min(start + self.cfg.batch_size, total)
                        _ = _forward_model_features(
                            model,
                            {
                                "input_ids": ids[start:end],
                                "attention_mask": (
                                    mask[start:end] if mask is not None else None
                                ),
                            },
                            tower="text",
                        )
            _sync()

            # Timed
            import time
            t0 = time.perf_counter()
            for _ in range(max(1, int(runs))):
                if self.scope in {"image_only", "joint"} and self.dataset.pixel_values is not None:
                    for batch_pixels in _split_batches(self.dataset.pixel_values.to(device), self.cfg.batch_size):
                        _ = _forward_model_features(
                            model,
                            {"pixel_values": batch_pixels},
                            tower="image",
                        )
                        total_iters += 1
                if self.scope in {"text_only", "joint"} and self.dataset.input_ids is not None:
                    total = self.dataset.input_ids.shape[0]
                    ids = self.dataset.input_ids.to(device)
                    mask = self.dataset.attention_mask.to(device) if self.dataset.attention_mask is not None else None
                    for start in range(0, total, self.cfg.batch_size):
                        _ = _forward_model_features(
                            model,
                            {
                                "input_ids": ids[start:end],
                                "attention_mask": (
                                    mask[start:end] if mask is not None else None
                                ),
                            },
                            tower="text",
                        )
                        total_iters += 1
            _sync()
            t1 = time.perf_counter()

        denom = max(total_iters, 1)
        return (t1 - t0) * 1000.0 / denom

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _prepare_quantized_model(
        self,
        policy: Dict[str, Dict[str, Dict[str, str]]],
        act_scales: Optional[Dict[str, torch.Tensor]] = None,
    ) -> nn.Module:
        model = _load_clip_model(self.cfg.model_id)
        model.load_state_dict(self.model.state_dict())
        model.eval()
        model.to(self.device)
        apply_policy_to_model(model, policy=policy, backend="gpu", act_scales=act_scales)
        # Optional coverage enforcement via env var AUTOQ_MIN_COVERAGE (0 disables)
        try:
            min_cov = float(os.environ.get("AUTOQ_MIN_COVERAGE", "0"))
        except Exception:
            min_cov = 0.0
        stats = getattr(model, "_quant_coverage_stats", None)
        if isinstance(stats, dict) and min_cov > 0.0:
            coverage = float(stats.get("coverage", 1.0))
            if coverage < min_cov:
                raise RuntimeError(
                    f"Quantization coverage {coverage:.2%} below threshold {min_cov:.0%} (targeted={stats.get('targeted')}, replaced={stats.get('replaced')})."
                )
        return model

    def _compute_metrics(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        teacher_quantized_side: torch.Tensor,
        mode: Literal["text", "image"],
    ) -> Dict[str, float]:
        if self.cfg.normalize:
            image_features = _normalize(image_features.to(torch.float32))
            text_features = _normalize(text_features.to(torch.float32))
            teacher_quantized_side = _normalize(teacher_quantized_side.to(torch.float32))

        sim_i2t = image_features @ text_features.T * self.logit_scale
        sim_t2i = text_features @ image_features.T * self.logit_scale

        rec_i2t = _compute_recall_at_k(sim_i2t, self.dataset.image_to_text, self.cfg.topk)
        rec_t2i = _compute_recall_at_k(sim_t2i, [[idx] for idx in self.dataset.text_to_image], self.cfg.topk)

        metrics: Dict[str, float] = {}
        for k, value in rec_i2t.items():
            metrics[f"i2t@{k}"] = float(value)
            metrics[f"student_i2t@{k}"] = float(value)
        for k, value in rec_t2i.items():
            metrics[f"t2i@{k}"] = float(value)
            metrics[f"student_t2i@{k}"] = float(value)

        if mode == "text":
            student_side = text_features
            teacher_side = teacher_quantized_side
            fixed_side = image_features
        else:
            student_side = image_features
            teacher_side = teacher_quantized_side
            fixed_side = text_features

        fd = torch.mean((student_side - teacher_side) ** 2)
        metrics["fd_mse"] = float(fd.item())

        teacher_logits = teacher_side @ fixed_side.T * self.logit_scale
        student_logits = student_side @ fixed_side.T * self.logit_scale
        teacher_prob = torch.softmax(teacher_logits, dim=-1)
        student_prob = torch.softmax(student_logits, dim=-1)
        crd = _kl_divergence(teacher_prob, student_prob).mean()
        icl = _kl_divergence(student_prob, teacher_prob).mean()
        metrics["crd_kl"] = float(crd.item())
        metrics["icl_kl"] = float(icl.item())

        return metrics

    def _compute_joint_metrics(
        self,
        student_image: torch.Tensor,
        student_text: torch.Tensor,
        teacher_image: torch.Tensor,
        teacher_text: torch.Tensor,
    ) -> Dict[str, float]:
        if self.cfg.normalize:
            student_image = _normalize(student_image.to(torch.float32))
            student_text = _normalize(student_text.to(torch.float32))
            teacher_image = _normalize(teacher_image.to(torch.float32))
            teacher_text = _normalize(teacher_text.to(torch.float32))

        sim_i2t = student_image @ student_text.T * self.logit_scale
        sim_t2i = student_text @ student_image.T * self.logit_scale

        rec_i2t = _compute_recall_at_k(sim_i2t, self.dataset.image_to_text, self.cfg.topk)
        rec_t2i = _compute_recall_at_k(sim_t2i, [[idx] for idx in self.dataset.text_to_image], self.cfg.topk)

        metrics: Dict[str, float] = {}
        for k, value in rec_i2t.items():
            metrics[f"i2t@{k}"] = float(value)
        for k, value in rec_t2i.items():
            metrics[f"t2i@{k}"] = float(value)

        fd_text = torch.mean((student_text - teacher_text) ** 2).item()
        fd_image = torch.mean((student_image - teacher_image) ** 2).item()
        metrics["fd_text_mse"] = float(fd_text)
        metrics["fd_image_mse"] = float(fd_image)
        metrics["fd_mse"] = (metrics["fd_text_mse"] + metrics["fd_image_mse"]) / 2.0

        teacher_logits_text = teacher_text @ teacher_image.T * self.logit_scale
        student_logits_text = student_text @ teacher_image.T * self.logit_scale
        teacher_logits_image = teacher_image @ teacher_text.T * self.logit_scale
        student_logits_image = student_image @ teacher_text.T * self.logit_scale

        teacher_prob_text = torch.softmax(teacher_logits_text, dim=-1)
        student_prob_text = torch.softmax(student_logits_text, dim=-1)
        teacher_prob_image = torch.softmax(teacher_logits_image, dim=-1)
        student_prob_image = torch.softmax(student_logits_image, dim=-1)

        crd_text = _kl_divergence(teacher_prob_text, student_prob_text).mean().item()
        crd_image = _kl_divergence(teacher_prob_image, student_prob_image).mean().item()
        icl_text = _kl_divergence(student_prob_text, teacher_prob_text).mean().item()
        icl_image = _kl_divergence(student_prob_image, teacher_prob_image).mean().item()

        metrics["crd_text_kl"] = float(crd_text)
        metrics["crd_image_kl"] = float(crd_image)
        metrics["icl_text_kl"] = float(icl_text)
        metrics["icl_image_kl"] = float(icl_image)
        metrics["crd_kl"] = (metrics["crd_text_kl"] + metrics["crd_image_kl"]) / 2.0
        metrics["icl_kl"] = (metrics["icl_text_kl"] + metrics["icl_image_kl"]) / 2.0

        return metrics


def _get_logit_scale(model: nn.Module) -> float:
    value = getattr(model, "logit_scale", None)
    if isinstance(value, torch.Tensor):
        return float(value.exp().item())
    if value is not None:
        try:
            return float(value)
        except Exception:
            pass
    return 1.0


def _load_clip_model(model_id: str = MODEL_ID) -> nn.Module:
    try:
        return AutoModel.from_pretrained(model_id, local_files_only=True)
    except Exception:  # noqa: BLE001
        try:
            return AutoModel.from_pretrained(model_id)
        except Exception:  # noqa: BLE001
            try:
                return CLIPModel.from_pretrained(model_id, local_files_only=True)
            except Exception:  # noqa: BLE001
                return CLIPModel.from_pretrained(model_id)
