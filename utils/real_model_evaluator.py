"""Evaluation utilities for running quantized policies on real pretrained models."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
import warnings
from pathlib import Path
import os
from typing import Dict, Iterable, List, Optional, Tuple, Callable, Any

import torch
import torch.nn as nn

from calibration import (
    CalibrationConfig,
    compute_minmax_scales,
    compute_mse_scales,
    compute_percentile_scales,
)
from quant_wrappers import (
    apply_policy_to_model,
    audit_paired_precision_routes,
    collect_quant_route_stats,
)
from utils.logger import get_logger

_PAIRED_PRECISION_BATCH_ALIGNMENT = 16
_TRUE_ENV_VALUES = frozenset({"1", "true", "yes", "on"})

# Suppress HF warning about slow image processor when use_fast is unset
warnings.filterwarnings(
    "ignore",
    message=r"Using a slow image processor as `use_fast` is unset.*",
    category=UserWarning,
)

try:
    from transformers import (
        AutoModelForSequenceClassification,
        CLIPModel,
        ViTForImageClassification,
    )
    try:  # SigLIP support is optional; skip if unavailable
        from transformers import SiglipModel, SiglipProcessor  # type: ignore
    except Exception:  # noqa: BLE001
        SiglipModel = None  # type: ignore[assignment]
        SiglipProcessor = None  # type: ignore[assignment]
    # Reduce Transformers logger noise (e.g., slow image processor warnings)
    try:
        from transformers.utils import logging as _hf_logging  # type: ignore

        _hf_logging.set_verbosity_error()
    except Exception:
        pass
except Exception as exc:  # noqa: BLE001
    raise RuntimeError("transformers package is required for real model evaluation") from exc


@dataclass
class RealModelConfig:
    workload: str
    model_name: str
    batch_size: int = 1
    seq_len: int = 128
    image_size: int = 224
    calibration_samples: int = 8
    eval_samples: int = 16
    seed: int = 7
    calibration: CalibrationConfig = field(
        default_factory=lambda: CalibrationConfig(method="percentile", percentile=99.9)
    )
    device_override: Optional[str] = None
    dataset_path: Optional[Path] = None
    dataset_type: Optional[str] = None  # one of: text_file, image_folder
    text_field: Optional[str] = None    # for jsonl text files
    text_max_length: Optional[int] = None  # tokenizer max_length override (BERT/CLIP)
    image_resize: Optional[int] = None      # shortest-edge resize before processor
    image_center_crop: Optional[int] = None # center-crop size (square) before processor
    # Joint CLIP inputs (optional)
    dataset_type_text: Optional[str] = None
    dataset_path_text: Optional[Path] = None
    dataset_type_image: Optional[str] = None
    dataset_path_image: Optional[Path] = None
    # Karpathy joint input (alternative to the above)
    dataset_type: Optional[str] = None  # allow 'karpathy' for joint
    dataset_karpathy_json: Optional[Path] = None
    dataset_images_root: Optional[Path] = None
    dataset_split: Optional[str] = None  # 'train'|'val'|'test'
    # Mixed-precision evaluation (CUDA autocast). Defaults off for parity.
    amp: bool = False
    # DataParallel removed; use DDP at the trainer level if needed
    # DDP optimization: when True, skip computing baseline outputs during __init__.
    # Useful for non-main ranks that will not directly evaluate policies.
    skip_baseline_on_init: bool = False


def _select_device(backend: str, device_override: Optional[str]) -> torch.device:
    if device_override:
        return torch.device(device_override)
    if backend == "gpu" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _from_pretrained_with_local_fallback(factory, model_name: str, **kwargs):
    try:
        return factory.from_pretrained(model_name, local_files_only=True, **kwargs)
    except Exception:
        return factory.from_pretrained(model_name, **kwargs)


def _merge_tensors(items: Iterable[torch.Tensor]) -> torch.Tensor:
    flat = [t.reshape(-1) for t in items if t is not None and t.numel() > 0]
    if not flat:
        return torch.zeros(1)
    return torch.cat(flat)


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


def _move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    moved: Dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if value is None:
            continue
        moved[key] = value.to(device)
    return moved


def _paired_precision_enabled() -> bool:
    value = os.environ.get("AUTOQ_PAIRED_PRECISION", "0")
    return value.strip().lower() in _TRUE_ENV_VALUES


def _pad_paired_precision_batch(
    batch: dict[str, torch.Tensor],
    *,
    alignment: int = _PAIRED_PRECISION_BATCH_ALIGNMENT,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Right-pad a tensor batch by repeating its final sample.

    Paired-precision kernels require a fixed batch alignment.  The returned
    sizes are ``(original_batch_size, executed_batch_size)`` so callers can
    remove only the synthetic tail from model features after the forward.
    """

    if (
        isinstance(alignment, bool)
        or not isinstance(alignment, int)
        or alignment <= 0
    ):
        raise ValueError("paired-precision batch alignment must be a positive integer")
    if not isinstance(batch, dict) or not batch:
        raise ValueError("paired-precision batch must be a non-empty dictionary")

    batch_size: int | None = None
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"paired-precision batch entry {key!r} must be a tensor, "
                f"got {type(value)!r}"
            )
        if value.ndim == 0:
            raise ValueError(
                f"paired-precision batch entry {key!r} must have a batch dimension"
            )
        value_batch_size = int(value.shape[0])
        if batch_size is None:
            batch_size = value_batch_size
        elif value_batch_size != batch_size:
            raise ValueError(
                "paired-precision batch entries have mismatched leading dimensions: "
                f"{key!r} has {value_batch_size}, expected {batch_size}"
            )

    if batch_size is None or batch_size <= 0:
        raise ValueError("paired-precision batch must contain at least one sample")

    executed_batch_size = ((batch_size + alignment - 1) // alignment) * alignment
    if executed_batch_size == batch_size:
        return batch, batch_size, executed_batch_size

    padding = executed_batch_size - batch_size
    padded: dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        tail_shape = (padding, *value.shape[1:])
        repeated_last_sample = value[-1:].expand(tail_shape)
        padded[key] = torch.cat((value, repeated_last_sample), dim=0)
    return padded, batch_size, executed_batch_size


def _restore_paired_precision_features(
    features: torch.Tensor,
    *,
    original_batch_size: int,
    executed_batch_size: int,
    context: str,
) -> torch.Tensor:
    """Validate forward output coverage and remove a synthetic padded tail."""

    if not isinstance(features, torch.Tensor) or features.ndim == 0:
        raise TypeError(f"{context} must produce a tensor with a batch dimension")
    if original_batch_size <= 0 or executed_batch_size < original_batch_size:
        raise ValueError("invalid paired-precision feature batch sizes")
    observed_batch_size = int(features.shape[0])
    if observed_batch_size != executed_batch_size:
        raise RuntimeError(
            f"{context} produced batch dimension {observed_batch_size}, "
            f"expected executed batch size {executed_batch_size}"
        )
    if original_batch_size == executed_batch_size:
        return features
    return features[:original_batch_size]


def _forward_paired_precision_features(
    forward: Callable[[dict[str, torch.Tensor]], Any],
    batch: dict[str, torch.Tensor | None],
    *,
    output_to_tensor: Callable[[Any], torch.Tensor],
    context: str,
) -> torch.Tensor:
    """Run a feature forward with paired-mode batch alignment when requested.

    The input mapping is never mutated.  Synthetic rows are appended only for
    kernel execution and removed immediately after normalizing the model output
    to a tensor, so callers always observe the original sample order and count.
    """

    if all(isinstance(value, torch.Tensor) for value in batch.values()):
        tensor_batch = batch  # type: ignore[assignment]
    else:
        tensor_batch: dict[str, torch.Tensor] = {}
        for key, value in batch.items():
            if value is None:
                continue
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"feature batch entry {key!r} must be a tensor or None, "
                    f"got {type(value)!r}"
                )
            tensor_batch[key] = value

    paired_sizes: tuple[int, int] | None = None
    execution_batch = tensor_batch
    if _paired_precision_enabled():
        execution_batch, original_batch_size, executed_batch_size = (
            _pad_paired_precision_batch(tensor_batch)
        )
        paired_sizes = (original_batch_size, executed_batch_size)

    features = output_to_tensor(forward(execution_batch))
    if paired_sizes is None:
        return features
    return _restore_paired_precision_features(
        features,
        original_batch_size=paired_sizes[0],
        executed_batch_size=paired_sizes[1],
        context=context,
    )


def _vision_token_count(
    image_size: int,
    patch_size: int,
    *,
    has_class_token: bool,
) -> int:
    """Return the encoder sequence length for one processed image."""

    if image_size <= 0 or patch_size <= 0:
        raise ValueError("image_size and patch_size must be positive")
    patch_tokens = (image_size // patch_size) ** 2
    if patch_tokens <= 0:
        raise ValueError("image_size must contain at least one patch")
    return patch_tokens + int(has_class_token)


def _fixed_vision_token_count(vision_cfg: Any, fallback_image_size: int) -> int:
    """Derive fixed-resolution sequence length from the loaded architecture."""

    model_type = str(getattr(vision_cfg, "model_type", "")).casefold()
    if model_type == "clip_vision_model":
        has_class_token = True
    elif model_type == "siglip_vision_model":
        has_class_token = False
    elif model_type == "siglip2_vision_model":
        raise ValueError(
            "SigLIP2 NaFlex vision inputs are unsupported by the fixed-shape LUT"
        )
    else:
        raise ValueError(
            f"unsupported fixed-resolution vision model type: {model_type or '<missing>'}"
        )
    patch_size = int(getattr(vision_cfg, "patch_size", 0))
    image_size = int(getattr(vision_cfg, "image_size", fallback_image_size))
    return _vision_token_count(
        image_size,
        patch_size,
        has_class_token=has_class_token,
    )


def _effective_sample_count(
    configured: int,
    *,
    backend: str,
    environment_value: str | None,
    cpu_default_cap: int,
) -> int:
    """Apply explicit caps everywhere and conservative implicit caps on CPU."""

    requested = int(configured)
    if requested <= 0:
        raise ValueError("sample count must be positive")
    if environment_value is not None:
        cap = int(environment_value)
    elif backend == "cpu":
        cap = int(cpu_default_cap)
    else:
        cap = requested
    if cap <= 0:
        raise ValueError("sample cap must be positive")
    return min(requested, cap)


class RealModelEvaluator:
    """Evaluate policies on pretrained models (BERT, ViT, CLIP)."""

    DEFAULT_MODELS = {
        "bert": "bert-base-uncased",
        "vit": "google/vit-base-patch16-224",
        "clip_text": "openai/clip-vit-base-patch16",
        "clip_vision": "openai/clip-vit-base-patch16",
        "clip_joint": "openai/clip-vit-base-patch16",
    }

    def __init__(self, backend: str, cfg: RealModelConfig) -> None:
        self.backend = backend
        self.cfg = cfg
        self.logger = get_logger("real_model_evaluator")
        torch.manual_seed(cfg.seed)
        self._generator = torch.Generator().manual_seed(cfg.seed)
        # Allow environment override of evaluation device regardless of backend.
        # When set (e.g., AUTOQ_EVAL_DEVICE=cuda), evaluation will run on that device
        # while preserving quantization backend semantics (e.g., backend='cpu').
        _eval_dev_env = os.environ.get("AUTOQ_EVAL_DEVICE")
        if (not getattr(cfg, "device_override", None)) and _eval_dev_env:
            try:
                self.cfg.device_override = _eval_dev_env.strip()
            except Exception:
                pass
        self.device = _select_device(backend, self.cfg.device_override)
        if backend == "gpu" and self.device.type != "cuda":
            self.logger.warning("Backend %s requested but CUDA is unavailable. Falling back to CPU.", backend)

        self.workload = cfg.workload
        self.model_name = cfg.model_name or self.DEFAULT_MODELS.get(cfg.workload, "")
        if not self.model_name:
            raise ValueError(f"No default model defined for workload: {cfg.workload}")

        self._is_siglip = "siglip" in self.model_name.lower()
        self._text_tokenizer = None
        self._image_processor = None

        # ------------------------------------------------------------------
        # Resource guards: clamp batch sizes and sample counts for CPU runs,
        # and optionally skip baseline computation during __init__.
        # These can be overridden via environment variables.
        # ------------------------------------------------------------------
        # Decide whether to skip baselines on init
        # Default: do NOT skip. Only skip when explicitly requested via cfg or env.
        skip_on_init_env = os.environ.get("AUTOQ_SKIP_BASELINE_ON_INIT", None)
        if skip_on_init_env is None:
            skip_on_init = bool(getattr(self.cfg, "skip_baseline_on_init", False))
        else:
            skip_on_init = getattr(self.cfg, "skip_baseline_on_init", False) or (
                skip_on_init_env.strip().lower() in {"1", "true", "yes", "on"}
            )
        # Persist the decision back to cfg so later checks see it
        self.cfg.skip_baseline_on_init = skip_on_init

        # Clamp batch sizes on both backends. Sample-count defaults remain
        # conservative on CPU, while GPU honors the declared evaluation
        # protocol unless an explicit environment cap is supplied.
        real_bs_env = os.environ.get("AUTOQ_REAL_BATCH")
        real_bs_cap = int(real_bs_env) if real_bs_env is not None else 32
        try:
            self.cfg.batch_size = max(1, min(int(self.cfg.batch_size), int(real_bs_cap)))
        except Exception:
            self.cfg.batch_size = int(real_bs_cap)

        calib_env = os.environ.get("AUTOQ_CALIB_SAMPLES")
        eval_env = os.environ.get("AUTOQ_EVAL_SAMPLES")
        self.cfg.calibration_samples = _effective_sample_count(
            self.cfg.calibration_samples,
            backend=backend,
            environment_value=calib_env,
            cpu_default_cap=512,
        )
        self.cfg.eval_samples = _effective_sample_count(
            self.cfg.eval_samples,
            backend=backend,
            environment_value=eval_env,
            cpu_default_cap=1024,
        )

        self._base_model = self._load_model()
        self._base_model.eval()
        self._base_state = copy.deepcopy(self._base_model.state_dict())
        # Cache activation scales collected on the FP baseline to avoid recomputing per episode
        self._cached_act_scales: Optional[Dict[str, torch.Tensor]] = None
        # Dataset summary for preflight logging
        self._summary: Dict[str, Any] = {}
        # Optional progress tagging for long evaluations
        self._progress_tag: Optional[str] = None
        # For windowed evaluation over a fixed split (Karpathy clip_joint)
        self._all_texts: Optional[List[str]] = None
        self._all_imgs: Optional[List[Path]] = None
        self._last_latency_route_audit: Dict[str, Any] = {}
        self._last_latency_profile_batch_sizes: Dict[str, int] = {}

        if self.workload == "clip_joint":
            if self._is_siglip:
                if SiglipProcessor is None:  # type: ignore[truthy-bool]
                    raise RuntimeError(
                        "SigLIP support requires transformers >= 4.37 and the sentencepiece dependency."
                    )
                proc = SiglipProcessor.from_pretrained(self.model_name)  # type: ignore[operator]
                self._text_tokenizer = proc.tokenizer
                # Prefer fast image processor if available via AutoImageProcessor
                try:
                    from transformers import AutoImageProcessor  # type: ignore

                    self._image_processor = AutoImageProcessor.from_pretrained(self.model_name, use_fast=True)
                except Exception:
                    self._image_processor = proc.image_processor
            else:
                from transformers import CLIPTokenizer, CLIPImageProcessor  # type: ignore

                self._text_tokenizer = CLIPTokenizer.from_pretrained(self.model_name)
                # Prefer fast; if CLIPImageProcessor doesn't support use_fast, try AutoImageProcessor
                try:
                    self._image_processor = CLIPImageProcessor.from_pretrained(self.model_name, use_fast=True)
                except TypeError:
                    try:
                        from transformers import AutoImageProcessor  # type: ignore
                        self._image_processor = AutoImageProcessor.from_pretrained(self.model_name, use_fast=True)
                    except Exception:
                        self._image_processor = CLIPImageProcessor.from_pretrained(self.model_name)

        # Enforce FP8-friendly batch sizes only for the GPU math stack.  CPU
        # evaluations intentionally use batch sizes as small as one to keep
        # large SigLIP/SigLIP2 models within the server memory limit.
        if (
            self.backend == "gpu"
            and self.workload in {"vit", "clip_text", "clip_vision", "clip_joint"}
            and (self.cfg.batch_size % 8 != 0)
        ):
            self.cfg.batch_size = ((self.cfg.batch_size + 7) // 8) * 8
        self._calibration_batches, self._evaluation_batches = self._prepare_batches()
        if not bool(getattr(self.cfg, "skip_baseline_on_init", False)):
            if self.workload == "clip_joint":
                self._baseline_text, self._baseline_image = self._compute_baseline_outputs_joint()
            else:
                self._baseline_outputs = self._compute_baseline_outputs()
        self.logger.info(
            "Initialized real model evaluator: workload=%s, model=%s, device=%s",
            self.workload,
            self.model_name,
            self.device,
        )

    # Windowed evaluation API (used by training epoch driver)
    def set_eval_window(self, offset: int, length: int) -> Tuple[int, int]:
        """Rebuild evaluation batches to cover a contiguous window on the current split.

        Returns a tuple (text_used, image_used) of actual items included.
        Only implemented for clip_joint with Karpathy inputs; otherwise no-op.
        """
        if self.workload != "clip_joint":
            return (0, 0)
        if (self._all_texts is None and not hasattr(self, "_evaluation_batches_text")) or (
            self._all_imgs is None and not hasattr(self, "_evaluation_batches_image")
        ):
            return (0, 0)
        # Rebuild text eval batches
        text_used = 0
        image_used = 0
        if self._all_texts is not None:
            texts = self._all_texts
            start = max(0, int(offset))
            end = max(start, min(len(texts), start + max(0, int(length))))
            sel = texts[start:end]
            tok = self._text_tokenizer
            if tok is None:
                try:
                    from transformers import CLIPTokenizer  # type: ignore

                    tok = CLIPTokenizer.from_pretrained(self.model_name)
                except Exception:
                    tok = None
                self._text_tokenizer = tok
            text_batches: List[Dict[str, torch.Tensor]] = []
            if tok is not None and sel:
                default_max = 64 if self._is_siglip else 77
                if self.cfg.text_max_length:
                    max_len = int(self.cfg.text_max_length)
                else:
                    try:
                        max_len = int(getattr(tok, "model_max_length", default_max))
                    except Exception:
                        max_len = default_max
                if max_len <= 0 or max_len > 10000 or max_len > 8 * max(default_max, 1):
                    max_len = int(getattr(self.cfg, "seq_len", default_max) or default_max)
                bs = max(1, int(self.cfg.batch_size))
                for s in range(0, len(sel), bs):
                    e = min(s + bs, len(sel))
                    toks = tok(sel[s:e], padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
                    text_batches.append({"input_ids": toks["input_ids"], "attention_mask": toks.get("attention_mask")})
            self._evaluation_batches_text = text_batches
            text_used = len(sel)
        if self._all_imgs is not None:
            paths = self._all_imgs
            start = max(0, int(offset))
            end = max(start, min(len(paths), start + max(0, int(length))))
            sel = paths[start:end]
            proc = self._image_processor
            if proc is None:
                try:
                    from transformers import CLIPImageProcessor  # type: ignore

                    proc = CLIPImageProcessor.from_pretrained(self.model_name)
                except Exception:
                    proc = None
                self._image_processor = proc
            image_batches: List[Dict[str, torch.Tensor]] = []
            if proc is not None and sel:
                from PIL import Image, ImageOps  # type: ignore

                bs = max(1, int(self.cfg.batch_size))
                for s in range(0, len(sel), bs):
                    e = min(s + bs, len(sel))
                    imgs: List[Image.Image] = []
                    for p in sel[s:e]:
                        with Image.open(p) as im:
                            if im.mode != "RGB":
                                im = im.convert("RGB")
                            img = im.copy()
                            if isinstance(self.cfg.image_resize, int) and self.cfg.image_resize > 0:
                                w, h = img.size
                                sz = int(self.cfg.image_resize)
                                scale = sz / max(min(w, h), 1)
                                new_w = max(1, int(round(w * scale)))
                                new_h = max(1, int(round(h * scale)))
                                img = img.resize((new_w, new_h), Image.BICUBIC)
                            if isinstance(self.cfg.image_center_crop, int) and self.cfg.image_center_crop > 0:
                                c = int(self.cfg.image_center_crop)
                                img = ImageOps.fit(img, (c, c), method=Image.BICUBIC, centering=(0.5, 0.5))
                            imgs.append(img)
                    t = proc(images=imgs, return_tensors="pt")
                    image_batches.append({"pixel_values": t["pixel_values"]})
            self._evaluation_batches_image = image_batches
            image_used = len(sel)
        # Recompute teacher baselines for this window (if not skipped)
        if not bool(getattr(self.cfg, "skip_baseline_on_init", False)):
            self.compute_and_cache_baselines()
        return (text_used, image_used)

    def shuffle_training_split(self) -> None:
        """Shuffle stored training items for windowed iteration (clip_joint Karpathy).

        Uses the evaluator's RNG (seeded by cfg.seed). No-op when full lists are
        unavailable or workload is unsupported.
        """
        try:
            if self.workload != "clip_joint":
                return
            if isinstance(self._all_texts, list) and len(self._all_texts) > 1:
                idx = torch.randperm(len(self._all_texts), generator=self._generator).tolist()
                self._all_texts = [self._all_texts[i] for i in idx]
            if isinstance(self._all_imgs, list) and len(self._all_imgs) > 1:
                idx = torch.randperm(len(self._all_imgs), generator=self._generator).tolist()
                self._all_imgs = [self._all_imgs[i] for i in idx]
        except Exception:
            pass

    # Public helpers to compute and cache baselines on demand (e.g., rank0 only)
    def compute_and_cache_baselines(self) -> None:
        if self.workload == "clip_joint":
            self._baseline_text, self._baseline_image = self._compute_baseline_outputs_joint()
        else:
            self._baseline_outputs = self._compute_baseline_outputs()

    # ------------------------------------------------------------------
    # Progress utilities
    # ------------------------------------------------------------------
    def enable_progress(self, tag: str = "eval") -> None:
        self._progress_tag = str(tag)

    def disable_progress(self) -> None:
        self._progress_tag = None

    @staticmethod
    def _batch_size(batch: Dict[str, torch.Tensor]) -> int:
        for v in batch.values():
            try:
                return int(v.shape[0])
            except Exception:
                continue
        return 0

    # --------------------------------------------------------------------- #
    # Model loading and meta info
    # --------------------------------------------------------------------- #
    def _load_model(self) -> nn.Module:
        workload = self.workload
        if workload == "bert":
            return _from_pretrained_with_local_fallback(AutoModelForSequenceClassification, self.model_name)
        if workload == "vit":
            return _from_pretrained_with_local_fallback(ViTForImageClassification, self.model_name)
        if workload in {"clip_text", "clip_vision", "clip_joint"}:
            if self._is_siglip:
                if SiglipModel is None:  # type: ignore[truthy-bool]
                    raise RuntimeError("SigLIP support requires transformers >=4.37; please upgrade transformers.")
                return _from_pretrained_with_local_fallback(SiglipModel, self.model_name)
            return _from_pretrained_with_local_fallback(CLIPModel, self.model_name)
        raise ValueError(f"Unsupported workload: {workload}")

    # --------------------------------------------------------------------- #
    # Data preparation
    # --------------------------------------------------------------------- #
    def _prepare_batches(self) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
        calib_batches: List[Dict[str, torch.Tensor]] = []
        eval_batches: List[Dict[str, torch.Tensor]] = []

        total_samples = self.cfg.calibration_samples + self.cfg.eval_samples
        batch_size = self.cfg.batch_size
        workload = self.workload

        # Helper: seeded random split of items into calibration/eval subsets
        def _random_split(items: List[Any], calib_n: int, eval_n: int) -> Tuple[List[Any], List[Any]]:
            n = len(items)
            if n == 0 or (calib_n + eval_n) <= 0:
                return [], []
            calib_n = max(0, min(calib_n, n))
            eval_n = max(0, min(eval_n, max(n - calib_n, 0)))
            idx = torch.randperm(n, generator=self._generator).tolist()
            items_shuf = [items[i] for i in idx]
            calib_items = items_shuf[:calib_n]
            eval_items = items_shuf[calib_n : calib_n + eval_n]
            return calib_items, eval_items

        dataset: List[Any] = []
        collate: Optional[Callable[[List[Any]], Dict[str, torch.Tensor]]] = None

        # Joint CLIP: build text and image batches separately
        if workload == "clip_joint":
            # Karpathy joint path (preferred)
            if (self.cfg.dataset_type and str(self.cfg.dataset_type).lower() == "karpathy") or (
                self.cfg.dataset_karpathy_json is not None
            ):
                kj = self.cfg.dataset_karpathy_json
                ir = self.cfg.dataset_images_root
                split = (self.cfg.dataset_split or "train").lower()
                if kj is None or ir is None or (not Path(kj).exists()) or (not Path(ir).exists()):
                    raise FileNotFoundError(
                        "clip_joint karpathy requires dataset_karpathy_json and dataset_images_root to exist"
                    )
                # Load Karpathy JSON
                import json as _json
                payload = _json.loads(Path(kj).read_text(encoding="utf-8"))
                images = payload.get("images", [])
                texts: List[str] = []
                img_paths: List[Path] = []
                root = Path(ir)
                for item in images:
                    if str(item.get("split", "")).lower() != split:
                        continue
                    fp = str(item.get("filepath", "")).strip()
                    fn = str(item.get("filename", "")).strip()
                    # Try standard COCO layout: <root>/<filepath>/<filename>
                    p = root / fp / fn if fp else root / fn
                    if p.exists():
                        img_paths.append(p)
                    else:
                        # Fallback: allow flat images folder: <root>/<filename>
                        alt = root / fn
                        if alt.exists():
                            img_paths.append(alt)
                    # collect captions
                    sents = item.get("sentences", []) or []
                    for s in sents:
                        raw = str(s.get("raw", "")).strip()
                        if raw:
                            texts.append(raw)

                # Build text batches
                tok = self._text_tokenizer
                if tok is None:
                    if self._is_siglip:
                        if SiglipProcessor is None:  # type: ignore[truthy-bool]
                            raise RuntimeError("SigLIP support requires transformers >=4.37 and sentencepiece.")
                        proc_bundle = SiglipProcessor.from_pretrained(self.model_name)  # type: ignore[operator]
                        tok = proc_bundle.tokenizer
                        self._text_tokenizer = tok
                        if self._image_processor is None:
                            self._image_processor = proc_bundle.image_processor
                    else:
                        from transformers import CLIPTokenizer  # type: ignore

                        tok = CLIPTokenizer.from_pretrained(self.model_name)
                        self._text_tokenizer = tok
                default_max = 64 if self._is_siglip else 77
                # Derive a safe max_len: prefer explicit cfg, else tokenizer hint, but clamp
                if self.cfg.text_max_length:
                    max_len = int(self.cfg.text_max_length)
                else:
                    try:
                        max_len = int(getattr(tok, "model_max_length", default_max))
                    except Exception:
                        max_len = default_max
                # Clamp absurdly large tokenizer defaults (e.g., sentinel 1e30) to a sane limit
                seq_fallback = int(getattr(self.cfg, "seq_len", default_max) or default_max)
                if max_len <= 0 or max_len > 10000 or max_len > 8 * max(default_max, 1):
                    max_len = max(2, seq_fallback)
                
                def collate_text(batch: List[str]) -> Dict[str, torch.Tensor]:
                    toks = tok(batch, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
                    return {"input_ids": toks["input_ids"], "attention_mask": toks.get("attention_mask")}

                # Build image batches
                from PIL import Image, ImageOps  # type: ignore
                proc = self._image_processor
                if proc is None:
                    if self._is_siglip:
                        if SiglipProcessor is None:  # type: ignore[truthy-bool]
                            raise RuntimeError("SigLIP support requires transformers >=4.37 and sentencepiece.")
                        # Try fast AutoImageProcessor first
                        try:
                            from transformers import AutoImageProcessor  # type: ignore

                            proc_img = AutoImageProcessor.from_pretrained(self.model_name, use_fast=True)
                        except Exception:
                            proc_img = SiglipProcessor.from_pretrained(self.model_name).image_processor  # type: ignore[operator]
                        self._image_processor = proc_img
                        if self._text_tokenizer is None:
                            self._text_tokenizer = SiglipProcessor.from_pretrained(self.model_name).tokenizer  # type: ignore[operator]
                    else:
                        from transformers import CLIPImageProcessor  # type: ignore

                        try:
                            proc = CLIPImageProcessor.from_pretrained(self.model_name, use_fast=True)
                        except TypeError:
                            try:
                                from transformers import AutoImageProcessor  # type: ignore
                                proc = AutoImageProcessor.from_pretrained(self.model_name, use_fast=True)
                            except Exception:
                                proc = CLIPImageProcessor.from_pretrained(self.model_name)
                        self._image_processor = proc

                def collate_image(batch: List[Path]) -> Dict[str, torch.Tensor]:
                    imgs: List[Image.Image] = []
                    for p in batch:
                        with Image.open(p) as im:
                            if im.mode != "RGB":
                                im = im.convert("RGB")
                            img = im.copy()
                            if isinstance(self.cfg.image_resize, int) and self.cfg.image_resize > 0:
                                w, h = img.size
                                s = int(self.cfg.image_resize)
                                scale = s / max(min(w, h), 1)
                                new_w = max(1, int(round(w * scale)))
                                new_h = max(1, int(round(h * scale)))
                                img = img.resize((new_w, new_h), Image.BICUBIC)
                            if isinstance(self.cfg.image_center_crop, int) and self.cfg.image_center_crop > 0:
                                c = int(self.cfg.image_center_crop)
                                img = ImageOps.fit(img, (c, c), method=Image.BICUBIC, centering=(0.5, 0.5))
                            imgs.append(img)
                    t = proc(images=imgs, return_tensors="pt")
                    return {"pixel_values": t["pixel_values"]}

            # Split counts per side independently
            # Text side (seeded random sampling)
                t_avail = len(texts)
                t_calib = min(self.cfg.calibration_samples, t_avail)
                t_eval = min(self.cfg.eval_samples, max(t_avail - t_calib, 0))
                t_calib_items, t_eval_items = _random_split(texts, t_calib, t_eval)

                text_calib: List[Dict[str, torch.Tensor]] = []
                text_eval: List[Dict[str, torch.Tensor]] = []
                for s in range(0, len(t_calib_items), batch_size):
                    e = min(s + batch_size, len(t_calib_items))
                    text_calib.append(collate_text(t_calib_items[s:e]))
                for s in range(0, len(t_eval_items), batch_size):
                    e = min(s + batch_size, len(t_eval_items))
                    text_eval.append(collate_text(t_eval_items[s:e]))

                # Image side (seeded random sampling)
                i_avail = len(img_paths)
                i_calib = min(self.cfg.calibration_samples, i_avail)
                i_eval = min(self.cfg.eval_samples, max(i_avail - i_calib, 0))
                i_calib_items, i_eval_items = _random_split(img_paths, i_calib, i_eval)

                image_calib: List[Dict[str, torch.Tensor]] = []
                image_eval: List[Dict[str, torch.Tensor]] = []
                for s in range(0, len(i_calib_items), batch_size):
                    e = min(s + batch_size, len(i_calib_items))
                    image_calib.append(collate_image(i_calib_items[s:e]))
                for s in range(0, len(i_eval_items), batch_size):
                    e = min(s + batch_size, len(i_eval_items))
                    image_eval.append(collate_image(i_eval_items[s:e]))

                # Persist full lists for windowed evaluation
                self._all_texts = texts
                self._all_imgs = img_paths
                self._calibration_batches_text = text_calib
                self._evaluation_batches_text = text_eval
                self._calibration_batches_image = image_calib
                self._evaluation_batches_image = image_eval
                # Save dataset summary (Karpathy)
                self._summary = {
                    "workload": self.workload,
                    "split": split,
                    "text_batch_count": len(text_calib) + len(text_eval),
                    "image_batch_count": len(image_calib) + len(image_eval),
                    "first_image_paths": [str(p) for p in img_paths[:2]],
                }
                return text_calib, text_eval
            # Text side
            txt_type = self.cfg.dataset_type_text or self.cfg.dataset_type or "text_file"
            txt_path = self.cfg.dataset_path_text or self.cfg.dataset_path
            # Image side
            img_type = self.cfg.dataset_type_image or self.cfg.dataset_type or "image_folder"
            img_path = self.cfg.dataset_path_image or self.cfg.dataset_path

            # Text batches
            text_calib: List[Dict[str, torch.Tensor]] = []
            text_eval: List[Dict[str, torch.Tensor]] = []
            if txt_path is not None and Path(txt_path).exists():
                import json
                texts: List[str] = []
                path = Path(txt_path)
                if path.suffix.lower() == ".jsonl":
                    field = self.cfg.text_field or "text"
                    with path.open("r", encoding="utf-8") as f:
                        for line in f:
                            try:
                                obj = json.loads(line)
                                t = str(obj.get(field, "")).strip()
                                if t:
                                    texts.append(t)
                            except Exception:
                                continue
                else:
                    with path.open("r", encoding="utf-8") as f:
                        for line in f:
                            t = line.strip()
                            if t:
                                texts.append(t)
                tok = self._text_tokenizer
                if tok is None:
                    if self._is_siglip:
                        if SiglipProcessor is None:  # type: ignore[truthy-bool]
                            raise RuntimeError("SigLIP support requires transformers >=4.37 and sentencepiece.")
                        proc_bundle = SiglipProcessor.from_pretrained(self.model_name)  # type: ignore[operator]
                        tok = proc_bundle.tokenizer
                        self._text_tokenizer = tok
                        if self._image_processor is None:
                            self._image_processor = proc_bundle.image_processor
                    else:
                        from transformers import CLIPTokenizer  # type: ignore

                        tok = CLIPTokenizer.from_pretrained(self.model_name)
                        self._text_tokenizer = tok
                default_max = 64 if self._is_siglip else 77
                if self.cfg.text_max_length:
                    max_len = int(self.cfg.text_max_length)
                else:
                    try:
                        max_len = int(getattr(tok, "model_max_length", default_max))
                    except Exception:
                        max_len = default_max
                seq_fallback = int(getattr(self.cfg, "seq_len", default_max) or default_max)
                if max_len <= 0 or max_len > 10000 or max_len > 8 * max(default_max, 1):
                    max_len = max(2, seq_fallback)
                def collate_text(batch: List[str]) -> Dict[str, torch.Tensor]:
                    toks = tok(batch, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
                    return {"input_ids": toks["input_ids"], "attention_mask": toks.get("attention_mask")}
                avail = len(texts)
                calib_n = min(self.cfg.calibration_samples, avail)
                eval_n = min(self.cfg.eval_samples, max(avail - calib_n, 0))
                calib_items, eval_items = _random_split(texts, calib_n, eval_n)
                for s in range(0, len(calib_items), batch_size):
                    e = min(s + batch_size, len(calib_items))
                    text_calib.append(collate_text(calib_items[s:e]))
                for s in range(0, len(eval_items), batch_size):
                    e = min(s + batch_size, len(eval_items))
                    text_eval.append(collate_text(eval_items[s:e]))

            # Image batches
            image_calib: List[Dict[str, torch.Tensor]] = []
            image_eval: List[Dict[str, torch.Tensor]] = []
            if img_path is not None and Path(img_path).exists():
                from pathlib import Path as _Path
                from PIL import Image, ImageOps  # type: ignore
                paths: List[_Path] = []
                for p in _Path(img_path).rglob("*"):
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                        paths.append(p)
                proc = self._image_processor
                if proc is None:
                    if self._is_siglip:
                        if SiglipProcessor is None:  # type: ignore[truthy-bool]
                            raise RuntimeError("SigLIP support requires transformers >=4.37 and sentencepiece.")
                        # Try fast AutoImageProcessor first
                        try:
                            from transformers import AutoImageProcessor  # type: ignore

                            proc_fast = AutoImageProcessor.from_pretrained(self.model_name, use_fast=True)
                        except Exception:
                            proc_fast = SiglipProcessor.from_pretrained(self.model_name).image_processor  # type: ignore[operator]
                        proc = proc_fast
                        self._image_processor = proc
                        if self._text_tokenizer is None:
                            self._text_tokenizer = SiglipProcessor.from_pretrained(self.model_name).tokenizer  # type: ignore[operator]
                    else:
                        from transformers import CLIPImageProcessor  # type: ignore

                        try:
                            proc = CLIPImageProcessor.from_pretrained(self.model_name, use_fast=True)
                        except TypeError:
                            try:
                                from transformers import AutoImageProcessor  # type: ignore
                                proc = AutoImageProcessor.from_pretrained(self.model_name, use_fast=True)
                            except Exception:
                                proc = CLIPImageProcessor.from_pretrained(self.model_name)
                        self._image_processor = proc
                def collate_image(batch: List[_Path]) -> Dict[str, torch.Tensor]:
                    imgs: List[Image.Image] = []
                    for p in batch:
                        with Image.open(p) as im:
                            if im.mode != "RGB":
                                im = im.convert("RGB")
                            img = im.copy()
                            if isinstance(self.cfg.image_resize, int) and self.cfg.image_resize > 0:
                                w, h = img.size
                                s = int(self.cfg.image_resize)
                                scale = s / max(min(w, h), 1)
                                new_w = max(1, int(round(w * scale)))
                                new_h = max(1, int(round(h * scale)))
                                img = img.resize((new_w, new_h), Image.BICUBIC)
                            if isinstance(self.cfg.image_center_crop, int) and self.cfg.image_center_crop > 0:
                                c = int(self.cfg.image_center_crop)
                                img = ImageOps.fit(img, (c, c), method=Image.BICUBIC, centering=(0.5, 0.5))
                            imgs.append(img)
                    t = proc(images=imgs, return_tensors="pt")
                    return {"pixel_values": t["pixel_values"]}
                avail = len(paths)
                calib_n = min(self.cfg.calibration_samples, avail)
                eval_n = min(self.cfg.eval_samples, max(avail - calib_n, 0))
                calib_items = paths[:calib_n]
                eval_items = paths[calib_n : calib_n + eval_n]
                for s in range(0, len(calib_items), batch_size):
                    e = min(s + batch_size, len(calib_items))
                    image_calib.append(collate_image(calib_items[s:e]))
                for s in range(0, len(eval_items), batch_size):
                    e = min(s + batch_size, len(eval_items))
                    image_eval.append(collate_image(eval_items[s:e]))

            # attach joint buffers
            self._calibration_batches_text = text_calib
            self._evaluation_batches_text = text_eval
            self._calibration_batches_image = image_calib
            self._evaluation_batches_image = image_eval
            # Return text batches for compatibility
            self._summary = {
                "workload": self.workload,
                "split": (self.cfg.dataset_split or "train"),
                "text_batch_count": len(text_calib) + len(text_eval),
                "image_batch_count": len(image_calib) + len(image_eval),
                "first_image_paths": [str(p) for p in (calib_items[:2] if 'calib_items' in locals() else [])],
            }
            return text_calib, text_eval

        # Priority 1: external dataloader-style inputs
        if self.cfg.dataset_type:
            dtype = str(self.cfg.dataset_type).lower()
            if workload in {"clip_text", "bert"} and dtype == "text_file":
                import json
                path = self.cfg.dataset_path
                if path is None or not path.exists():
                    raise FileNotFoundError("evaluation.dataset_path is required for dataset_type=text_file")
                # Accept .txt (one text per line) or .jsonl with a text field
                if path.suffix.lower() == ".jsonl":
                    field = self.cfg.text_field or "text"
                    with path.open("r", encoding="utf-8") as f:
                        for line in f:
                            try:
                                obj = json.loads(line)
                                txt = str(obj.get(field, "")).strip()
                                if txt:
                                    dataset.append(txt)
                            except Exception:
                                continue
                else:
                    with path.open("r", encoding="utf-8") as f:
                        for line in f:
                            txt = line.strip()
                            if txt:
                                dataset.append(txt)
                # Build collate using appropriate tokenizer
                if workload == "bert":
                    from transformers import AutoTokenizer  # type: ignore
                    tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                    def collate(batch: List[str]) -> Dict[str, torch.Tensor]:  # type: ignore[no-redef]
                        max_len = int(self.cfg.text_max_length) if self.cfg.text_max_length else int(self.cfg.seq_len)
                        toks = tokenizer(batch, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
                        return {"input_ids": toks["input_ids"], "attention_mask": toks.get("attention_mask")}
                else:  # clip_text
                    from transformers import CLIPTokenizer  # type: ignore
                    tok = CLIPTokenizer.from_pretrained(self.model_name)
                    def collate(batch: List[str]) -> Dict[str, torch.Tensor]:  # type: ignore[no-redef]
                        max_len = int(self.cfg.text_max_length) if self.cfg.text_max_length else 77
                        toks = tok(batch, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
                        return {"input_ids": toks["input_ids"], "attention_mask": toks.get("attention_mask")}

            elif workload in {"clip_vision", "vit"} and dtype == "image_folder":
                from pathlib import Path as _Path
                from PIL import Image, ImageOps  # type: ignore
                path = self.cfg.dataset_path
                if path is None or not path.exists():
                    raise FileNotFoundError("evaluation.dataset_path is required for dataset_type=image_folder")
                exts = {".jpg", ".jpeg", ".png", ".bmp"}
                for p in _Path(path).rglob("*"):
                    if p.is_file() and p.suffix.lower() in exts:
                        dataset.append(p)
                if workload == "vit":
                    from transformers import AutoImageProcessor  # type: ignore
                    try:
                        proc = AutoImageProcessor.from_pretrained(self.model_name, use_fast=True)
                    except TypeError:
                        proc = AutoImageProcessor.from_pretrained(self.model_name)
                else:
                    from transformers import CLIPImageProcessor  # type: ignore
                    try:
                        proc = CLIPImageProcessor.from_pretrained(self.model_name, use_fast=True)
                    except TypeError:
                        try:
                            from transformers import AutoImageProcessor  # type: ignore
                            proc = AutoImageProcessor.from_pretrained(self.model_name, use_fast=True)
                        except Exception:
                            proc = CLIPImageProcessor.from_pretrained(self.model_name)
                def collate(batch: List[_Path]) -> Dict[str, torch.Tensor]:  # type: ignore[no-redef]
                    imgs: List[Image.Image] = []
                    for p in batch:
                        with Image.open(p) as im:
                            if im.mode != "RGB":
                                im = im.convert("RGB")
                            img = im.copy()
                            # Optional resize (shortest-edge) and center-crop before processor
                            if isinstance(self.cfg.image_resize, int) and self.cfg.image_resize > 0:
                                w, h = img.size
                                s = int(self.cfg.image_resize)
                                scale = s / max(min(w, h), 1)
                                new_w = max(1, int(round(w * scale)))
                                new_h = max(1, int(round(h * scale)))
                                img = img.resize((new_w, new_h), Image.BICUBIC)
                            if isinstance(self.cfg.image_center_crop, int) and self.cfg.image_center_crop > 0:
                                c = int(self.cfg.image_center_crop)
                                img = ImageOps.fit(img, (c, c), method=Image.BICUBIC, centering=(0.5, 0.5))
                            imgs.append(img)
                    t = proc(images=imgs, return_tensors="pt")
                    return {"pixel_values": t["pixel_values"]}
            else:
                raise ValueError(f"Unsupported dataset_type {self.cfg.dataset_type} for workload {workload}")

            # Split into calibration/eval by counts first to avoid batch spillover
            available = len(dataset)
            calib_n = min(self.cfg.calibration_samples, available)
            eval_n = min(self.cfg.eval_samples, max(available - calib_n, 0))
            calib_items, eval_items = _random_split(dataset, calib_n, eval_n)
            # Build calibration batches
            for start in range(0, len(calib_items), batch_size):
                end = min(start + batch_size, len(calib_items))
                items = calib_items[start:end]
                inputs = collate(items) if collate is not None else {}
                calib_batches.append(inputs)
            # Build evaluation batches
            for start in range(0, len(eval_items), batch_size):
                end = min(start + batch_size, len(eval_items))
                items = eval_items[start:end]
                inputs = collate(items) if collate is not None else {}
                eval_batches.append(inputs)
            return calib_batches, eval_batches

        # Priority 2: cached pt tensors
        if self.cfg.dataset_path is not None and Path(self.cfg.dataset_path).exists():
            payload = torch.load(self.cfg.dataset_path, map_location="cpu")
            if workload in {"bert", "clip_text"}:
                input_ids = payload.get("input_ids")
                attention_mask = payload.get("attention_mask")
                if input_ids is None:
                    raise KeyError("dataset_path missing 'input_ids' for text workload")
                N = int(input_ids.shape[0])
                calib_n = min(self.cfg.calibration_samples, N)
                eval_n = min(self.cfg.eval_samples, max(N - calib_n, 0))
                # Calib in batches
                for start in range(0, calib_n, batch_size):
                    end = min(start + batch_size, calib_n)
                    batch = {"input_ids": input_ids[start:end]}
                    if attention_mask is not None:
                        batch["attention_mask"] = attention_mask[start:end]
                    else:
                        batch["attention_mask"] = torch.ones_like(input_ids[start:end])
                    calib_batches.append(batch)
                # Eval in batches
                eval_start = calib_n
                for start in range(eval_start, eval_start + eval_n, batch_size):
                    end = min(start + batch_size, eval_start + eval_n)
                    batch = {"input_ids": input_ids[start:end]}
                    if attention_mask is not None:
                        batch["attention_mask"] = attention_mask[start:end]
                    else:
                        batch["attention_mask"] = torch.ones_like(input_ids[start:end])
                    eval_batches.append(batch)
                return calib_batches, eval_batches
            elif workload in {"vit", "clip_vision"}:
                pixel_values = payload.get("pixel_values")
                if pixel_values is None:
                    raise KeyError("dataset_path missing 'pixel_values' for vision workload")
                N = int(pixel_values.shape[0])
                calib_n = min(self.cfg.calibration_samples, N)
                eval_n = min(self.cfg.eval_samples, max(N - calib_n, 0))
                # Calib
                for i in range(0, calib_n, batch_size):
                    batch = pixel_values[i : min(i + batch_size, calib_n)]
                    calib_batches.append({"pixel_values": batch})
                # Eval
                eval_start = calib_n
                for i in range(eval_start, eval_start + eval_n, batch_size):
                    batch = pixel_values[i : min(i + batch_size, eval_start + eval_n)]
                    eval_batches.append({"pixel_values": batch})
                return calib_batches, eval_batches
            else:
                raise ValueError(f"Unsupported workload: {workload}")

        # Priority 3: synthetic fallback
        if workload == "bert":
            config = self._base_model.config
            vocab = config.vocab_size
            seq_len = self.cfg.seq_len
            inputs = torch.randint(0, vocab, (total_samples, seq_len), generator=self._generator)
            mask = torch.ones_like(inputs)
            dataset = [{"input_ids": inputs[i], "attention_mask": mask[i]} for i in range(total_samples)]
        elif workload == "vit":
            image_size = getattr(self._base_model.config, "image_size", self.cfg.image_size)
            inputs = torch.randn(total_samples, 3, image_size, image_size, generator=self._generator)
            dataset = [{"pixel_values": inputs[i]} for i in range(total_samples)]
        elif workload in {"clip_text", "clip_vision"}:
            if workload == "clip_text":
                text_cfg = self._base_model.text_model.config
                vocab = text_cfg.vocab_size
                seq_len = self.cfg.seq_len
                input_ids = torch.randint(0, vocab, (total_samples, seq_len), generator=self._generator)
                mask = torch.ones_like(input_ids)
                dataset = [{"input_ids": input_ids[i], "attention_mask": mask[i]} for i in range(total_samples)]
            else:
                vision_cfg = self._base_model.vision_model.config
                image_size = getattr(vision_cfg, "image_size", self.cfg.image_size)
                pixel_values = torch.randn(total_samples, 3, image_size, image_size, generator=self._generator)
                dataset = [{"pixel_values": pixel_values[i]} for i in range(total_samples)]
        else:
            raise ValueError(f"Unsupported workload: {workload}")

        # Synthetic fallback: split by counts, then batch
        available = len(dataset)
        calib_n = min(self.cfg.calibration_samples, available)
        eval_n = min(self.cfg.eval_samples, max(available - calib_n, 0))
        calib_items, eval_items = _random_split(dataset, calib_n, eval_n)
        # Calib batching
        current_batch: List[Dict[str, torch.Tensor]] = []
        for item in calib_items:
            current_batch.append({k: v.unsqueeze(0) for k, v in item.items()})
            if len(current_batch) == batch_size:
                batch = {k: torch.cat([sample[k] for sample in current_batch], dim=0) for k in current_batch[0].keys()}
                calib_batches.append(batch)
                current_batch = []
        if current_batch:
            batch = {k: torch.cat([sample[k] for sample in current_batch], dim=0) for k in current_batch[0].keys()}
            calib_batches.append(batch)
        # Eval batching
        current_batch = []
        for item in eval_items:
            current_batch.append({k: v.unsqueeze(0) for k, v in item.items()})
            if len(current_batch) == batch_size:
                batch = {k: torch.cat([sample[k] for sample in current_batch], dim=0) for k in current_batch[0].keys()}
                eval_batches.append(batch)
                current_batch = []
        if current_batch:
            batch = {k: torch.cat([sample[k] for sample in current_batch], dim=0) for k in current_batch[0].keys()}
            eval_batches.append(batch)

        return calib_batches, eval_batches

    # --------------------------------------------------------------------- #
    # Helper utilities
    # --------------------------------------------------------------------- #
    def _feature_output_to_tensor(self, output: Any, *, context: str) -> torch.Tensor:
        """Normalize heterogeneous HF feature outputs into a float tensor.

        Some transformers versions/models (notably SigLIP2) may return a model
        output container (e.g., BaseModelOutputWithPooling) from
        `get_image_features`/`get_text_features` instead of a raw tensor.
        """
        if isinstance(output, torch.Tensor):
            return output.to(torch.float32)

        # Prefer explicit pooled/embedding fields when present.
        for attr in ("pooler_output", "text_embeds", "image_embeds"):
            value = getattr(output, attr, None)
            if isinstance(value, torch.Tensor):
                return value.to(torch.float32)

        # Fallback for output containers represented as mappings.
        if isinstance(output, dict):
            for key in ("pooler_output", "text_embeds", "image_embeds"):
                value = output.get(key)
                if isinstance(value, torch.Tensor):
                    return value.to(torch.float32)

        # Last-resort fallback for sequence outputs.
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

        raise TypeError(f"{context} returned unsupported output type: {type(output)!r}")

    def _forward(self, model: nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        use_amp = bool(self.cfg.amp and self.device.type == "cuda")
        if self.workload == "bert":
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(**batch)
            else:
                outputs = model(**batch)
            return outputs.logits.to(torch.float32)
        if self.workload == "vit":
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(**batch)
            else:
                outputs = model(**batch)
            return outputs.logits.to(torch.float32)
        if self.workload == "clip_text":
            def forward_text(execution_batch: dict[str, torch.Tensor]) -> Any:
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        return model.get_text_features(**execution_batch)
                return model.get_text_features(**execution_batch)

            return _forward_paired_precision_features(
                forward_text,
                batch,
                output_to_tensor=lambda output: self._feature_output_to_tensor(
                    output,
                    context="get_text_features",
                ),
                context="get_text_features",
            )
        if self.workload == "clip_vision":
            def forward_image(execution_batch: dict[str, torch.Tensor]) -> Any:
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        return model.get_image_features(**execution_batch)
                return model.get_image_features(**execution_batch)

            return _forward_paired_precision_features(
                forward_image,
                batch,
                output_to_tensor=lambda output: self._feature_output_to_tensor(
                    output,
                    context="get_image_features",
                ),
                context="get_image_features",
            )
        raise ValueError(f"Unsupported workload: {self.workload}")

    # Explicit tower forwards for joint mode
    def _forward_text(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        paired_sizes: tuple[int, int] | None = None
        if _paired_precision_enabled():
            batch, original_batch_size, executed_batch_size = (
                _pad_paired_precision_batch(batch)
            )
            paired_sizes = (original_batch_size, executed_batch_size)
        if self.cfg.amp and self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model.get_text_features(**batch)
        else:
            out = model.get_text_features(**batch)
        features = self._feature_output_to_tensor(out, context="get_text_features")
        if paired_sizes is None:
            return features
        return _restore_paired_precision_features(
            features,
            original_batch_size=paired_sizes[0],
            executed_batch_size=paired_sizes[1],
            context="get_text_features",
        )

    def _forward_image(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        paired_sizes: tuple[int, int] | None = None
        if _paired_precision_enabled():
            batch, original_batch_size, executed_batch_size = (
                _pad_paired_precision_batch(batch)
            )
            paired_sizes = (original_batch_size, executed_batch_size)
        if self.cfg.amp and self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model.get_image_features(**batch)
        else:
            out = model.get_image_features(**batch)
        features = self._feature_output_to_tensor(out, context="get_image_features")
        if paired_sizes is None:
            return features
        return _restore_paired_precision_features(
            features,
            original_batch_size=paired_sizes[0],
            executed_batch_size=paired_sizes[1],
            context="get_image_features",
        )

    def _clone_base_model(self) -> nn.Module:
        model = copy.deepcopy(self._base_model)
        model.load_state_dict(self._base_state)
        model.to(self.device)
        model.eval()
        return model

    # DataParallel support removed; rely on single-device or external DDP

    def _collect_activation_scales(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        activations: Dict[str, List[torch.Tensor]] = {}
        hooks = []

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):

                def capture(
                    _module: nn.Module,
                    _inputs: Tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                    key: str = name,
                ) -> None:
                    activations.setdefault(key, []).append(output.detach().cpu())

                hooks.append(module.register_forward_hook(capture))

        model.eval()
        with torch.no_grad():
            if self.workload == "clip_joint":
                # Run text-side calibration
                for batch in getattr(self, "_calibration_batches_text", []):
                    batch_device = _move_batch(batch, self.device)
                    _ = self._forward_text(model, batch_device)
                # Run image-side calibration
                for batch in getattr(self, "_calibration_batches_image", []):
                    batch_device = _move_batch(batch, self.device)
                    _ = self._forward_image(model, batch_device)
            else:
                for batch in self._calibration_batches:
                    batch_device = _move_batch(batch, self.device)
                    _ = self._forward(model, batch_device)

        for hook in hooks:
            hook.remove()

        scales: Dict[str, torch.Tensor] = {}
        for name, tensors in activations.items():
            merged = _merge_tensors(tensors)
            if merged.numel() > 1_000_000:
                idx = torch.randperm(merged.numel(), generator=self._generator)[:1_000_000]
                merged = merged[idx]
            scale_value = _compute_scale(merged, self.cfg.calibration)
            scales[name] = torch.tensor(scale_value, dtype=torch.float32, device=self.device)
        return scales

    def _compute_baseline_outputs(self) -> torch.Tensor:
        model = self._clone_base_model()
        with torch.no_grad():
            outputs = []
            for batch in self._evaluation_batches:
                batch_device = _move_batch(batch, self.device)
                outputs.append(self._forward(model, batch_device).cpu())
        return torch.cat(outputs, dim=0)

    def _compute_baseline_outputs_joint(self) -> Tuple[torch.Tensor, torch.Tensor]:
        model = self._clone_base_model()
        with torch.no_grad():
            outs_t: List[torch.Tensor] = []
            outs_i: List[torch.Tensor] = []
            for batch in getattr(self, "_evaluation_batches_text", []):
                batch_device = _move_batch(batch, self.device)
                outs_t.append(self._forward_text(model, batch_device).cpu())
            for batch in getattr(self, "_evaluation_batches_image", []):
                batch_device = _move_batch(batch, self.device)
                outs_i.append(self._forward_image(model, batch_device).cpu())
        text = torch.cat(outs_t, dim=0) if outs_t else torch.empty(0, 512)
        image = torch.cat(outs_i, dim=0) if outs_i else torch.empty(0, 512)
        return text, image

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def evaluate_accuracy(self, policy: Dict[str, Dict[str, Dict[str, str]]]) -> float:
        metrics = self.evaluate_metrics(policy)
        return float(metrics.get("accuracy", 0.0))

    def evaluate_metrics(self, policy: Dict[str, Dict[str, Dict[str, str]]]) -> Dict[str, float]:
        """Return accuracy proxy and embedding drift metrics for PPO reward.

        Metrics include:
        - accuracy: classification parity (bert/vit) or cosine similarity proxy (clip_*), in [0, 1]
        - fd_mse: mean squared error between normalized teacher and student outputs
        """
        # Joint CLIP: compute metrics for both towers
        if self.workload == "clip_joint":
            model = self._prepare_quantized_model(policy)
            with torch.no_grad():
                outs_t: List[torch.Tensor] = []
                outs_i: List[torch.Tensor] = []
                # Progress accounting (optional)
                show_prog = self._progress_tag is not None
                total_samples = 0
                processed = 0
                next_progress = 0.1
                if show_prog:
                    for b in getattr(self, "_evaluation_batches_text", []):
                        total_samples += self._batch_size(b)
                    for b in getattr(self, "_evaluation_batches_image", []):
                        total_samples += self._batch_size(b)
                    total_samples = max(total_samples, 1)

                for batch in getattr(self, "_evaluation_batches_text", []):
                    batch_device = _move_batch(batch, self.device)
                    outs_t.append(self._forward_text(model, batch_device).cpu())
                    if show_prog:
                        processed += self._batch_size(batch)
                        frac = processed / total_samples
                        while frac >= next_progress:
                            self.logger.info(
                                "%s progress: %.0f%% (%d/%d samples)",
                                self._progress_tag,
                                next_progress * 100,
                                processed,
                                total_samples,
                            )
                            next_progress += 0.1
                for batch in getattr(self, "_evaluation_batches_image", []):
                    batch_device = _move_batch(batch, self.device)
                    outs_i.append(self._forward_image(model, batch_device).cpu())
                    if show_prog:
                        processed += self._batch_size(batch)
                        frac = processed / total_samples
                        while frac >= next_progress:
                            self.logger.info(
                                "%s progress: %.0f%% (%d/%d samples)",
                                self._progress_tag,
                                next_progress * 100,
                                processed,
                                total_samples,
                            )
                            next_progress += 0.1
            stud_t = torch.cat(outs_t, dim=0) if outs_t else torch.empty(0, 512)
            stud_i = torch.cat(outs_i, dim=0) if outs_i else torch.empty(0, 512)
            teach_t = getattr(self, "_baseline_text", torch.empty_like(stud_t))
            teach_i = getattr(self, "_baseline_image", torch.empty_like(stud_i))
            metrics: Dict[str, float] = {}
            # text
            if stud_t.numel() > 0 and teach_t.numel() > 0:
                bn_t = torch.nn.functional.normalize(teach_t, dim=-1)
                sn_t = torch.nn.functional.normalize(stud_t, dim=-1)
                cos_t = torch.sum(bn_t * sn_t, dim=-1).clamp(-1.0, 1.0)
                fd_t = torch.mean((sn_t - bn_t) ** 2)
                acc_t = float(((cos_t + 1.0) / 2.0).mean().item())
                metrics["fd_text_mse"] = float(fd_t.item())
            else:
                acc_t = 0.0
                metrics["fd_text_mse"] = 0.0
            # image
            if stud_i.numel() > 0 and teach_i.numel() > 0:
                bn_i = torch.nn.functional.normalize(teach_i, dim=-1)
                sn_i = torch.nn.functional.normalize(stud_i, dim=-1)
                cos_i = torch.sum(bn_i * sn_i, dim=-1).clamp(-1.0, 1.0)
                fd_i = torch.mean((sn_i - bn_i) ** 2)
                acc_i = float(((cos_i + 1.0) / 2.0).mean().item())
                metrics["fd_image_mse"] = float(fd_i.item())
            else:
                acc_i = 0.0
                metrics["fd_image_mse"] = 0.0
            denom = int(stud_t.numel() > 0) + int(stud_i.numel() > 0)
            metrics["accuracy"] = (acc_t + acc_i) / max(denom, 1)
            metrics["fd_mse"] = (metrics["fd_text_mse"] + metrics["fd_image_mse"]) / 2.0
            # Auto-clear progress tag after a full evaluation
            self._progress_tag = None
            return metrics

        model = self._prepare_quantized_model(policy)
        with torch.no_grad():
            outputs = []
            show_prog = self._progress_tag is not None
            total_samples = 0
            processed = 0
            next_progress = 0.1
            if show_prog:
                for b in self._evaluation_batches:
                    total_samples += self._batch_size(b)
                total_samples = max(total_samples, 1)
            for batch in self._evaluation_batches:
                batch_device = _move_batch(batch, self.device)
                outputs.append(self._forward(model, batch_device).cpu())
                if show_prog:
                    processed += self._batch_size(batch)
                    frac = processed / total_samples
                    while frac >= next_progress:
                        self.logger.info(
                            "%s progress: %.0f%% (%d/%d samples)",
                            self._progress_tag,
                            next_progress * 100,
                            processed,
                            total_samples,
                        )
                        next_progress += 0.1
        quant_outputs = torch.cat(outputs, dim=0)
        base_outputs = self._baseline_outputs

        metrics: Dict[str, float] = {}
        if self.workload in {"bert", "vit"}:
            base_preds = base_outputs.argmax(dim=-1)
            quant_preds = quant_outputs.argmax(dim=-1)
            correct = (base_preds == quant_preds).sum().item()
            acc = correct / max(len(base_preds), 1)
            metrics["accuracy"] = float(acc)
            # Normalize logits for fd_mse proxy
            base_norm = torch.nn.functional.normalize(base_outputs, dim=-1)
            quant_norm = torch.nn.functional.normalize(quant_outputs, dim=-1)
            fd = torch.mean((quant_norm - base_norm) ** 2)
            metrics["fd_mse"] = float(fd.item())
            return metrics

        # CLIP workloads: cosine similarity proxy in [0,1] and fd_mse
        base_norm = torch.nn.functional.normalize(base_outputs, dim=-1)
        quant_norm = torch.nn.functional.normalize(quant_outputs, dim=-1)
        cos_sim = torch.sum(base_norm * quant_norm, dim=-1).clamp(-1.0, 1.0)
        acc = float((cos_sim + 1.0).mean().item() / 2.0)
        fd = torch.mean((quant_norm - base_norm) ** 2)
        metrics["accuracy"] = acc
        metrics["fd_mse"] = float(fd.item())
        # Auto-clear progress tag after a full evaluation
        self._progress_tag = None
        return metrics

    def _prepare_quantized_model(self, policy: Dict[str, Dict[str, Dict[str, str]]]) -> nn.Module:
        model = self._clone_base_model()
        # Collect scales and quantize on the unwrapped module first. Cache scales once on FP baseline.
        act_scales = self._cached_act_scales
        if act_scales is None:
            act_scales = self._collect_activation_scales(model)
            self._cached_act_scales = act_scales
        apply_policy_to_model(model, policy=policy, backend=self.backend, act_scales=act_scales)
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
        model.eval()
        return model

    def prepare_quantized_model(self, policy: Dict[str, Dict[str, Dict[str, str]]]) -> nn.Module:
        """
        Public wrapper that exposes the quantized backbone with cached activation scales.

        Downstream evaluation utilities (zero-shot, retrieval, etc.) can call this
        method to obtain a ready-to-use quantized CLIP model without reimplementing
        calibration logic.
        """
        return self._prepare_quantized_model(policy)

    def measure_latency_ms(self, policy: Dict[str, Dict[str, Dict[str, str]]], warmup: int, runs: int) -> float:
        model = self._prepare_quantized_model(policy)
        with torch.no_grad():
            # Warmup
            for _ in range(warmup):
                if self.workload == "clip_joint":
                    for batch in getattr(self, "_evaluation_batches_image", []):
                        batch_device = _move_batch(batch, self.device)
                        _ = self._forward_image(model, batch_device)
                    for batch in getattr(self, "_evaluation_batches_text", []):
                        batch_device = _move_batch(batch, self.device)
                        _ = self._forward_text(model, batch_device)
                else:
                    for batch in self._evaluation_batches:
                        batch_device = _move_batch(batch, self.device)
                        _ = self._forward(model, batch_device)
            if self.device.type == "cuda":
                torch.cuda.synchronize()

            # Timed
            import time
            start = time.perf_counter()
            iters = 0
            for _ in range(runs):
                if self.workload == "clip_joint":
                    for batch in getattr(self, "_evaluation_batches_image", []):
                        batch_device = _move_batch(batch, self.device)
                        _ = self._forward_image(model, batch_device)
                        iters += 1
                    for batch in getattr(self, "_evaluation_batches_text", []):
                        batch_device = _move_batch(batch, self.device)
                        _ = self._forward_text(model, batch_device)
                        iters += 1
                else:
                    for batch in self._evaluation_batches:
                        batch_device = _move_batch(batch, self.device)
                        _ = self._forward(model, batch_device)
                        iters += 1
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()

        denom = 0
        if self.workload == "clip_joint":
            denom = (len(getattr(self, "_evaluation_batches_image", [])) + len(getattr(self, "_evaluation_batches_text", []))) * max(runs, 1)
        else:
            denom = len(self._evaluation_batches) * max(runs, 1)
        return (end - start) * 1000.0 / max(denom, 1)

    def _time_fixed_batch_ms(
        self,
        forward: Callable[[nn.Module, Dict[str, torch.Tensor]], torch.Tensor],
        model: nn.Module,
        batch: Dict[str, torch.Tensor],
        *,
        warmup: int,
        runs: int,
    ) -> float:
        """Measure one already-prepared batch repeatedly without input-pipeline time."""

        batch_device = _move_batch(batch, self.device)
        with torch.no_grad():
            for _ in range(warmup):
                _ = forward(model, batch_device)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                event_pairs = []
                for _ in range(runs):
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    _ = forward(model, batch_device)
                    end_event.record()
                    event_pairs.append((start_event, end_event))
                torch.cuda.synchronize(self.device)
                timings_ms = [
                    float(start_event.elapsed_time(end_event))
                    for start_event, end_event in event_pairs
                ]
            else:
                timings_ms = []
                for _ in range(runs):
                    start = time.perf_counter()
                    _ = forward(model, batch_device)
                    timings_ms.append((time.perf_counter() - start) * 1000.0)

        return sum(timings_ms) / float(runs)

    def measure_latency_components_ms(
        self,
        policy: Dict[str, Dict[str, Dict[str, str]]],
        warmup: int,
        runs: int,
    ) -> Dict[str, float]:
        """Profile a fixed first batch for each model tower.

        Text and image towers are timed independently.  ``clip_joint`` reports
        their sum as ``joint_ms`` so the paper metric is independent of the
        number of prepared evaluation batches.  Route telemetry is collected
        from this exact timed model and paired-precision runs fail closed.
        """

        warmup = int(warmup)
        runs = int(runs)
        if warmup < 0:
            raise ValueError("warmup must be non-negative")
        if runs <= 0:
            raise ValueError("runs must be positive")

        model = self._prepare_quantized_model(policy)
        components: Dict[str, float] = {}
        batch_sizes: Dict[str, int] = {}

        if self.workload == "clip_joint":
            text_batches = list(getattr(self, "_evaluation_batches_text", []))
            image_batches = list(getattr(self, "_evaluation_batches_image", []))
            if not text_batches or not image_batches:
                raise RuntimeError(
                    "clip_joint latency profiling requires at least one text and one image batch"
                )
            text_batch = text_batches[0]
            image_batch = image_batches[0]
            components["text_ms"] = self._time_fixed_batch_ms(
                self._forward_text,
                model,
                text_batch,
                warmup=warmup,
                runs=runs,
            )
            components["image_ms"] = self._time_fixed_batch_ms(
                self._forward_image,
                model,
                image_batch,
                warmup=warmup,
                runs=runs,
            )
            batch_sizes["text"] = self._batch_size(text_batch)
            batch_sizes["image"] = self._batch_size(image_batch)
            components["joint_ms"] = components["text_ms"] + components["image_ms"]
        else:
            if not self._evaluation_batches:
                raise RuntimeError(
                    f"{self.workload} latency profiling requires at least one evaluation batch"
                )
            batch = self._evaluation_batches[0]
            component = "text" if self.workload in {"bert", "clip_text"} else "image"
            component_key = f"{component}_ms"
            components[component_key] = self._time_fixed_batch_ms(
                self._forward,
                model,
                batch,
                warmup=warmup,
                runs=runs,
            )
            batch_sizes[component] = self._batch_size(batch)
            components["joint_ms"] = components[component_key]

        paired_enabled = _paired_precision_enabled()
        if paired_enabled:
            route_audit = audit_paired_precision_routes(model, require_forward=True)
            self._last_latency_route_audit = copy.deepcopy(route_audit)
            if route_audit.get("status") != "pass":
                details = "; ".join(
                    str(error) for error in route_audit.get("errors", [])[:8]
                )
                raise RuntimeError(f"Paired precision route audit failed: {details}")
        else:
            self._last_latency_route_audit = {
                "status": "not_requested",
                "errors": [],
                "paired_precision": False,
                **collect_quant_route_stats(model),
            }
        self._last_latency_profile_batch_sizes = batch_sizes
        return components

    def latency_profile_batch_sizes(self) -> Dict[str, int]:
        """Return actual first-batch sizes used by the last component profile."""

        return dict(self._last_latency_profile_batch_sizes)

    def latency_route_audit(self) -> Dict[str, Any]:
        """Return route evidence collected from the exact last timed model."""

        return copy.deepcopy(self._last_latency_route_audit)

    def metadata(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        workload = self.workload
        if workload == "bert":
            cfg = self._base_model.config
            return self._metadata_layers(
                num_layers=cfg.num_hidden_layers,
                hidden_size=cfg.hidden_size,
                intermediate=cfg.intermediate_size,
                seq_len=self.cfg.seq_len,
            )
        if workload == "vit":
            cfg = self._base_model.config
            patch = int(getattr(cfg, "patch_size", 16))
            image_size = int(getattr(cfg, "image_size", self.cfg.image_size))
            tokens = _vision_token_count(
                image_size,
                patch,
                has_class_token=True,
            )
            return self._metadata_layers(
                num_layers=cfg.num_hidden_layers,
                hidden_size=cfg.hidden_size,
                intermediate=cfg.intermediate_size,
                seq_len=tokens,
            )
        if workload == "clip_text":
            cfg = self._base_model.text_model.config
            return self._metadata_layers(
                num_layers=cfg.num_hidden_layers,
                hidden_size=cfg.hidden_size,
                intermediate=cfg.intermediate_size,
                seq_len=self.cfg.seq_len,
                prefix="text_layer",
            )
        if workload == "clip_vision":
            cfg = self._base_model.vision_model.config
            tokens = _fixed_vision_token_count(cfg, int(self.cfg.image_size))
            return self._metadata_layers(
                num_layers=cfg.num_hidden_layers,
                hidden_size=cfg.hidden_size,
                intermediate=cfg.intermediate_size,
                seq_len=tokens,
                prefix="vision_layer",
            )
        if workload == "clip_joint":
            tcfg = self._base_model.text_model.config
            vcfg = self._base_model.vision_model.config
            tokens = _fixed_vision_token_count(vcfg, int(self.cfg.image_size))
            meta_t = self._metadata_layers(
                num_layers=tcfg.num_hidden_layers,
                hidden_size=tcfg.hidden_size,
                intermediate=tcfg.intermediate_size,
                seq_len=self.cfg.seq_len,
                prefix="text_layer",
            )
            meta_v = self._metadata_layers(
                num_layers=vcfg.num_hidden_layers,
                hidden_size=vcfg.hidden_size,
                intermediate=vcfg.intermediate_size,
                seq_len=tokens,
                prefix="vision_layer",
            )
            out: Dict[str, Dict[str, Dict[str, Any]]] = {}
            out.update(meta_t)
            out.update(meta_v)
            return out
        raise ValueError(f"Unsupported workload: {workload}")

    def dataset_summary(self) -> Dict[str, Any]:
        """Return a lightweight summary of prepared dataset batches.

        Keys may include: workload, split, text_batch_count, image_batch_count, first_image_paths.
        """
        return dict(self._summary)

    def _metadata_layers(
        self,
        num_layers: int,
        hidden_size: int,
        intermediate: int,
        seq_len: int,
        prefix: str = "layer",
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        metadata: Dict[str, Dict[str, Dict[str, Any]]] = {}
        batch_size = max(1, int(self.cfg.batch_size))
        flattened_tokens = batch_size * int(seq_len)

        def _entry(
            op: str,
            output_features: int,
            input_features: int,
        ) -> Dict[str, Any]:
            return {
                "op": op,
                "shape": [batch_size, seq_len, output_features],
                "gemm": [flattened_tokens, input_features, output_features],
            }

        for idx in range(num_layers):
            layer_key = f"{prefix}_{idx}"
            metadata[layer_key] = {
                "q_proj": _entry("q_proj", hidden_size, hidden_size),
                "k_proj": _entry("k_proj", hidden_size, hidden_size),
                "v_proj": _entry("v_proj", hidden_size, hidden_size),
                "o_proj": _entry("o_proj", hidden_size, hidden_size),
                "ffn1": _entry("ffn1", intermediate, hidden_size),
                "ffn2": _entry("ffn2", hidden_size, intermediate),
            }
        return metadata
