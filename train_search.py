"""
Architecture-search training loop for mixed-precision policy search (no PPO).

This loop uses per-tensor architecture parameters (logits over actions) and
Gumbel-Softmax sampling to select weight/activation precisions per layer. A
REINFORCE objective with an EMA baseline updates the logits using the reward
computed by the environment (accuracy/latency/size + penalties). Latency is
predicted from a LUT and can be validated by downstream scripts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
import math
import time
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Environment hardening (UCX/NCCL) for stability in single/process GPU runs
# Mirrors scripts/run_full_evaluation.py. Can be disabled via AUTOQ_DISABLE_UCX_AUTO.
# ---------------------------------------------------------------------------
_DISABLE_UCX_AUTO = os.environ.get("AUTOQ_DISABLE_UCX_AUTO", "0").strip().lower() not in {"1", "true", "yes", "on"}
if _DISABLE_UCX_AUTO:
    os.environ.setdefault("UCX_TLS", "self,sm")
    os.environ.setdefault("UCX_MEMTYPE_CACHE", "n")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("RDMAV_FORK_SAFE", "1")
    # Avoid UCX installing signal handlers in some HPC images
    os.environ.setdefault("UCX_ERROR_SIGNALS", "")

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributions import Categorical

from calibration import CalibrationConfig
from latency_predictor import LatencyPredictor, PredictorConfig
from memory_predictor import WeightSizeConfig, WeightSizePredictor
from ppo_env import ACT_TO_IDX, WEIGHT_TO_IDX, EnvConfig, PPOEnv, TensorSpec
from precision_modes import (
    GPU_PAIRED_MODE_KEYS,
    GPU_PAIRED_PRECISION_PAIRS,
    PrecisionMode,
    get_precision_mode,
    validate_paired_policy,
)
from utils.logger import get_logger
from utils.policy_evaluator import EvaluationSettings
from utils.seed import set_seed
from utils.rl import schedule_linear


WEIGHT_KEYS = list(WEIGHT_TO_IDX.keys())
ACT_KEYS = list(ACT_TO_IDX.keys())
SPARK_BUDGET_TOLERANCE_RATIO = 0.02
SPARK_BUDGET_VIOLATION_PENALTY = 100.0

PolicyDict = Dict[str, Dict[str, Dict[str, str]]]
Candidate = Tuple[PolicyDict, float, Dict[str, float]]


@dataclass
class ArchConfig:
    policy_lr: float = 3e-4
    gumbel_tau_start: float = 1.0
    gumbel_tau_end: float = 0.5
    gumbel_tau_warmup: int = 0
    gumbel_tau_decay: int = 200
    entropy_coef_start: float = 0.01
    entropy_coef_end: float = 0.01
    entropy_warmup: int = 0
    entropy_decay: int = 0
    reinforce_ema_beta: float = 0.9
    num_epochs: int = 1
    num_eval_samples: int = 4096
    # Optional cap on the number of training windows (= policy updates). ``None`` keeps the
    # original behaviour (one full pass over the train split per epoch). Used by the quickstart
    # configs so that the real pipeline can be exercised in a few minutes.
    max_updates: Optional[int] = None
    top_k: int = 8
    # Adaptive Top-K / nucleus sampling (validation re-ranking)
    top_k_adaptive: bool = False
    top_k_min_unique: Optional[int] = None  # if None: equals top_k
    top_k_max_samples: int = 32  # max attempts to reach min_unique
    top_k_top_p: float = 1.0  # 1.0 disables nucleus restriction
    top_k_temperature: Optional[float] = None  # override tau_end during Top-K if set


def _read_yaml(path: Path) -> Dict[str, Any]:
    import yaml  # type: ignore

    with path.open("r") as f:
        return yaml.safe_load(f)


def _expand_layers(layer_key: str, mappings: Dict[str, Any]) -> List[str]:
    mapping = mappings.get(layer_key)
    if mapping is None:
        return [layer_key]
    if isinstance(mapping, list):
        return [str(item) for item in mapping]
    if isinstance(mapping, dict):
        prefix = mapping.get("prefix")
        count = int(mapping.get("count", 0))
        start = int(mapping.get("start", 0))
        names: List[str] = []
        if prefix is None:
            prefix = layer_key if layer_key.endswith("_") else f"{layer_key}_"
        for idx in range(start, start + max(count, 0)):
            names.append(f"{prefix}{idx}")
        return names or [layer_key]
    return [layer_key]


def _configured_gpu_paired_modes(action_space: Dict[str, Any], backend: str) -> Tuple[PrecisionMode, ...]:
    """Resolve the optional joint GPU precision menu.

    ``action_space.gpu.paired_modes`` is the explicit switch.  Its absence
    preserves the legacy independent weight/activation action space.
    """

    if backend != "gpu" or "paired_modes" not in action_space:
        return tuple()
    raw_modes = action_space.get("paired_modes")
    if raw_modes is True or str(raw_modes).strip().lower() == "all":
        raw_modes = [f"{weight}_{activation}" for weight, activation in GPU_PAIRED_PRECISION_PAIRS]
    if isinstance(raw_modes, str):
        raw_modes = [raw_modes]
    if not isinstance(raw_modes, (list, tuple)) or not raw_modes:
        raise ValueError("action_space.gpu.paired_modes must be a non-empty list (or 'all')")

    modes: List[PrecisionMode] = []
    seen: set[str] = set()
    for value in raw_modes:
        mode = get_precision_mode(str(value))
        if mode.key in seen:
            continue
        modes.append(mode)
        seen.add(mode.key)
    missing = [key for key in GPU_PAIRED_MODE_KEYS if key not in seen]
    if missing:
        raise ValueError(
            "Joint GPU search requires all four paired precision modes; "
            f"missing: {', '.join(missing)}"
        )
    return tuple(modes)


def _parse_spark_7point_budget(config: Dict[str, Any]) -> Tuple[Optional[float], float, float]:
    """Parse only the root ``spark_7point.budget`` contract.

    Historical top-level ``target_latency_ms`` keys are intentionally ignored.
    """

    spark_cfg = config.get("spark_7point")
    if not isinstance(spark_cfg, dict):
        return None, SPARK_BUDGET_TOLERANCE_RATIO, SPARK_BUDGET_VIOLATION_PENALTY
    budget_cfg = spark_cfg.get("budget")
    if not isinstance(budget_cfg, dict) or budget_cfg.get("target_latency_ms") is None:
        return None, SPARK_BUDGET_TOLERANCE_RATIO, SPARK_BUDGET_VIOLATION_PENALTY

    target_latency_ms = float(budget_cfg["target_latency_ms"])
    tolerance_ratio = float(
        budget_cfg.get("tolerance_ratio", SPARK_BUDGET_TOLERANCE_RATIO)
    )
    violation_penalty = float(
        budget_cfg.get("violation_penalty", SPARK_BUDGET_VIOLATION_PENALTY)
    )
    if target_latency_ms <= 0.0:
        raise ValueError("spark_7point.budget.target_latency_ms must be positive")
    if tolerance_ratio < 0.0:
        raise ValueError("spark_7point.budget.tolerance_ratio must be non-negative")
    if violation_penalty < 0.0:
        raise ValueError("spark_7point.budget.violation_penalty must be non-negative")
    return target_latency_ms, tolerance_ratio, violation_penalty


def _select_top_k_candidate(
    candidates: Sequence[Candidate],
    *,
    target_latency_ms: Optional[float],
    tolerance_ratio: float,
) -> Optional[Candidate]:
    """Select by legacy reward or Spark budget feasibility.

    With a budget, the highest-accuracy feasible candidate wins.  If no
    candidate is feasible, the smallest latency violation wins, with accuracy
    as the first tie-breaker.
    """

    if not candidates:
        return None
    if target_latency_ms is None:
        return max(candidates, key=lambda item: item[1])

    limit_ms = float(target_latency_ms) * (1.0 + float(tolerance_ratio))
    feasible = [
        item
        for item in candidates
        if float(item[2].get("latency_ms", float("inf"))) <= limit_ms
    ]
    if feasible:
        return max(
            feasible,
            key=lambda item: (
                float(item[2].get("accuracy", 0.0)),
                float(item[1]),
                -float(item[2].get("latency_ms", float("inf"))),
            ),
        )
    return min(
        candidates,
        key=lambda item: (
            max(0.0, float(item[2].get("latency_ms", float("inf"))) - limit_ms),
            -float(item[2].get("accuracy", 0.0)),
            -float(item[1]),
        ),
    )


def _find_resume_policy(outputs_dir: Path) -> Optional[Path]:
    """Return the newest policy written below one configured save directory.

    Current searches write directly to ``save_dir/layer_bits.json``.  Older
    runs sometimes created a timestamped child directory, so retain support
    for that layout as well.
    """

    candidates = list(outputs_dir.glob("*/layer_bits.json"))
    direct = outputs_dir / "layer_bits.json"
    if direct.is_file():
        candidates.append(direct)
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _spark_evaluator_fail_closed(config: Dict[str, Any]) -> bool:
    """Return whether evaluator failures must invalidate search candidates."""

    return isinstance(config.get("spark_7point"), dict)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_tensor_specs(config: Dict[str, Any], backend: str) -> List[TensorSpec]:
    action_space = config.get("action_space", {}).get(backend)
    if not action_space:
        raise ValueError(f"No action space defined for backend {backend}")

    paired_modes = _configured_gpu_paired_modes(action_space, backend)
    backend_weights = set(action_space.get("weights", []))
    backend_acts = set(action_space.get("activations", []))
    if paired_modes:
        # The explicit paired menu is authoritative.  Legacy tensor_specs list
        # W/A axes independently (often A16-only), so applying those activation
        # filters here would silently remove A8/A4.
        backend_weights.update(mode.weight for mode in paired_modes)
        backend_acts.update(mode.activation for mode in paired_modes)

    specs_cfg = config.get("tensor_specs", [])
    layer_mappings: Dict[str, Union[Dict[str, Any], List[str]]] = config.get("layer_mappings", {})
    tensor_specs: List[TensorSpec] = []
    for entry in specs_cfg:
        if paired_modes:
            entry_modes = paired_modes
            raw_entry_modes = entry.get("paired_modes")
            if raw_entry_modes is not None:
                if isinstance(raw_entry_modes, str):
                    raw_entry_modes = [raw_entry_modes]
                if not isinstance(raw_entry_modes, (list, tuple)) or not raw_entry_modes:
                    raise ValueError(
                        f"tensor_specs entry {entry.get('layer')}/{entry.get('module')} has invalid paired_modes"
                    )
                selected = tuple(get_precision_mode(str(value)) for value in raw_entry_modes)
                enabled_keys = {mode.key for mode in paired_modes}
                disallowed = [mode.key for mode in selected if mode.key not in enabled_keys]
                if disallowed:
                    raise ValueError(
                        f"Tensor paired_modes {disallowed} are not enabled by action_space.gpu.paired_modes"
                    )
                entry_modes = selected

            weights = list(dict.fromkeys(mode.weight for mode in entry_modes))
            activations = list(dict.fromkeys(mode.activation for mode in entry_modes))
            precision_pairs: Optional[Sequence[Tuple[str, str]]] = tuple(mode.pair for mode in entry_modes)
        else:
            precision_pairs = None
            weights_cfg = entry.get("weights", [])
            weights = [w for w in weights_cfg if w in backend_weights]
            acts_cfg = entry.get("activations")
            if acts_cfg is None:
                activations = list(backend_acts)
            else:
                activations = [a for a in acts_cfg if a in backend_acts]
        if not weights or not activations:
            continue
        layer_keys = _expand_layers(entry["layer"], layer_mappings)
        for layer_name in layer_keys:
            tensor_specs.append(
                TensorSpec(
                    layer=layer_name,
                    module=entry["module"],
                    op=entry.get("op", entry["module"]),
                    shape=entry.get("shape", []),
                    gemm=tuple(int(v) for v in entry.get("gemm", [])),
                    weight_choices=weights,
                    act_choices=activations,
                    precision_pairs=precision_pairs,
                )
            )
    if not tensor_specs:
        raise ValueError("No tensor specs available after backend filtering")
    return tensor_specs


# PPO/Actor-Critic networks removed; architecture search uses Gumbel-Softmax over per-tensor logits.


def _mask_logits(logits: torch.Tensor, allowed_indices: Iterable[int]) -> torch.Tensor:
    mask = torch.full_like(logits, fill_value=-1e9)
    for idx in allowed_indices:
        mask[idx] = 0.0
    return logits + mask


def run_training(
    config_path: Path,
    backend: str = "gpu",
    policy_init: Optional[Path] = None,
    policy_export: Optional[Path] = None,
) -> None:
    logger = get_logger("train_search")
    # ------------------------
    # DDP initialization (torchrun) if present
    # ------------------------
    ddp_backend: Optional[str] = None
    def _env_int(name: str, default: int) -> int:
        try:
            return int(os.environ.get(name, str(default)))
        except Exception:
            return default

    ddp_enabled = False
    rank = _env_int("RANK", 0)
    world_size = _env_int("WORLD_SIZE", 1)
    local_rank = _env_int("LOCAL_RANK", 0)
    has_master = (os.environ.get("MASTER_ADDR") is not None) and (os.environ.get("MASTER_PORT") is not None)
    # Allow disabling DDP explicitly via environment
    ddp_disable_env = os.environ.get("AUTOQ_DISABLE_DDP", "0").strip().lower() in {"1", "true", "yes", "on"}
    should_init_ddp = (world_size > 1) and has_master and (not ddp_disable_env)
    if should_init_ddp:
        try:
            # Select process group backend based on requested quant backend.
            # Force 'gloo' for CPU runs even if CUDA is available to avoid NCCL/UCX issues.
            # Allow override via environment (e.g., AUTOQ_DDP_BACKEND=gloo to sidestep UCX)
            ddp_backend_env = os.environ.get("AUTOQ_DDP_BACKEND")
            if isinstance(ddp_backend_env, str) and ddp_backend_env.strip():
                ddp_backend = ddp_backend_env.strip().lower()
            else:
                ddp_backend = "nccl" if (backend == "gpu" and torch.cuda.is_available()) else "gloo"
            # Increase default timeout to tolerate long evaluator work on rank0
            from datetime import timedelta
            _timeout_s_env = os.environ.get("AUTOQ_DDP_TIMEOUT_S")
            try:
                _timeout_s = int(_timeout_s_env) if _timeout_s_env is not None else 36000
            except Exception:
                _timeout_s = 36000
            # Use env initialization; pass rank/world_size for clarity
            dist.init_process_group(
                backend=ddp_backend,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=max(60, _timeout_s)),
            )
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
            ddp_enabled = True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Skipping DDP initialization (rank=%d, world=%d, master=%s): %s",
                int(rank),
                int(world_size),
                "yes" if has_master else "no",
                exc,
            )
            ddp_enabled = False

    def is_main() -> bool:
        return (not ddp_enabled) or (rank == 0)
    cfg = _read_yaml(config_path)
    spark_contract = cfg.get("spark_7point")
    if isinstance(spark_contract, dict):
        if backend != "gpu":
            raise RuntimeError("spark_7point search configs require --backend gpu")
        if os.environ.get("AUTOQ_FORCE_BNB", "").strip().lower() in {"1", "true", "yes", "on"}:
            raise RuntimeError("spark_7point forbids AUTOQ_FORCE_BNB weight-only fallback")
        os.environ["AUTOQ_PAIRED_PRECISION"] = "1"
        os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

    # ------------------------
    # Resume detection (policy + metrics artifacts)
    # ------------------------
    resume_policy_path: Optional[Path] = None
    resume_run_dir: Optional[Path] = None
    resume_eval_done: bool = False
    # Compute outputs root (same logic as at save time)
    try:
        outputs_dir_resume = Path(cfg.get("logging", {}).get("save_dir", "outputs"))
        env_override_dir = os.environ.get("AUTOQ_RUN_SAVE_DIR")
        if env_override_dir:
            try:
                outputs_dir_resume = Path(env_override_dir)
            except Exception:
                pass
        # Only rank0 scans filesystem; broadcast result
        if world_size > 1 and dist.is_initialized():
            found_payload: List[Optional[str]] = [None, None, None]  # policy_path, run_dir, eval_done("0"/"1")
            if rank == 0:
                try:
                    resume_policy_path = _find_resume_policy(outputs_dir_resume)
                    if resume_policy_path is not None:
                        resume_run_dir = resume_policy_path.parent
                        eval_path = resume_run_dir / "metrics" / "evaluation_summary.json"
                        resume_eval_done = eval_path.is_file()
                        found_payload = [
                            str(resume_policy_path),
                            str(resume_run_dir),
                            "1" if resume_eval_done else "0",
                        ]
                except Exception:
                    pass
            dist.broadcast_object_list(found_payload, src=0)
            # Unpack on all ranks
            if found_payload[0]:
                resume_policy_path = Path(found_payload[0])
                resume_run_dir = Path(found_payload[1]) if found_payload[1] else None
                resume_eval_done = (found_payload[2] == "1")
        else:
            # Single-process path
            try:
                resume_policy_path = _find_resume_policy(outputs_dir_resume)
                if resume_policy_path is not None:
                    resume_run_dir = resume_policy_path.parent
                    eval_path = resume_run_dir / "metrics" / "evaluation_summary.json"
                    resume_eval_done = eval_path.is_file()
            except Exception:
                pass
    except Exception:
        # Any error during resume scan should not block training
        resume_policy_path = None
        resume_run_dir = None
        resume_eval_done = False

    # Global seed default: 42
    try:
        seed = int(cfg.get("seed", 42))
        set_seed(seed)
    except Exception:
        pass

    # Enforce Transformer Engine for FP8 and backend compatibility in action space
    try:
        from quant_wrappers import (
            _HAS_TE as _TE_AVAILABLE,
            _HAS_TE_FP8 as _TE_HAS_FP8,
            _HAS_TE_FP4 as _TE_HAS_FP4,
            _HAS_BNB_8BIT as _BNB_8BIT,
            _HAS_BNB_4BIT as _BNB_4BIT,
        )  # type: ignore
    except Exception:
        _TE_AVAILABLE = False  # pragma: no cover
        _TE_HAS_FP8 = False  # pragma: no cover
        _TE_HAS_FP4 = False  # pragma: no cover
        _BNB_8BIT = False  # pragma: no cover
        _BNB_4BIT = False  # pragma: no cover

    # Capability log for visibility
    logger.info(
        "GPU backend capabilities - TE:%s FP8:%s FP4:%s | BNB8:%s BNB4:%s",
        str(_TE_AVAILABLE),
        str(_TE_HAS_FP8),
        str(_TE_HAS_FP4),
        str(_BNB_8BIT),
        str(_BNB_4BIT),
    )

    action_space_cfg = cfg.get("action_space", {})
    backend_space = action_space_cfg.get(backend, {}) if isinstance(action_space_cfg, dict) else {}
    weights_menu = list(backend_space.get("weights", [])) if isinstance(backend_space, dict) else []
    paired_modes = (
        _configured_gpu_paired_modes(backend_space, backend)
        if isinstance(backend_space, dict)
        else tuple()
    )
    if paired_modes:
        weights_menu = list(dict.fromkeys([*weights_menu, *(mode.weight for mode in paired_modes)]))
        if not (_TE_AVAILABLE and _TE_HAS_FP8 and _TE_HAS_FP4):
            raise RuntimeError(
                "Paired Spark search requires native Transformer Engine FP8 and NVFP4; "
                "bitsandbytes fallback is forbidden"
            )
    if "fp8" in weights_menu:
        if backend != "gpu":
            raise RuntimeError(
                f"FP8 is only supported on 'gpu' backend; found 'fp8' in action_space for backend '{backend}'. "
                "Please remove 'fp8' from the action space or switch backend to 'gpu'."
            )
        # Allow if either TE has FP8 or BNB 8-bit is available
        if not (_TE_AVAILABLE and _TE_HAS_FP8) and not _BNB_8BIT:
            raise RuntimeError(
                "FP8 requested in action space but neither Transformer Engine nor bitsandbytes 8-bit is available. "
                "Install transformer_engine or bitsandbytes, or remove 'fp8' from action_space.gpu.weights."
            )
    if "fp4" in weights_menu:
        if backend != "gpu":
            raise RuntimeError(
                f"FP4 is only supported on 'gpu' backend; found 'fp4' in action_space for backend '{backend}'. "
                "Please remove 'fp4' from the action space or switch backend to 'gpu'."
            )
        if not (_TE_AVAILABLE and _TE_HAS_FP4) and not _BNB_4BIT:
            raise RuntimeError(
                "FP4 requested in action space but neither Transformer Engine FP4 nor bitsandbytes 4-bit is available. "
                "Install a compatible transformer_engine or bitsandbytes, or remove 'fp4' from action_space.gpu.weights."
            )

    tensor_specs = _build_tensor_specs(cfg, backend)


    lut_path_str = cfg.get("latency_lut", {}).get(backend)
    if not lut_path_str:
        raise ValueError(f"Missing latency LUT path for backend {backend}")
    lut_path = Path(lut_path_str)
    strict_lut_missing = bool(cfg.get("latency", {}).get("strict_missing", False))

    evaluator_cfg = cfg.get("evaluation", {})

    # Workload first to set sane defaults
    workload = str(evaluator_cfg.get("workload", "clip_text")).strip().lower()

    calib_cfg = evaluator_cfg.get("calibration", {})
    calibration = CalibrationConfig(
        method=calib_cfg.get("method", "percentile"),
        percentile=float(calib_cfg.get("percentile", 99.9)),
    )
    # Defaults aligned to common practice
    default_seq_len = 77 if workload in {"clip_text", "clip_joint"} else 128
    default_calib = 128
    default_eval = 256
    eval_settings = EvaluationSettings(
        hidden_size=int(evaluator_cfg.get("hidden_size", 768)),
        ffn_hidden=int(evaluator_cfg.get("ffn_hidden", 3072)),
        num_classes=int(evaluator_cfg.get("num_classes", 16)),
        seq_len=int(evaluator_cfg.get("seq_len", default_seq_len)),
        calibration_samples=int(evaluator_cfg.get("calibration_samples", default_calib)),
        eval_samples=int(evaluator_cfg.get("eval_samples", default_eval)),
        seed=int(evaluator_cfg.get("seed", 42)),
        calibration=calibration,
    )

    # Predictor + optional calibration
    predictor_cfg_dict = cfg.get("predictor", {}) if isinstance(cfg, dict) else {}
    calib_cfg = predictor_cfg_dict.get("calibration", {}) if isinstance(predictor_cfg_dict, dict) else {}
    calibration_enabled = bool(calib_cfg.get("enabled", False))
    calibration_source_csv = None
    try:
        src = calib_cfg.get("source_csv")
        if isinstance(src, str) and src:
            calibration_source_csv = Path(src)
    except Exception:
        calibration_source_csv = None
    calibration_method_label = str(calib_cfg.get("method_label", "autoquant")) if isinstance(calib_cfg, dict) else None
    calibration_a = None
    calibration_b = None
    calibration_mode_scales = None
    try:
        if calib_cfg.get("a") is not None:
            calibration_a = float(calib_cfg.get("a"))
        if calib_cfg.get("b") is not None:
            calibration_b = float(calib_cfg.get("b"))
    except Exception:
        calibration_a = calibration_a if calibration_a is not None else None
        calibration_b = calibration_b if calibration_b is not None else None
    raw_mode_scales = calib_cfg.get("mode_scales")
    if raw_mode_scales is not None:
        if not isinstance(raw_mode_scales, dict):
            raise ValueError("predictor.calibration.mode_scales must be a mapping")
        calibration_mode_scales = {
            str(mode): scale for mode, scale in raw_mode_scales.items()
        }

    predictor = LatencyPredictor(
        PredictorConfig(
            backend=backend,
            lut_path=lut_path,
            strict_missing=strict_lut_missing,
            calibration_enabled=calibration_enabled,
            calibration_source_csv=calibration_source_csv,
            calibration_method_label=calibration_method_label,
            calibration_a=calibration_a,
            calibration_b=calibration_b,
            calibration_mode_scales=calibration_mode_scales,
            legal_precision_pairs=(
                tuple(mode.pair for mode in paired_modes)
                if paired_modes
                else None
            ),
        )
    )

    evaluator = None
    predictor_metadata: Dict[str, Dict[str, Dict[str, Any]]] = {}
    real_cfg = None  # type: ignore[assignment]

    # workload already computed above
    real_model_name = evaluator_cfg.get("model_name")
    # Compute device selection (decoupled from backend)
    training_cfg = cfg.get("training", {}) if isinstance(cfg, dict) else {}
    compute_device_cfg = training_cfg.get("compute_device") or cfg.get("compute_device")
    compute_device_str: Optional[str]
    if isinstance(compute_device_cfg, str) and compute_device_cfg:
        compute_device_str = compute_device_cfg
    else:
        # auto: prefer CUDA when available for PPO nets
        if torch.cuda.is_available():
            compute_device_str = f"cuda:{local_rank}" if ddp_enabled else "cuda:0"
        else:
            compute_device_str = "cpu"
    # Evaluator device: default to CPU for cpu backend unless explicitly overridden in evaluation.device
    eval_device_cfg = evaluator_cfg.get("device")
    if backend == "cpu":
        device_override = str(eval_device_cfg) if isinstance(eval_device_cfg, str) and eval_device_cfg else "cpu"
    else:
        device_override = str(eval_device_cfg) if isinstance(eval_device_cfg, str) and eval_device_cfg else compute_device_str
    # Common batch size default (adjusted to multiple of 8 downstream in evaluator)
    batch_size = int(evaluator_cfg.get("batch_size", 256))
    image_size = int(evaluator_cfg.get("image_size", 224))

    eval_policy_fn: Optional[EvalFn] = None
    use_real = False
    if workload == "toy":
        from utils.policy_evaluator import PolicyEvaluator as _ToyEvaluator  # local import when used

        toy_evaluator = _ToyEvaluator(eval_settings)
        evaluator = None
        predictor_metadata = {}
        def toy_eval(policy: Dict[str, Dict[str, Dict[str, str]]]) -> Dict[str, float]:
            return {"accuracy": float(toy_evaluator.evaluate_accuracy(policy, backend))}
        eval_policy_fn = toy_eval
    else:
        use_real = True
    if use_real:
        from utils.real_model_evaluator import RealModelConfig, RealModelEvaluator  # local import when used

        real_cfg = RealModelConfig(
            workload=workload,
            model_name=str(real_model_name or ""),
            batch_size=max(1, batch_size),
            seq_len=eval_settings.seq_len,
            image_size=image_size,
            calibration_samples=eval_settings.calibration_samples,
            eval_samples=eval_settings.eval_samples,
            seed=eval_settings.seed,
            calibration=eval_settings.calibration,
            device_override=(device_override or (f"cuda:{local_rank}" if (ddp_enabled and backend == "gpu" and torch.cuda.is_available()) else None)),
            amp=bool(evaluator_cfg.get("amp", False)),
            dataset_path=(Path(evaluator_cfg.get("dataset_path")) if evaluator_cfg.get("dataset_path") else None),
            dataset_type=(str(evaluator_cfg.get("dataset_type")).lower() if evaluator_cfg.get("dataset_type") else None),
            text_field=(str(evaluator_cfg.get("text_field")) if evaluator_cfg.get("text_field") else None),
            text_max_length=(int(evaluator_cfg.get("text_max_length")) if evaluator_cfg.get("text_max_length") else None),
            image_resize=(int(evaluator_cfg.get("image_resize")) if evaluator_cfg.get("image_resize") else None),
            image_center_crop=(int(evaluator_cfg.get("image_center_crop")) if evaluator_cfg.get("image_center_crop") else None),
            dataset_type_text=(str(evaluator_cfg.get("dataset_type_text")).lower() if evaluator_cfg.get("dataset_type_text") else None),
            dataset_path_text=(Path(evaluator_cfg.get("dataset_path_text")) if evaluator_cfg.get("dataset_path_text") else None),
            dataset_type_image=(str(evaluator_cfg.get("dataset_type_image")).lower() if evaluator_cfg.get("dataset_type_image") else None),
            dataset_path_image=(Path(evaluator_cfg.get("dataset_path_image")) if evaluator_cfg.get("dataset_path_image") else None),
            dataset_karpathy_json=(Path(evaluator_cfg.get("dataset_karpathy_json")) if evaluator_cfg.get("dataset_karpathy_json") else None),
            dataset_images_root=(Path(evaluator_cfg.get("dataset_images_root")) if evaluator_cfg.get("dataset_images_root") else None),
            dataset_split=(str(evaluator_cfg.get("dataset_split")).lower() if evaluator_cfg.get("dataset_split") else None),
            skip_baseline_on_init=bool(ddp_enabled and rank != 0),
        )
        evaluator = RealModelEvaluator(backend=backend, cfg=real_cfg)
        predictor_metadata = evaluator.metadata()
        # Shuffle training split (clip_joint Karpathy) before training windows
        try:
            evaluator.shuffle_training_split()  # type: ignore[attr-defined]
            if is_main():
                logger.info("Shuffled training split for windowed training (seed=%d)", int(eval_settings.seed))
        except Exception:
            pass
        # Optional validation evaluator (e.g., COCO Karpathy val split)
        val_split = evaluator_cfg.get("dataset_split_val")
        val_evaluator = None
        if isinstance(val_split, str) and val_split:
            try:
                real_cfg_val = RealModelConfig(
                    workload=workload,
                    model_name=str(real_model_name or ""),
                    batch_size=max(1, batch_size),
                    seq_len=eval_settings.seq_len,
                    image_size=image_size,
                    calibration_samples=eval_settings.calibration_samples,
                    eval_samples=int(evaluator_cfg.get("eval_samples", 4096)),
                    seed=eval_settings.seed,
                    calibration=eval_settings.calibration,
                    device_override=(device_override or (f"cuda:{local_rank}" if (ddp_enabled and backend == "gpu" and torch.cuda.is_available()) else None)),
                    amp=bool(evaluator_cfg.get("amp", False)),
                    dataset_type=(str(evaluator_cfg.get("dataset_type")).lower() if evaluator_cfg.get("dataset_type") else None),
                    dataset_karpathy_json=(Path(evaluator_cfg.get("dataset_karpathy_json")) if evaluator_cfg.get("dataset_karpathy_json") else None),
                    dataset_images_root=(Path(evaluator_cfg.get("dataset_images_root")) if evaluator_cfg.get("dataset_images_root") else None),
                    dataset_split=str(val_split).lower(),
                )
                val_evaluator = RealModelEvaluator(backend=backend, cfg=real_cfg_val)
            except Exception as _exc:  # noqa: BLE001
                val_evaluator = None
                if is_main():
                    logger.warning("Validation evaluator init failed: %s", _exc)
    else:
        # Toy path already set eval_policy_fn and baseline_acc_val
        pass
    baseline_policy: Dict[str, Dict[str, Dict[str, str]]] = {}
    for spec in tensor_specs:
        base_a = (
            "a32"
            if spec.precision_pairs is not None
            else ("a16" if backend == "gpu" else "a32")
        )
        baseline_policy.setdefault(spec.layer, {})[spec.module] = {"w": "fp32", "a": base_a}

    # Initialize history early so retrieval_eval closure can reference it safely
    history: List[Dict[str, float]] = []
    if use_real and evaluator is not None:
        def _real_eval_single(policy: Dict[str, Dict[str, Dict[str, str]]]) -> Dict[str, float]:
            # Rank-local evaluation with progress logs
            try:
                evaluator.enable_progress("eval")  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                return evaluator.evaluate_metrics(policy)
            finally:
                try:
                    evaluator.disable_progress()  # type: ignore[attr-defined]
                except Exception:
                    pass

        def real_eval(policy: Dict[str, Dict[str, Dict[str, str]]]) -> Dict[str, float]:
            # DDP-aware evaluation wrapper: gather policies, rank0 evaluates all, broadcast results
            if not ddp_enabled:
                return _real_eval_single(policy)
            try:
                gathered: List[Optional[Dict[str, Dict[str, Dict[str, str]]]]] = [None] * world_size
                dist.all_gather_object(gathered, policy)
                metrics_list: List[Optional[Dict[str, float]]] = [None] * world_size
                if rank == 0:
                    for i, pol in enumerate(gathered):
                        assert pol is not None
                        # Tag each gathered eval for clearer logs
                        try:
                            evaluator.enable_progress(f"eval[{i+1}/{world_size}]")  # type: ignore[attr-defined]
                        except Exception:
                            pass
                        try:
                            metrics_list[i] = evaluator.evaluate_metrics(pol)
                        finally:
                            try:
                                evaluator.disable_progress()  # type: ignore[attr-defined]
                            except Exception:
                                pass
                dist.broadcast_object_list(metrics_list, src=0)
                my = metrics_list[rank]
                assert isinstance(my, dict)
                return my
            except Exception as exc:  # noqa: BLE001
                logger.warning("DDP eval failed on rank %d; falling back to local eval: %s", int(rank), exc)
                return _real_eval_single(policy)

        eval_policy_fn = real_eval
        # Baseline accuracy is only required for training. Skip when a saved policy exists.
        skip_baseline = (resume_policy_path is not None)
        if not skip_baseline:
            if is_main():
                logger.info(
                    "Computing baseline accuracy on %d eval samples (this may take a while)…",
                    int(eval_settings.eval_samples),
                )
            _t0 = time.time()
            if ddp_enabled:
                # Compute baseline on rank0 only; broadcast result
                baseline_metrics_obj: List[Optional[Dict[str, float]]] = [None]
                if is_main():
                    try:
                        try:
                            evaluator.enable_progress("baseline")
                        except Exception:
                            pass
                        baseline_metrics_obj[0] = evaluator.evaluate_metrics(baseline_policy)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Rank0 baseline evaluation failed: %s", exc)
                        baseline_metrics_obj[0] = {"accuracy": float(cfg.get("baseline_accuracy", 0.0))}
                    finally:
                        try:
                            evaluator.disable_progress()
                        except Exception:
                            pass
                dist.broadcast_object_list(baseline_metrics_obj, src=0)
                baseline_acc_val = float((baseline_metrics_obj[0] or {}).get("accuracy", 0.0))
            else:
                try:
                    evaluator.enable_progress("baseline")
                except Exception:
                    pass
                baseline_acc_val = eval_policy_fn(baseline_policy)["accuracy"]
                try:
                    evaluator.disable_progress()
                except Exception:
                    pass
            if is_main():
                logger.info("Baseline accuracy computed in %.1f s", time.time() - _t0)
    elif (not use_real) and eval_policy_fn is not None:
        baseline_acc_val = eval_policy_fn(baseline_policy)["accuracy"]

    baseline_accuracy = float(cfg.get("baseline_accuracy", baseline_acc_val))
    # Reward configuration
    reward_cfg = cfg.get("reward", {}) if isinstance(cfg, dict) else {}
    acc_weight = float(reward_cfg.get("acc_weight", 10.0))
    bops_weight = float(reward_cfg.get("bops_weight", 1.0))
    weight_penalty = float(cfg.get("weight_penalty", 0.0))
    # New: latency coefficient managed like other weights
    lat_weight_cfg = reward_cfg.get("lat_weight", 1.0)
    (
        target_latency_ms,
        budget_tolerance_ratio,
        budget_violation_penalty,
    ) = _parse_spark_7point_budget(cfg)

    env_cfg = EnvConfig(
        backend=backend,
        baseline_accuracy=baseline_accuracy,
        lat_weight=float(lat_weight_cfg) if lat_weight_cfg is not None else 1.0,
        acc_weight=acc_weight,
        bops_weight=bops_weight,
        weight_penalty=weight_penalty,
        target_latency_ms=target_latency_ms,
        tolerance_ratio=budget_tolerance_ratio,
        violation_penalty=budget_violation_penalty,
        fail_on_evaluator_error=_spark_evaluator_fail_closed(cfg),
    )
    if is_main() and target_latency_ms is not None:
        logger.info(
            "Spark latency budget: target=%.3f ms tolerance=%.2f%% limit=%.3f ms "
            "violation_penalty=%.3f",
            target_latency_ms,
            100.0 * budget_tolerance_ratio,
            target_latency_ms * (1.0 + budget_tolerance_ratio),
            budget_violation_penalty,
        )
    # Optional file-size predictor
    ws_cfg_dict = cfg.get("weight_size", {}) if isinstance(cfg, dict) else {}
    ws_cfg = WeightSizeConfig(
        group_size=int(ws_cfg_dict.get("group_size", 128)),
        scale_dtype_bytes=int(ws_cfg_dict.get("scale_dtype_bytes", 2)),
        zp_dtype_bytes=int(ws_cfg_dict.get("zp_dtype_bytes", 0)),
        scales_per_group=int(ws_cfg_dict.get("scales_per_group", 1)),
        zps_per_group=int(ws_cfg_dict.get("zps_per_group", 0)),
        pack_overhead_bytes_per_group=int(ws_cfg_dict.get("pack_overhead_bytes_per_group", 0)),
        header_bytes_per_tensor=int(ws_cfg_dict.get("header_bytes_per_tensor", 0)),
        align_to=int(ws_cfg_dict.get("align_to", 1)),
        strict_missing=bool(ws_cfg_dict.get("strict_missing", False)),
    )
    size_predictor = WeightSizePredictor(ws_cfg)
    if eval_policy_fn is None:
        raise RuntimeError("Evaluation function must be defined before constructing the environment")

    env = PPOEnv(
        tensor_specs=tensor_specs,
        latency_predictor=predictor,
        cfg=env_cfg,
        eval_policy_fn=eval_policy_fn,
        size_predictor=size_predictor,
    )

    # Compute device for architecture search
    try:
        device = torch.device(compute_device_str) if compute_device_str is not None else (torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu"))
    except Exception:
        device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    # Architecture search config
    arch_cfg_dict = cfg.get("arch", {}) if isinstance(cfg, dict) else {}
    arch_cfg = ArchConfig(
        policy_lr=float(arch_cfg_dict.get("policy_lr", arch_cfg_dict.get("lr", 3e-4))),
        gumbel_tau_start=float(arch_cfg_dict.get("gumbel_tau_start", 1.0)),
        gumbel_tau_end=float(arch_cfg_dict.get("gumbel_tau_end", 0.5)),
        gumbel_tau_warmup=int(arch_cfg_dict.get("gumbel_tau_warmup", 0)),
        gumbel_tau_decay=int(arch_cfg_dict.get("gumbel_tau_decay", 200)),
        entropy_coef_start=float(arch_cfg_dict.get("entropy_coef_start", 0.01)),
        entropy_coef_end=float(arch_cfg_dict.get("entropy_coef_end", arch_cfg_dict.get("entropy_coef_start", 0.01))),
        entropy_warmup=int(arch_cfg_dict.get("entropy_warmup", 0)),
        entropy_decay=int(arch_cfg_dict.get("entropy_decay", 0)),
        reinforce_ema_beta=float(arch_cfg_dict.get("reinforce_ema_beta", 0.9)),
        num_epochs=int(arch_cfg_dict.get("num_epochs", 1)),
        num_eval_samples=int(arch_cfg_dict.get("num_eval_samples", 4096)),
        max_updates=(
            int(arch_cfg_dict.get("max_updates")) if arch_cfg_dict.get("max_updates") is not None else None
        ),
        top_k=int(arch_cfg_dict.get("top_k", 8)),
        top_k_adaptive=bool(arch_cfg_dict.get("top_k_adaptive", False)),
        top_k_min_unique=(
            int(arch_cfg_dict.get("top_k_min_unique")) if arch_cfg_dict.get("top_k_min_unique") is not None else None
        ),
        top_k_max_samples=int(arch_cfg_dict.get("top_k_max_samples", 32)),
        top_k_top_p=float(arch_cfg_dict.get("top_k_top_p", 1.0)),
        top_k_temperature=(
            float(arch_cfg_dict.get("top_k_temperature")) if arch_cfg_dict.get("top_k_temperature") is not None else None
        ),
    )

    if is_main():
        try:
            eval_dev = getattr(evaluator, "device") if evaluator is not None else None
        except Exception:
            eval_dev = None
        logger.info(
            "Starting Architecture Search (Gumbel-REINFORCE) | backend=%s ddp=%s world=%d device=%s evaluator=%s",
            backend,
            str(ddp_enabled),
            int(world_size),
            str(device),
            str(eval_dev),
        )

    # Best-score tracking for early stopping (configurable metric)
    best_policy: Optional[Dict[str, Dict[str, Dict[str, str]]]] = None
    best_policy_metrics: Optional[Dict[str, float]] = None
    selected_final_metrics: Optional[Dict[str, float]] = None

    metadata: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for spec in tensor_specs:
        metadata.setdefault(spec.layer, {})[spec.module] = {
            "op": spec.op,
            "shape": list(spec.shape),
            "gemm": list(spec.gemm),
        }

    # Track best window reward for fallback (when no validation evaluator)
    best_score = float("-inf")

    # Preflight logs (dataset/LUT coverage)
    if use_real and evaluator is not None and is_main():
        ds = evaluator.dataset_summary() if hasattr(evaluator, "dataset_summary") else {}
        split = ds.get("split", evaluator_cfg.get("dataset_split") or "train")
        txt_n = int(ds.get("text_batch_count", len(getattr(evaluator, "_evaluation_batches", []))))
        img_n = int(ds.get("image_batch_count", 0))
        paths = ds.get("first_image_paths", []) or []
        if isinstance(paths, list):
            paths = paths[:2]
        logger.info(
            "Preflight: %s split=%s | text_batches=%d image_batches=%d | sample=%s",
            workload,
            str(split),
            txt_n,
            img_n,
            str(paths[0]) if paths else "-",
        )
    # LUT coverage quick check (baseline policy)
    if is_main():
        missing = predictor.missing_entries()
        logger.info("Preflight: LUT missing=%d (strict=%s)", len(missing), str(strict_lut_missing))
        if strict_lut_missing and missing:
            example = missing[0]
            raise RuntimeError(
                "Latency LUT coverage insufficient in strict mode. Example miss: op=%s shape=%s w=%s a=%s"
                % (example[0], example[1], example[2], example[3])
            )

    # Entropy schedule is configured under arch.*; GAE removed.

    # Differentiable architecture search with Gumbel-Softmax (REINFORCE-style)
    class ArchParamPolicy(nn.Module):
        def __init__(self, specs: List[TensorSpec]) -> None:
            super().__init__()
            self.spec_keys: List[Tuple[str, str]] = []
            self.w_choices: Dict[Tuple[str, str], List[str]] = {}
            self.a_choices: Dict[Tuple[str, str], List[str]] = {}
            self.pair_choices: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
            self.w_logits = nn.ParameterDict()
            self.a_logits = nn.ParameterDict()
            self.pair_logits = nn.ParameterDict()
            for spec in specs:
                key = (spec.layer, spec.module)
                self.spec_keys.append(key)
                w_list = list(spec.weight_choices)
                a_list = list(spec.act_choices)
                self.w_choices[key] = w_list
                self.a_choices[key] = a_list
                if spec.precision_pairs is not None:
                    pair_list = [
                        (str(weight).lower(), str(activation).lower())
                        for weight, activation in spec.precision_pairs
                    ]
                    if not pair_list:
                        raise ValueError(f"Paired precision menu is empty for {spec.layer}/{spec.module}")
                    self.pair_choices[key] = pair_list
                    self.pair_logits[self._name_pair(key)] = nn.Parameter(torch.zeros(len(pair_list)))
                else:
                    name_w = f"{spec.layer}::{spec.module}::w"
                    name_a = f"{spec.layer}::{spec.module}::a"
                    self.w_logits[name_w] = nn.Parameter(torch.zeros(len(w_list)))
                    self.a_logits[name_a] = nn.Parameter(torch.zeros(len(a_list)))

        def _name_w(self, key: Tuple[str, str]) -> str:
            return f"{key[0]}::{key[1]}::w"

        def _name_a(self, key: Tuple[str, str]) -> str:
            return f"{key[0]}::{key[1]}::a"

        def _name_pair(self, key: Tuple[str, str]) -> str:
            return f"{key[0]}::{key[1]}::pair"

        def sample_policy(self, temperature: float = 1.0, hard: bool = True) -> Tuple[Dict[str, Dict[str, Dict[str, str]]], torch.Tensor, torch.Tensor]:
            policy: Dict[str, Dict[str, Dict[str, str]]] = {}
            total_logp = torch.zeros((), device=next(self.parameters()).device)
            total_entropy = torch.zeros((), device=next(self.parameters()).device)
            for key in self.spec_keys:
                if key in self.pair_choices:
                    logits = self.pair_logits[self._name_pair(key)]
                    sampled = F.gumbel_softmax(
                        logits,
                        tau=max(1e-6, float(temperature)),
                        hard=hard,
                    )
                    idx = int(torch.argmax(sampled).item())
                    dist_pair = Categorical(logits=logits)
                    total_logp = total_logp + dist_pair.log_prob(
                        torch.tensor(idx, device=logits.device)
                    )
                    total_entropy = total_entropy + dist_pair.entropy().mean()
                    sel_w, sel_a = self.pair_choices[key][idx]
                    layer, module = key
                    policy.setdefault(layer, {})[module] = {"w": sel_w, "a": sel_a}
                    continue

                lw = self.w_logits[self._name_w(key)]
                la = self.a_logits[self._name_a(key)]
                # Gumbel-Softmax sampling (hard straight-through)
                y_w = F.gumbel_softmax(lw, tau=max(1e-6, float(temperature)), hard=hard)
                y_a = F.gumbel_softmax(la, tau=max(1e-6, float(temperature)), hard=hard)
                idx_w = int(torch.argmax(y_w).item())
                idx_a = int(torch.argmax(y_a).item())
                # Log prob and entropy under categorical parameterized by logits
                dist_w = Categorical(logits=lw)
                dist_a = Categorical(logits=la)
                total_logp = total_logp + dist_w.log_prob(torch.tensor(idx_w, device=lw.device)) + dist_a.log_prob(torch.tensor(idx_a, device=la.device))
                total_entropy = total_entropy + dist_w.entropy().mean() + dist_a.entropy().mean()
                # Build policy dict
                sel_w = self.w_choices[key][idx_w]
                sel_a = self.a_choices[key][idx_a]
                layer, module = key
                policy.setdefault(layer, {})[module] = {"w": sel_w, "a": sel_a}
            return policy, total_logp, total_entropy

        @torch.no_grad()
        def sample_policy_nucleus(
            self,
            top_p: float = 1.0,
            temperature: float = 1.0,
            hard: bool = True,
        ) -> Dict[str, Dict[str, Dict[str, str]]]:
            """Sample a full policy using per-spec nucleus (top-p) restriction.

            Notes
            - Applies nucleus filtering independently on each categorical (weights/activations).
            - Uses Gumbel-Softmax on masked logits to draw a hard one-hot sample.
            - Intended for Top-K candidate generation (no grads/logp needed).
            """
            p = float(top_p)
            t = max(1e-6, float(temperature))
            policy: Dict[str, Dict[str, Dict[str, str]]] = {}
            for key in self.spec_keys:
                def _nucleus_mask_logits(logits: torch.Tensor, p_th: float) -> torch.Tensor:
                    if p_th >= 1.0:
                        return logits
                    if p_th <= 0.0:
                        # Keep only the single most likely class
                        top_idx = int(torch.argmax(logits).item())
                        return _mask_logits(logits, [top_idx])
                    probs = torch.softmax(logits, dim=0)
                    vals, idxs = torch.sort(probs, descending=True)
                    csum = torch.cumsum(vals, dim=0)
                    keep_mask = csum <= p_th
                    # Always keep the top-1
                    if keep_mask.numel() > 0:
                        keep_mask[0] = True
                    kept = idxs[keep_mask]
                    if kept.numel() == 0:
                        kept = idxs[:1]
                    return _mask_logits(logits, kept.tolist())

                if key in self.pair_choices:
                    logits = self.pair_logits[self._name_pair(key)]
                    masked_logits = _nucleus_mask_logits(logits, p)
                    sampled = F.gumbel_softmax(masked_logits, tau=t, hard=hard)
                    idx = int(torch.argmax(sampled).item())
                    sel_w, sel_a = self.pair_choices[key][idx]
                    layer, module = key
                    policy.setdefault(layer, {})[module] = {"w": sel_w, "a": sel_a}
                    continue

                lw = self.w_logits[self._name_w(key)]
                la = self.a_logits[self._name_a(key)]
                # Apply nucleus and sample with Gumbel-Softmax
                lw_m = _nucleus_mask_logits(lw, p)
                la_m = _nucleus_mask_logits(la, p)
                y_w = F.gumbel_softmax(lw_m, tau=t, hard=hard)
                y_a = F.gumbel_softmax(la_m, tau=t, hard=hard)
                idx_w = int(torch.argmax(y_w).item())
                idx_a = int(torch.argmax(y_a).item())
                sel_w = self.w_choices[key][idx_w]
                sel_a = self.a_choices[key][idx_a]
                layer, module = key
                policy.setdefault(layer, {})[module] = {"w": sel_w, "a": sel_a}
            return policy

    # Run Gumbel-REINFORCE architecture search loop
    if True:
        if ddp_enabled and rank != 0:
            # Only rank0 runs training; others idle but join cleanup
            if is_main():
                logger.info("Gumbel REINFORCE: training on rank 0 only; other ranks idle.")
        # Arch params and optimizer
        arch_policy = ArchParamPolicy(tensor_specs).to(device)
        arch_opt = optim.Adam(arch_policy.parameters(), lr=arch_cfg.policy_lr)
        # Temperature / entropy schedules
        tau_start = float(arch_cfg.gumbel_tau_start)
        tau_end = float(arch_cfg.gumbel_tau_end)
        tau_warm = int(arch_cfg.gumbel_tau_warmup)
        tau_decay = int(arch_cfg.gumbel_tau_decay if arch_cfg.gumbel_tau_decay else max(1, updates))
        def _tau(u: int) -> float:
            return float(schedule_linear(tau_start, tau_end, tau_warm, tau_decay, u))
        # REINFORCE baseline: EMA of returns (reward)
        ema_beta = float(arch_cfg.reinforce_ema_beta)
        baseline_val: Optional[float] = None
        # Entropy coef reuse from PPO schedule
        if is_main():
            logger.info("Using Gumbel-REINFORCE (tau: %.3f->%.3f over %d) | ema_beta=%.2f", tau_start, tau_end, tau_decay, ema_beta)

        # Training/validation evaluators
        train_texts = getattr(evaluator, "_all_texts", None)
        train_imgs = getattr(evaluator, "_all_imgs", None)
        train_total = 0
        if isinstance(train_texts, list) or isinstance(train_imgs, list):
            t_n = len(train_texts) if isinstance(train_texts, list) else 0
            i_n = len(train_imgs) if isinstance(train_imgs, list) else 0
            train_total = max(t_n, i_n)
        # Candidate selection on val split uses a separate evaluator/env if available
        env_val = None
        if 'val_evaluator' in locals() and val_evaluator is not None:
            env_val = PPOEnv(
                tensor_specs=tensor_specs,
                latency_predictor=predictor,
                cfg=env_cfg,
                eval_policy_fn=lambda pol: val_evaluator.evaluate_metrics(pol),
                size_predictor=size_predictor,
            )

        # Epoch driver
        update_counter = 0
        windows_done = 0  # counted on every rank so that DDP ranks stop together
        for epoch_idx in range(int(arch_cfg.num_epochs)):
            offset = 0
            if arch_cfg.max_updates is not None and windows_done >= int(arch_cfg.max_updates):
                break
            while True:
                if arch_cfg.max_updates is not None and windows_done >= int(arch_cfg.max_updates):
                    break
                windows_done += 1
                # Determine window size
                if train_total <= 0:
                    # Fallback: use prepared evaluation batches as-is (single window)
                    used_t, used_i = (0, 0)
                else:
                    used_t, used_i = evaluator.set_eval_window(offset, int(arch_cfg.num_eval_samples))  # type: ignore[attr-defined]
                # Recompute baseline accuracy for this window
                try:
                    base_metrics = evaluator.evaluate_metrics(baseline_policy)
                    env.set_baseline_accuracy(float(base_metrics.get("accuracy", env_cfg.baseline_accuracy)))
                except Exception:
                    pass

                entropy_coef = schedule_linear(
                    arch_cfg.entropy_coef_start,
                    arch_cfg.entropy_coef_end,
                    arch_cfg.entropy_warmup,
                    arch_cfg.entropy_decay,
                    update_counter,
                )

                if ddp_enabled and rank != 0:
                    if dist.is_initialized():
                        try:
                            dist.barrier()
                        except Exception:
                            pass
                    # Advance offset and continue idle
                    if train_total > 0:
                        offset += int(arch_cfg.num_eval_samples)
                        if offset >= train_total or (used_t == 0 and used_i == 0):
                            break
                    else:
                        break
                    continue

                # Sample a policy and evaluate on current window (train split)
                tau_now = _tau(update_counter)
                policy_sample, logp_sum, entropy_sum = arch_policy.sample_policy(temperature=tau_now, hard=True)
                metrics_win = env.evaluate_policy_metrics(policy_sample)
                episode_reward = float(metrics_win.get("reward", 0.0))

                # REINFORCE update with EMA baseline
                if baseline_val is None:
                    baseline_val = episode_reward
                adv = episode_reward - baseline_val
                baseline_val = ema_beta * baseline_val + (1.0 - ema_beta) * episode_reward
                loss = -(torch.tensor(adv, device=device)) * logp_sum - float(entropy_coef) * entropy_sum

                arch_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(arch_policy.parameters(), 1.0)
                arch_opt.step()

                update_counter += 1
                # Logging
                if is_main():
                    acc_diff = float(
                        metrics_win.get("accuracy_diff", metrics_win.get("acc_diff", 0.0))
                    )
                    latency_ratio = float(metrics_win.get("latency_ratio", 0.0))
                    bitops_ratio = float(metrics_win.get("bitops_ratio", 0.0))
                    bitops_total = float(
                        metrics_win.get("bitops_total", metrics_win.get("bitops", 0.0))
                    )
                    logger.info(
                        "Epoch %d | Window %d [τ=%.3f]: reward=%.4f, acc=%.4f, latency=%.2fms, "
                        "acc_diff=%.4f, latency_ratio=%.3f, bitops_ratio=%.3f, bitops=%.3e",
                        int(epoch_idx + 1),
                        int(update_counter),
                        tau_now,
                        episode_reward,
                        float(metrics_win.get("accuracy", 0.0)),
                        float(metrics_win.get("latency_ms", 0.0)),
                        acc_diff,
                        latency_ratio,
                        bitops_ratio,
                        bitops_total,
                    )
                    if target_latency_ms is not None:
                        logger.info(
                            "Epoch %d | Window %d budget: feasible=%s target=%.3f ms "
                            "limit=%.3f ms violation=%.3f ms (ratio=%.6f) penalty=%.4f",
                            int(epoch_idx + 1),
                            int(update_counter),
                            bool(metrics_win.get("latency_budget_feasible", 0.0)),
                            float(metrics_win.get("latency_budget_target_ms", 0.0)),
                            float(metrics_win.get("latency_budget_limit_ms", 0.0)),
                            float(metrics_win.get("latency_budget_violation_ms", 0.0)),
                            float(metrics_win.get("latency_budget_violation_ratio", 0.0)),
                            float(metrics_win.get("latency_budget_penalty", 0.0)),
                        )

                # Track best window reward (for fallback if no validation evaluator)
                current_score = episode_reward
                if (current_score > best_score) and policy_sample:
                    best_score = current_score
                    best_policy = policy_sample
                    best_policy_metrics = dict(metrics_win)

                # Persist per-window metrics for CSV export (align with log fields)
                history.append(
                    {
                        "update": float(update_counter),
                        "reward": float(episode_reward),
                        "accuracy": float(metrics_win.get("accuracy", 0.0)),
                        "acc_diff": float(metrics_win.get("accuracy_diff", metrics_win.get("acc_diff", 0.0))),
                        "latency_ms": float(metrics_win.get("latency_ms", 0.0)),
                        "latency_ratio": float(metrics_win.get("latency_ratio", 0.0)),
                        "bitops_ratio": float(metrics_win.get("bitops_ratio", 0.0)),
                        "bitops_total": float(metrics_win.get("bitops_total", metrics_win.get("bitops", 0.0))),
                        "weight_size_bytes": float(metrics_win.get("weight_size_bytes", 0.0)),
                        "latency_budget_enabled": float(metrics_win.get("latency_budget_enabled", 0.0)),
                        "latency_budget_target_ms": float(metrics_win.get("latency_budget_target_ms", 0.0)),
                        "latency_budget_limit_ms": float(metrics_win.get("latency_budget_limit_ms", 0.0)),
                        "latency_budget_tolerance_ratio": float(
                            metrics_win.get("latency_budget_tolerance_ratio", 0.0)
                        ),
                        "latency_budget_feasible": float(metrics_win.get("latency_budget_feasible", 1.0)),
                        "latency_budget_violation_ms": float(
                            metrics_win.get("latency_budget_violation_ms", 0.0)
                        ),
                        "latency_budget_violation_ratio": float(
                            metrics_win.get("latency_budget_violation_ratio", 0.0)
                        ),
                        "latency_budget_penalty": float(metrics_win.get("latency_budget_penalty", 0.0)),
                    }
                )

                # No early stopping; iterate all windows

                # Advance to next window
                if train_total > 0:
                    offset += int(arch_cfg.num_eval_samples)
                    if offset >= train_total or (used_t == 0 and used_i == 0):
                        break
                else:
                    break

        # Top-K candidate selection on validation split
        final_policy = best_policy
        if env_val is not None:
            try:
                base_val = val_evaluator.evaluate_metrics(baseline_policy)
                env_val.set_baseline_accuracy(float(base_val.get("accuracy", env_cfg.baseline_accuracy)))
            except Exception:
                pass

            k_target = max(1, int(arch_cfg.top_k))
            if not arch_cfg.top_k_adaptive:
                # Original fixed-K behavior
                if is_main():
                    logger.info(
                        "Top-K reranking (LUT-based): K=%d | weights(acc=%.3f, lat=%.3f, bops=%.3f) | "
                        "reward=-(acc_diff*acc_w + lat_ratio*lat_w + (bops_ratio-1)*bops_w)",
                        int(k_target),
                        float(getattr(env_cfg, "acc_weight", 10.0)),
                        float(getattr(env_cfg, "lat_weight", 1.0)),
                        float(getattr(env_cfg, "bops_weight", 1.0)),
                    )
                candidates: List[Candidate] = []
                t_k = float(arch_cfg.top_k_temperature) if arch_cfg.top_k_temperature is not None else float(tau_end)
                for i in range(k_target):
                    pol_k, _, _ = arch_policy.sample_policy(temperature=t_k, hard=True)
                    met_k = env_val.evaluate_policy_metrics(pol_k)
                    reward_k = float(met_k.get("reward", 0.0))
                    candidates.append((pol_k, reward_k, met_k))
                    if is_main():
                        acc_k = float(met_k.get("accuracy", 0.0))
                        lat_ms_k = float(met_k.get("latency_ms", 0.0))
                        lat_ratio_k = float(met_k.get("latency_ratio", 0.0))
                        bops_ratio_k = float(met_k.get("bitops_ratio", 0.0))
                        size_mb_k = float(met_k.get("weight_size_bytes", 0.0)) / 1e6
                        logger.info(
                            "Top-K[%d/%d] reward=%.4f | acc=%.4f | latency=%.2f ms (ratio=%.3f) | bitops_ratio=%.3f | size=%.3f MB",
                            int(i + 1),
                            int(k_target),
                            reward_k,
                            acc_k,
                            lat_ms_k,
                            lat_ratio_k,
                            bops_ratio_k,
                            size_mb_k,
                        )
                        if target_latency_ms is not None:
                            logger.info(
                                "Top-K[%d/%d] budget: feasible=%s limit=%.3f ms "
                                "violation=%.3f ms (ratio=%.6f) penalty=%.4f",
                                int(i + 1),
                                int(k_target),
                                bool(met_k.get("latency_budget_feasible", 0.0)),
                                float(met_k.get("latency_budget_limit_ms", 0.0)),
                                float(met_k.get("latency_budget_violation_ms", 0.0)),
                                float(met_k.get("latency_budget_violation_ratio", 0.0)),
                                float(met_k.get("latency_budget_penalty", 0.0)),
                            )
                selected = _select_top_k_candidate(
                    candidates,
                    target_latency_ms=target_latency_ms,
                    tolerance_ratio=budget_tolerance_ratio,
                )
                if selected is not None:
                    best_pol, best_reward, best_metrics = selected
                    final_policy = best_pol
                    selected_final_metrics = dict(best_metrics)
                    if is_main():
                        logger.info(
                            "Top-K winner: reward=%.4f | acc=%.4f | latency=%.2f ms (ratio=%.3f) | bitops_ratio=%.3f | size=%.3f MB",
                            float(best_reward),
                            float(best_metrics.get("accuracy", 0.0)),
                            float(best_metrics.get("latency_ms", 0.0)),
                            float(best_metrics.get("latency_ratio", 0.0)),
                            float(best_metrics.get("bitops_ratio", 0.0)),
                            float(best_metrics.get("weight_size_bytes", 0.0)) / 1e6,
                        )
                        if target_latency_ms is not None:
                            logger.info(
                                "Top-K budget winner: feasible=%s target=%.3f ms limit=%.3f ms "
                                "violation=%.3f ms (ratio=%.6f)",
                                bool(best_metrics.get("latency_budget_feasible", 0.0)),
                                float(best_metrics.get("latency_budget_target_ms", 0.0)),
                                float(best_metrics.get("latency_budget_limit_ms", 0.0)),
                                float(best_metrics.get("latency_budget_violation_ms", 0.0)),
                                float(best_metrics.get("latency_budget_violation_ratio", 0.0)),
                            )
            else:
                # Adaptive K with optional nucleus (top-p)
                min_unique = int(arch_cfg.top_k_min_unique) if arch_cfg.top_k_min_unique is not None else int(k_target)
                max_samples = max(min_unique, int(arch_cfg.top_k_max_samples))
                top_p = float(arch_cfg.top_k_top_p)
                t_k = float(arch_cfg.top_k_temperature) if arch_cfg.top_k_temperature is not None else float(tau_end)
                if is_main():
                    logger.info(
                        "Top-K adaptive rerank: target_unique=%d max_samples=%d top_p=%.2f temp=%.3f | weights(acc=%.3f, lat=%.3f, bops=%.3f)",
                        int(min_unique),
                        int(max_samples),
                        max(0.0, min(top_p, 1.0)),
                        t_k,
                        float(getattr(env_cfg, "acc_weight", 10.0)),
                        float(getattr(env_cfg, "lat_weight", 1.0)),
                        float(getattr(env_cfg, "bops_weight", 1.0)),
                    )
                candidates: List[Candidate] = []
                seen_keys: set[str] = set()

                def _policy_key(pol: Dict[str, Dict[str, Dict[str, str]]]) -> str:
                    # Canonicalize for dedup (sorted keys)
                    return json.dumps(pol, sort_keys=True)

                attempts = 0
                while len(candidates) < min_unique and attempts < max_samples:
                    if top_p < 1.0:
                        pol_k = arch_policy.sample_policy_nucleus(top_p=max(0.0, min(1.0, top_p)), temperature=t_k, hard=True)  # type: ignore[attr-defined]
                    else:
                        pol_k, _, _ = arch_policy.sample_policy(temperature=t_k, hard=True)
                    key = _policy_key(pol_k)
                    attempts += 1
                    if key in seen_keys:
                        continue
                    met_k = env_val.evaluate_policy_metrics(pol_k)
                    reward_k = float(met_k.get("reward", 0.0))
                    candidates.append((pol_k, reward_k, met_k))
                    seen_keys.add(key)
                    if is_main():
                        acc_k = float(met_k.get("accuracy", 0.0))
                        lat_ms_k = float(met_k.get("latency_ms", 0.0))
                        lat_ratio_k = float(met_k.get("latency_ratio", 0.0))
                        bops_ratio_k = float(met_k.get("bitops_ratio", 0.0))
                        size_mb_k = float(met_k.get("weight_size_bytes", 0.0)) / 1e6
                        logger.info(
                            "Top-K[uniq %d/%d | attempts %d] reward=%.4f | acc=%.4f | latency=%.2f ms (ratio=%.3f) | bitops_ratio=%.3f | size=%.3f MB",
                            int(len(candidates)),
                            int(min_unique),
                            int(attempts),
                            reward_k,
                            acc_k,
                            lat_ms_k,
                            lat_ratio_k,
                            bops_ratio_k,
                            size_mb_k,
                        )
                        if target_latency_ms is not None:
                            logger.info(
                                "Top-K[uniq %d/%d] budget: feasible=%s limit=%.3f ms "
                                "violation=%.3f ms (ratio=%.6f) penalty=%.4f",
                                int(len(candidates)),
                                int(min_unique),
                                bool(met_k.get("latency_budget_feasible", 0.0)),
                                float(met_k.get("latency_budget_limit_ms", 0.0)),
                                float(met_k.get("latency_budget_violation_ms", 0.0)),
                                float(met_k.get("latency_budget_violation_ratio", 0.0)),
                                float(met_k.get("latency_budget_penalty", 0.0)),
                            )

                if is_main():
                    dup = max(0, attempts - len(candidates))
                    dup_ratio = (dup / max(1, attempts)) if attempts > 0 else 0.0
                    logger.info(
                        "Top-K adaptive summary: unique=%d attempts=%d dup=%d (%.1f%%)",
                        int(len(candidates)),
                        int(attempts),
                        int(dup),
                        100.0 * dup_ratio,
                    )

                selected = _select_top_k_candidate(
                    candidates,
                    target_latency_ms=target_latency_ms,
                    tolerance_ratio=budget_tolerance_ratio,
                )
                if selected is not None:
                    best_pol, best_reward, best_metrics = selected
                    final_policy = best_pol
                    selected_final_metrics = dict(best_metrics)
                    if is_main():
                        logger.info(
                            "Top-K winner: reward=%.4f | acc=%.4f | latency=%.2f ms (ratio=%.3f) | bitops_ratio=%.3f | size=%.3f MB",
                            float(best_reward),
                            float(best_metrics.get("accuracy", 0.0)),
                            float(best_metrics.get("latency_ms", 0.0)),
                            float(best_metrics.get("latency_ratio", 0.0)),
                            float(best_metrics.get("bitops_ratio", 0.0)),
                            float(best_metrics.get("weight_size_bytes", 0.0)) / 1e6,
                        )
                        if target_latency_ms is not None:
                            logger.info(
                                "Top-K budget winner: feasible=%s target=%.3f ms limit=%.3f ms "
                                "violation=%.3f ms (ratio=%.6f)",
                                bool(best_metrics.get("latency_budget_feasible", 0.0)),
                                float(best_metrics.get("latency_budget_target_ms", 0.0)),
                                float(best_metrics.get("latency_budget_limit_ms", 0.0)),
                                float(best_metrics.get("latency_budget_violation_ms", 0.0)),
                                float(best_metrics.get("latency_budget_violation_ratio", 0.0)),
                            )

    # Keep Top-K validation winner if selected; otherwise fallback remains.
    final_metrics: Optional[Dict[str, float]] = (
        selected_final_metrics or best_policy_metrics
        if target_latency_ms is not None
        else None
    )

    if is_main() and final_policy:
        outputs_dir = Path(cfg.get("logging", {}).get("save_dir", "outputs"))
        # Env override for programmatic runs (e.g., multi-seed scripts)
        env_override = os.environ.get("AUTOQ_RUN_SAVE_DIR")
        if env_override:
            try:
                outputs_dir = Path(env_override)
            except Exception:
                pass
        outputs_dir.mkdir(parents=True, exist_ok=True)

        # Reuse existing run_dir when resuming; otherwise create a new one and save policy
        if resume_run_dir is not None and resume_run_dir.exists():
            run_dir = resume_run_dir
            logger.info("Resume: reusing run directory %s", run_dir)
        else:
            # Build informative run directory name: <model>_<backend>_<device>_seed<seed>_<timestamp>
            def _tagify(x: str) -> str:
                import re

                return re.sub(r"[^A-Za-z0-9]+", "_", x).strip("_").lower() if isinstance(x, str) else "unk"

            model_tag = _tagify(str(cfg.get("model_name", "model")))
            device_name = "cpu" if backend == "cpu" else "gpu"
            try:
                if backend == "gpu" and torch.cuda.is_available():
                    device_name = torch.cuda.get_device_name(local_rank if 'local_rank' in locals() else 0)  # type: ignore[arg-type]
                elif backend == "cpu":
                    import platform

                    device_name = platform.processor() or platform.uname().processor or "cpu"
            except Exception:
                device_name = device_name
            dev_tag = _tagify(device_name)
            # Seed tag: prefer global seed, fallback to evaluation.seed
            seed_val: Optional[int] = None
            try:
                seed_val = int(seed) if isinstance(seed, int) else None  # type: ignore[arg-type]
            except Exception:
                seed_val = None
            try:
                if seed_val is None and isinstance(evaluator_cfg.get("seed"), int):
                    seed_val = int(evaluator_cfg.get("seed"))
            except Exception:
                pass
            # Final fallback: use eval_settings.seed (already resolved with defaults)
            try:
                if seed_val is None and hasattr(eval_settings, "seed"):
                    seed_val = int(getattr(eval_settings, "seed"))
            except Exception:
                pass
            seed_tag = f"seed{seed_val}" if isinstance(seed_val, int) else "seedunk"
            # Timestamp
            ts_tag = time.strftime("%Y%m%d_%H%M%S")
            stem = f"{model_tag}_{backend}_{dev_tag}_{seed_tag}_{ts_tag}"
            #run_dir = outputs_dir / stem
            run_dir = outputs_dir
            run_dir.mkdir(parents=True, exist_ok=True)

        # Save the policy for both fresh and resumed searches.  Otherwise a
        # resumed run can emit new metrics while leaving the old policy in
        # place, which downstream provenance auditing must reject.
        policy_path = run_dir / "layer_bits.json"
        policy_path.write_text(json.dumps(final_policy, indent=2))
        logger.info("Saved best policy to %s", policy_path)
        # Also mirror to outputs/policies/<family>/<model>/<backend>_autoquant.json
        try:
            fam = config_path.parent.name
            mdl_full = config_path.stem
            mdl = mdl_full[len(fam) + 1 :] if mdl_full.startswith(f"{fam}_") else mdl_full
            policies_root = Path("outputs") / "policies" / fam / mdl
            policies_root.mkdir(parents=True, exist_ok=True)
            variant_path = policies_root / f"{backend}_autoquant.json"
            variant_path.write_text(json.dumps(final_policy, indent=2))
            logger.info("Mirrored policy to %s", variant_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to mirror policy to outputs/policies: %s", exc)

        # Prepare CSV content and save under run dir
        # CSV header mirrors log fields plus size
        header = (
            "update,reward,accuracy,acc_diff,latency_ms,latency_ratio,bitops_ratio,bitops,weight_size_mb,"
            "latency_budget_enabled,latency_budget_target_ms,latency_budget_limit_ms,"
            "latency_budget_tolerance_ratio,latency_budget_feasible,latency_budget_violation_ms,"
            "latency_budget_violation_ratio,latency_budget_penalty\n"
        )
        lines = [header]
        for row in history:
            weight_size_mb = 0.0
            if isinstance(row.get("weight_size_bytes"), float):
                weight_size_mb = row.get("weight_size_bytes", 0.0) / 1e6
            acc_diff_val = float(row.get("acc_diff", 0.0))
            latency_ratio = float(row.get("latency_ratio", 0.0))
            bitops_ratio = float(row.get("bitops_ratio", 0.0))
            bitops_total = float(row.get("bitops_total", row.get("bitops", 0.0)))
            budget_enabled = float(row.get("latency_budget_enabled", 0.0))
            budget_target_ms = float(row.get("latency_budget_target_ms", 0.0))
            budget_limit_ms = float(row.get("latency_budget_limit_ms", 0.0))
            budget_tolerance = float(row.get("latency_budget_tolerance_ratio", 0.0))
            budget_feasible = float(row.get("latency_budget_feasible", 1.0))
            budget_violation_ms = float(row.get("latency_budget_violation_ms", 0.0))
            budget_violation_ratio = float(row.get("latency_budget_violation_ratio", 0.0))
            budget_penalty = float(row.get("latency_budget_penalty", 0.0))
            lines.append(
                f"{int(row['update'])},{row['reward']:.6f},{row['accuracy']:.6f},{acc_diff_val:.6f},"
                f"{row['latency_ms']:.6f},{latency_ratio:.6f},{bitops_ratio:.6f},{bitops_total:.6e},"
                f"{weight_size_mb:.6f},{budget_enabled:.0f},{budget_target_ms:.6f},{budget_limit_ms:.6f},"
                f"{budget_tolerance:.6f},{budget_feasible:.0f},{budget_violation_ms:.6f},"
                f"{budget_violation_ratio:.6f},{budget_penalty:.6f}\n"
            )
        if history:
            results_path = run_dir / "results.csv"
            results_path.write_text("".join(lines), encoding="utf-8")
            logger.info("Wrote training trace to %s", results_path)

        metrics_dir = run_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)

        if policy_export is not None and is_main():
            try:
                export_state: Dict[str, Any] = {"model_type": "arch_gumbel"}
                try:
                    export_state["arch_logits"] = arch_policy.state_dict()  # type: ignore[name-defined]
                except Exception:
                    export_state["arch_logits"] = {}
                policy_export.parent.mkdir(parents=True, exist_ok=True)
                torch.save(export_state, policy_export)
                logger.info("Saved architecture parameters to %s", policy_export)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to export architecture parameters to %s: %s", policy_export, exc)

        if final_metrics:
            predicted_latency_ms = float(
                final_metrics.get(
                    "predicted_latency_ms",
                    final_metrics.get("latency_ms", 0.0),
                )
            )
            measured_latency = final_metrics.get("measured_latency_ms")
            logger.info(
                "Selected final metrics - accuracy: %.4f, predicted latency: %.2f ms, "
                "budget feasible: %s, violation: %.3f ms",
                float(final_metrics.get("accuracy", 0.0)),
                predicted_latency_ms,
                bool(final_metrics.get("latency_budget_feasible", 0.0)),
                float(final_metrics.get("latency_budget_violation_ms", 0.0)),
            )
            search_metrics_path = metrics_dir / "search_metrics.json"
            payload = {
                "accuracy": float(final_metrics.get("accuracy", 0.0)),
                "predicted_latency_ms": predicted_latency_ms,
                "weight_size_bytes": float(final_metrics.get("weight_size_bytes", 0.0)),
                "reward": float(final_metrics.get("reward", 0.0)),
                "latency_budget_enabled": bool(final_metrics.get("latency_budget_enabled", 0.0)),
                "latency_budget_target_ms": float(final_metrics.get("latency_budget_target_ms", 0.0)),
                "latency_budget_limit_ms": float(final_metrics.get("latency_budget_limit_ms", 0.0)),
                "latency_budget_tolerance_ratio": float(
                    final_metrics.get("latency_budget_tolerance_ratio", 0.0)
                ),
                "latency_budget_feasible": bool(final_metrics.get("latency_budget_feasible", 0.0)),
                "latency_budget_violation_ms": float(
                    final_metrics.get("latency_budget_violation_ms", 0.0)
                ),
                "latency_budget_violation_ratio": float(
                    final_metrics.get("latency_budget_violation_ratio", 0.0)
                ),
                "latency_budget_penalty": float(final_metrics.get("latency_budget_penalty", 0.0)),
            }
            if measured_latency is not None:
                payload["measured_latency_ms"] = float(measured_latency)
            if isinstance(spark_contract, dict):
                budget_contract = spark_contract.get("budget")
                if not isinstance(budget_contract, dict):
                    raise RuntimeError("Spark search metrics require a budget contract")
                route_audit_raw = spark_contract.get("lut_route_audit_path")
                if not isinstance(route_audit_raw, str) or not route_audit_raw:
                    raise RuntimeError("Spark search metrics require a LUT route audit path")
                route_audit_path = Path(route_audit_raw)
                if not route_audit_path.is_file():
                    raise RuntimeError(
                        f"Spark LUT route audit is missing: {route_audit_path}"
                    )
                mode_counts = validate_paired_policy(final_policy)
                point = str(budget_contract.get("point") or "")
                model_id = str(spark_contract.get("model_id") or "")
                payload.update(
                    {
                        "schema": "autoquant.spark_search_metrics.v1",
                        "status": (
                            "pass"
                            if bool(payload["latency_budget_feasible"])
                            else "fail"
                        ),
                        "task_id": f"{model_id}:{point}",
                        "model_id": model_id,
                        "point": point,
                        "search_seed": int(seed),
                        "deterministic": True,
                        "mode_counts": mode_counts,
                        "policy_target_count": sum(mode_counts.values()),
                        "provenance": {
                            "search_config_sha256": _sha256_file(config_path),
                            "policy_sha256": _sha256_file(policy_path),
                            "lut_sha256": _sha256_file(lut_path),
                            "lut_route_audit_sha256": _sha256_file(
                                route_audit_path
                            ),
                        },
                    }
                )
            search_metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Saved search metrics to %s", search_metrics_path)
        else:
            if is_main():
                # When resuming and full eval summary exists, skip measuring latency too.
                eval_summary_path = metrics_dir / "evaluation_summary.json"
                if resume_run_dir is not None and eval_summary_path.is_file():
                    logger.info("Resume: evaluation summary present — skipping measured latency.")
                elif use_real and evaluator is not None:
                    measured_latency = evaluator.measure_latency_ms(final_policy, warmup=2, runs=5)
                    logger.info("Measured latency for best policy: %.3f ms", measured_latency)
                else:
                    logger.info("Measured latency skipped (toy evaluator)")

    elif is_main():
        # Fallback: persist a usable policy even if best not determined
        outputs_dir = Path(cfg.get("logging", {}).get("save_dir", "outputs"))
        env_override = os.environ.get("AUTOQ_RUN_SAVE_DIR")
        if env_override:
            try:
                outputs_dir = Path(env_override)
            except Exception:
                pass
        outputs_dir.mkdir(parents=True, exist_ok=True)
        run_dir = resume_run_dir if (resume_run_dir is not None and resume_run_dir.exists()) else outputs_dir
        try:
            fallback_policy = {}
            try:
                # Best effort: use last partial policy from env if any; else baseline
                fallback_policy = env.partial_policy()  # type: ignore[attr-defined]
            except Exception:
                fallback_policy = {}
            if not fallback_policy:
                # Construct baseline policy identical to initialization path
                for spec in tensor_specs:
                    base_a = (
                        "a32"
                        if spec.precision_pairs is not None
                        else ("a16" if backend == "gpu" else "a32")
                    )
                    fallback_policy.setdefault(spec.layer, {})[spec.module] = {"w": "fp32", "a": base_a}
            policy_path = run_dir / "layer_bits.json"
            policy_path.write_text(json.dumps(fallback_policy, indent=2), encoding="utf-8")
            logger.warning("No best policy found — wrote fallback policy to %s", policy_path)
            # Mirror fallback as well
            try:
                fam = config_path.parent.name
                mdl_full = config_path.stem
                mdl = mdl_full[len(fam) + 1 :] if mdl_full.startswith(f"{fam}_") else mdl_full
                policies_root = Path("outputs") / "policies" / fam / mdl
                policies_root.mkdir(parents=True, exist_ok=True)
                variant_path = policies_root / f"{backend}_autoquant.json"
                variant_path.write_text(json.dumps(fallback_policy, indent=2))
                logger.info("Mirrored fallback policy to %s", variant_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to mirror fallback policy to outputs/policies: %s", exc)
        except Exception as exc:
            logger.warning("Training finished without a valid policy export (and failed to write fallback): %s", exc)

    # Cleanup DDP
    if ddp_enabled:
        # Ensure all ranks exit the training routine together so torchrun can tear down cleanly.
        if dist.is_available() and dist.is_initialized():
            if is_main():
                logger.info("DDP cleanup: waiting for all ranks before shutdown.")
            try:
                if ddp_backend == "nccl" and torch.cuda.is_available():
                    dist.barrier(device_ids=[local_rank])
                else:
                    dist.barrier()
                if is_main():
                    logger.info("DDP cleanup: barrier passed.")
            except Exception as exc:  # noqa: BLE001
                logger.warning("DDP cleanup barrier failed: %s", exc)
        try:
            dist.destroy_process_group()
            if is_main():
                logger.info("DDP cleanup: process group destroyed.")
        except Exception:  # noqa: BLE001
            pass

    if is_main():
        logger.info("run_training() completed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoQuant PPO + Lagrangian training loop")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/autoq_config.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument("--backend", type=str, default="gpu", choices=["gpu", "cpu"], help="Target backend")
    parser.add_argument(
        "--policy-init",
        type=Path,
        default=None,
        help="Optional path to load initial policy/value weights (torch.save bundle).",
    )
    parser.add_argument(
        "--policy-export",
        type=Path,
        default=None,
        help="Optional path to save final policy/value weights.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="(Deprecated) No-op: full evaluation is no longer run here.",
    )
    args = parser.parse_args()

    if not args.config.exists():
        raise FileNotFoundError(f"Config not found: {args.config}")

    run_training(
        args.config,
        backend=args.backend,
        policy_init=args.policy_init,
        policy_export=args.policy_export,
    )
    get_logger("train_search").info("main() exiting.")


if __name__ == "__main__":
    main()
