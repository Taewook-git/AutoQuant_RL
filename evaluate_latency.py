"""Evaluate predicted latency against measured inference time."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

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
    os.environ.setdefault("UCX_ERROR_SIGNALS", "")

from calibration import CalibrationConfig
from latency_predictor import LatencyPredictor, PredictorConfig
from precision_modes import (
    GPU_PAIRED_PRECISION_PAIRS,
    get_precision_mode_for_pair,
    validate_paired_policy,
)
from quant_wrappers import configure_paired_precision_math
from utils.logger import get_logger
from utils.policy_evaluator import EvaluationSettings


LATENCY_PROFILE_SCHEMA = "autoquant.latency-profile.v1"


def _load_real_evaluator_types() -> tuple[Any, Any]:
    """Import optional Transformers-backed evaluator types only when running."""

    from utils.real_model_evaluator import RealModelConfig, RealModelEvaluator

    return RealModelConfig, RealModelEvaluator


def _load_config(config_path: Path) -> Dict[str, Any]:
    import yaml  # type: ignore

    with config_path.open("r") as f:
        return yaml.safe_load(f)


def _load_evaluation_settings(cfg: Dict[str, Any]) -> EvaluationSettings:
    evaluator_cfg = cfg.get("evaluation", {})
    calib_cfg = evaluator_cfg.get("calibration", {})
    calibration = CalibrationConfig(
        method=calib_cfg.get("method", "percentile"),
        percentile=float(calib_cfg.get("percentile", 99.9)),
    )
    return EvaluationSettings(
        hidden_size=int(evaluator_cfg.get("hidden_size", 768)),
        ffn_hidden=int(evaluator_cfg.get("ffn_hidden", 3072)),
        num_classes=int(evaluator_cfg.get("num_classes", 16)),
        seq_len=int(evaluator_cfg.get("seq_len", 128)),
        calibration_samples=int(evaluator_cfg.get("calibration_samples", 64)),
        eval_samples=int(evaluator_cfg.get("eval_samples", 128)),
        seed=int(evaluator_cfg.get("seed", 7)),
        calibration=calibration,
    )


def _build_metadata(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    metadata: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for spec in cfg.get("tensor_specs", []):
        layer = spec["layer"]
        module = spec["module"]
        metadata.setdefault(layer, {})[module] = {
            "op": spec.get("op", module),
            "shape": spec.get("shape", []),
            "gemm": spec.get("gemm", []),
        }
    return metadata


def _policy_sha256(policy_path: Path) -> str:
    digest = hashlib.sha256()
    with policy_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _precision_mode_summary(
    policy: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    paired_precision: bool,
) -> Dict[str, Any]:
    """Infer a canonical uniform mode or ``mixed`` from the complete policy."""

    if paired_precision:
        counts = validate_paired_policy(policy)
    else:
        counts: Dict[str, int] = {}
        for layer, modules in policy.items():
            if not isinstance(modules, Mapping):
                raise TypeError(f"Policy layer {layer!r} must map module names to precision entries")
            for module, entry in modules.items():
                if not isinstance(entry, Mapping):
                    raise TypeError(f"Policy entry {layer}/{module} must be a mapping")
                if "w" not in entry or "a" not in entry:
                    raise ValueError(f"Policy entry {layer}/{module} must contain both 'w' and 'a'")
                weight = str(entry["w"]).strip().lower()
                activation = str(entry["a"]).strip().lower()
                try:
                    key = get_precision_mode_for_pair(weight, activation).key
                except ValueError:
                    key = f"{weight}_{activation}"
                counts[key] = counts.get(key, 0) + 1

    nonzero_counts = {key: int(count) for key, count in counts.items() if int(count) > 0}
    if not nonzero_counts:
        raise ValueError("Policy contains no precision entries")
    uniform = len(nonzero_counts) == 1
    return {
        "mode": next(iter(nonzero_counts)) if uniform else "mixed",
        "kind": "uniform" if uniform else "mixed",
        "counts": nonzero_counts,
    }


def _configure_paired_precision(backend: str) -> Dict[str, Any]:
    """Enable fail-closed paired math before model construction."""

    if backend != "gpu":
        raise ValueError("--paired-precision requires --backend gpu")
    os.environ["AUTOQ_PAIRED_PRECISION"] = "1"
    os.environ["AUTOQ_MIN_COVERAGE"] = "1.0"
    os.environ["AUTOQ_FORCE_BNB"] = "0"
    os.environ["AUTOQ_REAL_BATCH"] = "16"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    return configure_paired_precision_math()


def _normalize_latency_components(components: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    required = "joint_ms"
    if required not in components:
        raise RuntimeError(f"Latency component profile is missing {required!r}")

    normalized: Dict[str, Optional[float]] = {
        "text": float(components["text_ms"]) if components.get("text_ms") is not None else None,
        "image": float(components["image_ms"]) if components.get("image_ms") is not None else None,
        "joint": float(components["joint_ms"]),
    }
    finite_values = [value for value in normalized.values() if value is not None]
    if not finite_values or any(not math.isfinite(value) or value < 0.0 for value in finite_values):
        raise RuntimeError(f"Invalid latency component profile: {dict(components)!r}")

    tower_values = [value for key, value in normalized.items() if key != "joint" and value is not None]
    if not tower_values:
        raise RuntimeError("Latency component profile contains no timed tower")
    expected_joint = sum(tower_values)
    if not math.isclose(
        float(normalized["joint"]),
        expected_joint,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise RuntimeError(
            "joint_ms must equal the sum of the fixed-batch text/image components: "
            f"joint={normalized['joint']} components={expected_joint}"
        )
    return normalized


def _write_profile_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate latency prediction and/or profile measured latency for a policy")
    parser.add_argument("--policy", type=Path, required=True, help="Path to layer_bits.json")
    parser.add_argument("--backend", type=str, default="gpu", choices=["gpu", "cpu"], help="Target backend")
    parser.add_argument(
        "--lut",
        type=Path,
        default=None,
        help="LUT override; defaults to latency_lut.<backend> from --config.",
    )
    parser.add_argument("--config", type=Path, default=Path("config/autoq_config.yaml"), help="Project config path")
    parser.add_argument("--mode", type=str, default="compare", choices=["compare", "profile"], help="compare = predicted vs measured; profile = measure only")
    parser.add_argument("--warmup", type=int, default=None, help="Override warmup iterations for measurement")
    parser.add_argument("--repeats", type=int, default=None, help="Override repeats for measurement")
    parser.add_argument(
        "--workload",
        type=str,
        default=None,
        choices=["bert", "vit", "clip_text", "clip_vision", "clip_joint"],
        help="Workload override; defaults to evaluation.workload from --config.",
    )
    parser.add_argument("--model-name", type=str, default=None, help="Optional pretrained model identifier")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override (paired protocol: 16)")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length override for text workloads")
    parser.add_argument("--image-size", type=int, default=None, help="Image resolution override for vision workloads")
    parser.add_argument("--calibration-samples", type=int, default=None, help="Calibration sample count for real models")
    parser.add_argument("--eval-samples", type=int, default=None, help="Evaluation sample count for real models")
    parser.add_argument("--device", type=str, default=None, help="Optional device override, e.g. cuda:0 or cpu")
    parser.add_argument(
        "--dataset-type",
        type=str,
        default=None,
        choices=["text_file", "image_folder", "karpathy"],
        help="Dataset type override.",
    )
    parser.add_argument("--dataset-path", type=Path, default=None, help="Path to dataset (file or folder)")
    parser.add_argument("--dataset-type-text", type=str, default=None, help="Joint text dataset type override")
    parser.add_argument("--dataset-path-text", type=Path, default=None, help="Joint text dataset path override")
    parser.add_argument("--dataset-type-image", type=str, default=None, help="Joint image dataset type override")
    parser.add_argument("--dataset-path-image", type=Path, default=None, help="Joint image dataset path override")
    parser.add_argument("--dataset-karpathy-json", type=Path, default=None, help="Karpathy JSON override")
    parser.add_argument("--dataset-images-root", type=Path, default=None, help="Karpathy images root override")
    parser.add_argument("--dataset-split", type=str, default=None, help="Dataset split override")
    parser.add_argument("--text-field", type=str, default=None, help="Field name for jsonl text_file")
    parser.add_argument("--text-max-length", type=int, default=None, help="Tokenizer max_length override (BERT/CLIP)")
    parser.add_argument("--image-resize", type=int, default=None, help="Resize shortest edge before processor")
    parser.add_argument("--image-center-crop", type=int, default=None, help="Center crop size (square) before processor")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override evaluation.amp (forced off for paired precision).",
    )
    parser.add_argument(
        "--paired-precision",
        action="store_true",
        help=(
            "Require exact W32A32/W16A16/FP8-E4M3/NVFP4-E2M1 routes, "
            "disable TF32 and forbid bitsandbytes fallback."
        ),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write a machine-readable fixed-batch latency profile.",
    )
    args = parser.parse_args(argv)

    if args.warmup is not None and args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.repeats is not None and args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.paired_precision and args.backend != "gpu":
        parser.error("--paired-precision requires --backend gpu")
    if args.paired_precision and args.batch_size is not None and args.batch_size != 16:
        parser.error("--paired-precision requires the fixed protocol --batch-size 16")

    paired_math: Optional[Dict[str, Any]] = None
    if args.paired_precision:
        paired_math = _configure_paired_precision(args.backend)

    logger = get_logger("evaluate_latency")
    policy: Dict[str, Any] = json.loads(args.policy.read_text())
    precision = _precision_mode_summary(
        policy,
        paired_precision=bool(args.paired_precision),
    )
    cfg = _load_config(args.config)
    evaluator_cfg = cfg.get("evaluation", {})
    if not isinstance(evaluator_cfg, dict):
        raise ValueError("evaluation config must be a mapping")
    workload = str(
        args.workload
        if args.workload is not None
        else evaluator_cfg.get("workload", "clip_text")
    )
    if workload not in {"bert", "vit", "clip_text", "clip_vision", "clip_joint"}:
        raise ValueError(f"Unsupported evaluation workload: {workload!r}")
    model_name = str(
        args.model_name
        if args.model_name is not None
        else evaluator_cfg.get("model_name", "")
    )
    batch_size = (
        16
        if args.paired_precision
        else int(
            args.batch_size
            if args.batch_size is not None
            else evaluator_cfg.get("batch_size", 16)
        )
    )
    seq_len = int(
        args.seq_len
        if args.seq_len is not None
        else evaluator_cfg.get("seq_len", 128)
    )
    image_size = int(
        args.image_size
        if args.image_size is not None
        else evaluator_cfg.get("image_size", 224)
    )
    if batch_size <= 0 or seq_len <= 0 or image_size <= 0:
        raise ValueError("batch_size, seq_len, and image_size must be positive")
    latency_lut_cfg = cfg.get("latency_lut", {})
    if not isinstance(latency_lut_cfg, dict):
        raise ValueError("latency_lut config must be a mapping")
    configured_lut = latency_lut_cfg.get(args.backend)
    lut_path = (
        args.lut
        if args.lut is not None
        else Path(configured_lut)
        if configured_lut not in {None, ""}
        else Path(
            "latency_lut/luts/gpu_bnb.json"
            if args.backend == "gpu"
            else "latency_lut/luts/cpu_openvino.json"
        )
    )
    strict_lut_missing = bool(
        args.paired_precision
        or cfg.get("latency", {}).get("strict_missing", False)
    )
    # Optional predictor calibration
    predictor_cfg = cfg.get("predictor", {}) if isinstance(cfg, dict) else {}
    calib_cfg = predictor_cfg.get("calibration", {}) if isinstance(predictor_cfg, dict) else {}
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
            backend=args.backend,
            lut_path=lut_path,
            strict_missing=strict_lut_missing,
            calibration_enabled=calibration_enabled,
            calibration_source_csv=calibration_source_csv,
            calibration_method_label=calibration_method_label,
            calibration_a=calibration_a,
            calibration_b=calibration_b,
            calibration_mode_scales=calibration_mode_scales,
            legal_precision_pairs=(
                GPU_PAIRED_PRECISION_PAIRS if args.paired_precision else None
            ),
        )
    )
    eval_settings = _load_evaluation_settings(cfg)

    calibration_samples = (
        int(args.calibration_samples)
        if args.calibration_samples is not None
        else eval_settings.calibration_samples
    )
    eval_samples = (
        int(args.eval_samples)
        if args.eval_samples is not None
        else eval_settings.eval_samples
    )
    if calibration_samples <= 0 or eval_samples <= 0:
        raise ValueError("calibration_samples and eval_samples must be positive")

    def config_or_cli_path(cli_value: Optional[Path], key: str) -> Optional[Path]:
        value = cli_value if cli_value is not None else evaluator_cfg.get(key)
        return Path(value) if value not in {None, ""} else None

    def config_or_cli_string(cli_value: Optional[str], key: str) -> Optional[str]:
        value = cli_value if cli_value is not None else evaluator_cfg.get(key)
        return str(value) if value not in {None, ""} else None

    amp = (
        False
        if args.paired_precision
        else bool(args.amp if args.amp is not None else evaluator_cfg.get("amp", False))
    )
    real_model_config_type, real_model_evaluator_type = _load_real_evaluator_types()
    real_cfg = real_model_config_type(
        workload=workload,
        model_name=model_name,
        batch_size=batch_size,
        seq_len=seq_len,
        image_size=image_size,
        calibration_samples=calibration_samples,
        eval_samples=eval_samples,
        seed=eval_settings.seed,
        calibration=eval_settings.calibration,
        device_override=config_or_cli_string(args.device, "device"),
        dataset_type=config_or_cli_string(args.dataset_type, "dataset_type"),
        dataset_path=config_or_cli_path(args.dataset_path, "dataset_path"),
        dataset_type_text=config_or_cli_string(args.dataset_type_text, "dataset_type_text"),
        dataset_path_text=config_or_cli_path(args.dataset_path_text, "dataset_path_text"),
        dataset_type_image=config_or_cli_string(args.dataset_type_image, "dataset_type_image"),
        dataset_path_image=config_or_cli_path(args.dataset_path_image, "dataset_path_image"),
        dataset_karpathy_json=config_or_cli_path(
            args.dataset_karpathy_json,
            "dataset_karpathy_json",
        ),
        dataset_images_root=config_or_cli_path(
            args.dataset_images_root,
            "dataset_images_root",
        ),
        dataset_split=config_or_cli_string(args.dataset_split, "dataset_split"),
        text_field=config_or_cli_string(args.text_field, "text_field"),
        text_max_length=int(
            args.text_max_length
            if args.text_max_length is not None
            else evaluator_cfg["text_max_length"]
        )
        if args.text_max_length is not None or evaluator_cfg.get("text_max_length") is not None
        else None,
        image_resize=int(
            args.image_resize
            if args.image_resize is not None
            else evaluator_cfg["image_resize"]
        )
        if args.image_resize is not None or evaluator_cfg.get("image_resize") is not None
        else None,
        image_center_crop=int(
            args.image_center_crop
            if args.image_center_crop is not None
            else evaluator_cfg["image_center_crop"]
        )
        if args.image_center_crop is not None
        or evaluator_cfg.get("image_center_crop") is not None
        else None,
        amp=amp,
    )
    real_evaluator = real_model_evaluator_type(backend=args.backend, cfg=real_cfg)
    metadata = real_evaluator.metadata()
    predicted_ms = float(predictor.predict_latency_ms(policy, metadata=metadata))
    warmup = args.warmup if args.warmup is not None else 2
    repeats = args.repeats if args.repeats is not None else 5
    accuracy = (
        float(real_evaluator.evaluate_accuracy(policy))
        if args.mode == "compare"
        else None
    )
    raw_components = real_evaluator.measure_latency_components_ms(
        policy,
        warmup=int(warmup),
        runs=int(repeats),
    )
    latency_ms = _normalize_latency_components(raw_components)
    measured_ms = float(latency_ms["joint"])
    fixed_batch_sizes = {
        str(key): int(value)
        for key, value in real_evaluator.latency_profile_batch_sizes().items()
    }
    if not fixed_batch_sizes or any(value <= 0 for value in fixed_batch_sizes.values()):
        raise RuntimeError(
            f"Latency profiler did not report valid fixed batch sizes: {fixed_batch_sizes!r}"
        )
    if args.paired_precision and any(value != 16 for value in fixed_batch_sizes.values()):
        raise RuntimeError(
            "Paired precision profiling requires an actual fixed batch size of 16 "
            f"for every timed tower, found {fixed_batch_sizes!r}"
        )
    route_audit = real_evaluator.latency_route_audit()
    if not isinstance(route_audit, dict):
        raise RuntimeError("Latency profiler returned a non-mapping route audit")
    if args.paired_precision and route_audit.get("status") != "pass":
        errors = "; ".join(str(error) for error in route_audit.get("errors", [])[:8])
        raise RuntimeError(f"Paired precision route audit failed: {errors or 'unknown route error'}")
    workload_label = workload

    logger.info("[%s] Predicted latency: %.3f ms", workload_label, predicted_ms)
    logger.info(
        "[%s] Measured fixed-batch latency: %.3f ms "
        "(text=%s, image=%s, warmup=%d, repeats=%d)",
        workload_label,
        measured_ms,
        f"{latency_ms['text']:.3f}" if latency_ms["text"] is not None else "n/a",
        f"{latency_ms['image']:.3f}" if latency_ms["image"] is not None else "n/a",
        warmup,
        repeats,
    )
    if accuracy is not None:
        logger.info("[%s] Consistency metric: %.3f", workload_label, accuracy)

    if args.json_out is not None:
        payload: Dict[str, Any] = {
            "schema": LATENCY_PROFILE_SCHEMA,
            "mode": args.mode,
            "model": {
                "name": str(real_evaluator.model_name),
                "workload": str(real_evaluator.workload),
                "backend": str(args.backend),
                "device": str(real_evaluator.device),
            },
            "policy": {
                "path": str(args.policy.resolve()),
                "sha256": _policy_sha256(args.policy),
            },
            "policy_sha256": _policy_sha256(args.policy),
            "lut": {
                "path": str(lut_path.resolve()),
                "sha256": _policy_sha256(lut_path),
            },
            "paired_precision": bool(args.paired_precision),
            "precision_mode": precision["mode"],
            "precision_mode_kind": precision["kind"],
            "precision_mode_counts": precision["counts"],
            "predicted_latency_ms": predicted_ms,
            "latency_ms": latency_ms,
            "joint_latency_ms": measured_ms,
            "fixed_batch_size": fixed_batch_sizes,
            "warmup": int(warmup),
            "repeats": int(repeats),
            "route_audit": route_audit,
        }
        if paired_math is not None:
            payload["paired_math"] = paired_math
        if accuracy is not None:
            payload["accuracy"] = accuracy
        _write_profile_json(args.json_out, payload)
        logger.info("Wrote latency profile JSON: %s", args.json_out)


if __name__ == "__main__":
    main()
