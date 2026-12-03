from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping


FAILURE_KEYS = frozenset({"error", "skipped"})
SUMMARY_SECTIONS = ("zero_shot", "few_shot", "retrieval", "robustness")
ZERO_SHOT_SAMPLE_COUNTS = {
    "imagenet1k": 50_000,
    "imagenet_v2:matched-frequency": 10_000,
    "imagenet_v2:top-images": 10_000,
    "imagenet_v2:threshold-0.7": 10_000,
}
RETRIEVAL_SAMPLE_COUNTS = {
    "coco_retrieval": {"num_images": 5_000, "num_texts": 25_000},
    "flickr30k_retrieval": {"num_images": 1_000, "num_texts": 5_000},
}
ROBUSTNESS_DATASETS = (
    "imagenet_v2:matched-frequency",
    "imagenet_v2:top-images",
    "imagenet_v2:threshold-0.7",
)

# Backward-compatible names used by the CPU cleanup tooling.  The canonical
# dataset contract is backend independent.
CPU_ZERO_SHOT_SAMPLE_COUNTS = ZERO_SHOT_SAMPLE_COUNTS
CPU_RETRIEVAL_DATASETS = tuple(RETRIEVAL_SAMPLE_COUNTS)
CPU_ROBUSTNESS_DATASETS = ROBUSTNESS_DATASETS


def _path_label(path: tuple[str, ...]) -> str:
    return ".".join(path) if path else "<root>"


def find_failure_markers(value: Any, path: tuple[str, ...] = ()) -> list[str]:
    """Return dotted paths for nested ``error``/``skipped`` summary markers."""
    failures: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = path + (str(key),)
            if str(key).strip().lower() in FAILURE_KEYS:
                failures.append(f"{_path_label(child_path)}={child!r}")
                continue
            failures.extend(find_failure_markers(child, child_path))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            failures.extend(find_failure_markers(child, path + (str(index),)))
    return failures


def validate_summary_payload(payload: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return ["summary root is not a mapping"]
    errors.extend(find_failure_markers(payload))
    for section in SUMMARY_SECTIONS:
        value = payload.get(section)
        if not isinstance(value, Mapping):
            errors.append(f"{section} is missing or is not a mapping")
    if not any(
        isinstance(payload.get(section), Mapping) and bool(payload.get(section))
        for section in ("zero_shot", "few_shot", "retrieval")
    ):
        errors.append("summary contains no completed evaluation dataset")
    return errors


def load_summary(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if not path.is_file():
        return None, [f"summary file is missing: {path}"]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"summary is unreadable: {exc}"]
    errors = validate_summary_payload(payload)
    if errors:
        return payload if isinstance(payload, dict) else None, errors
    return dict(payload), []


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_metric(
    metrics: Any,
    metric: str,
    path: str,
    errors: list[str],
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if not isinstance(metrics, Mapping):
        errors.append(f"{path} is missing or is not a mapping")
        return None
    value = metrics.get(metric)
    if not _finite_number(value):
        errors.append(f"{path}.{metric} is missing or non-finite: {value!r}")
        return None
    numeric = float(value)
    if minimum is not None and numeric < minimum:
        errors.append(f"{path}.{metric}={numeric} is below {minimum}")
    if maximum is not None and numeric > maximum:
        errors.append(f"{path}.{metric}={numeric} is above {maximum}")
    return numeric


def _validate_complete_summary(
    payload: Any,
    *,
    require_retrieval_counts: bool,
    require_robustness_consistency: bool,
) -> list[str]:
    errors = validate_summary_payload(payload)
    if not isinstance(payload, Mapping):
        return errors

    zero_shot = payload.get("zero_shot")
    if not isinstance(zero_shot, Mapping):
        errors.append("zero_shot is missing or is not a mapping")
    else:
        for dataset, expected_samples in ZERO_SHOT_SAMPLE_COUNTS.items():
            metrics = zero_shot.get(dataset)
            path = f"zero_shot.{dataset}"
            _require_metric(metrics, "top1", path, errors, minimum=0.0, maximum=1.0)
            _require_metric(metrics, "top5", path, errors, minimum=0.0, maximum=1.0)
            if isinstance(metrics, Mapping):
                actual_samples = metrics.get("total_samples")
                if actual_samples != expected_samples:
                    errors.append(
                        f"{path}.total_samples={actual_samples!r}, expected {expected_samples}"
                    )

    retrieval = payload.get("retrieval")
    if not isinstance(retrieval, Mapping):
        errors.append("retrieval is missing or is not a mapping")
    else:
        for dataset, expected_counts in RETRIEVAL_SAMPLE_COUNTS.items():
            metrics = retrieval.get(dataset)
            path = f"retrieval.{dataset}"
            for direction in ("i2t", "t2i"):
                previous: float | None = None
                for rank in (1, 5, 10):
                    metric = f"{direction}@{rank}"
                    value = _require_metric(metrics, metric, path, errors, minimum=0.0, maximum=1.0)
                    if value is not None and previous is not None and value + 1e-12 < previous:
                        errors.append(f"{path}.{metric}={value} is below the previous recall {previous}")
                    if value is not None:
                        previous = value
            if require_retrieval_counts and isinstance(metrics, Mapping):
                for field, expected_count in expected_counts.items():
                    actual_count = metrics.get(field)
                    if (
                        not isinstance(actual_count, int)
                        or isinstance(actual_count, bool)
                        or actual_count != expected_count
                    ):
                        errors.append(
                            f"{path}.{field}={actual_count!r}, expected {expected_count}"
                        )

    robustness = payload.get("robustness")
    if not isinstance(robustness, Mapping):
        errors.append("robustness is missing or is not a mapping")
    else:
        baseline_top1: float | None = None
        if isinstance(zero_shot, Mapping):
            baseline_metrics = zero_shot.get("imagenet1k")
            if isinstance(baseline_metrics, Mapping) and _finite_number(
                baseline_metrics.get("top1")
            ):
                baseline_top1 = float(baseline_metrics["top1"])
        for dataset in ROBUSTNESS_DATASETS:
            metrics = robustness.get(dataset)
            path = f"robustness.{dataset}"
            delta_top1 = _require_metric(
                metrics, "delta_top1", path, errors, minimum=-1.0, maximum=1.0
            )
            recorded_baseline = _require_metric(
                metrics, "baseline_top1", path, errors, minimum=0.0, maximum=1.0
            )
            if not require_robustness_consistency:
                continue
            shifted_top1 = _require_metric(
                metrics, "top1", path, errors, minimum=0.0, maximum=1.0
            )
            zero_shot_top1: float | None = None
            if isinstance(zero_shot, Mapping):
                shifted_metrics = zero_shot.get(dataset)
                if isinstance(shifted_metrics, Mapping) and _finite_number(
                    shifted_metrics.get("top1")
                ):
                    zero_shot_top1 = float(shifted_metrics["top1"])
            if shifted_top1 is not None and zero_shot_top1 is not None and not math.isclose(
                shifted_top1, zero_shot_top1, rel_tol=0.0, abs_tol=1.0e-12
            ):
                errors.append(
                    f"{path}.top1={shifted_top1} differs from zero_shot.{dataset}.top1="
                    f"{zero_shot_top1}"
                )
            if (
                recorded_baseline is not None
                and baseline_top1 is not None
                and not math.isclose(
                    recorded_baseline,
                    baseline_top1,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
            ):
                errors.append(
                    f"{path}.baseline_top1={recorded_baseline} differs from "
                    f"zero_shot.imagenet1k.top1={baseline_top1}"
                )
            if (
                shifted_top1 is not None
                and recorded_baseline is not None
                and delta_top1 is not None
                and not math.isclose(
                    delta_top1,
                    shifted_top1 - recorded_baseline,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
            ):
                errors.append(
                    f"{path}.delta_top1={delta_top1} is inconsistent with "
                    f"top1-baseline_top1={shifted_top1 - recorded_baseline}"
                )

    return errors


def validate_complete_summary(payload: Any) -> list[str]:
    """Validate the backend-independent canonical full-evaluation contract."""

    return _validate_complete_summary(
        payload,
        require_retrieval_counts=True,
        require_robustness_consistency=True,
    )


def validate_complete_cpu_summary(payload: Any) -> list[str]:
    """Validate legacy CPU summaries without requiring newly added count fields."""

    return _validate_complete_summary(
        payload,
        require_retrieval_counts=False,
        require_robustness_consistency=False,
    )
