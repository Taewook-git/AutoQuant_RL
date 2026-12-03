#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from precision_modes import GPU_PAIRED_MODE_KEYS, get_precision_mode


def build_uniform_policy(config: Path, backend: str, weight_prec: str) -> dict[str, dict[str, dict[str, str]]]:
    """Build the legacy weight-only uniform policy.

    This function intentionally preserves the historical behavior used by
    existing callers: activation precision is selected from the backend
    default, and an unavailable non-FP32 weight may fall back to another
    supported weight precision.
    """

    # Keep the historical tensor-spec builder for the legacy API, but avoid
    # importing the training stack (and therefore torch) for paired policies.
    from train_search import _build_tensor_specs, _read_yaml

    cfg = _read_yaml(config)
    specs = _build_tensor_specs(cfg, backend)
    if not specs:
        raise RuntimeError("No expanded tensor_specs for backend; check model_zoo config and action_space.")

    act_default = "a16" if backend == "gpu" else "a32"
    policy: dict[str, dict[str, dict[str, str]]] = {}
    want = weight_prec.lower()
    for ts in specs:
        layer = str(ts.layer)
        module = str(ts.module)
        allowed_w = [str(x).lower() for x in ts.weight_choices]
        allowed_a = [str(x).lower() for x in ts.act_choices]
        w = want
        if w not in allowed_w:
            if want == "fp32":
                # Some GPU search configs omit fp32 from action_space, but FP32
                # baselines must remain full precision instead of falling back.
                w = "fp32"
            else:
                # Choose the closest feasible precision with conservative preference order.
                pref = ["w4", "fp4", "w8", "fp8", "fp16", "fp32"]
                for p in pref:
                    if p in allowed_w:
                        w = p
                        break
                else:
                    raise RuntimeError(
                        f"No feasible fallback for requested weight precision {want!r} "
                        f"at {layer}/{module}; allowed={allowed_w}"
                    )
        a = act_default if act_default in allowed_a else (allowed_a[0] if allowed_a else act_default)
        policy.setdefault(layer, {})[module] = {"w": w, "a": a}
    return policy


def _read_paired_config(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to generate a paired uniform policy.") from exc

    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Model config must contain a YAML mapping: {path}")
    return payload


def _expand_layers(layer_key: str, mappings: dict[str, Any]) -> list[str]:
    mapping = mappings.get(layer_key)
    if mapping is None:
        return [layer_key]
    if isinstance(mapping, list):
        return [str(item) for item in mapping]
    if isinstance(mapping, dict):
        prefix = mapping.get("prefix")
        count = int(mapping.get("count", 0))
        start = int(mapping.get("start", 0))
        if prefix is None:
            prefix = layer_key if layer_key.endswith("_") else f"{layer_key}_"
        names = [f"{prefix}{index}" for index in range(start, start + max(count, 0))]
        return names or [layer_key]
    return [layer_key]


def _configured_paired_mode_keys(config: dict[str, Any], backend: str) -> tuple[str, ...]:
    action_space = config.get("action_space", {}).get(backend)
    if not isinstance(action_space, dict) or not action_space:
        raise ValueError(f"No action space defined for backend {backend}")

    raw_modes = action_space.get("paired_modes")
    if raw_modes is True or str(raw_modes).strip().lower() == "all":
        raw_modes = list(GPU_PAIRED_MODE_KEYS)
    if isinstance(raw_modes, str):
        raw_modes = [raw_modes]
    if not isinstance(raw_modes, (list, tuple)) or not raw_modes:
        raise ValueError("action_space.gpu.paired_modes must be a non-empty list (or 'all')")

    keys = tuple(dict.fromkeys(get_precision_mode(str(value)).key for value in raw_modes))
    missing = [key for key in GPU_PAIRED_MODE_KEYS if key not in keys]
    if missing:
        raise ValueError(
            "Joint GPU search requires all four paired precision modes; "
            f"missing: {', '.join(missing)}"
        )
    return keys


def build_paired_uniform_policy(
    config: Path,
    backend: str,
    paired_mode: str,
) -> dict[str, dict[str, dict[str, str]]]:
    """Build an exact uniform W/A policy for the Spark seven-point study.

    Unlike :func:`build_uniform_policy`, paired modes fail closed.  Silent
    precision fallback would turn (for example) an FP8/A8 baseline into a
    different experiment.  The generated Spark search configs therefore need
    to list every requested pair in each expanded tensor specification.
    """

    if backend != "gpu":
        raise ValueError("Paired Spark precision modes are only valid for the gpu backend.")

    mode = get_precision_mode(paired_mode)
    cfg = _read_paired_config(config)
    configured_mode_keys = set(_configured_paired_mode_keys(cfg, backend))
    specs = cfg.get("tensor_specs", [])
    if not isinstance(specs, list) or not specs:
        raise RuntimeError("No expanded tensor_specs for backend; check model_zoo config and action_space.")
    layer_mappings = cfg.get("layer_mappings", {})
    if not isinstance(layer_mappings, dict):
        raise TypeError("layer_mappings must be a mapping")

    policy: dict[str, dict[str, dict[str, str]]] = {}
    for entry in specs:
        if not isinstance(entry, dict):
            raise TypeError("tensor_specs entries must be mappings")
        layer_key = str(entry["layer"])
        module = str(entry["module"])
        raw_entry_modes = entry.get("paired_modes")
        if raw_entry_modes is None:
            entry_mode_keys = configured_mode_keys
        else:
            if isinstance(raw_entry_modes, str):
                raw_entry_modes = [raw_entry_modes]
            if not isinstance(raw_entry_modes, (list, tuple)) or not raw_entry_modes:
                raise ValueError(f"tensor_specs entry {layer_key}/{module} has invalid paired_modes")
            entry_mode_keys = {get_precision_mode(str(value)).key for value in raw_entry_modes}
            disallowed = sorted(entry_mode_keys - configured_mode_keys)
            if disallowed:
                raise ValueError(
                    f"Tensor paired_modes {disallowed} are not enabled by action_space.gpu.paired_modes"
                )
        if mode.key not in entry_mode_keys:
            raise RuntimeError(
                f"Exact paired mode {mode.key!r} is unavailable at {layer_key}/{module}; "
                f"paired_modes={sorted(entry_mode_keys)}"
            )
        for layer in _expand_layers(layer_key, layer_mappings):
            policy.setdefault(layer, {})[module] = mode.policy_entry()
    if not policy:
        raise RuntimeError("No expanded tensor_specs for backend; check model_zoo config and action_space.")
    return policy


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate a uniform per-tensor policy (layer_bits.json) from a model config")
    ap.add_argument("--config", type=Path, required=True, help="Model config YAML (config/model_zoo/*/*.yaml)")
    ap.add_argument("--backend", type=str, choices=["gpu", "cpu"], required=True)
    precision = ap.add_mutually_exclusive_group(required=True)
    precision.add_argument("--weight", type=str, help="Legacy weight precision (e.g., w4, w8, fp16, fp32)")
    precision.add_argument(
        "--paired-mode",
        type=str,
        choices=list(GPU_PAIRED_MODE_KEYS),
        help="Exact Spark W/A pair; no precision fallback is allowed.",
    )
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.paired_mode:
        pol = build_paired_uniform_policy(args.config, args.backend, args.paired_mode)
    else:
        pol = build_uniform_policy(args.config, args.backend, args.weight)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(pol, indent=2), encoding="utf-8")
    print(f"Wrote uniform policy to {args.out}")


if __name__ == "__main__":
    main()
