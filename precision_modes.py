"""Canonical precision modes for the Spark mixed-precision study.

The paper experiment treats weight and activation precision as one joint action.
This avoids invalid cross-products such as FP32 weights with NVFP4 activations and
keeps the AutoQuant search space identical to the four uniform baselines.

The ``fp4`` token intentionally means NVIDIA NVFP4 (E2M1 operands with block-16
scaling), not INT4 or bitsandbytes NF4.  Runtime backends must fail closed when
the requested native format is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Tuple

TE_NVFP4_K_ALIGNMENT = 32


@dataclass(frozen=True)
class PrecisionMode:
    """One legal weight/activation operand-precision pair."""

    key: str
    weight: str
    activation: str
    weight_bits: int
    activation_bits: int
    runtime_format: str
    paper_label: str

    @property
    def pair(self) -> Tuple[str, str]:
        return self.weight, self.activation

    def policy_entry(self) -> Dict[str, str]:
        return {"w": self.weight, "a": self.activation}


GPU_PAIRED_MODES: Dict[str, PrecisionMode] = {
    "fp32_a32": PrecisionMode(
        key="fp32_a32",
        weight="fp32",
        activation="a32",
        weight_bits=32,
        activation_bits=32,
        runtime_format="fp32",
        paper_label="Uniform FP32 (W32A32)",
    ),
    "fp16_a16": PrecisionMode(
        key="fp16_a16",
        weight="fp16",
        activation="a16",
        weight_bits=16,
        activation_bits=16,
        runtime_format="fp16",
        paper_label="Uniform FP16 (W16A16)",
    ),
    "fp8_a8": PrecisionMode(
        key="fp8_a8",
        weight="fp8",
        activation="a8",
        weight_bits=8,
        activation_bits=8,
        runtime_format="fp8_e4m3",
        paper_label="Uniform FP8-E4M3 (W8A8-FP)",
    ),
    "fp4_a4": PrecisionMode(
        key="fp4_a4",
        weight="fp4",
        activation="a4",
        weight_bits=4,
        activation_bits=4,
        runtime_format="nvfp4_e2m1",
        paper_label="Uniform NVFP4-E2M1 (W4A4-FP)",
    ),
}

GPU_PAIRED_MODE_KEYS: Tuple[str, ...] = tuple(GPU_PAIRED_MODES)
GPU_PAIRED_PRECISION_PAIRS: Tuple[Tuple[str, str], ...] = tuple(
    mode.pair for mode in GPU_PAIRED_MODES.values()
)

_MODE_ALIASES = {
    "fp32": "fp32_a32",
    "w32a32": "fp32_a32",
    "fp32_a32": "fp32_a32",
    "fp16": "fp16_a16",
    "w16a16": "fp16_a16",
    "fp16_a16": "fp16_a16",
    "fp8": "fp8_a8",
    "w8a8": "fp8_a8",
    "fp8_a8": "fp8_a8",
    "fp8_e4m3": "fp8_a8",
    "nvfp4": "fp4_a4",
    "fp4": "fp4_a4",
    "w4a4": "fp4_a4",
    "fp4_a4": "fp4_a4",
    "nvfp4_e2m1": "fp4_a4",
}

_PAIR_TO_MODE = {mode.pair: mode for mode in GPU_PAIRED_MODES.values()}


def normalize_precision_mode(value: str) -> str:
    """Return a canonical mode key from a CLI/config alias."""

    normalized = str(value).strip().lower().replace("-", "_").replace("/", "_")
    try:
        return _MODE_ALIASES[normalized]
    except KeyError as exc:
        choices = ", ".join(GPU_PAIRED_MODE_KEYS)
        raise ValueError(f"Unknown GPU paired precision mode {value!r}; expected one of: {choices}") from exc


def get_precision_mode(value: str) -> PrecisionMode:
    """Resolve a mode alias to its immutable specification."""

    return GPU_PAIRED_MODES[normalize_precision_mode(value)]


def get_precision_mode_for_pair(weight: str, activation: str) -> PrecisionMode:
    """Resolve an exact policy pair, rejecting unsupported cross-pairs."""

    pair = (str(weight).strip().lower(), str(activation).strip().lower())
    try:
        return _PAIR_TO_MODE[pair]
    except KeyError as exc:
        legal = ", ".join(f"{w}/{a}" for w, a in GPU_PAIRED_PRECISION_PAIRS)
        raise ValueError(f"Illegal GPU precision pair {pair[0]}/{pair[1]}; legal pairs: {legal}") from exc


def validate_paired_policy(
    policy: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> Dict[str, int]:
    """Validate every policy entry and return counts by canonical mode."""

    counts = {key: 0 for key in GPU_PAIRED_MODE_KEYS}
    for layer, modules in policy.items():
        if not isinstance(modules, Mapping):
            raise TypeError(f"Policy layer {layer!r} must map module names to precision entries")
        for module, entry in modules.items():
            if not isinstance(entry, Mapping):
                raise TypeError(f"Policy entry {layer}/{module} must be a mapping")
            if "w" not in entry or "a" not in entry:
                raise ValueError(f"Policy entry {layer}/{module} must contain both 'w' and 'a'")
            mode = get_precision_mode_for_pair(str(entry["w"]), str(entry["a"]))
            counts[mode.key] += 1
    return counts


def paired_choices_for(
    weight_choices: Iterable[str],
    activation_choices: Iterable[str],
) -> Tuple[PrecisionMode, ...]:
    """Return legal paired modes present in both per-tensor choice lists."""

    weights = {str(value).strip().lower() for value in weight_choices}
    activations = {str(value).strip().lower() for value in activation_choices}
    return tuple(
        mode
        for mode in GPU_PAIRED_MODES.values()
        if mode.weight in weights and mode.activation in activations
    )
