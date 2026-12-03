from __future__ import annotations

import pytest

from precision_modes import (
    GPU_PAIRED_MODE_KEYS,
    get_precision_mode,
    get_precision_mode_for_pair,
    paired_choices_for,
    validate_paired_policy,
)


def test_precision_aliases_resolve_to_canonical_modes() -> None:
    assert get_precision_mode("W32A32").key == "fp32_a32"
    assert get_precision_mode("FP16").key == "fp16_a16"
    assert get_precision_mode("W8A8").runtime_format == "fp8_e4m3"
    assert get_precision_mode("NVFP4").runtime_format == "nvfp4_e2m1"


def test_illegal_cross_pair_is_rejected() -> None:
    with pytest.raises(ValueError, match="Illegal GPU precision pair"):
        get_precision_mode_for_pair("fp4", "a16")


def test_validate_policy_counts_modes() -> None:
    counts = validate_paired_policy(
        {
            "layer_0": {
                "q_proj": {"w": "fp8", "a": "a8"},
                "k_proj": {"w": "fp16", "a": "a16"},
            }
        }
    )
    assert tuple(counts) == GPU_PAIRED_MODE_KEYS
    assert counts["fp8_a8"] == 1
    assert counts["fp16_a16"] == 1


def test_paired_choices_intersects_tensor_menus() -> None:
    modes = paired_choices_for(
        ["fp32", "fp16", "fp8", "fp4"],
        ["a32", "a16", "a8"],
    )
    assert [mode.key for mode in modes] == ["fp32_a32", "fp16_a16", "fp8_a8"]
