from __future__ import annotations

from contextlib import nullcontext
from typing import ClassVar

import pytest
import torch
from torch import nn

import quant_wrappers
from quant_wrappers import (
    apply_policy_to_model,
    assert_paired_precision_routes,
    audit_paired_precision_routes,
)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_0 = nn.Module()
        self.layer_0.q_proj = nn.Linear(8, 8)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.layer_0.q_proj(tensor)


class _FakeNVFP4Recipe:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


class _FakeFormat:
    E4M3 = "fake_e4m3"


class _FakeTELinear(nn.Module):
    instances: ClassVar[list[_FakeTELinear]] = []

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool,
        params_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.out_features = out_features
        self.params_dtype = params_dtype
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=params_dtype)
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=params_dtype))
            if bias
            else None
        )
        self.calls: list[dict[str, object]] = []
        self.inputs: list[torch.Tensor] = []
        self.in_features = in_features
        self.failures_remaining = 0
        self.__class__.instances.append(self)

    def forward(
        self,
        tensor: torch.Tensor,
        *,
        is_first_microbatch: bool,
    ) -> torch.Tensor:
        self.inputs.append(tensor.detach().clone())
        self.calls.append(
            {
                "dtype": tensor.dtype,
                "contiguous": tensor.is_contiguous(),
                "is_first_microbatch": is_first_microbatch,
            }
        )
        if self.failures_remaining:
            self.failures_remaining -= 1
            raise RuntimeError("injected TE failure")
        return torch.zeros(
            (*tensor.shape[:-1], self.out_features),
            dtype=tensor.dtype,
            device=tensor.device,
        )


class _FakeTE:
    Linear = _FakeTELinear
    autocast_calls: ClassVar[list[dict[str, object]]] = []

    @classmethod
    def autocast(cls, *, enabled: bool, recipe: object):
        cls.autocast_calls.append({"enabled": enabled, "recipe": recipe})
        return nullcontext()


def _install_fake_nvfp4(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeTELinear.instances.clear()
    _FakeTE.autocast_calls.clear()
    monkeypatch.setattr(quant_wrappers, "te", _FakeTE)
    monkeypatch.setattr(quant_wrappers, "NVFP4BlockScaling", _FakeNVFP4Recipe)
    monkeypatch.setattr(quant_wrappers, "_HAS_TE", True)
    monkeypatch.setattr(quant_wrappers, "_HAS_TE_AUTOCAST", True)
    monkeypatch.setattr(quant_wrappers, "_HAS_TE_FP4", True)


def _install_fake_fp8(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeTELinear.instances.clear()
    _FakeTE.autocast_calls.clear()
    monkeypatch.setattr(quant_wrappers, "te", _FakeTE)
    monkeypatch.setattr(quant_wrappers, "DelayedScaling", _FakeNVFP4Recipe)
    monkeypatch.setattr(quant_wrappers, "Format", _FakeFormat)
    monkeypatch.setattr(quant_wrappers, "_HAS_TE", True)
    monkeypatch.setattr(quant_wrappers, "_HAS_TE_AUTOCAST", True)
    monkeypatch.setattr(quant_wrappers, "_HAS_TE_FP8", True)


def test_paired_fp16_route_passes_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    model = TinyModel()
    policy = {"layer_0": {"q_proj": {"w": "fp16", "a": "a16"}}}

    apply_policy_to_model(model, policy=policy, backend="gpu", min_coverage=1.0)
    model(torch.randn(2, 8))

    report = assert_paired_precision_routes(model)
    assert report["status"] == "pass"
    assert report["runtime_route_counts"] == {"native_fp16": 1}


def test_paired_fp16_weight_cast_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    model = TinyModel()
    policy = {"layer_0": {"q_proj": {"w": "fp16", "a": "a16"}}}
    apply_policy_to_model(model, policy=policy, backend="gpu")

    wrapper = model.layer_0.q_proj
    wrapper(torch.randn(2, 8))
    cached = wrapper._frozen_weight_q  # type: ignore[attr-defined]
    wrapper(torch.randn(2, 8))

    assert cached is not None
    assert cached.dtype == torch.float16
    assert wrapper._frozen_weight_q is cached  # type: ignore[attr-defined]


def test_paired_mode_rejects_cross_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    policy = {"layer_0": {"q_proj": {"w": "fp4", "a": "a16"}}}

    with pytest.raises(ValueError, match="Illegal GPU precision pair"):
        apply_policy_to_model(TinyModel(), policy=policy, backend="gpu")


def test_paired_fp4_fails_closed_without_native_te(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    monkeypatch.setattr(quant_wrappers, "_HAS_TE", False)
    monkeypatch.setattr(quant_wrappers, "_HAS_TE_FP4", False)
    policy = {"layer_0": {"q_proj": {"w": "fp4", "a": "a4"}}}

    with pytest.raises(RuntimeError, match="bitsandbytes NF4 fallback is forbidden"):
        apply_policy_to_model(TinyModel(), policy=policy, backend="gpu")


def test_nvfp4_wrapper_uses_bf16_static_weight_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_nvfp4(monkeypatch)
    source = nn.Linear(32, 32, bias=True)
    wrapper = quant_wrappers.TE4LinearWrapper(
        source,
        act_precision="a4",
        strict_native=True,
    )

    assert wrapper.te_linear.params_dtype == torch.bfloat16
    assert wrapper.te_linear.weight.dtype == torch.bfloat16
    assert wrapper.te_linear.bias.dtype == torch.bfloat16
    assert torch.equal(
        wrapper.te_linear.weight,
        source.weight.to(torch.bfloat16),
    )
    assert torch.equal(wrapper.te_linear.bias, source.bias.to(torch.bfloat16))
    assert wrapper.te_linear.training is False
    assert all(
        not parameter.requires_grad for parameter in wrapper.te_linear.parameters()
    )
    assert wrapper._nvfp4_recipe.kwargs == {  # type: ignore[attr-defined]
        "disable_rht": False,
        "disable_stochastic_rounding": False,
        "disable_2d_quantization": False,
        "row_scaled_activation": False,
    }

    first = wrapper(torch.randn(16, 32, dtype=torch.float32))
    second = wrapper(torch.randn(16, 32, dtype=torch.float32))

    assert first.dtype == torch.float32
    assert second.dtype == torch.float32
    assert wrapper.te_linear.calls == [
        {
            "dtype": torch.bfloat16,
            "contiguous": True,
            "is_first_microbatch": True,
        },
        {
            "dtype": torch.bfloat16,
            "contiguous": True,
            "is_first_microbatch": False,
        },
    ]
    assert len(_FakeTE.autocast_calls) == 2
    assert all(
        call["recipe"] is wrapper._nvfp4_recipe  # type: ignore[attr-defined]
        for call in _FakeTE.autocast_calls
    )
    report = assert_paired_precision_routes(wrapper)
    assert report["status"] == "pass"
    stats = report["wrappers"][""]
    assert stats["internal_dtype"] == "torch.bfloat16"
    assert stats["weight_cache_protocol"] == "te_first_microbatch_static"
    assert stats["weight_cache_refreshes"] == 1
    assert stats["weight_cache_reuses"] == 1


def test_nvfp4_wrapper_right_zero_pads_k_to_32_and_reports_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_nvfp4(monkeypatch)
    torch.manual_seed(7)
    source = nn.Linear(4304, 16, bias=True)
    wrapper = quant_wrappers.TE4LinearWrapper(
        source,
        act_precision="a4",
        strict_native=True,
    )

    assert quant_wrappers.TE_NVFP4_K_ALIGNMENT == 32
    assert wrapper.logical_in_features == 4304
    assert wrapper.execution_in_features == 4320
    assert wrapper.input_padding_features == 16
    assert wrapper.te_linear.in_features == 4320
    assert torch.equal(
        wrapper.te_linear.weight[:, :4304],
        source.weight.to(torch.bfloat16),
    )
    assert torch.count_nonzero(wrapper.te_linear.weight[:, 4304:]).item() == 0

    activation = torch.randn(16, 4304)
    output = wrapper(activation)

    assert output.shape == (16, 16)
    assert len(wrapper.te_linear.inputs) == 1
    executed = wrapper.te_linear.inputs[0]
    assert executed.shape == (16, 4320)
    assert executed.is_contiguous()
    assert torch.equal(executed[:, :4304], activation.to(torch.bfloat16))
    assert torch.count_nonzero(executed[:, 4304:]).item() == 0

    report = assert_paired_precision_routes(wrapper)
    assert report["status"] == "pass"
    stats = report["wrappers"][""]
    assert stats["logical_in_features"] == 4304
    assert stats["execution_in_features"] == 4320
    assert stats["input_padding_features"] == 16
    assert stats["input_padding_alignment"] == 32
    assert stats["input_padding_protocol"] == "right_zero_k"
    assert stats["input_padding_calls"] == 1
    assert stats["input_padding_included_in_latency"] is True
    assert stats["weight_padding_zero_verified"] is True


def test_nvfp4_wrapper_aligned_k_uses_no_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_nvfp4(monkeypatch)
    source = nn.Linear(64, 16, bias=False)
    wrapper = quant_wrappers.TE4LinearWrapper(
        source,
        act_precision="a4",
        strict_native=True,
    )

    assert wrapper.logical_in_features == 64
    assert wrapper.execution_in_features == 64
    assert wrapper.input_padding_features == 0
    assert wrapper.te_linear.in_features == 64
    assert torch.equal(wrapper.te_linear.weight, source.weight.to(torch.bfloat16))

    activation = torch.randn(16, 64)
    wrapper(activation)

    assert wrapper.te_linear.inputs[0].shape == (16, 64)
    assert torch.equal(wrapper.te_linear.inputs[0], activation.to(torch.bfloat16))
    report = assert_paired_precision_routes(wrapper)
    assert report["status"] == "pass"
    stats = report["wrappers"][""]
    assert stats["logical_in_features"] == 64
    assert stats["execution_in_features"] == 64
    assert stats["input_padding_features"] == 0
    assert stats["input_padding_alignment"] == 32
    assert stats["input_padding_protocol"] == "right_zero_k"
    assert stats["input_padding_calls"] == 0
    assert stats["input_padding_included_in_latency"] is True
    assert stats["weight_padding_zero_verified"] is True


def test_fp8_wrapper_uses_fp16_static_weight_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_fp8(monkeypatch)
    wrapper = quant_wrappers.TELinearWrapper(
        nn.Linear(16, 32),
        act_precision="a8",
        strict_native=True,
    )

    assert wrapper.te_linear.params_dtype == torch.float16
    assert wrapper.te_linear.training is False
    assert all(
        not parameter.requires_grad for parameter in wrapper.te_linear.parameters()
    )
    assert wrapper._fp8_recipe.kwargs == {"fp8_format": _FakeFormat.E4M3}  # type: ignore[attr-defined]

    first = wrapper(torch.randn(16, 16))
    second = wrapper(torch.randn(16, 16))

    assert first.dtype == torch.float32
    assert second.dtype == torch.float32
    assert [call["is_first_microbatch"] for call in wrapper.te_linear.calls] == [
        True,
        False,
    ]
    assert all(call["dtype"] == torch.float16 for call in wrapper.te_linear.calls)
    assert all(
        call["recipe"] is wrapper._fp8_recipe  # type: ignore[attr-defined]
        for call in _FakeTE.autocast_calls
    )
    report = assert_paired_precision_routes(wrapper)
    assert report["status"] == "pass"
    stats = report["wrappers"][""]
    assert stats["internal_dtype"] == "torch.float16"
    assert stats["weight_cache_refreshes"] == 1
    assert stats["weight_cache_reuses"] == 1


def test_nvfp4_wrapper_retries_cache_refresh_after_failed_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_nvfp4(monkeypatch)
    wrapper = quant_wrappers.TE4LinearWrapper(
        nn.Linear(16, 16, bias=False),
        act_precision="a4",
        strict_native=True,
    )
    wrapper.te_linear.failures_remaining = 1

    with pytest.raises(RuntimeError, match="injected TE failure"):
        wrapper(torch.randn(16, 16))
    output = wrapper(torch.randn(16, 16))

    assert output.dtype == torch.float32
    assert [call["is_first_microbatch"] for call in wrapper.te_linear.calls] == [
        True,
        True,
    ]
    assert wrapper._route_stats["weight_cache_refreshes"] == 1  # type: ignore[attr-defined]
    assert wrapper._route_stats["weight_cache_reuses"] == 0  # type: ignore[attr-defined]


def test_nvfp4_wrapper_rejects_unaligned_shape_before_te_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_nvfp4(monkeypatch)
    wrapper = quant_wrappers.TE4LinearWrapper(
        nn.Linear(16, 16),
        act_precision="a4",
        strict_native=True,
    )

    with pytest.raises(RuntimeError, match="shape fallback is forbidden"):
        wrapper(torch.randn(15, 16))

    assert wrapper.te_linear.calls == []


def test_route_audit_detects_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOQ_PAIRED_PRECISION", "1")
    model = TinyModel()
    policy = {"layer_0": {"q_proj": {"w": "fp16", "a": "a16"}}}
    apply_policy_to_model(model, policy=policy, backend="gpu")
    model(torch.randn(2, 8))

    stats = model.layer_0.q_proj._route_stats  # type: ignore[attr-defined]
    stats["runtime_routes"] = {"fp16_shape_fallback": 1}
    report = audit_paired_precision_routes(model)
    assert report["status"] == "fail"
    assert any("expected only native_fp16" in error for error in report["errors"])
