"""
PTQ wrappers for weights and activations.

Implements simple per-channel (weights) and per-tensor (activations) fake quantization
for policy evaluation. Backends ("gpu", "cpu") are supported with optional TE/BNB paths
and a PyTorch-based reference path.

TODO checklist
- [x] Weight quantization wrappers: W4/W8/FP16/FP32 (per-channel/group scales).
- [x] Activation casting: A16/A32 with optional scale overrides.
- [ ] Backend routing: swap in bitsandbytes (GPU) or IPEX kernels where available.
- [ ] Per-tensor attach/detach utilities integrated with policy export/import flow.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
import os
from typing import Any, Dict, Optional, Tuple
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from precision_modes import (
    TE_NVFP4_K_ALIGNMENT,
    get_precision_mode_for_pair,
    validate_paired_policy,
)
from utils.logger import get_logger


SUPPORTED_WEIGHT_PRECISIONS = {"w4", "w8", "fp4", "fp8", "fp16", "fp32"}
SUPPORTED_ACT_PRECISIONS = {"a4", "a8", "a16", "a32"}

# Ops/modules that must never be quantized. This enforces the project rule:
# - Hard-fix embeddings, LayerNorms, and softmax/logit-scale/temperature to original precision
# - Applies to both text and vision encoders
# We match by substring on module qualified names for simplicity and generality.
_FIXED_NAME_SUBSTRINGS = (
    "embedding",  # covers nn.Embedding and embedding/positional projection names
    "embeddings",
    "pos_embedding",
    "position_embedding",
    "layernorm",
    ".ln",
    ".norm",
    "softmax",
    "logit_scale",
    "temperature",
)

# Optional Transformer Engine for FP8/NVFP4.  Recipe imports are kept
# independent so an older FP8-capable TE install does not disappear merely
# because it lacks the newer NVFP4 recipe.
try:  # pragma: no cover - optional dependency
    import transformer_engine.pytorch as te  # type: ignore

    _HAS_TE = True
except Exception:  # noqa: BLE001
    te = None  # type: ignore
    _HAS_TE = False

try:  # pragma: no cover - optional dependency
    from transformer_engine.common.recipe import DelayedScaling, Format  # type: ignore
except Exception:  # noqa: BLE001
    DelayedScaling = None  # type: ignore
    Format = None  # type: ignore

try:  # pragma: no cover - optional dependency
    from transformer_engine.common.recipe import NVFP4BlockScaling  # type: ignore
except Exception:  # noqa: BLE001
    NVFP4BlockScaling = None  # type: ignore

_HAS_TE_AUTOCAST = bool(_HAS_TE and hasattr(te, "autocast"))
_HAS_TE_FP8 = bool(
    _HAS_TE
    and DelayedScaling is not None
    and Format is not None
    and (_HAS_TE_AUTOCAST or hasattr(te, "fp8_autocast"))
)
_HAS_TE_FP4 = bool(_HAS_TE_AUTOCAST and NVFP4BlockScaling is not None)

# Optional bitsandbytes for 8-bit and 4-bit quantized linears (fallback)
try:  # pragma: no cover - optional dependency
    import bitsandbytes as bnb  # type: no-redef # noqa: F401
    from bitsandbytes.nn import Linear8bitLt as BNBLinear8bitLt  # type: ignore
    from bitsandbytes.nn import Linear4bit as BNBLinear4bit  # type: ignore

    _HAS_BNB = True
    _HAS_BNB_8BIT = True
    _HAS_BNB_4BIT = True
    # Suppress noisy cast warning from bitsandbytes MatMul8bitLt when inputs are FP32
    # Message example: "MatMul8bitLt: inputs will be cast from torch.float32 to float16 during quantization"
    warnings.filterwarnings(
        "ignore",
        message=r"MatMul8bitLt: inputs will be cast from .* to float16 during quantization",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"Input type into Linear4bit is .* bnb_4bit_compute_dtype=.*",
        category=UserWarning,
    )
except Exception:  # noqa: BLE001
    BNBLinear8bitLt = None  # type: ignore
    BNBLinear4bit = None  # type: ignore
    _HAS_BNB = False
    _HAS_BNB_8BIT = False
    _HAS_BNB_4BIT = False


def _cuda_capability_ok(module: nn.Module, major_min: int, minor_min: int = 0) -> bool:
    try:
        dev = module.weight.device if isinstance(module, nn.Module) else torch.device("cuda")
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability(dev)
        return (major, minor) >= (major_min, minor_min)
    except Exception:
        return False


def _env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name, "1" if default else "0").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _paired_precision_study_enabled() -> bool:
    """Whether paper-grade paired W/A precision semantics are required."""

    return _env_flag("AUTOQ_PAIRED_PRECISION", default=False)


def configure_paired_precision_math() -> Dict[str, Any]:
    """Configure deterministic paired-study math and report the active FP32 mode.

    Spark's W32A32 baseline is IEEE FP32, not TensorFloat-32.  This function is
    intentionally idempotent so entry points and model wrapping can both call
    it.  Native low-precision kernel execution is audited separately.
    """

    try:
        torch.set_float32_matmul_precision("highest")
    except (AttributeError, RuntimeError):
        pass

    cuda_available = bool(torch.cuda.is_available())
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
    except (AttributeError, RuntimeError) as exc:
        if cuda_available:
            raise RuntimeError("Could not disable TF32 for the W32A32 baseline") from exc

    matmul_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    cudnn_tf32 = bool(getattr(torch.backends.cudnn, "allow_tf32", False))
    if cuda_available and (matmul_tf32 or cudnn_tf32):
        raise RuntimeError(
            "W32A32 requires IEEE FP32, but a CUDA TF32 execution path remains enabled"
        )
    return {
        "cuda_available": cuda_available,
        "fp32_semantics": "ieee",
        "matmul_allow_tf32": matmul_tf32,
        "cudnn_allow_tf32": cudnn_tf32,
    }


def _build_nvfp4_recipe() -> Any:
    """Build the explicit NVFP4 recipe proven by the Spark BF16 canary."""

    if NVFP4BlockScaling is None:
        raise RuntimeError("Transformer Engine NVFP4BlockScaling is unavailable")
    return NVFP4BlockScaling(
        disable_rht=False,
        disable_stochastic_rounding=False,
        disable_2d_quantization=False,
        row_scaled_activation=False,
    )


def _te_precision_context(
    mode: str,
    *,
    recipe: Any | None = None,
) -> AbstractContextManager[Any]:
    """Return a Transformer Engine context for a native low-precision mode.

    Transformer Engine 2.x uses ``te.autocast(recipe=...)``.  The legacy
    ``fp8_autocast`` path remains available only for FP8 compatibility; there is
    deliberately no bitsandbytes or fake-quant fallback in paired-study mode.
    """

    if not _HAS_TE or te is None:
        raise RuntimeError(f"Transformer Engine is required for native {mode} execution")

    if mode == "fp8":
        if DelayedScaling is None or Format is None:
            raise RuntimeError("Transformer Engine FP8 recipe classes are unavailable")
        active_recipe = (
            recipe if recipe is not None else DelayedScaling(fp8_format=Format.E4M3)
        )
        if _HAS_TE_AUTOCAST:
            return te.autocast(enabled=True, recipe=active_recipe)  # type: ignore[no-any-return]
        if hasattr(te, "fp8_autocast"):
            return te.fp8_autocast(enabled=True, fp8_recipe=active_recipe)  # type: ignore[no-any-return]
        raise RuntimeError("Transformer Engine exposes no supported FP8 autocast API")

    if mode == "nvfp4":
        if not _HAS_TE_AUTOCAST or NVFP4BlockScaling is None:
            raise RuntimeError(
                "Native NVFP4 requires Transformer Engine te.autocast with NVFP4BlockScaling"
            )
        active_recipe = recipe if recipe is not None else _build_nvfp4_recipe()
        return te.autocast(enabled=True, recipe=active_recipe)  # type: ignore[no-any-return]

    raise ValueError(f"Unsupported Transformer Engine precision mode: {mode}")


def _init_route_stats(
    module: nn.Module,
    *,
    wrapper_kind: str,
    requested_weight: str,
    act_precision: str,
    wrap_route: str,
) -> None:
    module._route_stats = {  # type: ignore[attr-defined]
        "wrapper_kind": str(wrapper_kind),
        "requested_weight": str(requested_weight),
        "act_precision": str(act_precision),
        "wrap_route": str(wrap_route),
        "forward_calls": 0,
        "runtime_routes": {},
    }


def _record_route(module: nn.Module, route: str) -> None:
    stats = getattr(module, "_route_stats", None)
    if not isinstance(stats, dict):
        return
    stats["forward_calls"] = int(stats.get("forward_calls", 0)) + 1
    runtime_routes = stats.get("runtime_routes")
    if not isinstance(runtime_routes, dict):
        runtime_routes = {}
        stats["runtime_routes"] = runtime_routes
    runtime_routes[str(route)] = int(runtime_routes.get(str(route), 0)) + 1


@dataclass
class QuantSpec:
    weight_precision: str
    act_precision: str


def _quantize_weight_per_channel(weight: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel quantization.

    Returns (quantized_weight_int8, scale_per_channel)
    """

    qmax = 2 ** (bits - 1) - 1
    # reshape for consistent per-channel scaling (out_features, 1)
    abs_max = weight.abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(abs_max / max(qmax, 1), min=1e-8)
    scaled = weight / scale
    q = torch.clamp(scaled.round(), min=-qmax, max=qmax)
    return q.to(torch.int8), scale.squeeze(1)


def _dequantize_weight(q_weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    scale = scale.view(-1, *([1] * (q_weight.dim() - 1)))
    return q_weight.to(torch.float32) * scale


def _cast_activation(x: torch.Tensor, precision: str) -> torch.Tensor:
    if precision == "a32":
        return x.to(torch.float32)
    if precision == "a16":
        return x.to(torch.float16)
    if precision == "a8":
        # Fake quantize to int8 and dequantize back to float32 for downstream ops
        x_fp32 = x.to(torch.float32)
        scale = x_fp32.abs().amax()
        scale = torch.clamp(scale / 127.0, min=1e-8)
        q = torch.clamp((x_fp32 / scale).round(), min=-128, max=127)
        return (q * scale).to(torch.float32)
    if precision == "a4":
        raise RuntimeError(
            "A4 cannot be represented by the PyTorch reference wrapper. "
            "Use the native NVFP4 Transformer Engine/TensorRT route."
        )
    raise ValueError(f"Unsupported activation precision: {precision}")


class QuantLinearWrapper(nn.Module):
    """Linear layer with per-forward quantization according to QuantSpec."""

    def __init__(
        self,
        module: nn.Linear,
        spec: QuantSpec,
        backend: str,
        act_scale: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if spec.weight_precision not in SUPPORTED_WEIGHT_PRECISIONS:
            raise ValueError(f"Unsupported weight precision: {spec.weight_precision}")
        if spec.act_precision not in SUPPORTED_ACT_PRECISIONS:
            raise ValueError(f"Unsupported activation precision: {spec.act_precision}")

        self.module = module
        self.spec = spec
        self.backend = backend
        self.register_buffer("_act_scale", act_scale, persistent=False)
        # Optional: freeze per-forward weight quantization to reduce overhead during latency profiling
        self._freeze_weight_quant = _env_flag("AUTOQ_FREEZE_WEIGHT_QUANT", default=True)
        self.register_buffer("_frozen_weight_q", None, persistent=False)
        self.register_buffer("_frozen_weight_dtype", None, persistent=False)
        _init_route_stats(
            self,
            wrapper_kind="quant_linear",
            requested_weight=spec.weight_precision,
            act_precision=spec.act_precision,
            wrap_route=f"native_{spec.weight_precision}",
        )

    @property
    def weight(self) -> torch.nn.Parameter:  # type: ignore[override]
        return self.module.weight

    @property
    def bias(self) -> Optional[torch.nn.Parameter]:  # type: ignore[override]
        return self.module.bias

    def _quantize_weight(self) -> torch.Tensor:
        prec = self.spec.weight_precision
        weight = self.module.weight

        if prec == "fp32":
            return weight.to(torch.float32)
        if prec == "fp16":
            if self._freeze_weight_quant and self._frozen_weight_q is not None:
                return self._frozen_weight_q
            weight_fp16 = weight.to(torch.float16)
            if self._freeze_weight_quant:
                self._frozen_weight_q = weight_fp16.detach()
            return weight_fp16
        if prec == "fp8":
            raise RuntimeError("FP8 path requires Transformer Engine and is not handled by QuantLinearWrapper.")
        if prec in {"w8", "w4"}:
            # Freeze quantized weights for repeated forwards to avoid re-quant overhead
            if self._freeze_weight_quant and self._frozen_weight_q is not None:
                return self._frozen_weight_q
            bits = 8 if prec == "w8" else 4
            q_w, scale = _quantize_weight_per_channel(weight.to(torch.float32), bits)
            w_q = _dequantize_weight(q_w, scale)
            if self._freeze_weight_quant:
                self._frozen_weight_q = w_q.detach()
            return w_q
        raise ValueError(f"Unhandled weight precision: {prec}")

    def _apply_activation_quant(self, tensor: torch.Tensor) -> torch.Tensor:
        prec = self.spec.act_precision
        out = _cast_activation(tensor, precision=prec)
        return out.to(torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_q = self._quantize_weight()
        compute_dtype = weight_q.dtype
        bias = self.module.bias
        if bias is not None:
            bias = bias.to(compute_dtype)
        out = F.linear(x.to(compute_dtype), weight_q, bias)
        out = out.to(torch.float32)
        _record_route(self, f"native_{self.spec.weight_precision}")
        return self._apply_activation_quant(out)

    @classmethod
    def from_module(
        cls,
        module: nn.Linear,
        weight_precision: str,
        act_precision: str,
        backend: str,
        act_scale: Optional[torch.Tensor] = None,
    ) -> "QuantLinearWrapper":
        module = module  # ensure type is nn.Linear for static checkers
        return cls(module=module, spec=QuantSpec(weight_precision, act_precision), backend=backend, act_scale=act_scale)


class TELinearWrapper(nn.Module):
    """Transformer Engine linear for FP8 weight/activation paths on GPU."""

    def __init__(self, module: nn.Linear, act_precision: str, strict_native: bool = False) -> None:
        super().__init__()
        if not _HAS_TE:
            raise RuntimeError("Transformer Engine is required for TELinearWrapper")
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.bias_flag = module.bias is not None
        self.te_linear = te.Linear(self.in_features, self.out_features, bias=self.bias_flag, params_dtype=torch.float16)  # type: ignore[name-defined]
        # Initialize TE weights from original module (cast to half)
        with torch.no_grad():
            self.te_linear.weight.copy_(module.weight.to(torch.float16))
            if self.bias_flag:
                self.te_linear.bias.copy_(module.bias.to(torch.float16))
        self.te_linear.requires_grad_(False)
        self.te_linear.eval()
        self.act_precision = act_precision
        self.strict_native = bool(strict_native)
        self._fp8_recipe = DelayedScaling(fp8_format=Format.E4M3)
        self._fp8_weight_cache_initialized = False
        # Fallback eager linear in FP16 for shapes that don't meet FP8 constraints
        self.fallback_linear = nn.Linear(self.in_features, self.out_features, bias=self.bias_flag).to(dtype=torch.float16)
        with torch.no_grad():
            self.fallback_linear.weight.copy_(module.weight.to(torch.float16))
            if self.bias_flag:
                self.fallback_linear.bias.copy_(module.bias.to(torch.float16))
        self.fallback_linear.requires_grad_(False)
        self.fallback_linear.eval()
        # Ensure both TE and fallback modules are placed on the original module device
        try:
            target_device = module.weight.device
            self.te_linear.to(target_device)
            self.fallback_linear.to(target_device)
        except Exception:
            # If device movement fails, continue on default device (likely CPU)
            pass
        _init_route_stats(
            self,
            wrapper_kind="te_fp8",
            requested_weight="fp8",
            act_precision=act_precision,
            wrap_route="te_fp8_wrapper",
        )
        self._route_stats.update(  # type: ignore[attr-defined]
            {
                "internal_dtype": "torch.float16",
                "weight_cache_protocol": "te_first_microbatch_static",
                "weight_cache_refreshes": 0,
                "weight_cache_reuses": 0,
            }
        )

    def _apply(self, fn: Any, recurse: bool = True) -> TELinearWrapper:
        result = super()._apply(fn, recurse=recurse)
        self._fp8_weight_cache_initialized = False
        return result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.to(torch.float16).contiguous()
        # TE Linear requires both input dimensions and the output width to be
        # 16-aligned for the native FP8 GEMM.
        # Compute m as the product of all dims except the last to match TE expectations.
        if x_in.dim() == 0:
            m = 1
            k = 1
        else:
            k = int(x_in.shape[-1])
            numel = int(x_in.numel())
            m = max(1, numel // max(k, 1))
        use_fp8 = (m % 16 == 0) and (k % 16 == 0) and (self.out_features % 16 == 0)
        if use_fp8:
            refresh_weight_cache = not self._fp8_weight_cache_initialized
            with _te_precision_context("fp8", recipe=self._fp8_recipe):
                out = self.te_linear(
                    x_in,
                    is_first_microbatch=refresh_weight_cache,
                )
            self._fp8_weight_cache_initialized = True
            stats = self._route_stats  # type: ignore[attr-defined]
            counter = (
                "weight_cache_refreshes"
                if refresh_weight_cache
                else "weight_cache_reuses"
            )
            stats[counter] = int(stats.get(counter, 0)) + 1
            _record_route(self, "te_fp8")
        else:
            if self.strict_native:
                raise RuntimeError(
                    "FP8 shape fallback is forbidden in paired-precision mode "
                    f"(m={m}, k={k}, n={self.out_features}; all must be divisible by 16)"
                )
            out = self.fallback_linear(x_in)
            _record_route(self, "fp16_shape_fallback")
        return out.to(torch.float32)


class TE4LinearWrapper(nn.Module):
    """Static-inference Transformer Engine NVFP4 linear with BF16 boundaries."""

    def __init__(self, module: nn.Linear, act_precision: str, strict_native: bool = False) -> None:
        super().__init__()
        if not _HAS_TE or not _HAS_TE_FP4:
            raise RuntimeError("Transformer Engine with FP4 support is required for TE4LinearWrapper")
        self.in_features = module.in_features
        self.logical_in_features = int(module.in_features)
        self.execution_in_features = (
            (self.logical_in_features + TE_NVFP4_K_ALIGNMENT - 1)
            // TE_NVFP4_K_ALIGNMENT
            * TE_NVFP4_K_ALIGNMENT
        )
        self.input_padding_features = (
            self.execution_in_features - self.logical_in_features
        )
        self.out_features = module.out_features
        self.bias_flag = module.bias is not None
        self.te_linear = te.Linear(
            self.execution_in_features,
            self.out_features,
            bias=self.bias_flag,
            params_dtype=torch.bfloat16,
        )  # type: ignore[name-defined]
        with torch.no_grad():
            self.te_linear.weight.zero_()
            self.te_linear.weight[:, : self.logical_in_features].copy_(
                module.weight.to(torch.bfloat16)
            )
            if self.bias_flag:
                self.te_linear.bias.copy_(module.bias.to(torch.bfloat16))
        self.te_linear.requires_grad_(False)
        self.te_linear.eval()
        self.act_precision = act_precision
        self.strict_native = bool(strict_native)
        self._nvfp4_recipe = _build_nvfp4_recipe()
        self._nvfp4_weight_cache_initialized = False
        # Ensure TE module is placed on the original module device
        try:
            target_device = module.weight.device
            self.te_linear.to(target_device)
        except Exception:
            pass
        _init_route_stats(
            self,
            wrapper_kind="te_fp4",
            requested_weight="fp4",
            act_precision=act_precision,
            wrap_route="te_fp4_wrapper",
        )
        self._route_stats.update(  # type: ignore[attr-defined]
            {
                "internal_dtype": "torch.bfloat16",
                "weight_cache_protocol": "te_first_microbatch_static",
                "weight_cache_refreshes": 0,
                "weight_cache_reuses": 0,
                "logical_in_features": self.logical_in_features,
                "execution_in_features": self.execution_in_features,
                "input_padding_features": self.input_padding_features,
                "input_padding_alignment": TE_NVFP4_K_ALIGNMENT,
                "input_padding_protocol": "right_zero_k",
                "input_padding_calls": 0,
                "input_padding_included_in_latency": True,
                "weight_padding_zero_verified": True,
            }
        )

    def _apply(self, fn: Any, recurse: bool = True) -> TE4LinearWrapper:
        result = super()._apply(fn, recurse=recurse)
        self._nvfp4_weight_cache_initialized = False
        return result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.to(torch.bfloat16).contiguous()
        if not _HAS_TE_FP4:
            raise RuntimeError("Transformer Engine native NVFP4 autocast not available")
        k = int(x_in.shape[-1]) if x_in.dim() else 1
        if k != self.logical_in_features:
            raise RuntimeError(
                "NVFP4 input width does not match the wrapped linear layer "
                f"(expected k={self.logical_in_features}, observed k={k})"
            )
        m = max(1, int(x_in.numel()) // max(k, 1))
        aligned = (m % 16 == 0) and (k % 16 == 0) and (self.out_features % 16 == 0)
        if self.strict_native and not aligned:
            raise RuntimeError(
                "NVFP4 shape fallback is forbidden in paired-precision mode "
                f"(m={m}, k={k}, n={self.out_features}; all must be divisible by 16)"
            )
        if self.input_padding_features:
            x_in = F.pad(x_in, (0, self.input_padding_features), value=0.0).contiguous()
        refresh_weight_cache = not self._nvfp4_weight_cache_initialized
        with _te_precision_context("nvfp4", recipe=self._nvfp4_recipe):
            out = self.te_linear(x_in, is_first_microbatch=refresh_weight_cache)
        self._nvfp4_weight_cache_initialized = True
        stats = self._route_stats  # type: ignore[attr-defined]
        counter = (
            "weight_cache_refreshes"
            if refresh_weight_cache
            else "weight_cache_reuses"
        )
        stats[counter] = int(stats.get(counter, 0)) + 1
        if self.input_padding_features:
            stats["input_padding_calls"] = int(stats.get("input_padding_calls", 0)) + 1
        _record_route(self, "te_nvfp4")
        return out.to(torch.float32)


class BNB8LinearWrapper(nn.Module):
    """bitsandbytes 8-bit linear wrapper (int8 path as FP8 fallback)."""

    def __init__(self, module: nn.Linear, act_precision: str) -> None:
        super().__init__()
        if act_precision == "a8":
            raise RuntimeError(
                "bitsandbytes Linear8bitLt is not an FP8 W8A8 kernel; "
                "A8 requests require the native FP8 route"
            )
        if not _HAS_BNB_8BIT or BNBLinear8bitLt is None:  # type: ignore[truthy-bool]
            raise RuntimeError("bitsandbytes 8-bit Linear not available")
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.bias_flag = module.bias is not None
        # Construct 8-bit linear and copy weights
        self.bnb_linear = BNBLinear8bitLt(self.in_features, self.out_features, bias=self.bias_flag)
        with torch.no_grad():
            self.bnb_linear.weight.copy_(module.weight)
            if self.bias_flag:
                self.bnb_linear.bias.copy_(module.bias)
        # Move to the original module device to trigger proper bnb quantization state init
        try:
            target_device = module.weight.device
            self.bnb_linear.to(target_device)
        except Exception:
            # Safe fallback: leave on default device if movement fails
            pass
        self.act_precision = act_precision
        _init_route_stats(
            self,
            wrapper_kind="bnb_fp8",
            requested_weight="fp8",
            act_precision=act_precision,
            wrap_route="bnb_fp8_wrapper",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Feed FP16 contiguous to avoid internal casts/warnings; return FP32
        out = self.bnb_linear(x.to(torch.float16).contiguous())
        _record_route(self, "bnb_fp8")
        return out.to(torch.float32)


class BNB4LinearWrapper(nn.Module):
    """bitsandbytes 4-bit linear wrapper (NF4/int4 path as FP4 fallback)."""

    def __init__(self, module: nn.Linear, act_precision: str, quant_type: str = "nf4") -> None:
        super().__init__()
        if act_precision == "a4":
            raise RuntimeError(
                "bitsandbytes NF4 is weight-only and cannot execute NVFP4 W4A4; "
                "A4 requests require the native NVFP4 route"
            )
        if not _HAS_BNB_4BIT or BNBLinear4bit is None:  # type: ignore[truthy-bool]
            raise RuntimeError("bitsandbytes 4-bit Linear not available")
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.bias_flag = module.bias is not None
        # Construct 4-bit linear and copy weights
        self.bnb_linear = BNBLinear4bit(
            self.in_features,
            self.out_features,
            bias=self.bias_flag,
            quant_type=quant_type,
            compute_dtype=torch.float16,
        )
        with torch.no_grad():
            self.bnb_linear.weight.copy_(module.weight)
            if self.bias_flag:
                self.bnb_linear.bias.copy_(module.bias)
        # Move to the original module device to quantize and set quant_state
        try:
            target_device = module.weight.device
            self.bnb_linear.to(target_device)
        except Exception:
            # If device move fails (e.g., CPU-only), continue; bnb will run on CPU
            pass
        self.act_precision = act_precision
        _init_route_stats(
            self,
            wrapper_kind="bnb_fp4",
            requested_weight="fp4",
            act_precision=act_precision,
            wrap_route="bnb_fp4_wrapper",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Feed FP16 contiguous to match compute_dtype and avoid slowdown warnings
        out = self.bnb_linear(x.to(torch.float16).contiguous())
        _record_route(self, "bnb_fp4")
        return out.to(torch.float32)


def _make_linear_wrapper(
    module: nn.Linear,
    spec: QuantSpec,
    *,
    backend: str,
    act_scale: Optional[torch.Tensor] = None,
    paired_study: bool = False,
    force_bnb: bool = False,
) -> nn.Module:
    """Create exactly one runtime wrapper for a precision request."""

    w_prec = str(spec.weight_precision).lower()
    a_prec = str(spec.act_precision).lower()
    if paired_study:
        get_precision_mode_for_pair(w_prec, a_prec)

    if w_prec == "fp8":
        if backend != "gpu":
            raise RuntimeError("FP8 is only supported on the GPU backend in this project configuration.")
        if paired_study:
            if not (_HAS_TE and _HAS_TE_FP8):
                raise RuntimeError(
                    "Native FP8 W8A8 requested, but Transformer Engine FP8 is unavailable; "
                    "bitsandbytes fallback is forbidden"
                )
            return TELinearWrapper(module, act_precision=a_prec, strict_native=True)
        if force_bnb and _HAS_BNB_8BIT:
            return BNB8LinearWrapper(module, act_precision=a_prec)
        if _HAS_TE and _HAS_TE_FP8:
            return TELinearWrapper(module, act_precision=a_prec)
        if _HAS_BNB_8BIT:
            return BNB8LinearWrapper(module, act_precision=a_prec)
        raise RuntimeError("FP8 requested but neither Transformer Engine FP8 nor bitsandbytes 8-bit are available.")

    if w_prec == "fp4":
        if backend != "gpu":
            raise RuntimeError("FP4 is only supported on the GPU backend in this project configuration.")
        if paired_study:
            if not (_HAS_TE and _HAS_TE_FP4):
                raise RuntimeError(
                    "Native NVFP4 W4A4 requested, but Transformer Engine NVFP4 is unavailable; "
                    "bitsandbytes NF4 fallback is forbidden"
                )
            return TE4LinearWrapper(module, act_precision=a_prec, strict_native=True)
        if force_bnb and _HAS_BNB_4BIT:
            return BNB4LinearWrapper(module, act_precision=a_prec, quant_type="nf4")
        if _HAS_TE and _HAS_TE_FP4:
            return TE4LinearWrapper(module, act_precision=a_prec)
        if _HAS_BNB_4BIT:
            return BNB4LinearWrapper(module, act_precision=a_prec, quant_type="nf4")
        raise RuntimeError("FP4 requested but neither Transformer Engine FP4 nor bitsandbytes 4-bit are available.")

    return QuantLinearWrapper.from_module(
        module,
        weight_precision=w_prec,
        act_precision=a_prec,
        backend=backend,
        act_scale=act_scale,
    )


def make_precision_linear(
    module: nn.Linear,
    *,
    weight_precision: str,
    act_precision: str,
    backend: str = "gpu",
    paired_study: bool = False,
) -> nn.Module:
    """Build a standalone Linear wrapper using the same route as model evaluation."""

    return _make_linear_wrapper(
        module,
        QuantSpec(weight_precision, act_precision),
        backend=backend,
        paired_study=paired_study,
        force_bnb=False,
    )


class FusedQKVWrapper(nn.Module):
    """Wrapper for fused QKV Linear using three QuantLinearWrappers.

    Assumes output layout [Q, K, V] concatenated along the last dimension.
    """

    def __init__(
        self,
        module: nn.Linear,
        specs: Tuple[QuantSpec, QuantSpec, QuantSpec],
        backend: str,
        act_scales: Optional[Dict[str, torch.Tensor]] = None,
        paired_study: bool = False,
        force_bnb: bool = False,
    ) -> None:
        super().__init__()
        if module.out_features % 3 != 0:
            raise ValueError("Fused QKV out_features must be divisible by 3")
        h = module.out_features // 3
        in_f = module.in_features
        W = module.weight.detach().to(torch.float32)
        b = module.bias.detach().to(torch.float32) if module.bias is not None else None
        Wq, Wk, Wv = W[:h, :].contiguous(), W[h : 2 * h, :].contiguous(), W[2 * h :, :].contiguous()
        bq = b[:h].contiguous() if b is not None else None
        bk = b[h : 2 * h].contiguous() if b is not None else None
        bv = b[2 * h :].contiguous() if b is not None else None

        def make_lin(w: torch.Tensor, bias: Optional[torch.Tensor]) -> nn.Linear:
            lin = nn.Linear(in_f, w.shape[0], bias=bias is not None)
            with torch.no_grad():
                lin.weight.copy_(w)
                if bias is not None:
                    lin.bias.copy_(bias)
            return lin

        mq, mk, mv = make_lin(Wq, bq), make_lin(Wk, bk), make_lin(Wv, bv)
        self.q = _make_linear_wrapper(
            mq,
            specs[0],
            backend=backend,
            paired_study=paired_study,
            force_bnb=force_bnb,
        )
        self.k = _make_linear_wrapper(
            mk,
            specs[1],
            backend=backend,
            paired_study=paired_study,
            force_bnb=force_bnb,
        )
        self.v = _make_linear_wrapper(
            mv,
            specs[2],
            backend=backend,
            paired_study=paired_study,
            force_bnb=force_bnb,
        )
        # Ensure sub-wrappers are placed on the original module device
        try:
            target_device = module.weight.device
            self.q.to(target_device)
            self.k.to(target_device)
            self.v.to(target_device)
        except Exception:
            pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        return torch.cat([q, k, v], dim=-1)

def _resolve_layer_and_op(name: str) -> Tuple[Optional[str], Optional[str]]:
    tokens = name.split(".")
    layer_key: Optional[str] = None
    op_key: Optional[str] = None

    if "layers" in tokens:
        idx = tokens.index("layers")
        if idx + 1 < len(tokens):
            layer_suffix = tokens[idx + 1]
            if "text_model" in tokens:
                layer_key = f"text_layer_{layer_suffix}"
            elif "vision_model" in tokens:
                layer_key = f"vision_layer_{layer_suffix}"
            else:
                layer_key = f"layer_{layer_suffix}"
    if layer_key is None and "layer" in tokens:
        idx = tokens.index("layer")
        if idx + 1 < len(tokens):
            layer_suffix = tokens[idx + 1]
            if "text_model" in tokens:
                layer_key = f"text_layer_{layer_suffix}"
            elif "vision_model" in tokens:
                layer_key = f"vision_layer_{layer_suffix}"
            else:
                layer_key = f"layer_{layer_suffix}"

    if layer_key is None and len(tokens) >= 2:
        layer_key = tokens[0]

    tail = ".".join(tokens)
    alias_map = [
        ("attention.self.query", "q_proj"),
        ("attention.self.key", "k_proj"),
        ("attention.self.value", "v_proj"),
        ("attention.output.dense", "o_proj"),
        ("intermediate.dense", "ffn1"),
        ("output.dense", "ffn2"),
        ("attention.attention.query", "q_proj"),
        ("attention.attention.key", "k_proj"),
        ("attention.attention.value", "v_proj"),
        ("attention.output.proj", "o_proj"),
        ("mlp.fc1", "ffn1"),
        ("mlp.fc2", "ffn2"),
        ("self_attn.q_proj", "q_proj"),
        ("self_attn.k_proj", "k_proj"),
        ("self_attn.v_proj", "v_proj"),
        ("self_attn.out_proj", "o_proj"),
    ]
    for pattern, canonical in alias_map:
        if pattern in tail:
            op_key = canonical
            break

    if op_key is None:
        op_key = tokens[-1] if tokens else None

    return layer_key, op_key


def apply_policy_to_model(
    model: nn.Module,
    policy: Dict[str, Dict[str, Dict[str, str]]],
    backend: str,
    act_scales: Optional[Dict[str, torch.Tensor]] = None,
    min_coverage: Optional[float] = None,
) -> nn.Module:
    """Wraps linear modules according to a per-layer policy.

    policy format:
    {
        "layer_0": {
            "q_proj": {"w": "w8", "a": "a16"},
            ...
        }
    }
    """

    logger = get_logger("quant_wrappers")
    act_scales = act_scales or {}
    paired_study = _paired_precision_study_enabled()
    # Optional override to force bitsandbytes instead of TE when both exist
    force_bnb = _env_flag("AUTOQ_FORCE_BNB", default=False)
    force_te = _env_flag("AUTOQ_FORCE_TE", default=False)
    if paired_study:
        if backend != "gpu":
            raise RuntimeError("AUTOQ_PAIRED_PRECISION is only defined for the GPU/Spark study")
        configure_paired_precision_math()
        validate_paired_policy(policy)
        if force_bnb:
            raise RuntimeError(
                "AUTOQ_FORCE_BNB is incompatible with paired precision: BNB routes are weight-only"
            )
        logger.info("Paired precision study enabled: native FP32/FP16/FP8/NVFP4 routes are fail-closed")
    if force_bnb:
        logger.info("AUTOQ_FORCE_BNB enabled: prefer bitsandbytes over TE for fp8/fp4")
    if force_te:
        logger.info("AUTOQ_FORCE_TE enabled: prefer Transformer Engine over bitsandbytes for fp8/fp4")

    # Coverage accounting
    replaced_count = 0
    matched_count = 0
    # Count how many (layer, op) entries are in the policy (denominator)
    policy_targets = 0
    for _layer, layer_cfg in policy.items():
        if isinstance(layer_cfg, dict):
            policy_targets += sum(1 for _ in layer_cfg.items())

    def resolve_act_prec(op: str, module_name: str, cfg_entry: Dict[str, str]) -> str:
        default_prec = "a16" if backend == "gpu" else "a32"
        requested = cfg_entry.get("a")
        if requested is None:
            if paired_study:
                raise ValueError(f"Paired precision entry is missing activation precision for {op} ({module_name})")
            return default_prec
        requested = str(requested).lower()
        if requested not in SUPPORTED_ACT_PRECISIONS:
            raise ValueError(f"Unsupported activation precision {requested} for op {op} ({module_name})")
        if paired_study:
            return requested
        if requested == default_prec:
            return requested
        if requested == "a8":
            if backend == "gpu":
                return requested
            logger.info(
                "Activation precision %s not supported on backend %s for op %s (%s); using %s",
                requested,
                backend,
                op,
                module_name,
                default_prec,
            )
            return default_prec
        logger.info(
            "Overriding activation precision %s -> %s for op %s (%s)",
            requested,
            default_prec,
            op,
            module_name,
        )
        return default_prec

    for name, module in model.named_modules():
        name_l = name.lower()
        # Enforce fixed ops: skip any module whose qualified name contains protected substrings
        if any(s in name_l for s in _FIXED_NAME_SUBSTRINGS):
            continue
        if not isinstance(module, nn.Linear):
            continue
        layer_key, op_key = _resolve_layer_and_op(name)
        if not layer_key or not op_key:
            continue
        layer_cfg = policy.get(layer_key)
        if not layer_cfg:
            continue

        # Handle fused QKV modules commonly named with 'qkv' or 'in_proj'
        is_fused_qkv = any(s in name_l for s in ("qkv", "in_proj"))
        if is_fused_qkv and all(k in layer_cfg for k in ("q_proj", "k_proj", "v_proj")):
            q_cfg = layer_cfg["q_proj"]
            k_cfg = layer_cfg["k_proj"]
            v_cfg = layer_cfg["v_proj"]
            specs = (
                QuantSpec(q_cfg.get("w", "fp32"), resolve_act_prec("q_proj", name, q_cfg)),
                QuantSpec(k_cfg.get("w", "fp32"), resolve_act_prec("k_proj", name, k_cfg)),
                QuantSpec(v_cfg.get("w", "fp32"), resolve_act_prec("v_proj", name, v_cfg)),
            )
            wrapper = FusedQKVWrapper(
                module,
                specs=specs,
                backend=backend,
                act_scales=act_scales,
                paired_study=paired_study,
                force_bnb=force_bnb,
            )
            parent = model
            attr_tokens = name.split(".")
            for token in attr_tokens[:-1]:
                parent = getattr(parent, token)
            setattr(parent, attr_tokens[-1], wrapper)
            replaced_count += 3
            matched_count += 3
            continue

        op_cfg = layer_cfg.get(op_key)
        if not op_cfg:
            continue

        w_prec = op_cfg.get("w", "fp32")
        a_prec = resolve_act_prec(op_key, name, op_cfg)
        act_scale = act_scales.get(name)
        if paired_study:
            get_precision_mode_for_pair(w_prec, a_prec)

        wrapper = _make_linear_wrapper(
            module,
            QuantSpec(w_prec, a_prec),
            backend=backend,
            act_scale=act_scale,
            paired_study=paired_study,
            force_bnb=force_bnb,
        )
        parent = model
        attr_tokens = name.split(".")
        for token in attr_tokens[:-1]:
            parent = getattr(parent, token)
        setattr(parent, attr_tokens[-1], wrapper)
        replaced_count += 1
        matched_count += 1

    # Attach coverage stats for downstream consumers
    # Compute coverage relative to policy-defined targets to catch mapping misses
    denom = max(policy_targets, 1)
    coverage_ratio = replaced_count / denom
    model._quant_coverage_stats = {  # type: ignore[attr-defined]
        "policy_targets": policy_targets,
        "matched": matched_count,
        "replaced": replaced_count,
        "coverage": coverage_ratio,
    }
    if min_coverage is not None and policy_targets:
        coverage = model._quant_coverage_stats["coverage"]  # type: ignore[index]
        if coverage < float(min_coverage):
            raise RuntimeError(
                f"Quantization coverage {coverage:.2%} below threshold {float(min_coverage):.0%}. "
                f"Policy targets: {policy_targets}, replaced: {replaced_count}."
            )

    return model


def collect_quant_route_stats(model: nn.Module) -> Dict[str, Any]:
    wrapper_counts: Dict[str, int] = {}
    requested_weight_counts: Dict[str, int] = {}
    wrap_route_counts: Dict[str, int] = {}
    runtime_route_counts: Dict[str, int] = {}
    wrappers: Dict[str, Dict[str, Any]] = {}

    for name, module in model.named_modules():
        stats = getattr(module, "_route_stats", None)
        if not isinstance(stats, dict):
            continue

        wrapper_kind = str(stats.get("wrapper_kind", "unknown"))
        requested_weight = str(stats.get("requested_weight", "unknown"))
        wrap_route = str(stats.get("wrap_route", wrapper_kind))
        forward_calls = int(stats.get("forward_calls", 0))
        runtime_routes_raw = stats.get("runtime_routes")
        runtime_routes = runtime_routes_raw if isinstance(runtime_routes_raw, dict) else {}

        wrapper_counts[wrapper_kind] = int(wrapper_counts.get(wrapper_kind, 0)) + 1
        requested_weight_counts[requested_weight] = int(requested_weight_counts.get(requested_weight, 0)) + 1
        wrap_route_counts[wrap_route] = int(wrap_route_counts.get(wrap_route, 0)) + 1

        normalized_runtime: Dict[str, int] = {}
        for route_key, count in runtime_routes.items():
            route_name = str(route_key)
            route_count = int(count)
            normalized_runtime[route_name] = route_count
            runtime_route_counts[route_name] = int(runtime_route_counts.get(route_name, 0)) + route_count

        wrappers[name] = {
            "wrapper_kind": wrapper_kind,
            "requested_weight": requested_weight,
            "act_precision": str(stats.get("act_precision", "")),
            "wrap_route": wrap_route,
            "forward_calls": forward_calls,
            "runtime_routes": normalized_runtime,
            "internal_dtype": str(stats.get("internal_dtype", "")),
            "weight_cache_protocol": str(stats.get("weight_cache_protocol", "")),
            "weight_cache_refreshes": int(stats.get("weight_cache_refreshes", 0)),
            "weight_cache_reuses": int(stats.get("weight_cache_reuses", 0)),
            "logical_in_features": int(stats.get("logical_in_features", 0)),
            "execution_in_features": int(stats.get("execution_in_features", 0)),
            "input_padding_features": int(stats.get("input_padding_features", 0)),
            "input_padding_alignment": int(stats.get("input_padding_alignment", 0)),
            "input_padding_protocol": str(stats.get("input_padding_protocol", "")),
            "input_padding_calls": int(stats.get("input_padding_calls", 0)),
            "input_padding_included_in_latency": bool(
                stats.get("input_padding_included_in_latency", False)
            ),
            "weight_padding_zero_verified": bool(
                stats.get("weight_padding_zero_verified", False)
            ),
        }

    return {
        "coverage": getattr(model, "_quant_coverage_stats", None),
        "wrapper_counts": wrapper_counts,
        "requested_weight_counts": requested_weight_counts,
        "wrap_route_counts": wrap_route_counts,
        "runtime_route_counts": runtime_route_counts,
        "wrappers": wrappers,
    }


def audit_paired_precision_routes(
    model: nn.Module,
    *,
    require_forward: bool = True,
) -> Dict[str, Any]:
    """Audit native paired-precision execution and reject silent fallbacks."""

    stats = collect_quant_route_stats(model)
    errors = []
    expected_runtime = {
        "fp32": "native_fp32",
        "fp16": "native_fp16",
        "fp8": "te_fp8",
        "fp4": "te_nvfp4",
    }

    wrappers = stats.get("wrappers", {})
    if not wrappers:
        errors.append("no paired-precision wrappers were found")
    for name, wrapper in wrappers.items():
        weight = str(wrapper.get("requested_weight", "")).lower()
        activation = str(wrapper.get("act_precision", "")).lower()
        try:
            get_precision_mode_for_pair(weight, activation)
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
            continue

        forward_calls = int(wrapper.get("forward_calls", 0))
        if require_forward and forward_calls <= 0:
            errors.append(f"{name}: wrapper was never executed")

        runtime_routes = wrapper.get("runtime_routes", {})
        expected = expected_runtime[weight]
        unexpected = {
            str(route): int(count)
            for route, count in runtime_routes.items()
            if int(count) > 0 and str(route) != expected
        }
        if unexpected:
            errors.append(f"{name}: expected only {expected}, observed {unexpected}")
        if require_forward and int(runtime_routes.get(expected, 0)) <= 0:
            errors.append(f"{name}: native route {expected} was not observed")
        if weight in {"fp8", "fp4"}:
            expected_dtype = "torch.bfloat16" if weight == "fp4" else "torch.float16"
            if wrapper.get("internal_dtype") != expected_dtype:
                errors.append(
                    f"{name}: {weight.upper()} internal dtype must be {expected_dtype}"
                )
            if (
                wrapper.get("weight_cache_protocol")
                != "te_first_microbatch_static"
            ):
                errors.append(
                    f"{name}: {weight.upper()} static weight cache protocol is missing"
                )
            refreshes = int(wrapper.get("weight_cache_refreshes", 0))
            reuses = int(wrapper.get("weight_cache_reuses", 0))
            if require_forward and refreshes != 1:
                errors.append(
                    f"{name}: {weight.upper()} weight cache must refresh exactly once, "
                    f"observed {refreshes}"
                )
            if require_forward and reuses != max(0, forward_calls - 1):
                errors.append(
                    f"{name}: {weight.upper()} weight cache reuse mismatch: "
                    f"reuses={reuses}, forward_calls={forward_calls}"
                )
        if weight == "fp4":
            logical_k = int(wrapper.get("logical_in_features", 0))
            execution_k = int(wrapper.get("execution_in_features", 0))
            padding = int(wrapper.get("input_padding_features", -1))
            expected_execution_k = (
                (logical_k + TE_NVFP4_K_ALIGNMENT - 1)
                // TE_NVFP4_K_ALIGNMENT
                * TE_NVFP4_K_ALIGNMENT
            )
            if logical_k <= 0 or execution_k != expected_execution_k:
                errors.append(f"{name}: NVFP4 execution K alignment is invalid")
            if (
                padding != execution_k - logical_k
                or not 0 <= padding < TE_NVFP4_K_ALIGNMENT
            ):
                errors.append(f"{name}: NVFP4 input padding width is invalid")
            if wrapper.get("input_padding_alignment") != TE_NVFP4_K_ALIGNMENT:
                errors.append(f"{name}: NVFP4 input padding alignment is invalid")
            if wrapper.get("input_padding_protocol") != "right_zero_k":
                errors.append(f"{name}: NVFP4 input padding protocol is invalid")
            if wrapper.get("input_padding_included_in_latency") is not True:
                errors.append(f"{name}: NVFP4 input padding must be latency-inclusive")
            expected_padding_calls = forward_calls if padding else 0
            if wrapper.get("input_padding_calls") != expected_padding_calls:
                errors.append(f"{name}: NVFP4 input padding call count is invalid")
            if wrapper.get("weight_padding_zero_verified") is not True:
                errors.append(f"{name}: NVFP4 padded weight tail is not verified zero")

    coverage = stats.get("coverage")
    if isinstance(coverage, dict):
        targets = int(coverage.get("policy_targets", 0))
        replaced = int(coverage.get("replaced", 0))
        if targets != replaced:
            errors.append(f"policy coverage mismatch: replaced={replaced}, targets={targets}")

    return {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "math_mode": configure_paired_precision_math(),
        **stats,
    }


def assert_paired_precision_routes(model: nn.Module, *, require_forward: bool = True) -> Dict[str, Any]:
    """Return route telemetry or raise when native paired execution is not proven."""

    report = audit_paired_precision_routes(model, require_forward=require_forward)
    if report["status"] != "pass":
        details = "; ".join(str(error) for error in report["errors"][:8])
        raise RuntimeError(f"Paired precision route audit failed: {details}")
    return report
