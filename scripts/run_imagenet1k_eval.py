#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Environment hardening for single-process GPU evaluation
# (mirrors scripts/run_full_evaluation.py)
# ---------------------------------------------------------------------------
_DISABLE_UCX_AUTO = os.environ.get("AUTOQ_DISABLE_UCX_AUTO", "0").strip().lower() not in {"1", "true", "yes", "on"}
if _DISABLE_UCX_AUTO:
    os.environ.setdefault("UCX_TLS", "self,sm")
    os.environ.setdefault("UCX_MEMTYPE_CACHE", "n")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("RDMAV_FORK_SAFE", "1")
    os.environ.setdefault("UCX_ERROR_SIGNALS", "")
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

try:
    import torch.multiprocessing as mp  # type: ignore

    mp.set_start_method("spawn", force=True)
    import torch  # type: ignore

    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except Exception:
        pass
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def _patch_transformers_feature_outputs() -> None:
    """Force CLIP/SigLIP get_*_features to return tensors for older eval code."""
    try:
        from transformers import CLIPModel  # type: ignore

        def _wrap(fn):
            def _inner(*args, **kwargs):
                out = fn(*args, **kwargs)
                return getattr(out, "pooler_output", out)

            return _inner

        if hasattr(CLIPModel, "get_image_features"):
            CLIPModel.get_image_features = _wrap(CLIPModel.get_image_features)  # type: ignore[assignment]
        if hasattr(CLIPModel, "get_text_features"):
            CLIPModel.get_text_features = _wrap(CLIPModel.get_text_features)  # type: ignore[assignment]
    except Exception:
        pass

    try:
        from transformers import SiglipModel  # type: ignore

        def _wrap(fn):
            def _inner(*args, **kwargs):
                out = fn(*args, **kwargs)
                return getattr(out, "pooler_output", out)

            return _inner

        if hasattr(SiglipModel, "get_image_features"):
            SiglipModel.get_image_features = _wrap(SiglipModel.get_image_features)  # type: ignore[assignment]
        if hasattr(SiglipModel, "get_text_features"):
            SiglipModel.get_text_features = _wrap(SiglipModel.get_text_features)  # type: ignore[assignment]
    except Exception:
        pass


_patch_transformers_feature_outputs()

from utils.eval_suite import run_suite


DEFAULT_SUITE = Path("config/eval_imagenet1k_only.yaml")


def _infer_backend_from_policy_name(policy_path: Path) -> Optional[str]:
    name = policy_path.stem.lower()
    if name.startswith("gpu_"):
        return "gpu"
    if name.startswith("cpu_"):
        return "cpu"
    return None


def _infer_variant_from_policy_name(policy_path: Path) -> str:
    name = policy_path.stem
    if "_" in name:
        return name.split("_", 1)[1]
    return "custom"


def _infer_family_model(policy_path: Path) -> Tuple[str, str]:
    parts = policy_path.resolve().parts
    if "policies" in parts:
        idx = parts.index("policies")
        if idx + 2 < len(parts):
            return parts[idx + 1], parts[idx + 2]
    return "unknown_family", "unknown_model"


def _default_out_dir(policy_path: Path, backend: str) -> Path:
    variant = _infer_variant_from_policy_name(policy_path)
    family, model = _infer_family_model(policy_path)
    if family == "unknown_family" or model == "unknown_model":
        return Path("new_results") / f"custom_{policy_path.stem}" / f"eval_{backend}"
    return Path("new_results") / f"{family}_{model}_{backend}_{variant}" / f"eval_{backend}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ImageNet1k-only evaluation for a policy.")
    parser.add_argument("--policy", type=Path, required=True, help="Path to layer_bits.json.")
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Target backend (gpu|cpu). If omitted, inferred from policy filename.",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=DEFAULT_SUITE,
        help="Evaluation suite config (defaults to ImageNet1k-only suite).",
    )
    parser.add_argument("--model-family", type=str, default=None, help="Model family key in config/model_registry.yaml.")
    parser.add_argument("--model-id", type=str, default=None, help="Model identifier in config/model_registry.yaml.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("config/model_registry.yaml"),
        help="Model registry used to resolve evaluation defaults.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Directory to store evaluation metrics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inferred_backend = _infer_backend_from_policy_name(args.policy)
    backend = (args.backend or inferred_backend or "gpu").strip().lower()
    if backend not in {"gpu", "cpu"}:
        raise ValueError(f"Invalid backend '{backend}'. Use 'gpu' or 'cpu'.")

    out_dir = args.out or _default_out_dir(args.policy, backend)

    os.environ.setdefault("AUTOQ_SKIP_BASELINE_ON_INIT", "1")
    os.environ.setdefault("AUTOQ_REAL_BATCH", "16")
    os.environ.setdefault("AUTOQ_CALIB_SAMPLES", "64")
    os.environ.setdefault("AUTOQ_EVAL_SAMPLES", "512")

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            if (backend == "cpu") and not os.environ.get("AUTOQ_EVAL_DEVICE"):
                os.environ["AUTOQ_EVAL_DEVICE"] = "cuda"
            if not os.environ.get("AUTOQ_RETRIEVAL_DEVICE"):
                os.environ["AUTOQ_RETRIEVAL_DEVICE"] = "cuda"
    except Exception:
        pass

    results = run_suite(
        policy_path=args.policy,
        suite_path=args.suite,
        outputs_dir=out_dir,
        backend=backend,
        model_family=args.model_family,
        model_id=args.model_id,
        registry_path=args.registry,
    )
    summary = results.to_dict()
    print("Evaluation completed (ImageNet1k-only).")
    print(f"Saved to: {out_dir / 'evaluation_summary.json'}")
    print(f"Zero-shot datasets: {list(summary['zero_shot'].keys())}")


if __name__ == "__main__":
    main()
