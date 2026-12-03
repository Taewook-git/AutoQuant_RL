#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment hardening for single-process GPU evaluation
#
# UCX/NCCL stacks in some HPC images (e.g., HPC-X) can crash in single-process
# GPU runs during heavy tensor ops or when forking workers. Apply conservative
# defaults unless the user explicitly overrides via environment variables.
# ---------------------------------------------------------------------------
_DISABLE_UCX_AUTO = os.environ.get("AUTOQ_DISABLE_UCX_AUTO", "0").strip().lower() not in {"1", "true", "yes", "on"}
if _DISABLE_UCX_AUTO:
    # Prefer shared-memory only for UCX; disable memtype cache which can
    # segfault on fork; and turn off NCCL RDMA/P2P to avoid IB transport.
    os.environ.setdefault("UCX_TLS", "self,sm")
    os.environ.setdefault("UCX_MEMTYPE_CACHE", "n")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    # Make libibverbs fork-safe when any forking is used (e.g., DataLoader)
    os.environ.setdefault("RDMAV_FORK_SAFE", "1")
    # Prevent UCX from installing signal handlers that can crash on teardown
    os.environ.setdefault("UCX_ERROR_SIGNALS", "")
    # Make NCCL wait synchronously on errors (safer in HPC containers)
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")

# Avoid Hugging Face tokenizers parallelism issues after forking DataLoader workers
# Set this before importing any tokenizers/transformers modules.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Harden runtime before importing our modules or torch DataLoader
# - Limit BLAS threads to reduce contention/segfault risks in forked workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:
    import torch.multiprocessing as mp  # type: ignore

    # Prefer spawn to avoid CUDA/OMP state copy-on-fork issues
    mp.set_start_method("spawn", force=True)
    # Use file_system sharing for large CPU tensors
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

from utils.eval_suite import run_suite
from utils.evaluation_summary import validate_summary_payload


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AutoQuant full evaluation suite on a policy.")
    parser.add_argument("--policy", type=Path, required=True, help="Path to layer_bits.json.")
    parser.add_argument("--suite", type=Path, default=Path("config/eval_suite.yaml"), help="Evaluation suite config.")
    parser.add_argument("--backend", type=str, default="gpu", choices=["gpu", "cpu"], help="Target backend.")
    parser.add_argument("--model-family", type=str, default=None, help="Model family key in config/model_registry.yaml.")
    parser.add_argument("--model-id", type=str, default=None, help="Model identifier in config/model_registry.yaml.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("config/model_registry.yaml"),
        help="Model registry used to resolve evaluation defaults.",
    )
    parser.add_argument(
        "--paired-precision",
        action="store_true",
        help=(
            "Require exact Spark paired precision semantics "
            "(W32A32/W16A16/FP8-E4M3/NVFP4-E2M1) with no BNB or shape fallback."
        ),
    )
    parser.add_argument("--out", type=Path, required=True, help="Directory to store evaluation metrics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.paired_precision:
        if args.backend != "gpu":
            raise SystemExit("--paired-precision requires --backend gpu")
        if _env_flag("AUTOQ_FORCE_BNB"):
            raise SystemExit("--paired-precision forbids AUTOQ_FORCE_BNB weight-only fallback")
        os.environ["AUTOQ_PAIRED_PRECISION"] = "1"
        os.environ.setdefault("AUTOQ_MIN_COVERAGE", "1.0")
        # Keep W32A32 as IEEE FP32.  quant_wrappers repeats and verifies these
        # settings immediately before wrapping the model.
        os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    # Default to skipping baseline computation on init for evaluation runs
    os.environ.setdefault("AUTOQ_SKIP_BASELINE_ON_INIT", "1")
    # Conservative default caps for memory stability on large models
    os.environ.setdefault("AUTOQ_REAL_BATCH", "16")
    os.environ.setdefault("AUTOQ_CALIB_SAMPLES", "64")
    os.environ.setdefault("AUTOQ_EVAL_SAMPLES", "512")
    # If backend is 'cpu' but a GPU is available, prefer running evaluation compute
    # on GPU while keeping quantization backend semantics as CPU.
    # If backend is CPU but a GPU exists, run compute on GPU to speed up
    try:
        import torch  # local import to avoid hard dependency here

        if torch.cuda.is_available():
            if (args.backend == "cpu") and not os.environ.get("AUTOQ_EVAL_DEVICE"):
                os.environ["AUTOQ_EVAL_DEVICE"] = "cuda"
            if not os.environ.get("AUTOQ_RETRIEVAL_DEVICE"):
                os.environ["AUTOQ_RETRIEVAL_DEVICE"] = "cuda"
    except Exception:
        pass
    results = run_suite(
        policy_path=args.policy,
        suite_path=args.suite,
        outputs_dir=args.out,
        backend=args.backend,
        model_family=args.model_family,
        model_id=args.model_id,
        registry_path=args.registry,
    )
    summary = results.to_dict()
    if _env_flag("AUTOQ_STRICT_EVAL"):
        summary_errors = validate_summary_payload(summary)
        if summary_errors:
            for error in summary_errors:
                print(f"[strict-eval] {error}", file=sys.stderr)
            raise SystemExit(1)
    print("Evaluation completed.")
    print(f"Zero-shot datasets: {list(summary['zero_shot'].keys())}")
    if summary["few_shot"]:
        print(f"Few-shot datasets: {list(summary['few_shot'].keys())}")
    if summary["retrieval"]:
        print(f"Retrieval datasets: {list(summary['retrieval'].keys())}")
    if summary["robustness"]:
        print(f"Robustness entries: {list(summary['robustness'].keys())}")


if __name__ == "__main__":
    main()
