#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Environment hardening (mirrors run_full_evaluation.py)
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
    """Force CLIP/SigLIP get_*_features to return tensors for eval code."""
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


def _iter_policy_files(root: Path) -> List[Path]:
    files = [
        p
        for p in root.rglob("*.json")
        if ".ipynb_checkpoints" not in p.parts and not p.name.endswith("-checkpoint.json")
    ]
    return sorted(files)


def _parse_policy_path(policy_path: Path, policies_root: Path) -> Tuple[str, str, str, str]:
    rel = policy_path.relative_to(policies_root)
    parts = rel.parts
    if len(parts) < 3:
        raise ValueError(f"Policy path must be <family>/<model>/<backend>_<variant>.json: {policy_path}")
    family = parts[0]
    model = parts[1]
    name = policy_path.stem
    if "_" not in name:
        raise ValueError(f"Policy filename must be <backend>_<variant>.json: {policy_path.name}")
    backend, variant = name.split("_", 1)
    return family, model, backend, variant


def _default_out_dir(out_root: Path, family: str, model: str, backend: str, variant: str) -> Path:
    return out_root / f"{family}_{model}_{backend}_{variant}" / f"eval_{backend}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ImageNet1k accuracy on all policies.")
    parser.add_argument("--policies-root", type=Path, default=Path("outputs/policies"))
    parser.add_argument("--out-root", type=Path, default=Path("new_results"))
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--registry", type=Path, default=Path("config/model_registry.yaml"))
    parser.add_argument("--family", type=str, default=None, help="Optional family filter (e.g., clip).")
    parser.add_argument("--model", type=str, default=None, help="Optional model filter (e.g., vit_b16).")
    parser.add_argument("--backend", type=str, default=None, help="Optional backend filter (gpu|cpu).")
    parser.add_argument("--max-policies", type=int, default=0, help="Limit number of policies (0=all).")
    parser.add_argument("--dry-run", action="store_true", help="List targets without running.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if results exist.")
    parser.add_argument("--offline", action="store_true", help="Force HF offline mode using local cache.")
    return parser.parse_args()


def _apply_offline_env() -> None:
    # Use shared cache if available; safe to set even if absent
    os.environ.setdefault("HF_HOME", "/data/hf_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main() -> None:
    args = parse_args()
    if args.offline:
        _apply_offline_env()

    os.environ.setdefault("AUTOQ_SKIP_BASELINE_ON_INIT", "1")
    os.environ.setdefault("AUTOQ_REAL_BATCH", "16")
    os.environ.setdefault("AUTOQ_CALIB_SAMPLES", "64")
    os.environ.setdefault("AUTOQ_EVAL_SAMPLES", "512")

    policies_root = args.policies_root
    if not policies_root.exists():
        raise FileNotFoundError(f"policies root not found: {policies_root}")

    all_policies = _iter_policy_files(policies_root)
    if args.family:
        all_policies = [p for p in all_policies if p.parts[-3] == args.family]
    if args.model:
        all_policies = [p for p in all_policies if p.parts[-2] == args.model]
    if args.backend:
        all_policies = [p for p in all_policies if p.stem.startswith(f"{args.backend}_")]

    if args.max_policies and args.max_policies > 0:
        all_policies = all_policies[: args.max_policies]

    total = len(all_policies)
    if total == 0:
        print("No policies found for the given filters.")
        return

    failures: List[str] = []
    for idx, policy_path in enumerate(all_policies, start=1):
        family, model, backend, variant = _parse_policy_path(policy_path, policies_root)
        out_dir = _default_out_dir(args.out_root, family, model, backend, variant)
        summary_path = out_dir / "evaluation_summary.json"

        if summary_path.exists() and not args.overwrite:
            print(f"[{idx}/{total}] SKIP {family}/{model}/{backend}_{variant}")
            continue

        print(f"[{idx}/{total}] RUN {family}/{model}/{backend}_{variant}")
        if args.dry_run:
            print(f"  policy={policy_path}")
            print(f"  out={out_dir}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            run_suite(
                policy_path=policy_path,
                suite_path=args.suite,
                outputs_dir=out_dir,
                backend=backend,
                model_family=family,
                model_id=f"{family}_{model}",
                registry_path=args.registry,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{family}/{model}/{backend}_{variant}: {exc}")
            print(f"[{idx}/{total}] FAIL {family}/{model}/{backend}_{variant}: {exc}")

        # best-effort cleanup
        try:
            import gc
            import torch  # type: ignore

            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            gc.collect()
        except Exception:
            pass

    print(f"Done. total={total} failures={len(failures)}")
    if failures:
        print("Failures:")
        for item in failures:
            print(f"  - {item}")


if __name__ == "__main__":
    main()
