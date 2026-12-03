#!/usr/bin/env python3
"""
Download every model referenced in config/model_registry.yaml into the local Hugging Face cache.

The script walks the registry, calls `huggingface_hub.snapshot_download` for each repo,
and prints a short per-model summary. The Hub cache is resumable, so re-running the
script only fetches missing files. By default, framework-duplicate Flax/TensorFlow
weights are excluded and safetensors are preferred over PyTorch BIN weights.

Usage:
    python scripts/download_model_zoo.py \
        --registry config/model_registry.yaml \
        --cache-dir ~/.cache/huggingface/hub
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE as DEFAULT_HF_HUB_CACHE
from huggingface_hub.utils import LocalEntryNotFoundError, RepositoryNotFoundError

RUNTIME_ASSET_PATTERNS = (
    "*.json",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "*.py",
)
RUNTIME_REQUIRED_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
)
WEIGHT_INDEX_FILES = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
SHARD_PATTERN = re.compile(
    r"^(?:model|pytorch_model)-(\d+)-of-(\d+)\.(?:safetensors|bin)$"
)


def _iter_registry_models(registry_path: Path) -> Iterator[tuple[str, dict[str, str]]]:
    payload = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    families = payload.get("families", {})
    for family, family_cfg in families.items():
        for model in family_cfg.get("models", []):
            yield family, model


def _cached_snapshot_paths(hub_id: str, cache_dir: Path | None = None) -> list[Path]:
    root = Path(cache_dir) if cache_dir is not None else Path(DEFAULT_HF_HUB_CACHE)
    repo_root = root / f"models--{hub_id.replace('/', '--')}"
    snapshots_root = repo_root / "snapshots"
    candidates = [path for path in snapshots_root.glob("*") if path.is_dir()]

    main_ref = repo_root / "refs" / "main"
    preferred = None
    if main_ref.is_file():
        revision = main_ref.read_text(encoding="utf-8").strip()
        candidate = snapshots_root / revision
        if candidate.is_dir():
            preferred = candidate
    ordered = sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)
    if preferred is not None:
        ordered = [preferred, *(path for path in ordered if path != preferred)]
    return ordered


def _indexed_weights_ready(snapshot: Path, index_path: Path) -> bool:
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    filenames = {str(filename) for filename in weight_map.values()}
    return all((snapshot / filename).is_file() for filename in filenames)


def _unindexed_weights_ready(snapshot: Path) -> bool:
    if (snapshot / "model.safetensors").is_file() or (
        snapshot / "pytorch_model.bin"
    ).is_file():
        return True

    shard_groups: dict[int, set[int]] = {}
    for path in (*snapshot.glob("*.safetensors"), *snapshot.glob("*.bin")):
        match = SHARD_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        index, total = (int(value) for value in match.groups())
        shard_groups.setdefault(total, set()).add(index)
    return any(
        indices == set(range(1, total + 1)) for total, indices in shard_groups.items()
    )


def _snapshot_runtime_ready(snapshot: Path) -> bool:
    if not all((snapshot / filename).is_file() for filename in RUNTIME_REQUIRED_FILES):
        return False
    for filename in WEIGHT_INDEX_FILES:
        index_path = snapshot / filename
        if index_path.is_file():
            return _indexed_weights_ready(snapshot, index_path)
    return _unindexed_weights_ready(snapshot)


def _already_cached(hub_id: str, cache_dir: Path | None = None) -> bool:
    return any(
        _snapshot_runtime_ready(snapshot)
        for snapshot in _cached_snapshot_paths(hub_id, cache_dir)
    )


def _runtime_allow_patterns(repo_files: Sequence[str]) -> list[str]:
    """Select one Transformers-compatible weight format plus runtime metadata."""

    safetensors = sorted(path for path in repo_files if path.endswith(".safetensors"))
    if safetensors:
        weights = safetensors
    else:
        weights = sorted(
            path
            for path in repo_files
            if Path(path).name == "pytorch_model.bin"
            or (
                Path(path).name.startswith("pytorch_model-")
                and Path(path).name.endswith(".bin")
            )
        )
    if not weights:
        raise RuntimeError("repository has no safetensors or PyTorch BIN weights")
    return [*RUNTIME_ASSET_PATTERNS, *weights]


def _download_model(
    hub_id: str,
    cache_dir: Path | None,
    allow_offline: bool,
    all_files: bool,
) -> tuple[bool, str]:
    try:
        if allow_offline:
            if _already_cached(hub_id, cache_dir):
                return True, "verified runtime snapshot (offline)"
            return False, "missing or incomplete runtime snapshot (offline mode)"
        allow_patterns = None
        if not all_files:
            repo_files = HfApi().list_repo_files(repo_id=hub_id)
            allow_patterns = _runtime_allow_patterns(repo_files)
        snapshot_path = Path(
            snapshot_download(
                repo_id=hub_id,
                cache_dir=str(cache_dir) if cache_dir else None,
                allow_patterns=allow_patterns,
            )
        )
        if not _snapshot_runtime_ready(snapshot_path):
            return False, f"downloaded snapshot failed runtime validation: {snapshot_path}"
        return (
            True,
            "downloaded (all files)" if all_files else "downloaded (runtime files)",
        )
    except LocalEntryNotFoundError:
        return False, "missing locally (offline mode)"
    except RepositoryNotFoundError as exc:
        return False, f"repository not found: {exc}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download every model listed in the model registry."
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("config/model_registry.yaml"),
        help="Path to model registry YAML.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional HuggingFace cache directory override.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify models using existing cache only (no network calls).",
    )
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Download complete repositories, including duplicate framework weights.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    registry_path = args.registry
    if not registry_path.exists():
        parser.error(f"Registry file not found: {registry_path}")

    models = list(_iter_registry_models(registry_path))
    if not models:
        print(f"No models found in registry {registry_path}", file=sys.stderr)
        return 1

    cache_dir = args.cache_dir
    if cache_dir is not None:
        cache_dir = cache_dir.expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)

    successes = 0
    print(f"Discovered {len(models)} models in {registry_path}.")
    for idx, (family, model) in enumerate(models, start=1):
        model_id = model.get("id", "<unknown>")
        hub_id = model.get("hf_hub_id")
        if not hub_id:
            print(
                f"[{idx}/{len(models)}] {model_id}: missing hf_hub_id, skipping.",
                file=sys.stderr,
            )
            continue

        prefix = f"[{idx}/{len(models)}] {family}/{model_id} ({hub_id})"
        ok, detail = _download_model(
            hub_id,
            cache_dir,
            allow_offline=args.offline,
            all_files=args.all_files,
        )
        if ok:
            successes += 1
            print(f"{prefix}: {detail}.")
        else:
            print(f"{prefix}: FAILED -> {detail}", file=sys.stderr)

    print(f"Completed: {successes}/{len(models)} models ready.")
    return 0 if successes == len(models) else 1


if __name__ == "__main__":
    raise SystemExit(main())
