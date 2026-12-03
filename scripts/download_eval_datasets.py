#!/usr/bin/env python3
from __future__ import annotations

"""
Utility for downloading the evaluation datasets referenced in Evaluation.md.

The script focuses on openly redistributable corpora (Flowers102, Caltech101,
Oxford-IIIT Pets, Food101, EuroSAT, RESISC45, Stanford Cars, FGVC Aircraft,
DTD, SUN397, CIFAR-10/100, STL-10, GTSRB, Country211, PatchCamelyon,
ImageNetV2, ImageNet-R, Flickr30k Karpathy JSON). Datasets with restricted
licenses (ImageNet-1k, ObjectNet, ImageNet-A, ImageNet-Sketch) are surfaced
as manual actions so that users acknowledge the original terms.

Examples
--------
Download the core zero-shot suite:
  python scripts/download_eval_datasets.py --suite zeroshot-core

Download specific datasets into a custom folder:
  python scripts/download_eval_datasets.py --root data/eval --datasets flowers102 imagenet_v2

List available dataset keys:
  python scripts/download_eval_datasets.py --list
"""

import argparse
import textwrap
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional


class DownloadError(RuntimeError):
    """Raised when a dataset cannot be downloaded."""


class DependencyError(RuntimeError):
    """Raised when an optional dependency is missing."""


def _load_torchvision():
    try:
        import torchvision.datasets  # type: ignore
    except ModuleNotFoundError as exc:
        raise DependencyError("torchvision is required; install via `pip install torchvision scipy`") from exc
    return torchvision.datasets


def _load_hf_datasets():
    try:
        from datasets import load_dataset  # type: ignore
    except ModuleNotFoundError as exc:
        raise DependencyError("datasets is required; install via `pip install datasets`") from exc
    return load_dataset


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _write_manual_notice(target: Path, message: str) -> None:
    _ensure_parent(target)
    target.write_text(textwrap.dedent(message).strip() + "\n", encoding="utf-8")


@dataclass(frozen=True)
class TorchvisionSpec:
    dataset_cls: str
    splits: List[dict]
    extra_kwargs: Dict[str, object] | None = None


@dataclass(frozen=True)
class HuggingFaceConfig:
    config: Optional[str]
    split: str
    alias: str


@dataclass(frozen=True)
class HuggingFaceSpec:
    dataset_path: str
    configs: List[HuggingFaceConfig]


@dataclass(frozen=True)
class ScriptSpec:
    script: str
    args: List[str]


@dataclass(frozen=True)
class DatasetHandler:
    description: str
    handler: Callable[[Path, argparse.Namespace], None]


def register_torchvision(
    name: str,
    spec: TorchvisionSpec,
) -> DatasetHandler:
    def _runner(root: Path, args: argparse.Namespace) -> None:
        datasets = _load_torchvision()
        dataset_cls = getattr(datasets, spec.dataset_cls, None)
        if dataset_cls is None:
            raise DownloadError(f"torchvision.datasets has no entry '{spec.dataset_cls}' (upgrade torchvision?)")

        dataset_root = root / name
        dataset_root.mkdir(parents=True, exist_ok=True)
        for split_kwargs in spec.splits:
            kwargs = dict(split_kwargs)
            if spec.extra_kwargs:
                kwargs.update(spec.extra_kwargs)
            # Torchvision datasets expect str paths
            kwargs["root"] = str(dataset_root)
            kwargs["download"] = True
            dataset_cls(**kwargs)

    description = f"Torchvision dataset {spec.dataset_cls}"
    return DatasetHandler(description=description, handler=_runner)


def register_huggingface(
    name: str,
    spec: HuggingFaceSpec,
) -> DatasetHandler:
    def _runner(root: Path, args: argparse.Namespace) -> None:
        load_dataset = _load_hf_datasets()
        dataset_root = root / name
        dataset_root.mkdir(parents=True, exist_ok=True)

        for config in spec.configs:
            target_dir = dataset_root / config.alias
            if target_dir.exists() and any(target_dir.iterdir()):
                print(f"[skip] {name}:{config.alias} already exists at {target_dir}")
                continue

            ds = load_dataset(
                path=spec.dataset_path,
                name=config.config,
                split=config.split,
                cache_dir=str(args.hf_cache) if args.hf_cache else None,
            )
            print(f"[save] {name}:{config.alias} -> {target_dir}")
            ds.save_to_disk(str(target_dir))

    description = f"Hugging Face dataset {spec.dataset_path}"
    return DatasetHandler(description=description, handler=_runner)


def register_script(name: str, spec: ScriptSpec) -> DatasetHandler:
    def _runner(root: Path, args: argparse.Namespace) -> None:
        script_path = Path(__file__).resolve().parent / spec.script
        if not script_path.exists():
            raise DownloadError(f"helper script {script_path} not found")
        cmd = ["python", str(script_path), "--root", str(root / name)]
        cmd.extend(spec.args)
        import subprocess

        print(f"[exec] {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    description = f"Helper script {spec.script}"
    return DatasetHandler(description=description, handler=_runner)


def register_manual(name: str, notice: str) -> DatasetHandler:
    def _runner(root: Path, args: argparse.Namespace) -> None:
        target = root / name / "README.txt"
        _write_manual_notice(target, notice)
        print(f"[info] Manual steps required for '{name}'. See {target}.")

    return DatasetHandler(description="Manual download required", handler=_runner)


def _download_file(url: str, out_path: Path, chunk_size: int = 1 << 20) -> None:
    if out_path.exists():
        print(f"[skip] {out_path} exists")
        return
    _ensure_parent(out_path)
    print(f"[download] {url} -> {out_path}")
    with urllib.request.urlopen(url) as response, out_path.open("wb") as out_file:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
    print(f"[done] {out_path}")


def register_flickr30k_annotations(name: str) -> DatasetHandler:
    karpathy_url = "http://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip"

    def _runner(root: Path, args: argparse.Namespace) -> None:
        dataset_root = root / name
        dataset_root.mkdir(parents=True, exist_ok=True)
        zip_path = dataset_root / "caption_datasets.zip"
        _download_file(karpathy_url, zip_path)
        target_json = dataset_root / "dataset_flickr30k.json"
        if target_json.exists():
            print(f"[skip] {target_json} exists")
            return
        with zipfile.ZipFile(zip_path, "r") as archive:
            member_name = None
            for info in archive.infolist():
                if info.filename.endswith("dataset_flickr30k.json"):
                    member_name = info.filename
                    break
            if member_name is None:
                raise DownloadError("dataset_flickr30k.json not found in caption_datasets.zip")
            print(f"[extract] {member_name} -> {target_json}")
            archive.extract(member_name, dataset_root)
        extracted = dataset_root / member_name  # type: ignore[name-defined]
        if extracted.exists() and extracted.resolve() != target_json.resolve():
            target_json.write_bytes(extracted.read_bytes())
            extracted.unlink()
        print(
            "[info] Downloaded Flickr30k Karpathy annotations. Obtain Flickr30k images separately "
            "via the official license or Kaggle (`kaggle datasets download hsankesara/flickr-image-dataset`)."
        )

    description = "Flickr30k Karpathy JSON (annotations only)"
    return DatasetHandler(description=description, handler=_runner)


TORCHVISION_DATASETS: Dict[str, TorchvisionSpec] = {
    "caltech101": TorchvisionSpec(
        dataset_cls="Caltech101",
        splits=[{"target_type": "category"}],
    ),
    "flowers102": TorchvisionSpec(
        dataset_cls="Flowers102",
        splits=[{"split": split} for split in ("train", "val", "test")],
    ),
    "oxford_pets": TorchvisionSpec(
        dataset_cls="OxfordIIITPet",
        splits=[{"split": split} for split in ("trainval", "test")],
    ),
    "food101": TorchvisionSpec(
        dataset_cls="Food101",
        splits=[{}],
    ),
    "sun397": TorchvisionSpec(
        dataset_cls="SUN397",
        splits=[{}],
    ),
    "dtd": TorchvisionSpec(
        dataset_cls="DTD",
        splits=[{"split": split} for split in ("train", "val", "test")],
    ),
    "stanford_cars": TorchvisionSpec(
        dataset_cls="StanfordCars",
        splits=[{"split": split} for split in ("train", "test")],
    ),
    "fgvc_aircraft": TorchvisionSpec(
        dataset_cls="FGVCAircraft",
        splits=[{"split": split} for split in ("train", "val", "test")],
    ),
    "cifar10": TorchvisionSpec(
        dataset_cls="CIFAR10",
        splits=[{"train": True}, {"train": False}],
    ),
    "cifar100": TorchvisionSpec(
        dataset_cls="CIFAR100",
        splits=[{"train": True}, {"train": False}],
    ),
    "stl10": TorchvisionSpec(
        dataset_cls="STL10",
        splits=[{"split": split} for split in ("train", "test", "unlabeled")],
    ),
    "eurosat": TorchvisionSpec(
        dataset_cls="EuroSAT",
        splits=[{}],
    ),
    "resisc45": TorchvisionSpec(
        dataset_cls="RESISC45",
        splits=[{}],
    ),
    "gtsrb": TorchvisionSpec(
        dataset_cls="GTSRB",
        splits=[{"split": split} for split in ("train", "test")],
    ),
}


HF_DATASETS: Dict[str, HuggingFaceSpec] = {
    "country211": HuggingFaceSpec(
        dataset_path="nateraw/country211",
        configs=[HuggingFaceConfig(config=None, split="train", alias="train")],
    ),
    "patch_camelyon": HuggingFaceSpec(
        dataset_path="patch_camelyon",
        configs=[
            HuggingFaceConfig(config=None, split="train", alias="train"),
            HuggingFaceConfig(config=None, split="validation", alias="validation"),
            HuggingFaceConfig(config=None, split="test", alias="test"),
        ],
    ),
    "imagenet_r": HuggingFaceSpec(
        dataset_path="axiong/imagenet-r",
        configs=[HuggingFaceConfig(config=None, split="test", alias="test")],
    ),
}


SCRIPT_DATASETS: Dict[str, ScriptSpec] = {
    "coco_karpathy": ScriptSpec(script="download_coco_karpathy.py", args=[]),
}


MANUAL_DATASETS: Dict[str, str] = {
    "imagenet": """
        Download ImageNet-1k from the official site (https://image-net.org/download.php),
        agree to the terms, and extract the `train` and `val` folders under this directory.
        Recommended layout:
            imagenet/
              train/
              val/
        Create synset subfolders (or symlinks) as provided in the official archives.
    """,
    "imagenet_v2": """
        Download the three ImageNetV2 test sets from https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/main.
        Grab the ZIP archives (matched-frequency, top-images, threshold-0.7), extract them, and place the resulting
        folders under this directory:
            imagenet_v2/
              matched-frequency/
              top-images/
              threshold-0.7/
        Ensure each folder contains WNID subdirectories with images (same structure as ImageNet validation).
    """,
    "imagenet1k": """
        Download ImageNet-1k from the official site (https://image-net.org/download.php),
        agree to the terms, and extract the `ILSVRC2012_img_train.tar` and `ILSVRC2012_img_val.tar`
        archives into this directory. Expected structure:
            imagenet1k/
              train/
              val/
        Use the provided helper scripts from ImageNet (or torchvision's `prepare_data.py`) to split
        the validation set into per-class folders if needed. Respect the dataset license.
    """,
    "imagenet_a": """
        Obtain ImageNet-A from https://github.com/hendrycks/natural-adv-examples.
        Place the extracted `imagenet-a` folder here. Respect the dataset license.
    """,
    "imagenet_sketch": """
        Download ImageNet-Sketch from https://github.com/HaohanWang/ImageNet-Sketch.
        Extract into `imagenet_sketch/` with the standard split files.
    """,
}


def build_dataset_registry() -> Dict[str, DatasetHandler]:
    registry: Dict[str, DatasetHandler] = {}

    for name, spec in TORCHVISION_DATASETS.items():
        registry[name] = register_torchvision(name, spec)
    for name, spec in HF_DATASETS.items():
        registry[name] = register_huggingface(name, spec)
    for name, spec in SCRIPT_DATASETS.items():
        registry[name] = register_script(name, spec)
    registry["flickr30k"] = register_flickr30k_annotations("flickr30k")
    for name, notice in MANUAL_DATASETS.items():
        registry[name] = register_manual(name, notice)

    return registry


SUITES: Dict[str, List[str]] = {
    "zeroshot-core": [
        "caltech101",
        "flowers102",
        "oxford_pets",
        "food101",
        "sun397",
        "dtd",
        "stanford_cars",
        "fgvc_aircraft",
        "cifar10",
        "cifar100",
        "stl10",
        "eurosat",
        "resisc45",
        "gtsrb",
        "country211",
        "patch_camelyon",
    ],
    "robustness": [
        "imagenet_v2",
        "imagenet_r",
        "imagenet_a",
        "imagenet_sketch",
    ],
    "retrieval": [
        "coco_karpathy",
        "flickr30k",
    ],
    "clip-eval": [
        "caltech101",
        "flowers102",
        "oxford_pets",
        "food101",
        "sun397",
        "dtd",
        "stanford_cars",
        "fgvc_aircraft",
        "cifar10",
        "cifar100",
        "stl10",
        "eurosat",
        "resisc45",
        "gtsrb",
        "country211",
        "patch_camelyon",
        "imagenet1k",
        "imagenet_v2",
        "imagenet_r",
        "imagenet_a",
        "imagenet_sketch",
        "coco_karpathy",
        "flickr30k",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download evaluation datasets for AutoQuant benchmarks.")
    parser.add_argument("--root", type=Path, default=Path("data"), help="Root directory for downloaded datasets.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help="Specific dataset keys to download.",
    )
    parser.add_argument(
        "--suite",
        action="append",
        default=[],
        choices=sorted(SUITES.keys()),
        help="Named suite(s) to download (can be repeated).",
    )
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=None,
        help="Optional cache directory passed to Hugging Face `load_dataset`.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available dataset keys and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the datasets that would be downloaded without performing any action.",
    )
    return parser.parse_args()


def list_datasets(registry: Dict[str, DatasetHandler]) -> None:
    print("Available datasets:")
    for name in sorted(registry.keys()):
        description = registry[name].description
        print(f"  {name:18s} {description}")
    print("\nSuites:")
    for suite, datasets in SUITES.items():
        print(f"  {suite:18s} {', '.join(datasets)}")


def expand_selection(args: argparse.Namespace, registry: Dict[str, DatasetHandler]) -> List[str]:
    selected: List[str] = []
    if args.datasets:
        selected.extend(args.datasets)
    for suite in args.suite:
        selected.extend(SUITES.get(suite, []))
    if not selected:
        raise ValueError("No datasets selected. Provide --datasets, --suite, or both.")
    # Preserve order while removing duplicates
    seen = set()
    unique: List[str] = []
    for name in selected:
        if name not in registry:
            raise KeyError(f"Unknown dataset key '{name}'. Use --list to see options.")
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def main() -> None:
    args = parse_args()
    registry = build_dataset_registry()

    if args.list:
        list_datasets(registry)
        return

    try:
        datasets = expand_selection(args, registry)
    except (KeyError, ValueError) as exc:
        print(f"[error] {exc}")
        print("Use --list to inspect available dataset keys.")
        raise SystemExit(1) from exc

    if args.dry_run:
        print("Dry run; datasets that would be processed:")
        for name in datasets:
            print(f"  {name}")
        return

    root = args.root.expanduser().resolve()
    success: List[str] = []
    failures: List[str] = []

    for name in datasets:
        handler = registry[name].handler
        try:
            handler(root, args)
            success.append(name)
        except DependencyError as exc:
            print(f"[dependency-missing] {name}: {exc}")
            failures.append(name)
        except DownloadError as exc:
            print(f"[failed] {name}: {exc}")
            failures.append(name)
        except Exception as exc:  # pragma: no cover - catch-all to keep loop alive
            print(f"[failed] {name}: {exc}")
            failures.append(name)

    print("\nSummary")
    print("-------")
    print(f"Success ({len(success)}): {', '.join(success) if success else 'none'}")
    print(f"Failures ({len(failures)}): {', '.join(failures) if failures else 'none'}")


if __name__ == "__main__":
    main()
