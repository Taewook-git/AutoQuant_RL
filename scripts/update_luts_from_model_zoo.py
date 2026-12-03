#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Sequence


def _discover_configs(root: Path) -> List[Path]:
    """Return sorted YAML configs, excluding any checkpoint artifacts."""
    if not root.exists():
        raise FileNotFoundError(f"Config root not found: {root}")
    configs: List[Path] = []
    for path in sorted(root.rglob("*.yaml")):
        if any(part.startswith(".ipynb_checkpoints") for part in path.parts):
            continue
        configs.append(path)
    if not configs:
        raise RuntimeError(f"No YAML configs found under {root}")
    return configs


def _run(cmd: Sequence[str]) -> None:
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _relative_stem(config: Path, root: Path) -> Path:
    rel = config.relative_to(root)
    return rel.with_suffix("")  # drop .yaml


def _fill_for_config(
    *,
    backend: str,
    lut_path: Path,
    config_path: Path,
    config_root: Path,
    measure_root: Path,
    prefer: str,
    gpu_device: str,
    warmup: int,
    repeats: int,
) -> None:
    rel_stem = _relative_stem(config_path, config_root)
    out_measure = measure_root / backend / rel_stem.with_suffix(".json")
    out_measure.parent.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [
        sys.executable,
        str(Path("latency_lut/fill_missing.py")),
        "--backend",
        backend,
        "--lut",
        str(lut_path),
        "--config",
        str(config_path),
        "--out-measure",
        str(out_measure),
        "--prefer",
        prefer,
    ]
    if backend == "gpu":
        cmd.extend(
            [
                "--device",
                gpu_device,
                "--warmup",
                str(warmup),
                "--repeats",
                str(repeats),
            ]
        )
    print(f"[lut] backend={backend} config={config_path} measure={out_measure}")
    _run(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Update latency LUTs by sweeping all configs under config/model_zoo."
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path("config/model_zoo"),
        help="Directory containing per-model YAML configs.",
    )
    parser.add_argument(
        "--measure-root",
        type=Path,
        default=Path("outputs/lut_updates"),
        help="Directory to store intermediate measurement JSON files.",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["gpu", "cpu"],
        default=["gpu", "cpu"],
        help="Backends to update (default: both).",
    )
    parser.add_argument(
        "--gpu-lut",
        type=Path,
        default=Path("latency_lut/luts/gpu_bnb.json"),
        help="Path to the GPU LUT JSON file.",
    )
    parser.add_argument(
        "--cpu-lut",
        type=Path,
        default=Path("latency_lut/luts/cpu_openvino.json"),
        help="Path to the CPU LUT JSON file.",
    )
    parser.add_argument(
        "--prefer",
        choices=["measure", "base"],
        default="measure",
        help="Preference when merging new measurements into the LUT.",
    )
    parser.add_argument(
        "--gpu-device",
        type=str,
        default="cuda:0",
        help="GPU device identifier passed to measure_gpu.py.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Warmup iterations for GPU measurements.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=50,
        help="Timing repeats for GPU measurements.",
    )
    args = parser.parse_args()

    configs = _discover_configs(args.config_root)
    args.measure_root.mkdir(parents=True, exist_ok=True)

    for backend in args.backends:
        lut_path = args.gpu_lut if backend == "gpu" else args.cpu_lut
        for cfg in configs:
            _fill_for_config(
                backend=backend,
                lut_path=lut_path,
                config_path=cfg,
                config_root=args.config_root,
                measure_root=args.measure_root,
                prefer=args.prefer,
                gpu_device=args.gpu_device,
                warmup=args.warmup,
                repeats=args.repeats,
            )


if __name__ == "__main__":
    main()
