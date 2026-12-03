#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import List, Tuple


def run_once(config: Path, backend: str, seed: int, save_dir: Path) -> Tuple[int, float, Path]:
    env = os.environ.copy()
    # Inject/override seed via a temporary config copy
    cfg_tmp = save_dir / f"cfg_seed_{seed}.yaml"
    cfg_text = Path(config).read_text(encoding="utf-8")
    # naive: add/override seed at top
    cfg_text = f"seed: {seed}\n" + cfg_text
    cfg_tmp.write_text(cfg_text, encoding="utf-8")
    out_dir = save_dir / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["python", "train_search.py", "--config", str(cfg_tmp), "--backend", backend]
    print(f"[run] seed={seed} -> {out_dir}")
    subprocess.run(cmd, check=True, cwd=str(Path(__file__).resolve().parents[1]))
    # Collect score from results.csv last line: supports new run-dir layout
    # Prefer outputs under the seed save_dir (AUTOQ_RUN_SAVE_DIR), else global outputs
    candidates = []
    # 1) New layout under save_dir: <save_dir>/<run_dir>/results.csv
    for p in save_dir.rglob("results.csv"):
        candidates.append(p)
    # 2) Fallback: global outputs tree
    for p in (Path("outputs")).rglob("results.csv"):
        candidates.append(p)
    # Pick latest by mtime
    res = None
    if candidates:
        res = max(candidates, key=lambda p: p.stat().st_mtime)
    best = -1e9
    if res.exists():
        last = res.read_text(encoding="utf-8").strip().splitlines()[-1]
        parts = last.split(",")
        if len(parts) >= 2:
            try:
                best = float(parts[1])
            except Exception:
                best = -1e9
    # Resolve policy path near results.csv if available
    pol = None
    if res is not None:
        pol_path = Path(res).parent / "layer_bits.json"
        if pol_path.exists():
            pol = pol_path
    if pol is None:
        # Fallbacks: search in save_dir or global outputs
        pols = list(save_dir.rglob("layer_bits.json")) + list(Path("outputs").rglob("layer_bits.json"))
        if pols:
            pol = max(pols, key=lambda p: p.stat().st_mtime)
        else:
            pol = Path("outputs") / "layer_bits.json"
    return seed, best, pol


def main() -> None:
    ap = argparse.ArgumentParser(description="Run AutoQuant search across multiple seeds and pick best policy")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--backend", type=str, default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--save_dir", type=Path, default=Path("outputs/multi_seeds"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 21])
    args = ap.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    results: List[Tuple[int, float, Path]] = []
    for s in args.seeds:
        sd = args.save_dir / f"seed_{s}"
        sd.mkdir(parents=True, exist_ok=True)
        os.environ["AUTOQ_RUN_SAVE_DIR"] = str(sd)
        try:
            results.append(run_once(args.config, args.backend, s, sd))
        except subprocess.CalledProcessError as e:
            print(f"[warn] seed {s} failed: {e}")
            continue

    if not results:
        print("No successful runs")
        return
    # Pick best by reward
    results.sort(key=lambda t: t[1], reverse=True)
    best_seed, best_score, best_policy = results[0]
    print(f"best_seed={best_seed} reward={best_score:.4f}")
    # Symlink/copy the best policy
    link_path = args.save_dir / "best_policy.json"
    try:
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(best_policy.resolve())
    except Exception:
        shutil.copyfile(best_policy, link_path)
    # Save summary
    (args.save_dir / "summary.json").write_text(
        json.dumps(
            {"best_seed": best_seed, "best_reward": best_score, "policy_path": str(best_policy)}, indent=2
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
