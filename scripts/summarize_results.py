#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


# -----------------------------
# Utilities
# -----------------------------


def _read_json(path: Path) -> Dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _find_summary_path(run_dir: Path, *parts: str) -> Optional[Path]:
    """
    Locate an evaluation summary file under the given run directory.

    Older runs store summaries under eval_<backend>/evaluation_summary.json,
    while newer pipelines drop them under metrics/evaluation_summary.json.
    We also allow metrics/eval_<backend>/* layouts so the helper returns the
    first existing candidate path.
    """
    candidates = []
    candidates.append(run_dir.joinpath(*parts))
    # metrics/<parts...>
    candidates.append(run_dir.joinpath("metrics", *parts))
    # metrics/eval_<backend>/<parts[1:]> when parts starts with eval_*
    if parts and parts[0].startswith("eval_"):
        candidates.append(run_dir.joinpath("metrics", parts[0], *parts[1:]))

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.is_file():
            return cand
    return None


def _flatten(prefix: str, obj: Any, out: Dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten(key, v, out)
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            key = f"{prefix}[{idx}]"
            _flatten(key, v, out)
        return
    out[prefix] = obj


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, (list, tuple, dict)):
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except Exception:
            return str(value)
    return str(value)


def _guess_backend(run_dir: Path) -> Optional[str]:
    name = run_dir.name.lower()
    if name.endswith("_gpu") or name.endswith("gpu") or "_gpu_" in name or "gpu" in name.split("_"):
        return "gpu"
    if name.endswith("_cpu") or name.endswith("cpu") or "_cpu_" in name or "cpu" in name.split("_"):
        return "cpu"
    return None


@dataclass
class Row:
    model: str
    eval_fields: Dict[str, Any]


def collect_rows(outputs_root: Path) -> List[Row]:
    rows: List[Row] = []
    for run_dir in sorted([p for p in outputs_root.iterdir() if p.is_dir()]):
        if run_dir.name in {"plots"}:
            continue
        backend = _guess_backend(run_dir)
        if backend is None:
            continue

        # Accuracy (current policy) from eval_<backend>/evaluation_summary.json
        eval_path = _find_summary_path(run_dir, f"eval_{backend}", "evaluation_summary.json")
        if eval_path is None:
            eval_path = _find_summary_path(run_dir, "evaluation_summary.json")
        eval_payload: Dict[str, Any] = {}
        if eval_path is not None:
            eval_payload = _read_json(eval_path)
        eval_fields: Dict[str, Any] = {}
        if eval_payload:
            _flatten("evaluation_summary", eval_payload, eval_fields)

        if not eval_fields:
            continue

        rows.append(Row(model=run_dir.name, eval_fields=eval_fields))
    return rows


def write_csv(rows: List[Row], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    base_fields = ["model"]
    extra_keys: List[str] = sorted({k for r in rows for k in r.eval_fields.keys()})
    fieldnames = base_fields + extra_keys
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            row = {"model": r.model}
            for key in extra_keys:
                row[key] = _stringify(r.eval_fields.get(key))
            w.writerow(row)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Summarize outputs to a main paper table CSV")
    ap.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("new_results"),
        help="Directory containing per-run evaluation summaries (default: new_results).",
    )
    ap.add_argument("--out-csv", type=Path, default=Path("outputs/paper_main_table.csv"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_rows(args.outputs_root)
    # Sort by model name for readability
    rows.sort(key=lambda r: r.model)
    write_csv(rows, args.out_csv)
    print(f"Wrote {args.out_csv} with {len(rows)} rows")


if __name__ == "__main__":
    main()
