from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Tuple


def _key(entry: Dict[str, Any]) -> Tuple[str, Tuple[int, ...], str, str]:
    op = entry.get("op")
    shape = tuple(int(v) for v in entry.get("shape", []))
    w = entry.get("w_prec")
    a = entry.get("a_prec")
    return op, shape, w, a


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge measurement entries into a base LUT JSON")
    parser.add_argument("--base", type=Path, required=True, help="Base LUT (JSON)")
    parser.add_argument("--measure", type=Path, required=True, help="Measurements JSON from measure_* script")
    parser.add_argument("--out", type=Path, required=True, help="Output LUT path (JSON)")
    parser.add_argument("--prefer", type=str, default="measure", choices=["measure", "base"], help="Conflict resolution policy")
    args = parser.parse_args()

    base = json.loads(args.base.read_text()) if args.base.exists() else {"backend": "", "entries": []}
    meas = json.loads(args.measure.read_text())

    idx: Dict[Tuple[str, Tuple[int, ...], str, str], Dict[str, Any]] = {}
    for e in base.get("entries", []):
        idx[_key(e)] = e

    for m in meas.get("entries", []):
        k = _key(m)
        if k in idx and args.prefer == "base":
            continue
        idx[k] = m

    merged: List[Dict[str, Any]] = list(idx.values())
    meta = {
        "merged_at": datetime.utcnow().isoformat() + "Z",
        "sources": [str(args.base), str(args.measure)],
        "base_meta": base.get("meta"),
        "measure_meta": meas.get("meta"),
    }
    version_tag = meas.get("version_tag") or base.get("version_tag")
    payload = {
        "backend": base.get("backend") or meas.get("backend", ""),
        "version_tag": version_tag,
        "meta": meta,
        "entries": merged,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote merged LUT with {len(merged)} entries to {args.out}")


if __name__ == "__main__":
    main()
