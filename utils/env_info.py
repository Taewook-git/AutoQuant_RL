from __future__ import annotations

import json
import os
import platform
from datetime import datetime
from typing import Any, Dict


def _safe_import(module: str):
    try:
        return __import__(module)
    except Exception:  # noqa: BLE001
        return None


def collect_env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "env": {},
    }
    # Torch / CUDA
    torch = _safe_import("torch")
    if torch is not None:
        try:
            info["torch"] = {
                "version": getattr(torch, "__version__", ""),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": getattr(torch.version, "cuda", None),
                "cudnn_version": getattr(torch.backends, "cudnn", None) and torch.backends.cudnn.version(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            }
        except Exception:  # noqa: BLE001
            pass

    # Transformer Engine
    te = _safe_import("transformer_engine") or _safe_import("transformer_engine.pytorch")
    if te is not None:
        try:
            version = getattr(te, "__version__", None)
        except Exception:  # noqa: BLE001
            version = None
        info["transformer_engine"] = {"version": version}

    # bitsandbytes
    bnb = _safe_import("bitsandbytes")
    if bnb is not None:
        version = getattr(bnb, "__version__", None)
        info["bitsandbytes"] = {"version": version}

    # OpenVINO
    ov = _safe_import("openvino")
    if ov is not None:
        try:
            version = getattr(ov, "__version__", None)
        except Exception:  # noqa: BLE001
            version = None
        info["openvino"] = {"version": version}

    # Selected environment variables for determinism/TE
    for key in ("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "NVTE_FLASH_ATTN", "CUDA_VISIBLE_DEVICES"):
        if key in os.environ:
            info["env"][key] = os.environ[key]

    return info


def version_tag(meta: Dict[str, Any]) -> str:
    t = []
    torch = meta.get("torch", {})
    te = meta.get("transformer_engine", {})
    bnb = meta.get("bitsandbytes", {})
    ov = meta.get("openvino", {})
    t.append(f"torch-{torch.get('version')}")
    if torch.get("cuda_version"):
        t.append(f"cuda-{torch.get('cuda_version')}")
    if te:
        t.append(f"te-{te.get('version')}")
    if bnb:
        t.append(f"bnb-{bnb.get('version')}")
    if ov:
        t.append(f"ov-{ov.get('version')}")
    return "+".join(filter(None, t))


def main() -> None:
    meta = collect_env_info()
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

