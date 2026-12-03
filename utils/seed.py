from __future__ import annotations

import os
import random
from typing import Optional
import os


def set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
        torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
        # Optional stricter determinism controls
        if os.environ.get("AUTOQ_STRICT_DETERMINISTIC", "0") == "1":
            try:
                torch.use_deterministic_algorithms(True)  # type: ignore[attr-defined]
            except Exception:
                pass
            # Suggest deterministic TE settings
            os.environ.setdefault("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
            # If necessary, disable FlashAttention for determinism
            if os.environ.get("AUTOQ_DISABLE_FLASH_ATTN", "0") == "1":
                os.environ.setdefault("NVTE_FLASH_ATTN", "0")
    except Exception:
        pass
