"""pytest configuration for engine-py/python/tests.

`test_policy_static.py` is a CLI battery (needs --ckpt and a GPU; its test_*
helpers take positional data, not fixtures), so pytest must not collect it:

    python python/tests/test_policy_static.py --ckpt X.pt --n-states 30000

Shared-machine manners: a test process never takes more than a fifth of the
GPU's memory (`BALATRO_TEST_VRAM_FRACTION` overrides, 0 disables the cap).
"""

import os

collect_ignore = ["test_policy_static.py"]

try:
    import torch

    _frac = float(os.environ.get("BALATRO_TEST_VRAM_FRACTION", "0.2"))
    if torch.cuda.is_available() and _frac > 0:
        torch.cuda.set_per_process_memory_fraction(_frac)
except Exception:  # pragma: no cover - no torch / no GPU
    pass
