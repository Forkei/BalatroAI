"""The default build (mimalloc's C sources via cc-rs) must work in a
conda-activated Windows shell, which exports MinGW `CC`/`AR`/`CXX`.

Regression for `engine-py/.cargo/config.toml`: without its empty
`*_x86_64_pc_windows_msvc` overrides cc-rs drives the MinGW archiver with
MSVC flags and `libmimalloc-sys` fails to build.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CRATE = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not sys.platform.startswith("win") or not shutil.which("cargo"),
                    reason="MSVC-target build quirk of Windows hosts")
def test_mimalloc_builds_with_mingw_cc_ar_in_env(tmp_path):
    env = dict(os.environ)
    env.update(CC="x86_64-w64-mingw32-gcc.exe", AR="x86_64-w64-mingw32-ar.exe",
               CXX="x86_64-w64-mingw32-g++.exe")
    r = subprocess.run(
        ["cargo", "build", "--release", "-p", "libmimalloc-sys", "--target-dir", str(tmp_path)],
        cwd=CRATE, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
