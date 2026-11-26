"""Regenerate engine/tests/fixtures/start_kit_vectors.tsv: every scenario of
gen_vectors.lua, ONE LuaJIT process per scenario (the harness leaks state
between runs in a process), several processes at a time, results concatenated
in scenario order.

    python tools/start_kit_parity/run_all.py --jobs 3
    BALATRO_SRC=... when vendor/ is not beside the repo root.
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORACLE = HERE.parent / "headless_oracle"
GEN = HERE / "gen_vectors.lua"
FIXTURE = HERE.parent.parent / "engine" / "tests" / "fixtures" / "start_kit_vectors.tsv"


def run(args, **kw):
    return subprocess.run(["luajit", str(GEN), "all", "1", "1", *args], cwd=ORACLE,
                          capture_output=True, **kw)


def one(sid: str) -> tuple[str, bytes]:
    for attempt in range(2):
        r = run([f"={sid}"])
        if r.returncode == 0 and r.stdout:
            return sid, r.stdout
    raise SystemExit(f"scenario {sid} failed:\n{r.stderr.decode(errors='replace')[-2000:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=str(FIXTURE))
    ap.add_argument("--only", default="", help="substring filter on scenario ids (partial fixture)")
    a = ap.parse_args()
    ids = [x.strip() for x in run(["LIST"]).stdout.decode().splitlines() if x.strip()]
    if a.only:
        ids = [i for i in ids if a.only in i]
    print(f"{len(ids)} scenarios, {a.jobs} jobs", file=sys.stderr)
    t0 = time.time()
    done = 0
    results: dict[str, bytes] = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        for sid, out in ex.map(one, ids):
            results[sid] = out
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(ids)} {time.time() - t0:.0f}s", file=sys.stderr)
    with open(a.out, "wb") as f:
        for sid in ids:
            f.write(results[sid].replace(b"\r\n", b"\n"))
    print(f"wrote {a.out}: {sum(len(v) for v in results.values()):,} bytes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
