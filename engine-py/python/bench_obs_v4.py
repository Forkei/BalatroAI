"""Env-only cost of observation v4 on a REALISTIC policy trace (no NN in the timed loop).

A trace is recorded once with the real policy driving an obs_version-4 env (the
policy ignores the new keys; v4 masks are a subset of v3's, so the recorded
actions are legal in every arm) and replayed with identical seeds through

  v3            obs_version 3 (new fields exist but are zero; legacy behaviour)
  v4 nopreview  obs_version 4, preview=false (all new columns except sub_play /
                the preview columns of g_pv)
  v4 preview    obs_version 4, preview=true (the default)

using ``step_arrays`` on a dedicated rayon pool. Reports us/env-step (wall of the
parallel region) and the per-phase CPU breakdown from ``vec.profile_stats``
(summed over threads), plus the share of steps taken in SelectingHand (the only
state that pays for the preview). Medians over ``--reps`` interleaved repetitions.

    python engine-py/python/bench_obs_v4.py --ckpt CKPT [--n 512] [--threads 6]

Keep it polite on a shared machine: <= 6 threads, ~1 minute.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=6)
_t, _ = _pre.parse_known_args()
os.environ["RAYON_NUM_THREADS"] = str(_t.threads)

import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
sys.path.insert(0, str(HERE.parent.parent / "mcts"))

import balatro_env as be  # noqa: E402

BASE = {"unlock_mode": "random", "stake": 1}
ARMS = {
    "v3": dict(BASE, obs_version=3),
    "v4 nopreview": dict(BASE, obs_version=4, preview=False),
    "v4 preview": dict(BASE, obs_version=4, preview=True),
}
G_STATE = None


def get_trace(ckpt, n, steps, trace_dir: Path):
    path = trace_dir / f"bench_v4_trace_n{n}_s{steps}.npz"
    if not path.exists():
        assert ckpt, f"no cached trace {path}; pass --ckpt to record one"
        from test_array_equivalence import record_trace
        trace_dir.mkdir(parents=True, exist_ok=True)
        print(f"recording {steps}-step v4 trace at N={n} ...", flush=True)
        record_trace(ckpt, ARMS["v4 preview"], n, steps, 888_000 + n, path,
                     schedule=False, fallback_p=0.0)
    return np.load(path)


def replay(t, n, cfg, threads, warm):
    seeds = [int(x) for x in t["seeds"]]
    S = t["a_type"].shape[0]
    vec = be.BalatroVecEnv(n, cfg, threads=threads)
    vec.reset_arrays(seeds)
    spec = be.env_spec()
    P = spec["PACKED"]["obs_f"]["global"]
    g_off = P["offset"]
    bufs = vec.buffers()
    acts = [[np.ascontiguousarray(t[k][s]) for k in
             ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")] for s in range(S)]
    tt = 0.0
    hand_rows = 0
    steps_timed = 0
    for s in range(S):
        if s == warm:
            tt = 0.0
            vec.profile(True)
            vec.profile_stats(True)
        a = time.perf_counter()
        vec.step_arrays(*acts[s])
        tt += time.perf_counter() - a
        if s >= warm:
            # state one-hot index 1 = SelectingHand (spec G_STATE = 0)
            hand_rows += int((bufs["obs_f"][:, g_off + 1] > 0.5).sum())
            steps_timed += n
    stats = vec.profile_stats(True)
    return tt / (S - warm), stats, hand_rows / max(1, steps_timed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("BALATRO_CKPT"))
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--trace-dir", default=str(HERE / "tests" / "_traces"))
    a = ap.parse_args()
    t = get_trace(a.ckpt, a.n, a.steps, Path(a.trace_dir))
    n = a.n
    res = {k: [] for k in ARMS}
    for r in range(a.reps):
        for name, cfg in ARMS.items():
            res[name].append(replay(t, n, cfg, a.threads, a.warm))
    print(f"\nN={n} threads={a.threads} ({a.steps - a.warm} timed vec steps, {a.reps} reps, median)")
    med = lambda v: float(np.median(v))
    base = None
    for name in ARMS:
        wall = med([x[0] for x in res[name]])
        us = wall / n * 1e6
        st = res[name][-1][1]
        k = st["env_steps"]
        per = lambda x: x / 1e3 / k
        hand = med([x[2] for x in res[name]])
        # median across reps of the per-env-step phase CPU (us)
        ph = lambda key: med([x[1][key] / 1e3 / x[1]["env_steps"] for x in res[name]])
        print(f"  {name:13s}: {us:6.2f} us/env-step wall ({n / wall:9.0f} env-steps/s) | CPU us/env-step: "
              f"decode {ph('decode_ns'):.3f} step {ph('step_ns'):.3f} reset {ph('reset_ns'):.3f} "
              f"obs+mask write {ph('write_ns'):.3f} | SelectingHand share {100 * hand:.1f}%")
        if name == "v3":
            base = ph("write_ns")
        elif base is not None:
            print(f"                 obs+mask write vs v3: {ph('write_ns') - base:+.3f} us CPU per env-step")
    w_off = med([x[1]["write_ns"] / 1e3 / x[1]["env_steps"] for x in res["v4 nopreview"]])
    w_on = med([x[1]["write_ns"] / 1e3 / x[1]["env_steps"] for x in res["v4 preview"]])
    print(f"\n  preview cost = write(v4 preview) - write(v4 nopreview) = {w_on - w_off:+.3f} us CPU per env-step "
          f"(target <= 15)")


if __name__ == "__main__":
    main()
