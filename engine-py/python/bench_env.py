"""Env-only throughput: dict API vs lean array API on a REALISTIC action trace.

No NN in the timed loop. A trace is recorded once with the real policy
(checkpoint, GPU, greedy=False; schedule-free, unlock_mode=random, stake 1) and
then replayed, with identical seeds, through

  (a) OLD:  ``policy.actions_to_dicts`` + ``fill_fallbacks`` + ``vec.step(dicts)``
            (the Python glue the trainer pays today)         -> Python dict outputs
  (b) NEW:  ``vec.step_arrays(...)``                          -> packed buffers
            (+ the Rust-internal phase breakdown from ``profile_stats``)

at N=512 and N=1024 with ``threads`` rayon threads (a dedicated pool for (b); the
global pool, capped via RAYON_NUM_THREADS, for (a) which has no `threads` knob).
(a) and (b) are interleaved ``--reps`` times; medians are reported.

    python engine-py/python/bench_env.py --ckpt CKPT [--ns 512 1024] [--threads 8]

NOTE: "OLD" is the dict API of the CURRENT build (it also profits from the single-
pass masks / obs_into / mimalloc changes). The pre-F1 baseline (commit 1e180e1,
~12 us/env-step at N=512) needs a separate build of that commit on PYTHONPATH,
run with ``--old-only``.

Traces are cached in ``--trace-dir`` (re-used if present; no GPU needed then).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=8)
_t, _ = _pre.parse_known_args()
os.environ["RAYON_NUM_THREADS"] = str(_t.threads)  # before the global pool starts

import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
sys.path.insert(0, str(HERE.parent.parent / "mcts"))

import balatro_env as be  # noqa: E402
from policy import actions_to_dicts  # noqa: E402

CFG = {"unlock_mode": "random", "stake": 1}


def get_trace(ckpt, n, steps, trace_dir: Path):
    path = trace_dir / f"bench_trace_n{n}_s{steps}.npz"
    if not path.exists():
        assert ckpt, f"no cached trace {path}; pass --ckpt to record one"
        from test_array_equivalence import record_trace
        trace_dir.mkdir(parents=True, exist_ok=True)
        print(f"recording {steps}-step trace at N={n} ...", flush=True)
        record_trace(ckpt, CFG, n, steps, 777_000 + n, path, schedule=False, fallback_p=0.0)
    return np.load(path)


def run_old(t, n):
    seeds = [int(x) for x in t["seeds"]]
    S = t["a_type"].shape[0]
    vec = be.BalatroVecEnv(n, CFG)
    obs, mask, _ = vec.reset(seeds)
    return vec, obs, S


def timed_old(t, n, warm):
    vec, obs, S = run_old(t, n)
    t_glue = t_step = 0.0
    for s in range(S):
        arr = [t[k][s] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")]
        if s == warm:
            t_glue = t_step = 0.0
        a = time.perf_counter()
        dicts = actions_to_dicts(*arr, np.asarray(obs["consumables_id"]),
                                 np.asarray(obs["pack_id"]))
        for i, d in enumerate(dicts):
            if d is None:
                dicts[i] = vec.legal_actions(i)[0]
        b = time.perf_counter()
        obs, rew, term, trunc, mask, infos = vec.step(dicts)
        c = time.perf_counter()
        t_glue += b - a
        t_step += c - b
    m = S - warm
    return t_glue / m, t_step / m


def timed_new(t, n, warm, threads, profile=False):
    seeds = [int(x) for x in t["seeds"]]
    S = t["a_type"].shape[0]
    vec = be.BalatroVecEnv(n, CFG, threads=threads)
    vec.reset_arrays(seeds)
    acts = [[np.ascontiguousarray(t[k][s]) for k in
             ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")] for s in range(S)]
    tt = 0.0
    for s in range(S):
        if s == warm:
            tt = 0.0
            if profile:
                vec.profile(True)
                vec.profile_stats(True)
        a = time.perf_counter()
        vec.step_arrays(*acts[s])
        tt += time.perf_counter() - a
    stats = vec.profile_stats(True) if profile else None
    return tt / (S - warm), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("BALATRO_CKPT"))
    ap.add_argument("--ns", type=int, nargs="+", default=[512, 1024])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warm", type=int, default=15)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--trace-dir", default=str(HERE / "tests" / "_traces"))
    ap.add_argument("--old-only", action="store_true",
                    help="only the dict API (works with a pre-array-API balatro_env build)")
    a = ap.parse_args()
    print(f"threads={a.threads} (dict API: global pool RAYON_NUM_THREADS={os.environ['RAYON_NUM_THREADS']}; "
          f"array API: dedicated pool of {a.threads})")
    for n in a.ns:
        t = get_trace(a.ckpt, n, a.steps, Path(a.trace_dir))
        fb = float((t["a_type"] < 0).mean())
        old_glue, old_step, new_step = [], [], []
        stats = None
        for r in range(a.reps):
            g, s = timed_old(t, n, a.warm)
            old_glue.append(g)
            old_step.append(s)
            if not a.old_only:
                ns_, stats = timed_new(t, n, a.warm, a.threads, profile=(r == a.reps - 1))
                new_step.append(ns_)
        med = lambda v: float(np.median(v))
        og, os_ = med(old_glue), med(old_step)
        old_total = og + os_
        print(f"\nN={n}  ({a.steps - a.warm} timed vec steps, fallback rows {100 * fb:.2f}%)")
        print(f"  OLD dict API (this build): actions_to_dicts+fallbacks {og * 1e3:7.2f} ms + vec.step {os_ * 1e3:7.2f} ms"
              f" = {old_total * 1e3:7.2f} ms/step -> {n / old_total:9.0f} env-steps/s, {old_total / n * 1e6:6.2f} us/env-step")
        if a.old_only:
            print(f"  (reps old total ms/step: {[round((x + y) * 1e3, 2) for x, y in zip(old_glue, old_step)]})")
            continue
        nn = med(new_step)
        print(f"  NEW array API: step_arrays                         {nn * 1e3:7.2f} ms/step"
              f" -> {n / nn:9.0f} env-steps/s, {nn / n * 1e6:6.2f} us/env-step   ({old_total / nn:.1f}x)")
        if stats and stats["env_steps"]:
            k = stats["env_steps"]
            per = lambda x: x / 1e3 / k
            print(f"  NEW breakdown (CPU-us per env-step, summed over threads): decode {per(stats['decode_ns']):.3f} | "
                  f"engine step {per(stats['step_ns']):.3f} | auto-reset {per(stats['reset_ns']):.3f} | "
                  f"obs+mask write {per(stats['write_ns']):.3f}; sequential plan {per(stats['plan_ns']):.3f}; "
                  f"parallel-region wall {per(stats['wall_ns']):.3f} us/env-step")
        print(f"  (reps old total ms/step: {[round((x + y) * 1e3, 2) for x, y in zip(old_glue, old_step)]}; "
              f"new: {[round(x * 1e3, 2) for x in new_step]})")


if __name__ == "__main__":
    main()
