"""CPU cost of env revision 5 (reach and capacity): env step, packed row width, policy forward.

No checkpoint and no GPU: every net is freshly initialised (the cost of a forward does not depend
on the weights) and every number is a median over interleaved repetitions on a shared machine, so
read ratios, not absolutes.

    python bench_r5.py [--n 256] [--steps 60] [--threads 4] [--reps 5]

Arms
  env     revision 3 / 4 / 5 on the same seeds, first-legal-action policy (a_type -1 = the env's
          fallback), `step_arrays` on a dedicated rayon pool: us per env step and the width of the
          packed observation row; a long-hand variant (Painted Deck + Palette: 11-12 cards, reach legal).
  policy  `act_packed` of a revision-4 net on revision-4 observations versus a revision-5 net on
          revision-5 observations of the same seeds, at the token bucket those states need, and the
          revision-5 net on a synthetic full board (hand 32, 24 jokers, 16 consumables) at every K.
  merge   the cost of `BalatroPolicy._merge_r5` alone.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_t, _ = _pre.parse_known_args()
os.environ["RAYON_NUM_THREADS"] = str(_t.threads)

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(HERE))
import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import policy as PO  # noqa: E402
from policy import BalatroPolicy  # noqa: E402

SPEC = be.env_spec()
X5 = SPEC["X5"]
LONG = {"deck": "b_painted", "start_kit": {"vouchers": ["v_palette"]}}


def med(xs):
    return statistics.median(xs)


def make_vec(n, cfg, threads, seed0=1000):
    vec = be.BalatroVecEnv(n, cfg, threads=threads)
    bufs = vec.buffers()
    vec.reset_arrays(list(range(seed0, seed0 + n)))
    return vec, bufs


def first_legal_step(vec, n):
    neg = np.full(n, -1, dtype=np.int64)
    tg = np.full((n, PO.MAX_TGT), -1, dtype=np.int64)
    vec.step_arrays(neg, neg.copy(), neg.copy(), tg, np.zeros(n, dtype=np.int64))


def bench_env(n, steps, threads, reps):
    print(f"\n== env: {n} envs, {threads} threads, first-legal policy, {steps} steps x {reps} reps ==")
    print(f"packed float row: " + ", ".join(
        f"{k}={v}" for k, v in (("OBS_F", SPEC["PACKED"]["OBS_F"]), ("OBS_F_V3", SPEC["PACKED"]["OBS_F_V3"]),
                                ("x5", SPEC["PACKED"]["obs_f"]["x5"]["len"]), ("OBS_I", SPEC["PACKED"]["OBS_I"]),
                                ("MASK_B", SPEC["PACKED"]["MASK_B"]), ("MASK_I", SPEC["PACKED"]["MASK_I"]))))
    arms = {
        "r3": {"obs_version": 3, "unlock_mode": "random"},
        "r4": {"obs_version": 4, "unlock_mode": "random"},
        "r5": {"obs_version": 5, "unlock_mode": "random"},
        "r4 long": {"obs_version": 4, "unlock_mode": "random", **LONG},
        "r5 long": {"obs_version": 5, "unlock_mode": "random", **LONG},
    }
    envs = {k: make_vec(n, c, threads) for k, c in arms.items()}
    for k, (v, _) in envs.items():
        for _ in range(10):
            first_legal_step(v, n)
    ts = {k: [] for k in arms}
    for _ in range(reps):
        for k, (v, _) in envs.items():
            t = time.perf_counter()
            for _ in range(steps):
                first_legal_step(v, n)
            ts[k].append((time.perf_counter() - t) / (steps * n) * 1e6)
    for k in arms:
        print(f"  {k:<8} {med(ts[k]):7.2f} us/env-step  ({1e6 / med(ts[k]):9.0f} env steps/s)")
    return envs


def collect(cfg, n, steps, threads, pol, seed0=2000):
    """Real states of `n` games after `steps` steps of a freshly initialised net acting (sampling)."""
    vec, bufs = make_vec(n, cfg, threads, seed0)
    for _ in range(steps):
        o = P.obs_dict(torch.from_numpy(bufs["obs_f"].copy()), torch.from_numpy(bufs["obs_i"].copy()))
        m = P.mask_dict(torch.from_numpy(bufs["mask_b"].copy()), torch.from_numpy(bufs["mask_i"].copy()))
        with torch.no_grad():
            ip, _ = pol.act_packed(o, m, False, k_tokens=24)
        a = ip.numpy()
        vec.step_arrays(*[np.ascontiguousarray(x) for x in (
            a[:, PO.IP_TYPE], a[:, PO.IP_SUB], a[:, PO.IP_PTR],
            a[:, PO.IP_TGT:PO.IP_TGT + PO.MAX_TGT], a[:, PO.IP_NTGT])])
    o = P.obs_dict(torch.from_numpy(bufs["obs_f"].copy()), torch.from_numpy(bufs["obs_i"].copy()))
    m = P.mask_dict(torch.from_numpy(bufs["mask_b"].copy()), torch.from_numpy(bufs["mask_i"].copy()))
    return o, m


def synthetic_full_board(o, m, n_hand, n_jok, n_cons):
    """The real rows of `o` with the x5 rows filled up to the given counts."""
    o = {k: v.clone() for k, v in o.items()}
    m = {k: v.clone() for k, v in m.items()}
    x5, x5id, mx = o["x5"], o["x5_id"], m["mask_x5"]
    for r in range(min(n_hand - 16, X5["HAND_X5"])):
        b = X5["HAND"] + r * SPEC["F_CARD"]
        x5[:, b + PO.C_PRESENT] = 1.0
        x5[:, b + PO.C_RANK + (r % 13)] = 1.0
        x5[:, b + PO.C_SUIT + r % 4] = 1.0
    mx[:, X5["M_CARD"]:X5["M_CARD"] + min(n_hand - 16, X5["HAND_X5"])] = True
    for r in range(min(n_jok - 10, X5["JOK_X5"])):
        x5[:, X5["JOKERS"] + r * SPEC["F_JOKER"] + PO.J_PRESENT] = 1.0
        x5id[:, X5["ID_JOKERS"] + r] = 5 + r
    for r in range(min(n_cons - 4, X5["CONS_X5"])):
        x5[:, X5["CONS"] + r * SPEC["F_CONS"] + PO.CO_PRESENT] = 1.0
        x5id[:, X5["ID_CONS"] + r] = 9 + r
    return o, m


def time_act(pol, o, m, k, reps, warm=2):
    ts = []
    with torch.no_grad():
        for i in range(reps + warm):
            t = time.perf_counter()
            pol.act_packed(o, m, False, k_tokens=k)
            if i >= warm:
                ts.append((time.perf_counter() - t) * 1e3)
    return med(ts)


def bench_policy(n, steps, threads, reps):
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    print(f"\n== policy: act_packed on CPU ({threads} torch threads), d_model 256 / 4 layers / d_trunk 1024 (trainer defaults), rows {n} ==")
    kw = dict(d_model=256, n_layers=4, n_heads=8, d_ff=1024, d_trunk=1024, obs_v4=True)
    p4 = BalatroPolicy(**kw).eval()
    p5 = BalatroPolicy(obs_r5=True, **kw).eval()
    print(f"parameters: r4 net {PO.count_params(p4):,}   r5 net {PO.count_params(p5):,}   (+{PO.count_params(p5) - PO.count_params(p4):,})")
    o4, m4 = collect({"obs_version": 4, "unlock_mode": "random"}, n, min(steps, 25), threads, p4)
    o5, m5 = collect({"obs_version": 5, "unlock_mode": "random"}, n, min(steps, 25), threads, p5)
    c4 = PO.token_counts_np({k: v.numpy() for k, v in o4.items() if k in ("hand", "jokers", "consumables", "shop", "pack")})
    c5 = PO.token_counts_np({k: v.numpy() for k, v in o5.items()})
    k4 = PO.pick_k(int(c4.max()), p4.k_buckets)
    k5 = PO.pick_k(int(c5.max()), p5.k_buckets)
    print(f"present tokens at the sampled states: median {int(np.median(c5))}, p99 {int(np.percentile(c5, 99))}, max {int(c5.max())} -> bucket r4 {k4} / r5 {k5}")
    rows = []
    for _ in range(reps):
        a = time_act(p4, o4, m4, k4, 1)
        b = time_act(p5, o5, m5, k5, 1)
        rows.append((a, b))
    a, b = med([r[0] for r in rows]), med([r[1] for r in rows])
    print(f"  act, typical boards (K={k5}):  r4 net {a:8.1f} ms   r5 net {b:8.1f} ms   ratio {b / a:5.2f}")
    # same K for both: isolates the merge + the wider tables
    k_same = PO.pick_k(int(c5.max()))
    a2 = med([time_act(p4, o4, m4, k_same, 1) for _ in range(reps)])
    b2 = med([time_act(p5, o5, m5, k_same, 1) for _ in range(reps)])
    print(f"  act, same K={k_same}:          r4 net {a2:8.1f} ms   r5 net {b2:8.1f} ms   ratio {b2 / a2:5.2f}")
    # the merge alone
    ts = []
    for _ in range(max(reps, 5)):
        t = time.perf_counter()
        p5._merge_r5(o5, m5)
        ts.append((time.perf_counter() - t) * 1e3)
    print(f"  _merge_r5 alone: {med(ts):.2f} ms for {n} rows")
    # full boards at every K
    of, mf = synthetic_full_board(o5, m5, 32, 24, 16)
    cf = PO.token_counts_np({k: v.numpy() for k, v in of.items()})
    print(f"synthetic full board (hand 32, jokers 24, consumables 16): {int(cf.min())}..{int(cf.max())} present tokens")
    for k in p5.k_buckets:
        if k < int(cf.max()) and k != p5.k_buckets[-1]:
            continue
        print(f"  act, K={k:>3}: {time_act(p5, of, mf, k, max(2, reps // 2)):8.1f} ms")
    print(f"  act at the sampled states, every bucket (the cost of a larger K when the rows are mostly empty):")
    for k in p5.k_buckets:
        if k < int(c5.max()):
            continue
        print(f"    K={k:>3}: {time_act(p5, o5, m5, k, max(2, reps // 2)):8.1f} ms")


def main():
    ap = argparse.ArgumentParser(parents=[_pre])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--skip-env", action="store_true")
    ap.add_argument("--skip-policy", action="store_true")
    a = ap.parse_args()
    if not a.skip_env:
        bench_env(a.n, a.steps, a.threads, a.reps)
    if not a.skip_policy:
        bench_policy(a.n, a.steps, a.threads, a.reps)


if __name__ == "__main__":
    main()
