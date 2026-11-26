"""The existing policy must run UNCHANGED on obs_version 4 buffers.

Drives the same policy (greedy, bf16 autocast like the trainer) through the lean
array API on three envs started from identical seeds:

  A  obs_version 3                                       (legacy)
  B  obs_version 4, all defaults                         (skip mask + move budget 3 + leak closure)
  C  obs_version 4, mask_unmodeled_skips=false, move_budget=-1
                                                         (ONLY the leak closure differs from A)

The policy ignores the new keys, so as long as the obs/masks it reads are equal the
actions are equal. For every env this finds the first step where A's and B's (and
A's and C's) greedy actions differ and classifies the cause at that step by diffing
the two arms' state (obs keys the policy reads, masks).

    python engine-py/python/policy_v4_divergence.py --ckpt CKPT [--n 256] [--steps 200]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "mcts"))

import balatro_env as be  # noqa: E402
import packed  # noqa: E402

BASE = {"unlock_mode": "random", "stake": 1}
ARMS = {
    "A v3": dict(BASE, obs_version=3),
    "B v4 default": dict(BASE, obs_version=4),
    "C v4 leak-closure only": dict(BASE, obs_version=4, mask_unmodeled_skips=False, move_budget=-1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("BALATRO_CKPT"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    from common import load_policy, OBS_SPECS, MASK_SPECS, to_torch

    dev = torch.device("cuda")
    pol = load_policy(a.ckpt, dev)
    n, S = a.n, a.steps
    seeds = [123_000 + i for i in range(n)]
    envs, bufs = {}, {}
    for name, cfg in ARMS.items():
        v = be.BalatroVecEnv(n, cfg, threads=a.threads)
        v.reset_arrays(seeds)
        envs[name], bufs[name] = v, v.buffers()

    acts = {k: [] for k in ARMS}
    views = {k: [] for k in ARMS}  # per step: (obs-keys-read-by-policy copies, masks)
    for s in range(S):
        for name, v in envs.items():
            obs, masks = packed.unpack(bufs[name], int_dtype="int64")
            snap_o = {k: np.array(obs[k]) for k in OBS_SPECS}
            snap_m = {k: np.array(masks[k]) for k in MASK_SPECS}
            views[name].append((snap_o, snap_m))
            ot = to_torch(snap_o, OBS_SPECS, dev)
            mt = to_torch(snap_m, MASK_SPECS, dev)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = pol.act(ot, mt, greedy=True)
            arr = packed.actions_to_arrays(out)
            acts[name].append(tuple(np.array(x) for x in arr))
            v.step_arrays(*arr)

    # The new keys are ignored: acting on the FULL packed dict (all 21 float/id keys,
    # v4 fields included) equals acting on the keys the policy reads.
    obs, masks = packed.unpack(bufs["B v4 default"], int_dtype="int64")
    full = {k: torch.as_tensor(np.asarray(v)).to(dev) for k, v in obs.items()}
    assert set(full) > set(OBS_SPECS), "v4 keys missing from the packed dict"
    part = to_torch({k: np.asarray(obs[k]) for k in OBS_SPECS}, OBS_SPECS, dev)
    mt = to_torch({k: np.asarray(masks[k]) for k in MASK_SPECS}, MASK_SPECS, dev)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        o1 = pol.act(full, mt, greedy=True)
        o2 = pol.act(part, mt, greedy=True)
    assert all(torch.equal(o1[k], o2[k]) for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt"))
    print(f"policy acts identically on the full packed dict ({len(full)} keys incl. the 6 v4 fields) "
          f"and on the {len(OBS_SPECS)} keys it reads")

    def first_div(x, y):
        d = np.full(n, -1)
        for s in range(S):
            same = np.ones(n, bool)
            for p, q in zip(acts[x][s], acts[y][s]):
                same &= (p == q).reshape(n, -1).all(1)
            d[(d < 0) & ~same] = s
        return d

    def classify(x, y, d):
        """At the first divergent step the states are identical (same history);
        say what differs between what the policy READ in the two arms."""
        causes = {}
        for i in np.flatnonzero(d >= 0):
            s = d[i]
            (ox, mx), (oy, my) = views[x][s], views[y][s]
            keys = [f"obs.{k}" for k in OBS_SPECS if not np.array_equal(ox[k][i], oy[k][i])]
            keys += [f"mask.{k}" for k in MASK_SPECS if not np.array_equal(mx[k][i], my[k][i])]
            key = ",".join(keys) if keys else "NOTHING (nondeterminism!)"
            causes[key] = causes.get(key, 0) + 1
        return causes

    for y in ("B v4 default", "C v4 leak-closure only"):
        d = first_div("A v3", y)
        div = d[d >= 0]
        print(f"\nA v3 vs {y}: {n} envs x {S} greedy steps (N={n})")
        print(f"  envs that diverge: {len(div)}/{n}; "
              f"first divergence step: min {div.min() if len(div) else '-'}, "
              f"median {int(np.median(div)) if len(div) else '-'}, "
              f"identical for the first {int(div.min()) if len(div) else S} steps in every env")
        print(f"  envs identical for all {S} steps: {int((d < 0).sum())}")
        ident = {k: int(((d < 0) | (d >= k)).sum()) for k in (5, 10, 25, 50, 100) if k <= S}
        print(f"  envs with identical actions for the first k steps: {ident} (of {n})")
        for k, c in sorted(classify("A v3", y, d).items(), key=lambda kv: -kv[1]):
            print(f"    {c:4d} envs: first divergence caused by differing {k}")


if __name__ == "__main__":
    main()
