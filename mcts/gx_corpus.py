"""Expert-iteration Step 1: discover a supervised (obs -> action) corpus.

Runs the v2 seeded+targeted Go-Explore on a set of TRAINING Gold seeds, extracts
the BEST trajectory found per seed (deepest / winning line from game start),
replays it to recover the (obs, mask, taken-action) pair at every real decision
point, encodes each taken action into the policy's factored action struct
(a_type / a_sub / a_ptr / a_tgt / a_ntgt) -- reusing exactly the encoding that
`actions_to_dicts` inverts, so `policy.evaluate` can score its log-prob -- and
saves everything to a single .npz for behavior cloning (`bc_train.py`).

Parallel across seeds (one process each). Deterministic: the engine reproduces
a stored trajectory exactly from reset (Go-Explore never calls determinize).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "engine-py", "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import balatro_env as be  # noqa: E402
from policy import (  # noqa: E402
    SUBSETS, MAX_TGT, A_PLAY, A_DISCARD, A_SELL_J, A_SELL_C, A_USE_C, A_MOVE_J,
    A_BUY, A_BUY_USE, A_OPEN_PACK, A_PICK_PACK,
)
import go_explore as gx  # noqa: E402
from common import OBS_SPECS, MASK_SPECS  # noqa: E402

_SUB_INDEX = {s: i for i, s in enumerate(SUBSETS)}


def dict_to_struct(d: dict, env=None):
    """Inverse of policy.actions_to_dicts: action-dict -> factored struct
    (a_type, a_sub, a_ptr, a_tgt[MAX_TGT], a_ntgt) for the logprob path.

    `a_sub` / `a_tgt` index the 10-slot hand WINDOW. Pass the env the action is
    taken in: its Cerulean Bell permutation (`BalatroEnv.to_window_action`)
    turns real hand positions (what `legal_actions()` gives) into window slots;
    a dict already carrying `"slots": "window"` passes through. Without `env`
    the dict's positions are used as given (exact unless a Bell card sits at
    hand index 10 or more)."""
    if env is not None:
        d = env.to_window_action(d)
    t = int(d["type"])
    a_sub = a_ptr = a_ntgt = 0
    a_tgt = [0] * MAX_TGT
    if t in (A_PLAY, A_DISCARD):
        a_sub = _SUB_INDEX[tuple(sorted(int(x) for x in d["cards"]))]
    elif t in (A_SELL_J, A_SELL_C, A_BUY, A_BUY_USE, A_OPEN_PACK):
        a_ptr = int(d["index"])
    elif t == A_MOVE_J:
        a_ptr = int(d["index"])
        a_tgt[0] = int(d["to"])
        a_ntgt = 1
    elif t in (A_USE_C, A_PICK_PACK):
        a_ptr = int(d.get("index", 0))
        tg = [int(x) for x in d.get("targets", [])]
        a_ntgt = len(tg)
        for j, x in enumerate(tg[:MAX_TGT]):
            a_tgt[j] = x
    return t, a_sub, a_ptr, a_tgt, a_ntgt


def replay_pairs(seed, cfg, trajectory):
    """Replay a trajectory from reset; yield (obs, mask, struct) at each real
    decision (>=2 legal). Returns (pairs, final_ante, ok)."""
    env = be.BalatroEnv(cfg)
    env.reset(seed)
    pairs = []
    for a in trajectory:
        if env.done:
            break
        legal = env.legal_actions()
        if not legal:
            break
        if len(legal) >= 2:
            pairs.append((env.obs(), env.masks(), dict_to_struct(a, env)))
        try:
            env.step(a)
        except be.IllegalActionError:
            return pairs, int(env.info().get("ante", 0)), False
    return pairs, int(env.info().get("ante", 0)), True


def _work(args):
    (i, prefix, pad, cfg, ckpt, tries, iterations, K, time_cap, strong, scale) = args
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    seed = gx._seed_str(prefix, i, pad)
    try:
        base, best, archive = gx.explore_seed(
            seed, cfg, ckpt, dev, iterations, K, 0.0, time_cap,
            tries=tries, return_archive=True, strong=strong, scale=scale)
        entry = gx.best_entry(archive)
        pairs, replay_ante, ok = replay_pairs(seed, cfg, entry.trajectory)
        # outcome-only trajectory signals (no tactics): depth, win, engine score.
        w = float(entry.ante) + (10.0 if entry.won else 0.0)
        outcome = (float(entry.ante), 1.0 if entry.won else 0.0,
                   float(entry.best_score))
        # ARCHETYPE signature: the trajectory's FINAL joker-id set (the built
        # engine) -- broadcast to every pair so the corpus can be clustered by
        # archetype. EXPLORATION/analysis metadata only; never enters the reward.
        final_jokers = (list(map(int, np.asarray(pairs[-1][0]["jokers_id"])))
                        if pairs else [0] * 10)
        return (seed, dict(base=base, gx_ante=best["ante"], gx_won=best["won"],
                           outcome=outcome, final_jokers=final_jokers,
                           entry_ante=entry.ante, entry_won=bool(entry.won),
                           entry_score=entry.best_score, replay_ante=replay_ante,
                           replay_ok=ok, n_pairs=len(pairs), weight=w),
                pairs, None)
    except Exception:
        return (seed, None, None, traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="SOLVE")
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--end", type=int, default=280)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--unlock", default="fresh")
    ap.add_argument("--ckpt", default="training/priors/run9_gold_latest.pt")
    ap.add_argument("--tries", type=int, default=16)
    ap.add_argument("--iterations", type=int, default=20000)
    ap.add_argument("--K", type=int, default=35)
    ap.add_argument("--time-cap", type=float, default=90.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="scratchpad/gx_corpus.npz")
    ap.add_argument("--strong", action="store_true",
                    help="use v3 strengthened discovery to build the corpus")
    ap.add_argument("--scale", action="store_true",
                    help="ride exponential branches (parity with the findability run)")
    a = ap.parse_args()
    cfg = {"unlock_mode": a.unlock, "stake": a.stake}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    jobs = [(i, a.prefix, a.pad, cfg, a.ckpt, a.tries, a.iterations, a.K,
             a.time_cap, a.strong, a.scale) for i in range(a.start, a.end)]

    import multiprocessing as mp
    all_pairs = []
    metas = []
    t0 = time.time()
    with mp.Pool(processes=min(a.workers, len(jobs))) as pool:
        for seed, meta, pairs, err in pool.imap_unordered(_work, jobs):
            if err:
                print(f"{seed}: ERROR\n{err}", flush=True)
                continue
            metas.append((seed, meta))
            for (obs, mask, struct) in pairs:
                all_pairs.append((obs, mask, struct, meta["weight"],
                                  meta["outcome"], meta["final_jokers"]))
            print(f"DONE {seed}: entry_ante={meta['entry_ante']} "
                  f"won={meta['entry_won']} pairs={meta['n_pairs']} "
                  f"replay_ok={meta['replay_ok']}(ante={meta['replay_ante']}) "
                  f"pol_b1={meta['base']['best_of_1']} "
                  f"pol_b{a.tries}={meta['base']['best_ante']}", flush=True)

    # ---- stack + save ----
    if not all_pairs:
        print("NO PAIRS -- aborting", flush=True)
        return
    save = {}
    for k in OBS_SPECS:
        save[f"obs_{k}"] = np.stack([np.asarray(p[0][k]) for p in all_pairs])
    for k in MASK_SPECS:
        save[f"mask_{k}"] = np.stack([np.asarray(p[1][k]) for p in all_pairs])
    save["a_type"] = np.asarray([p[2][0] for p in all_pairs], dtype=np.int64)
    save["a_sub"] = np.asarray([p[2][1] for p in all_pairs], dtype=np.int64)
    save["a_ptr"] = np.asarray([p[2][2] for p in all_pairs], dtype=np.int64)
    save["a_tgt"] = np.asarray([p[2][3] for p in all_pairs], dtype=np.int64)
    save["a_ntgt"] = np.asarray([p[2][4] for p in all_pairs], dtype=np.int64)
    save["weight"] = np.asarray([p[3] for p in all_pairs], dtype=np.float32)
    save["g_ante"] = np.asarray([p[4][0] for p in all_pairs], dtype=np.float32)
    save["g_won"] = np.asarray([p[4][1] for p in all_pairs], dtype=np.float32)
    save["g_score"] = np.asarray([p[4][2] for p in all_pairs], dtype=np.float32)
    save["g_finaljokers"] = np.asarray([p[5] for p in all_pairs], dtype=np.int64)
    np.savez_compressed(a.out, **save)

    # ---- corpus stats ----
    antes = [m["entry_ante"] for _, m in metas]
    wins = sum(int(m["entry_won"]) for _, m in metas)
    bad = sum(1 for _, m in metas if not m["replay_ok"])
    hist = {}
    for x in antes:
        hist[x] = hist.get(x, 0) + 1
    print("\n=== CORPUS STATS ===", flush=True)
    print(f"seeds={len(metas)} trajectories={len(metas)} "
          f"pairs={len(all_pairs)} wins={wins} replay_mismatch={bad}", flush=True)
    print(f"entry-ante histogram: "
          f"{dict(sorted(hist.items()))}", flush=True)
    print(f"mean entry ante={np.mean(antes):.2f} "
          f"time={time.time()-t0:.0f}s  wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
