"""Same-luck replay (docs/SAME_LUCK.md): study seeds, recording, forced demonstrations, the update override.

* replay: a demonstration reproduces its play bit for bit (full packed-row hashes at every step, `--sl-debug`
  mode), ends on its last action with the same return; restores give the start row back;
* divergence: a corrupted fingerprint or action aborts the demonstration before the step, cleanly;
* lifecycle: K plays per seed, play 1 counted and plays 2..K / demonstrations excluded, best = argmax with
  ties to the earliest, demonstration iff margin, demonstration lanes <= D, queue cap, snapshots freed,
  hard-pool resets never become study seeds;
* statistics: `EpisodeStats.step(exclude)`;
* update: the arrays handed to the updater (advantage, value target, old log-prob of demonstration rows;
  every other row unchanged); GAE stays per lane and per episode;
* trainer: smoke with the flag, resume note, refusals, and the flag with --sl-share 0 is inert.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
from policy import IP_COLS, IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE, IP_VALID, MAX_TGT  # noqa: E402
from randpol import random_actions  # noqa: E402
from same_luck import COLS7, Fingerprint, SameLuck  # noqa: E402

torch.set_num_threads(3)
TYPE_OFF = P.PACKED["mask_b"]["action_type_mask"]["offset"]
CFG = {"obs_version": 5, "unlock_mode": "random", "stake": 1, "auto_order": True}


def _env(n, seed=0, cfg=CFG):
    vec = be.BalatroVecEnv(n, cfg, threads=2)
    host, arrays = P.alloc_buffers(n, pin_memory=False)
    vec.bind_buffers(arrays)
    vec.reset_arrays([f"SL{seed}_{i}" for i in range(n)])
    return vec, host, arrays


def _step(vec, ipn):
    return vec.step_arrays(np.ascontiguousarray(ipn[:, IP_TYPE]), np.ascontiguousarray(ipn[:, IP_SUB]),
                           np.ascontiguousarray(ipn[:, IP_PTR]),
                           np.ascontiguousarray(ipn[:, IP_TGT:IP_TGT + MAX_TGT]),
                           np.ascontiguousarray(ipn[:, IP_NTGT]))


def _rand_ipn(arrays, rng, n):
    a = random_actions(P.mask_dict(arrays["mask_b"], arrays["mask_i"]), rng)
    ipn = np.zeros((n, IP_COLS), dtype=np.int64)
    ipn[:, IP_TYPE], ipn[:, IP_SUB], ipn[:, IP_PTR] = a[0], a[1], a[2]
    ipn[:, IP_TGT:IP_TGT + MAX_TGT], ipn[:, IP_NTGT] = a[3], a[4]
    ipn[:, IP_VALID] = (a[0] >= 0)
    return ipn


def _drive(n=8, steps=600, T=8, seed=0, hook=None, pre_hook=None, sl_kw=None, cfg=CFG, setup=None):
    """The trainer's call order with a random legal policy: pre_step -> step_arrays -> take_finished ->
    post_step. `hook(sl, vec, arrays, t, done)` runs after every post_step; `pre_hook(sl, step)` before
    every pre_step."""
    vec, host, arrays = _env(n, seed, cfg)
    kw = dict(share=1.0, plays=2, margin=-1e9, demo_share=0.5, demo_adv=1.0, max_steps=3000, seed=seed,
              log=lambda m: None, debug=True)
    kw.update(sl_kw or {})
    sl = SameLuck(vec, n, T, **kw)
    if setup is not None:
        setup(sl, vec)
    rng = np.random.default_rng(seed)
    for k in range(steps):
        t = k % T
        if t == 0:
            sl.begin_rollout()
        ipn = _rand_ipn(arrays, rng, n)
        if pre_hook is not None:
            pre_hook(sl, k, arrays)
        sl.pre_step(t, ipn, arrays)
        n_fin = _step(vec, ipn)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        fin = vec.take_finished() if n_fin else ()
        sl.post_step(arrays, done, fin)
        if hook is not None:
            hook(sl, vec, arrays, t, done)
    return sl, vec, arrays


def _invariants(sl, vec, arrays, t, done):
    # snapshots: one per open seed and one per seed with a queued replay (a seed's best and contrast replays
    # share it; it is freed at the restore of the seed's last replay)
    qh = {q[0] for q in sl.queue}
    assert vec.num_snapshots == len(sl.seeds) + len(qh)
    assert set(sl.h_refs) == qh and all(sl.h_refs[h] == sum(q[0] == h for q in sl.queue) for h in qh)
    assert int(sl.demo.sum()) <= sl.D and len(sl.free_slots) + int(sl.demo.sum()) == sl.D
    assert not (sl.rec & sl.demo).any()
    # contrast rows are forced rows of lanes replaying a contrast line
    assert not (sl.neg_rows & ~sl.demo_rows).any()
    if sl.neg_rows[t].any():
        assert sl.contrast
    # play 1 of a study seed is counted, plays 2..K and demonstrations are not
    first = sl.rec & (sl.play_of == 0)
    assert not sl.excl[first].any()
    assert sl.excl[sl.rec & (sl.play_of > 0)].all()
    assert sl.excl[sl.demo].all()
    assert len(sl.queue) <= 4 * sl.N
    for sd in sl.seeds.values():
        assert 1 <= sd.assigned <= sl.K and len(sd.results) < sl.K


def test_replay_reproduces_the_play(tmp_path):
    sl, vec, arrays = _drive(n=8, steps=700, sl_kw=dict(debug_dir=tmp_path), hook=_invariants)
    c = sl.c
    assert c["aborts"] == 0 and c["end_mismatch"] == 0 and c["ret_mismatch"] == 0
    assert c["restore_mismatch"] == 0 and c["restores"] > 20
    assert c["demos_done"] >= 5 and c["demo_steps"] >= 200, c
    demos = list(csv.DictReader(open(tmp_path / "same_luck_demos.csv")))
    assert demos and all(d["outcome"] == "ok" and d["forced"] == d["len"] and d["G"] == d["G_rec"] for d in demos)
    assert all(d["kind"] == "best" for d in demos) and sl.c["contrasts_queued"] == 0 and not sl.neg_rows.any()
    # each demonstrated G is the best G of its seed's recorded plays
    plays = list(csv.DictReader(open(tmp_path / "same_luck_plays.csv")))
    best = {}
    for p in plays:
        best[p["sid"]] = max(best.get(p["sid"], -1e300), float(p["G"]))
    for d in demos:
        assert float(d["G"]) == best[d["sid"]]


def test_full_and_short_fingerprints_see_the_same_rows():
    vec, host, arrays = _env(6, seed=3)
    rng = np.random.default_rng(3)
    full, short = Fingerprint(full=True), Fingerprint()
    lanes = np.arange(6)
    for _ in range(20):
        _step(vec, _rand_ipn(arrays, rng, 6))
    a_full, a_short = full(arrays, lanes), short(arrays, lanes)
    assert len(set(a_full.tolist())) == 6 and len(set(a_short.tolist())) == 6
    keep = {k: arrays[k].copy() for k in ("obs_f", "obs_i", "mask_b", "mask_i")}
    # one bit of a mask / one id / one global float / one other float
    for key, col in (("mask_b", 5), ("obs_i", 3), ("obs_f", P.PACKED["obs_f"]["global"]["offset"] + 2), ("obs_f", 0)):
        arrays[key][2, col] = 1 - arrays[key][2, col] if key == "mask_b" else arrays[key][2, col] + 1
        f2, s2 = full(arrays, lanes), short(arrays, lanes)
        assert f2[2] != a_full[2] and (f2[[0, 1, 3, 4, 5]] == a_full[[0, 1, 3, 4, 5]]).all()
        if not (key == "obs_f" and col == 0):          # the short one ignores obs_f outside `global`
            assert s2[2] != a_short[2]
        for k, v in keep.items():
            arrays[k][:] = v


def test_divergence_aborts_cleanly(tmp_path):
    state = {"slot": None, "lane": None, "abort_t": None, "after": [], "ended": False}

    def corrupt_fp(sl, k, arrays):
        if state["slot"] is None:
            for i in np.flatnonzero(sl.demo):
                s = int(sl.dem_slot[i])
                if sl.pos[i] == 0 and sl.dem_len[s] > 6:
                    sl.dem_fp[s, 3] ^= np.uint64(1)
                    state["slot"], state["lane"] = s, int(i)
                    break

    def watch(sl, vec, arrays, t, done):
        i = state["lane"]
        if i is None or state["ended"]:
            return
        if state["abort_t"] is None and not sl.demo[i]:
            state["abort_t"] = t
            assert sl.c["aborts"] == 1 and sl.pos[i] == 3      # three forced steps, then the abort
            assert sl.demo_rows[t, i] == False and sl.excl[i]  # noqa: E712
        elif state["abort_t"] is not None:
            if done[i]:
                state["ended"] = True
                assert not sl.excl[i] or sl.rec[i] or sl.demo[i]    # its next game may be a study play again
            else:
                assert sl.excl[i] and not sl.demo[i] and not sl.demo_rows[t, i]

    sl, vec, arrays = _drive(n=8, steps=500, pre_hook=corrupt_fp, hook=watch, sl_kw=dict(debug_dir=tmp_path))
    assert state["abort_t"] is not None and state["ended"]
    assert sl.c["aborts"] == 1 and sl.c["end_mismatch"] == 0 and sl.c["ret_mismatch"] == 0
    assert vec.num_snapshots == len(sl.seeds) + len(sl.queue)


def test_a_changed_action_diverges_and_aborts():
    """The first action of a demonstration (Small Blind Select) switched between select and skip: the next
    state differs, so the demonstration aborts at its second step; no exception, nothing illegal stepped."""
    state = {"lane": None}

    def corrupt_act(sl, k, arrays):
        if state["lane"] is None:
            for i in np.flatnonzero(sl.demo):
                s = int(sl.dem_slot[i])
                tm = arrays["mask_b"][i, TYPE_OFF:TYPE_OFF + 2]
                if sl.pos[i] == 0 and sl.dem_act[s, 0, 0] in (0, 1) and tm.all():
                    sl.dem_act[s, 0, 0] = 1 - sl.dem_act[s, 0, 0]
                    state["lane"] = int(i)
                    break

    def watch(sl, vec, arrays, t, done):
        i = state["lane"]
        if i is not None and "t" not in state and not sl.demo[i]:
            state["t"] = t
            state["pos"] = int(sl.pos[i])

    sl, vec, arrays = _drive(n=8, steps=400, pre_hook=corrupt_act, hook=watch, seed=5)
    assert state["lane"] is not None and state["pos"] == 1
    assert sl.c["aborts"] == 1 and sl.c["end_mismatch"] == 0


def test_forcing_touches_only_forced_lanes_and_an_aborted_lane_plays_its_own_actions():
    """Independent check (docs/SAME_LUCK.md section 7): after `pre_step` the action pack differs from the
    sampled one exactly on the rows marked as demonstration rows, where it equals the recorded action of that
    step; every other lane keeps its sampled action, including a lane whose demonstration was aborted (one
    recorded action of a demonstration is corrupted to make it diverge)."""
    state = {"lane": None, "aborted_rows": 0, "forced_rows": 0, "after_abort": 0}
    vec, host, arrays = _env(8, seed=7)
    sl = SameLuck(vec, 8, 8, share=1.0, plays=2, margin=-1e9, demo_share=0.5, demo_adv=1.0, max_steps=3000,
                  seed=7, log=lambda m: None)
    rng = np.random.default_rng(7)
    for k in range(600):
        t = k % 8
        if t == 0:
            sl.begin_rollout()
        if state["lane"] is None:                     # corrupt the first action of a fresh demonstration
            for i in np.flatnonzero(sl.demo):         # (select <-> skip blind, both legal here)
                s = int(sl.dem_slot[i])
                tm = arrays["mask_b"][i, TYPE_OFF:TYPE_OFF + 2]
                if sl.pos[i] == 0 and sl.dem_len[s] > 10 and sl.dem_act[s, 0, 0] in (0, 1) and tm.all():
                    sl.dem_act[s, 0, 0] = 1 - sl.dem_act[s, 0, 0]
                    state["lane"] = int(i)
                    break
        ipn = _rand_ipn(arrays, rng, 8)
        before = ipn.copy()
        demo_before = sl.demo.copy()
        slot = sl.dem_slot.copy()
        pos = sl.pos.copy()
        sl.pre_step(t, ipn, arrays)
        changed = (ipn != before).any(1)
        forced = sl.demo_rows[t]
        assert not changed[~forced].any()                       # only demonstration rows can change
        assert (ipn[:, [c for c in range(ipn.shape[1]) if c not in COLS7]] ==
                before[:, [c for c in range(ipn.shape[1]) if c not in COLS7]]).all()
        for i in np.flatnonzero(forced):                        # ... and they carry the recorded action
            assert (ipn[i, COLS7] == sl.dem_act[slot[i], pos[i]]).all()
        state["forced_rows"] += int(forced.sum())
        i = state["lane"]
        if i is not None and demo_before[i] and not sl.demo[i]:
            state["aborted_rows"] += 1                          # aborted at this step: its own sample
            assert not forced[i] and (ipn[i] == before[i]).all()
        elif i is not None and state["aborted_rows"] and not sl.demo[i] and sl.excl[i]:
            state["after_abort"] += 1                           # the rest of that game: ordinary rows
            assert not forced[i] and (ipn[i] == before[i]).all()
        n_fin = _step(vec, ipn)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        fin = vec.take_finished() if n_fin else ()
        sl.post_step(arrays, done, fin)
    assert state["lane"] is not None and state["aborted_rows"] == 1 and state["after_abort"] > 0
    assert sl.c["aborts"] == 1 and sl.c["end_mismatch"] == 0 and state["forced_rows"] > 100


def test_seed_lifecycle_queue_cap_and_snapshots(tmp_path):
    K = 3
    sl, vec, arrays = _drive(n=8, steps=900, sl_kw=dict(plays=K, demo_share=1 / 8, debug_dir=tmp_path),
                             hook=_invariants, seed=1)
    assert sl.D == 1
    plays = list(csv.DictReader(open(tmp_path / "same_luck_plays.csv")))
    seeds = list(csv.DictReader(open(tmp_path / "same_luck_seeds.csv")))
    per = Counter(p["sid"] for p in plays)
    assert len(seeds) >= 15
    for s in seeds:                                  # every closed seed: exactly K plays, 0..K-1
        assert per[s["sid"]] == K
        assert sorted(int(p["play"]) for p in plays if p["sid"] == s["sid"]) == list(range(K))
        G = [float(p["G"]) for p in sorted((p for p in plays if p["sid"] == s["sid"]), key=lambda p: int(p["play"]))]
        b = int(np.argmax(G))
        assert int(s["best_play"]) == b and float(s["G_best"]) == G[b]
        assert float(s["margin"]) == G[b] - np.mean(G[:b] + G[b + 1:])
        assert int(s["demo"]) == 1                    # margin -1e9: every seed is demonstrated (none long)
    # one demonstration lane, demonstrations queue up and the oldest are dropped past 4 x lanes
    assert sl.c["dropped"] > 0 and 4 * sl.N - 2 <= len(sl.queue) <= 4 * sl.N
    # the stake of a study seed comes from the seed: every play of a seed reports the same stake
    for sid in per:
        assert len({p["stake"] for p in plays if p["sid"] == sid}) == 1
    # draining: free everything the feature holds
    vec.free_snapshots([q[0] for q in sl.queue] + [sd.handle for sd in sl.seeds.values()])
    assert vec.num_snapshots == 0


def test_margin_decides_the_demonstration(tmp_path):
    sl, vec, arrays = _drive(n=8, steps=700, sl_kw=dict(plays=2, margin=0.1, debug_dir=tmp_path), seed=2,
                             hook=_invariants)
    seeds = list(csv.DictReader(open(tmp_path / "same_luck_seeds.csv")))
    assert seeds
    for s in seeds:
        assert int(s["demo"]) == int(float(s["margin"]) >= 0.1)
    assert sl.c["demos_queued"] == sum(int(s["demo"]) for s in seeds)


def test_ties_go_to_the_earliest_play():
    """Identical plays (the env's first legal action everywhere: a deterministic policy) tie on G: the best is
    play 0, the margin is 0."""
    vec, host, arrays = _env(4, seed=9)
    sl = SameLuck(vec, 4, 8, share=1.0, plays=3, margin=0.0, demo_share=0.5, demo_adv=1.0, max_steps=3000,
                  seed=9, log=lambda m: None)
    closes = []
    orig = sl._close
    sl._close = lambda sd: (closes.append((sd.best[1], [r[1] for r in sorted(sd.results)])), orig(sd))[1]
    ipn = np.zeros((4, IP_COLS), dtype=np.int64)
    ipn[:, IP_TYPE] = -1
    for k in range(400):
        sl.pre_step(k % 8, ipn, arrays)
        n_fin = _step(vec, ipn)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        sl.post_step(arrays, done, vec.take_finished() if n_fin else ())
        ipn[:, IP_TYPE] = -1
    assert closes
    for b, G in closes:
        assert len(set(G)) == 1 and b == 0
    assert sl.c["demos_done"] > 0 and sl.c["aborts"] == 0 and sl.c["end_mismatch"] == 0


def test_pool_resets_never_become_study_seeds():
    pool = [f"POOL{i}" for i in range(20)]

    def setup(sl, vec):
        vec.set_curriculum(pool, 1.0)
        sl.set_curriculum(pool)
    sl, vec, arrays = _drive(n=6, steps=300, setup=setup)
    assert sl.c["seeds"] == 0 and sl.c["pool_skips"] > 0 and vec.num_snapshots == 0
    assert not sl.excl.any() and not sl.rec.any()


def test_long_plays_are_not_demonstrated(tmp_path):
    sl, vec, arrays = _drive(n=6, steps=500, sl_kw=dict(max_steps=10, debug_dir=tmp_path), hook=_invariants)
    seeds = list(csv.DictReader(open(tmp_path / "same_luck_seeds.csv")))
    plays = list(csv.DictReader(open(tmp_path / "same_luck_plays.csv")))
    assert seeds and sl.c["long_plays"] > 0
    long_sids = {p["sid"] for p in plays if p["long"] == "1"}
    for s in seeds:
        best = next(p for p in plays if p["sid"] == s["sid"] and p["play"] == s["best_play"])
        assert int(s["demo"]) == int(best["long"] == "0")
    assert long_sids and sl.c["aborts"] == 0 and sl.c["end_mismatch"] == 0 and sl.c["ret_mismatch"] == 0


def test_share_zero_is_inert():
    sl, vec, arrays = _drive(n=6, steps=200, sl_kw=dict(share=0.0))
    assert sl.c["seeds"] == 0 and vec.num_snapshots == 0 and not sl.excl.any() and not sl.demo_rows.any()


# ---------------------------------------------------------------------------
# v2: contrast replay and minimum stake (docs/SAME_LUCK.md section 8)
# ---------------------------------------------------------------------------

def _csv(p):
    return list(csv.DictReader(open(p)))


def test_contrast_replays_are_exact_and_replay_a_lowest_play(tmp_path):
    """Contrast replays (K 3, every seed demonstrated, full-row fingerprints): every forced step's whole packed
    row equals the original losing play's (else an abort), each ends on its last action with the recorded G; the
    replayed play is a lowest-G play of its seed, strictly below the best and never the best; seeds whose plays
    all tie get no contrast; both replays of a seed share one snapshot, freed after the last restore."""
    sl, vec, arrays = _drive(n=8, steps=1400, seed=4, hook=_invariants,
                             sl_kw=dict(plays=3, contrast_adv=1.0, debug_dir=tmp_path))
    c = sl.c
    assert c["aborts"] == 0 and c["end_mismatch"] == 0 and c["ret_mismatch"] == 0 and c["restore_mismatch"] == 0
    assert c["contrasts_aborted"] == 0 and c["long_contrast"] == 0
    assert c["contrasts_done"] >= 5 and c["contrast_steps"] >= 200, c
    demos, plays, seeds = (_csv(tmp_path / f"same_luck_{x}.csv") for x in ("demos", "plays", "seeds"))
    assert all(d["outcome"] == "ok" and d["forced"] == d["len"] and d["G"] == d["G_rec"] for d in demos)
    con = [d for d in demos if d["kind"] == "contrast"]
    assert len(con) == c["contrasts_done"] and len(demos) - len(con) == c["demos_done"] - c["contrasts_done"]
    G = {}
    for p in plays:
        G.setdefault(p["sid"], {})[int(p["play"])] = float(p["G"])
    by_sid = {s["sid"]: s for s in seeds}
    n_con = n_tied = 0
    for s in seeds:
        g = [G[s["sid"]][k] for k in range(3)]
        lo, hi = min(g), max(g)
        w = int(s["worst_play"])
        assert float(s["G_worst"]) == lo and g[w] == lo and int(s["worst_ties"]) == g.count(lo)
        assert int(s["demo"]) == 1                     # margin -1e9: every seed's best is demonstrated
        if lo < hi:
            assert int(s["contrast"]) == 1 and w != int(s["best_play"])
            assert 0 <= int(s["prefix"]) <= min(int(s["len_best"]), int(s["len_worst"]))
            assert int(s["prefix"]) <= int(s["shared_rows"]) <= int(s["shared_states"]) <= int(s["len_best"])
            if int(s["prefix"]) < min(int(s["len_best"]), int(s["len_worst"])):
                # the recorded actions are canonical: the lines' states part one step after their actions do
                assert int(s["fp_prefix"]) == int(s["prefix"]) + 1, s
            n_con += 1
        else:
            assert int(s["contrast"]) == 0 and s["prefix"] == ""     # all plays tie: nothing to contrast
            n_tied += 1
    # (with the default shaped reward full ties are rare here: test_identical_plays_get_no_contrast has them)
    assert n_con == c["contrasts_queued"] and n_con >= 10, (n_con, n_tied)
    for d in con:                                       # the replayed line is the seed's recorded lowest play
        assert float(d["G_rec"]) == float(by_sid[d["sid"]]["G_worst"])
        assert int(d["len"]) == int(by_sid[d["sid"]]["len_worst"])
    lines = sl.log_lines()
    assert "contrast" in lines[0] and "prefix best/losing: steps mean" in lines[0], lines[0]
    assert "contrasts started" in lines[1] and "(+ " in lines[1] and "logp + - - -" in lines[1], lines[1]


def test_common_prefix():
    from same_luck import common_prefix
    a = np.arange(35, dtype=np.int16).reshape(5, 7)
    b = a.copy()
    assert common_prefix(a, b) == 5 and common_prefix(a, b[:3]) == 3 and common_prefix(a[:0], b) == 0
    b[2, 6] += 1
    assert common_prefix(a, b) == 2
    b[0, 0] += 1
    assert common_prefix(a, b) == 0


def test_contrast_pick_is_uniform_among_the_lowest_plays():
    """The reservoir keeps one play drawn uniformly among the plays with the lowest G (ties in arrival order),
    copying a play's line only when it keeps it."""
    from same_luck import _Seed
    sl = SameLuck(None, 1, 1, share=1.0, plays=6, margin=0.0, demo_share=0.0, demo_adv=1.0, max_steps=10, seed=0,
                  log=lambda m: None, contrast_adv=1.0)
    rng = np.random.default_rng(1)
    picks, K = Counter(), 6
    for _ in range(30000):
        g = rng.integers(0, 3, size=K).astype(float)
        sd, copies = _Seed(0, 0, 0), []
        for p in range(K):
            def line(p=p):
                copies.append(p)
                return np.full((2, 7), p, np.int16), np.full(2, p, np.uint64)
            sl._offer_worst(sd, p, float(g[p]), line)
        low = list(np.flatnonzero(g == g.min()))
        Gw, ties, play, act, fp = sd.worst
        assert Gw == g.min() and ties == len(low) and play in low and (act == play).all() and (fp == play).all()
        assert copies[-1] == play and len(copies) == len(set(copies))   # one copy per kept play, the last one kept
        picks[(len(low), low.index(play))] += 1
    checked = 0
    for t in range(1, K + 1):
        n_t = sum(picks[(t, r)] for r in range(t))
        if n_t < 1000:
            continue
        for r in range(t):
            exp, sd_ = n_t / t, (n_t * (1 / t) * (1 - 1 / t)) ** 0.5
            assert abs(picks[(t, r)] - exp) <= 4.5 * max(sd_, 1e-9), (t, r, picks[(t, r)], exp)
        checked += 1
    assert checked >= 4, picks


def test_identical_plays_get_no_contrast():
    """All K plays identical (the env's first legal action everywhere): every G ties, no contrast is queued, the
    best is still demonstrated."""
    vec, host, arrays = _env(4, seed=9)
    sl = SameLuck(vec, 4, 8, share=1.0, plays=3, margin=0.0, demo_share=0.5, demo_adv=1.0, max_steps=3000,
                  seed=9, log=lambda m: None, contrast_adv=1.0)
    ipn = np.zeros((4, IP_COLS), dtype=np.int64)
    for k in range(400):
        ipn[:, IP_TYPE] = -1
        sl.pre_step(k % 8, ipn, arrays)
        n_fin = _step(vec, ipn)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        sl.post_step(arrays, done, vec.take_finished() if n_fin else ())
    assert sl.c["closed"] > 0 and sl.c["demos_done"] > 0 and sl.c["contrasts_queued"] == 0
    assert sl.c["aborts"] == 0 and sl.c["end_mismatch"] == 0


def test_min_stake_refuses_lower_stakes_as_study_seeds(tmp_path):
    """--sl-min-stake 5 under a uniform stake mix: every study seed has stake >= 5 (recorded plays and the stake
    the env's own draw gives the reset seed), every refused fresh game has stake < 5, the refusal counter equals
    the direct count, and refused games are ordinary (counted) games of stakes 1-4."""
    mix = [1.0] * 8
    cfg = dict(CFG, stake_mix=mix)
    vec, host, arrays = _env(8, seed=6, cfg=cfg)
    sl = SameLuck(vec, 8, 8, share=1.0, plays=2, margin=-1e9, demo_share=0.25, demo_adv=1.0, max_steps=3000,
                  seed=6, log=lambda m: None, debug=True, debug_dir=tmp_path, min_stake=5)
    rng = np.random.default_rng(6)
    refused = new = 0
    counted_low = counted_high = 0
    for k in range(900):
        t = k % 8
        if t == 0:
            sl.begin_rollout()
        ipn = _rand_ipn(arrays, rng, 8)
        sl.pre_step(t, ipn, arrays)
        n_fin = _step(vec, ipn)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        fin = vec.take_finished() if n_fin else ()
        for i, _played, _reset in fin:                    # what the trainer's statistics would count
            if not sl.excl[i]:
                if int(arrays["final_stake"][i]) < 5:
                    counted_low += 1
                else:
                    counted_high += 1
        sl.post_step(arrays, done, fin)
        stake_now = vec.lane_progress()["stake"]
        for i, _played, reset_to in fin:
            i = int(i)
            st = be.mix_stake(reset_to, mix)
            assert st == int(stake_now[i]) or sl.rec[i] or sl.demo[i]   # restored lanes play another world
            if sl.rec[i] and sl.play_of[i] == 0:              # a new study seed
                assert st >= 5 and st == int(stake_now[i]) and not sl.excl[i]
                new += 1
            elif not sl.rec[i] and not sl.demo[i]:            # share 1.0, no pool: only a stake refusal
                assert st < 5 and not sl.excl[i]
                refused += 1
        _invariants(sl, vec, arrays, t, done)
    assert refused == sl.c["stake_refusals"] > 20 and new == sl.c["seeds"] > 10, (refused, new, sl.c)
    plays = _csv(tmp_path / "same_luck_plays.csv")
    assert plays and all(int(p["stake"]) >= 5 for p in plays)
    assert counted_low > 20 and counted_high > 0
    assert "stake refusals" in sl.log_lines()[1]


# ---------------------------------------------------------------------------
# v2 independent check (docs/SAME_LUCK.md section 9)
# ---------------------------------------------------------------------------

def test_shared_rows():
    from same_luck import shared_rows
    a = np.arange(35, dtype=np.int16).reshape(5, 7)
    fa = np.array([10, 11, 12, 13, 14], dtype=np.uint64)
    b, fb = a[[0, 3, 2]].copy(), fa[[0, 3, 2]].copy()       # rows 0, 3, 2 of a, in another order
    assert shared_rows(a, fa, b, fb) == (3, 3)
    b[1, 6] += 1                                             # state 13 met with another action
    assert shared_rows(a, fa, b, fb) == (2, 3)
    assert shared_rows(a, fa, b[:0], fb[:0]) == (0, 0)


class _ScriptedRng:
    """Stands in for the contrast generator: `integers(n)` returns the next scripted draw (0 when the script is
    used up) and records the bound n."""

    def __init__(self, draws=()):
        self.draws, self.bounds = list(draws), []

    def integers(self, n):
        self.bounds.append(int(n))
        return self.draws.pop(0) if self.draws else 0


def _reservoir(sl, G, order, draws=()):
    """Offer the plays of one seed in finish order `order` with scripted draws; returns (worst, bounds, copies)."""
    from same_luck import _Seed
    sl.rng_c = _ScriptedRng(draws)
    sd, copies = _Seed(0, 0, 0), []

    def line(p):
        copies.append(p)
        return np.full((2, 7), p, np.int16), np.full(2, p, np.uint64)
    for p in order:
        sl._offer_worst(sd, int(p), float(G[p]), lambda p=int(p): line(p))
    return sd.worst, sl.rng_c.bounds, copies


def test_contrast_reservoir_on_a_constructed_sequence_of_finishes():
    """Finish order 3, 0, 5, 1, 4, 2 with G 2, 0, 0, 1, 0, 0: play 3 is kept (first), play 0 replaces it (lower,
    no draw), play 5 ties (draw of 2: 0 = replace), play 1 is higher (no draw), play 4 ties (draw of 3: 1 = keep),
    play 2 ties (draw of 4: 0 = replace). A line is copied only when its play is kept."""
    sl = SameLuck(None, 1, 1, share=1.0, plays=6, margin=0.0, demo_share=0.0, demo_adv=1.0, max_steps=10, seed=0,
                  log=lambda m: None, contrast_adv=1.0)
    G = {0: 0.0, 1: 1.0, 2: 0.0, 3: 2.0, 4: 0.0, 5: 0.0}
    w, bounds, copies = _reservoir(sl, G, [3, 0, 5, 1, 4, 2], [0, 1, 0])
    assert bounds == [2, 3, 4] and copies == [3, 0, 5, 2]
    assert w[:3] == (0.0, 4, 2) and (w[3] == 2).all() and (w[4] == 2).all()
    # the same finishes with draws that never replace: the first lowest play (0) stays, no copy after it
    w, bounds, copies = _reservoir(sl, G, [3, 0, 5, 1, 4, 2], [1, 1, 1])
    assert bounds == [2, 3, 4] and copies == [3, 0] and w[:3] == (0.0, 4, 0)
    # a strictly lower G after ties restarts the count: G 1, 1, 1, 0 -> the last play, ties 1
    w, bounds, copies = _reservoir(sl, {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.0}, [0, 1, 2, 3], [0, 0])
    assert bounds == [2, 3] and w[:3] == (0.0, 1, 3) and copies == [0, 1, 2, 3]


def test_contrast_reservoir_is_exactly_uniform_among_the_lowest_plays():
    """Exact distribution of the pick: for every G in {0, 1, 2}^5 (a random finish order each) all draw paths of
    the reservoir are enumerated with their probabilities; each lowest play is picked with probability exactly
    1 / (number of lowest plays), any other play never."""
    import math
    from fractions import Fraction
    from itertools import product
    sl = SameLuck(None, 1, 1, share=1.0, plays=5, margin=0.0, demo_share=0.0, demo_adv=1.0, max_steps=10, seed=0,
                  log=lambda m: None, contrast_adv=1.0)
    rng = np.random.default_rng(3)
    paths = 0
    for gv in product((0.0, 1.0, 2.0), repeat=5):
        G = dict(enumerate(gv))
        order = [int(x) for x in rng.permutation(5)]
        _, bounds, _ = _reservoir(sl, G, order)
        prob = Counter()
        for draws in product(*[range(b) for b in bounds]):
            w, b2, _ = _reservoir(sl, G, order, draws)
            assert b2 == bounds                                   # the bounds depend on G and the order only
            assert (w[3] == w[2]).all()                           # the kept line is the pick's own
            prob[w[2]] += Fraction(1, math.prod(bounds))
            paths += 1
        low = [p for p in range(5) if gv[p] == min(gv)]
        assert set(prob) == set(low) and all(prob[p] == Fraction(1, len(low)) for p in low), (gv, order, prob)
    assert paths > 1000


class _FreeOnlyVec:
    def __init__(self):
        self.freed = []

    def free_snapshots(self, hs):
        self.freed += list(hs)


def test_contrast_is_queued_only_strictly_below_the_best_and_never_the_best():
    """`_close` on constructed seeds (every G in {0, 1, 2}^4, random finish orders, every best demonstrated): the
    best replay is the argmax play (ties to the earliest); a contrast replay follows it iff the lowest G is
    strictly below the best, and it replays a lowest-G play, never the best play; the snapshot is referenced
    once per queued replay."""
    from itertools import product
    from same_luck import _Seed
    K = 4
    vec = _FreeOnlyVec()
    sl = SameLuck(vec, 4, 1, share=1.0, plays=K, margin=-1e9, demo_share=0.5, demo_adv=1.0, max_steps=50, seed=1,
                  log=lambda m: None, contrast_adv=1.0)
    rng = np.random.default_rng(2)
    n_con = n_tie = 0
    for h, gv in enumerate(product((0.0, 1.0, 2.0), repeat=K)):
        G = np.array(gv)
        sd = _Seed(h, h, np.uint64(h))
        sl.seeds[h] = sd
        for p in (int(x) for x in rng.permutation(K)):            # the trainer's _finish, without an env
            line = (np.full((3 + p, 7), p, np.int16), np.full(3 + p, p, np.uint64))
            sd.results.append((p, float(G[p]), False, 1, False))
            b = sd.best
            if b is None or G[p] > b[0] or (G[p] == b[0] and p < b[1]):
                sd.best = (float(G[p]), p, *line)
            sl._offer_worst(sd, p, float(G[p]), lambda line=line: line)
        sl.queue.clear()
        sl.h_refs.clear()
        sl._close(sd)
        q = list(sl.queue)
        bp = int(np.argmax(G))
        assert q[0][6] is False and (q[0][1] == bp).all() and q[0][3] == G[bp] and q[0][4] == h
        if G.min() < G.max():
            wp = int(q[1][1][0, 0])
            assert len(q) == 2 and q[1][6] is True and q[1][4] == h and sl.h_refs[h] == 2
            assert wp != bp and G[wp] == G.min() and q[1][3] == G.min() and len(q[1][1]) == 3 + wp
            n_con += 1
        else:
            assert len(q) == 1 and sl.h_refs[h] == 1
            n_tie += 1
    assert n_con == 3 ** K - 3 and n_tie == 3 and not vec.freed and not sl.seeds


def _replay_kinds_run(demo_share, seed, steps=1500, T=8, n=8, share=1.0):
    """Random-policy driver with contrast on; the best and losing lines are copied from the seed when it closes
    (before anything is queued) and every forced row is checked against the line of its lane's kind."""
    vec, host, arrays = _env(n, seed=seed)
    sl = SameLuck(vec, n, T, share=share, plays=2, margin=-1e9, demo_share=demo_share, demo_adv=1.0, max_steps=3000,
                  seed=seed, log=lambda m: None, debug=True, contrast_adv=1.0)
    lines = {}
    orig = sl._close

    def close(sd):
        best = None if sd.best[2] is None else sd.best[2].copy()
        worst = None if sd.worst is None or sd.worst[3] is None else sd.worst[3].copy()
        orig(sd)
        lines[sd.sid] = {False: best, True: worst}
    sl._close = close
    seen: dict = {}
    rng = np.random.default_rng(seed)
    for k in range(steps):
        t = k % T
        if t == 0:
            sl.begin_rollout()
        ipn = _rand_ipn(arrays, rng, n)
        cur = [(int(i), int(sl.dem_sid[sl.dem_slot[i]]), bool(sl.dem_neg[sl.dem_slot[i]]), int(sl.pos[i]))
               for i in np.flatnonzero(sl.demo)]
        sl.pre_step(t, ipn, arrays)
        for i, sid, neg, p in cur:
            assert sl.demo_rows[t, i] and sl.neg_rows[t, i] == neg
            assert (ipn[i, COLS7] == lines[sid][neg][p]).all()
            seen.setdefault(sid, {}).setdefault(neg, []).append((k, k // T, i))
        assert sl.neg_rows[t].sum() == sum(c[2] for c in cur)
        n_fin = _step(vec, ipn)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        sl.post_step(arrays, done, vec.take_finished() if n_fin else ())
        _invariants(sl, vec, arrays, t, done)
    c = sl.c
    assert c["aborts"] == 0 and c["end_mismatch"] == 0 and c["ret_mismatch"] == 0 and c["restore_mismatch"] == 0
    return sl, seen


def test_both_replays_of_a_seed_in_one_rollout_and_in_different_rollouts():
    """A seed's best and contrast replays run in two lanes at the same steps (D 4 of 8) or one after the other in
    different rollouts (D 1): at every forced step each lane forces ITS line (the best or the losing one, copied
    when the seed closed) and only the contrast lane's rows are contrast rows; both replays end exactly."""
    overlap = same_rollout = split = 0
    for demo_share, seed, share in ((0.5, 12, 1.0), (1 / 8, 13, 0.2)):
        sl, seen = _replay_kinds_run(demo_share, seed, share=share)
        assert sl.c["contrasts_done"] >= 5
        for sid, kinds in seen.items():
            if True not in kinds or False not in kinds:
                continue
            b, c = kinds[False], kinds[True]
            assert len({x[2] for x in b}) == 1 and len({x[2] for x in c}) == 1     # one lane per replay
            if {x[0] for x in b} & {x[0] for x in c}:
                assert b[0][2] != c[0][2]                                          # the same steps: two lanes
                overlap += 1
            if {x[1] for x in b} & {x[1] for x in c}:
                same_rollout += 1
            if max(x[1] for x in b) < min(x[1] for x in c):
                split += 1
    assert overlap >= 3 and same_rollout >= 3 and split >= 3, (overlap, same_rollout, split)


def test_a_contrast_replay_aborts_on_a_changed_action_and_its_lane_plays_on_as_ordinary(tmp_path):
    """The first recorded action of a contrast line switched between select and skip blind (both legal): that
    step is forced (one contrast row), the next state differs, the replay aborts before the second step
    (`aborts` 1, `contrasts aborted` 1); the lane then plays its own sampled actions on ordinary rows (no
    demonstration or contrast row) until its game ends, still out of the statistics; every other replay ends
    exactly and the snapshot bookkeeping holds."""
    vec, host, arrays = _env(8, seed=11)
    sl = SameLuck(vec, 8, 8, share=1.0, plays=2, margin=-1e9, demo_share=0.5, demo_adv=1.0, max_steps=3000,
                  seed=11, log=lambda m: None, debug=True, debug_dir=tmp_path, contrast_adv=1.0)
    rng = np.random.default_rng(11)
    st = dict(lane=None, sid=None, forced=0, after=0, ended=False)
    for k in range(1500):
        t = k % 8
        if t == 0:
            sl.begin_rollout()
        if st["lane"] is None:
            for i in np.flatnonzero(sl.demo):
                s = int(sl.dem_slot[i])
                tm = arrays["mask_b"][i, TYPE_OFF:TYPE_OFF + 2]
                if (sl.dem_neg[s] and sl.pos[i] == 0 and sl.dem_len[s] > 6 and sl.dem_act[s, 0, 0] in (0, 1)
                        and tm.all()):
                    sl.dem_act[s, 0, 0] = 1 - sl.dem_act[s, 0, 0]
                    st["lane"], st["sid"] = int(i), int(sl.dem_sid[s])
                    break
        ipn = _rand_ipn(arrays, rng, 8)
        before = ipn.copy()
        i = st["lane"]
        was_demo = i is not None and bool(sl.demo[i])
        sl.pre_step(t, ipn, arrays)
        if i is not None and not st["ended"]:
            if was_demo and sl.demo[i]:
                assert sl.demo_rows[t, i] and sl.neg_rows[t, i]
                st["forced"] += 1
            else:
                assert not sl.demo_rows[t, i] and not sl.neg_rows[t, i] and (ipn[i] == before[i]).all()
                assert sl.excl[i] and not sl.demo[i]
                st["after"] += 1
        n_fin = _step(vec, ipn)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        sl.post_step(arrays, done, vec.take_finished() if n_fin else ())
        if i is not None and done[i]:
            st["ended"] = True
        _invariants(sl, vec, arrays, t, done)
    assert st["lane"] is not None and st["forced"] == 1 and st["after"] >= 1 and st["ended"], st
    c = sl.c
    assert c["aborts"] == 1 and c["contrasts_aborted"] == 1 and c["end_mismatch"] == 0 and c["ret_mismatch"] == 0
    demos = _csv(tmp_path / "same_luck_demos.csv")
    mine = [d for d in demos if int(d["sid"]) == st["sid"] and d["kind"] == "contrast"]
    assert len(mine) == 1 and mine[0]["outcome"] == "abort" and mine[0]["forced"] == "1"
    assert all(d["outcome"] == "ok" for d in demos if d is not mine[0]) and c["contrasts_done"] >= 3


def test_contrast_pairs_under_queue_overflow_and_no_seed_left_open():
    """One demonstration lane, contrast on: the queue overflows; a queued contrast is at the head (its best
    started) or right behind its own best; every open seed is accounted for (plays finished + plays running =
    plays assigned, and a seed still needing plays is in the fill list); snapshot references as in
    `_invariants`; after draining nothing is held."""
    K = 3

    def hook(sl, vec, arrays, t, done):
        _invariants(sl, vec, arrays, t, done)
        q = list(sl.queue)
        for j, e in enumerate(q):
            if e[6]:
                assert j == 0 or (q[j - 1][4] == e[4] and not q[j - 1][6])
        assert set(sl.fill) <= set(sl.seeds)
        for sd in sl.seeds.values():
            running = int(((sl.seed_of == sd.sid) & sl.rec).sum())
            assert sd.assigned == len(sd.results) + running
            assert (sd.assigned < K) == (sd.sid in sl.fill)

    sl, vec, arrays = _drive(n=8, steps=2500, seed=14, hook=hook,
                             sl_kw=dict(plays=K, demo_share=1 / 8, contrast_adv=1.0))
    c = sl.c
    assert c["dropped"] > 0 and c["contrasts_queued"] > 10 and c["contrasts_done"] > 0, c
    assert c["aborts"] == 0 and c["end_mismatch"] == 0 and c["ret_mismatch"] == 0 and c["restore_mismatch"] == 0
    vec.free_snapshots(sorted({q[0] for q in sl.queue}) + [sd.handle for sd in sl.seeds.values()])
    assert vec.num_snapshots == 0


def test_min_stake_keeps_the_share_among_eligible_resets():
    """--sl-min-stake 5, uniform stake mix, share 0.5: every decision for a finished lane is recorded with its
    reset seed's stake. Without a queued replay: an open seed needing plays takes the lane with probability share
    whatever the stake; otherwise a reset of stake >= 5 becomes a new seed with probability share and one of
    stake < 5 is refused with probability share (never a seed); everything else is an ordinary game."""
    import math
    mix = [1.0] * 8
    vec, host, arrays = _env(8, seed=15, cfg=dict(CFG, stake_mix=mix))
    share = 0.5
    sl = SameLuck(vec, 8, 8, share=share, plays=3, margin=-1e9, demo_share=0.25, demo_adv=1.0, max_steps=3000,
                  seed=15, log=lambda m: None, min_stake=5, contrast_adv=1.0)
    rec = []
    orig = sl._next_game

    def next_game(i, reset_to, arrays_, restores, to_free):
        demo, fill, c0 = bool(sl.queue and sl.free_slots), bool(sl.fill), dict(sl.c)
        orig(i, reset_to, arrays_, restores, to_free)
        out = ("demo" if demo else "new" if sl.c["seeds"] > c0["seeds"] else "refused"
               if sl.c["stake_refusals"] > c0["stake_refusals"] else "fill"
               if sl.c["study_plays"] > c0["study_plays"] else "ordinary")
        rec.append((be.mix_stake(reset_to, mix), fill, out))
    sl._next_game = next_game
    rng = np.random.default_rng(15)
    for k in range(3000):
        t = k % 8
        if t == 0:
            sl.begin_rollout()
        ipn = _rand_ipn(arrays, rng, 8)
        sl.pre_step(t, ipn, arrays)
        n_fin = _step(vec, ipn)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        sl.post_step(arrays, done, vec.take_finished() if n_fin else ())
    groups = {"eligible": ([o for s, f, o in rec if o != "demo" and not f and s >= 5], "new"),
              "below": ([o for s, f, o in rec if o != "demo" and not f and s < 5], "refused"),
              "fill": ([o for s, f, o in rec if o != "demo" and f], "fill")}
    for name, (xs, win) in groups.items():
        assert set(xs) <= {win, "ordinary"}, (name, Counter(xs))
        n_, k_ = len(xs), xs.count(win)
        assert n_ > 150 and abs(k_ - share * n_) <= 4.5 * math.sqrt(n_ * share * (1 - share)), (name, n_, k_)
    assert sl.c["stake_refusals"] == groups["below"][0].count("refused")
    assert sl.c["seeds"] == groups["eligible"][0].count("new")


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def _fake_arrays(n, **cols):
    a = {k: np.zeros(n, dtype=np.int32) for k in ("final_ante", "final_restart", "final_stake")}
    a.update(reward=np.zeros(n, np.float32), blind_cleared=np.zeros(n, np.uint8),
             terminated=np.ones(n, np.uint8), truncated=np.zeros(n, np.uint8),
             final_won=np.zeros(n, np.uint8), final_goal_reached=np.zeros(n, np.uint8))
    for k, v in cols.items():
        a[k][:] = v
    return a


def test_episode_stats_exclude():
    import train_v3 as TV
    n = 4
    arrays = _fake_arrays(n, final_ante=[2, 9, 5, 3], final_goal_reached=[0, 1, 0, 0], reward=[0.5, 1, 0.25, 0])
    a = TV.EpisodeStats(n)
    a.step(arrays)
    b = TV.EpisodeStats(n)
    b.step(arrays, None)
    assert a.n_episodes == b.n_episodes == 4 and {k: list(v) for k, v in a.q.items()} == {k: list(v) for k, v in b.q.items()}
    c = TV.EpisodeStats(n)
    c.step(arrays, np.array([False, True, False, True]))
    assert c.n_episodes == 2 and list(c.q["ante"]) == [2, 5] and list(c.q["ret"]) == [0.5, 0.25]
    assert list(c.kind) == [0, 0] and not c.rq
    assert (c.rets == 0).all() and (c.lens == 0).all()        # every finished lane's counters restart


# ---------------------------------------------------------------------------
# the update
# ---------------------------------------------------------------------------

def _tiny(seed=0):
    from policy import BalatroPolicy
    torch.manual_seed(seed)
    return BalatroPolicy(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_trunk=64, obs_v4=True, obs_r5=True,
                         pv_prior=64.0)


def _rollout_with_demos(T=16, n=8, seed=0, max_rollouts=40, contrast_adv=0.0):
    """The trainer's rollout loop (CPU, eager actor) with a tiny net and SameLuck (K 2, every seed
    demonstrated); returns the first rollout holding demonstration rows (with `contrast_adv`: at least 10
    rows of each kind)."""
    import train_v3 as TV
    from policy import FP_VALUE, needy_count_np, token_counts_np
    policy = _tiny(seed)
    vec, host, arrays = _env(n, seed)
    sl = SameLuck(vec, n, T, share=1.0, plays=2, margin=-1e9, demo_share=0.5, demo_adv=0.7, max_steps=3000,
                  seed=seed, log=lambda m: None, debug=True, contrast_adv=contrast_adv)
    dev = torch.device("cpu")
    actor = TV.PackedActor(policy, host, dev, None, use_graph=False)
    obs_host = P.obs_dict(arrays["obs_f"], arrays["obs_i"])
    st = {k: torch.zeros((T,) + tuple(host[k].shape), dtype=host[k].dtype) for k in TV.PACKED_KEYS}
    st_ip = torch.zeros((T, n, IP_COLS), dtype=torch.int64)
    st_fp = torch.zeros((T, n, 3))
    st_rew = torch.zeros((T, n))
    st_done = torch.zeros((T, n))
    sampled = torch.zeros((T, n, IP_COLS), dtype=torch.int64)
    ip_host = torch.zeros((n, IP_COLS), dtype=torch.int64)
    for _ in range(max_rollouts):
        sl.begin_rollout()
        for t in range(T):
            actor.load()
            ip, fp = actor.act(int(token_counts_np(obs_host).max()), needy_count_np(obs_host))
            for k in TV.PACKED_KEYS:
                st[k][t].copy_(actor.dev[k])
            st_ip[t].copy_(ip)
            st_fp[t].copy_(fp)
            ip_host.copy_(ip)
            sampled[t].copy_(ip)
            ipn = ip_host.numpy()
            if sl.pre_step(t, ipn, arrays):
                st_ip[t].copy_(ip_host)
            n_fin = _step(vec, ipn)
            done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
            fin = vec.take_finished() if n_fin else ()
            st_rew[t].copy_(torch.from_numpy(arrays["reward"]))
            st_done[t].copy_(torch.from_numpy(done.astype(np.float32)))
            sl.post_step(arrays, done, fin)
        actor.load()
        _, fp = actor.act(int(token_counts_np(obs_host).max()), needy_count_np(obs_host))
        next_val = fp[:, FP_VALUE].clone()
        if contrast_adv == 0.0 and sl.demo_rows.sum() >= 10:
            return policy, sl, st, st_ip, st_fp, st_rew, st_done, next_val, sampled
        if contrast_adv > 0.0 and sl.neg_rows.sum() >= 10 and (sl.demo_rows & ~sl.neg_rows).sum() >= 10:
            return policy, sl, st, st_ip, st_fp, st_rew, st_done, next_val, sampled
    raise AssertionError("no demonstration rows")


def test_update_inputs_of_demonstration_rows():
    import graph_update as GU
    import train_v3 as TV
    from policy import FP_LOGP, FP_VALUE
    policy, sl, st, st_ip, st_fp, st_rew, st_done, next_val, sampled = _rollout_with_demos()
    T, n = st_rew.shape
    dmask = sl.demo_rows.copy()
    assert sl.c["aborts"] == 0 and sl.c["restore_mismatch"] == 0
    # the rollout storage holds the forced actions on demonstration rows and the sampled ones elsewhere
    assert torch.equal(st_ip[~torch.from_numpy(dmask)], sampled[~torch.from_numpy(dmask)])
    differs = (st_ip[:, :, COLS7.tolist()] != sampled[:, :, COLS7.tolist()]).any(-1).numpy()
    assert differs[dmask].any() and not differs[~dmask].any()
    adv, ret = GU.gae(st_rew, st_done, st_fp[:, :, FP_VALUE], next_val, 0.999, 0.95)
    dm_t = sl.demo_mask(torch.device("cpu"))
    assert dm_t is not None and torch.equal(dm_t, torch.from_numpy(dmask.reshape(-1)))
    base, _, _ = TV.update_data(st, st_ip, st_fp, adv, ret, dm_t)
    ud, b_ret, b_val = TV.update_data(st, st_ip, st_fp, adv, ret, dm_t)
    patched = sl.patch_update(policy, ud, None, torch.device("cpu"), micro=64)
    rows = np.flatnonzero(dmask.reshape(-1))
    assert patched == len(rows) >= 10
    other = np.setdiff1d(np.arange(T * n), rows)
    # every other row (and every other field) is exactly what the updater gets without the override
    assert torch.equal(ud.aux[other], base.aux[other])
    # the normalisation statistics come from the valid NON-demonstration rows only (independent recompute)
    a = adv.flatten().double()
    keep = st_ip.flatten(0, 1)[:, IP_VALID].bool() & ~dm_t
    mu, sd = a[keep].mean(), a[keep].std(unbiased=False)
    assert torch.allclose(ud.aux[other, GU.AUX_ADV].double(), ((a - mu) / (sd + 1e-8))[other], atol=1e-5)
    assert abs(float(ud.aux[keep, GU.AUX_ADV].mean())) < 1e-5
    assert abs(float(ud.aux[keep, GU.AUX_ADV].double().std(unbiased=False)) - 1.0) < 1e-4
    # with the demonstration rows inside the statistics (the engineer's first build) the other rows differ
    inside, _, _ = TV.update_data(st, st_ip, st_fp, adv, ret)
    assert not torch.equal(inside.aux[other, GU.AUX_ADV], ud.aux[other, GU.AUX_ADV])
    # the diagnostics of the forced actions' log-probs were accumulated over exactly these rows
    assert sl.w_lp_rows == len(rows)
    assert abs(sl.w_lp_forced - float(ud.aux[rows, GU.AUX_LOGP].sum())) < 1e-3
    for k in ("obs_f", "obs_i", "mask_b", "mask_i", "ip"):
        assert torch.equal(getattr(ud, k), getattr(base, k))
    # demonstration rows: advantage = --sl-demo-adv exactly, after the normalisation of the whole batch
    assert (ud.aux[rows, GU.AUX_ADV] == 0.7).all()
    # old value: the acting value of the same state; old log-prob: an independent evaluate of the forced action
    assert torch.allclose(ud.aux[rows, GU.AUX_RET], b_val[rows], atol=1e-5)
    r = torch.as_tensor(rows)
    ip = ud.ip[r]
    with torch.no_grad(), policy.with_ext(None):
        for j in range(len(rows)):                 # one row at a time, all tokens (no K compaction)
            e = policy.evaluate(P.obs_dict(ud.obs_f[r[j:j + 1]], ud.obs_i[r[j:j + 1]]),
                                P.mask_dict(ud.mask_b[r[j:j + 1]], ud.mask_i[r[j:j + 1]]),
                                {"a_type": ip[j:j + 1, IP_TYPE], "a_sub": ip[j:j + 1, IP_SUB],
                                 "a_ptr": ip[j:j + 1, IP_PTR], "a_ntgt": ip[j:j + 1, IP_NTGT],
                                 "a_tgt": ip[j:j + 1, IP_TGT:IP_TGT + MAX_TGT]})
            assert abs(float(e["logp"][0]) - float(ud.aux[rows[j], GU.AUX_LOGP])) < 1e-5
            assert abs(float(e["value"][0]) - float(ud.aux[rows[j], GU.AUX_RET])) < 1e-5
    # where the forced action is the policy's own sample, the old log-prob is the acting one
    same = rows[~differs.reshape(-1)[rows]]
    assert len(same) > 0
    assert torch.allclose(ud.aux[same, GU.AUX_LOGP], st_fp.reshape(-1, 3)[same, FP_LOGP], atol=1e-5)
    # the loss weight (valid flag) and the entropy term are untouched
    assert torch.equal(ud.aux[:, GU.AUX_W], base.aux[:, GU.AUX_W])


def test_update_inputs_of_contrast_rows():
    """v2: a rollout holding demonstration rows of both kinds (best lines and contrast lines). After
    `update_data` + `patch_update`: advantage exactly -A on contrast rows and +sl-demo-adv on best-line rows; the
    normalisation statistics over the valid rows of NEITHER kind (independent recompute); value target = the
    acting value (no value signal) and old log-prob = a one-row-at-a-time evaluate of the forced action, on
    both kinds; every other row and field identical to the same rollout without the overrides."""
    import graph_update as GU
    import train_v3 as TV
    from policy import FP_LOGP, FP_VALUE
    A = 0.4
    policy, sl, st, st_ip, st_fp, st_rew, st_done, next_val, sampled = _rollout_with_demos(contrast_adv=A,
                                                                                          max_rollouts=120)
    T, n = st_rew.shape
    assert sl.c["aborts"] == 0 and sl.c["restore_mismatch"] == 0 and sl.c["end_mismatch"] == 0
    dmask, neg = sl.demo_rows.reshape(-1).copy(), sl.neg_rows.reshape(-1).copy()
    assert not (neg & ~dmask).any()
    adv, ret = GU.gae(st_rew, st_done, st_fp[:, :, FP_VALUE], next_val, 0.999, 0.95)
    dm_t = sl.demo_mask(torch.device("cpu"))
    assert torch.equal(dm_t, torch.from_numpy(dmask))
    base, _, _ = TV.update_data(st, st_ip, st_fp, adv, ret, dm_t)
    ud, b_ret, b_val = TV.update_data(st, st_ip, st_fp, adv, ret, dm_t)
    patched = sl.patch_update(policy, ud, None, torch.device("cpu"), micro=64)
    rows, pos_rows, neg_rows = np.flatnonzero(dmask), np.flatnonzero(dmask & ~neg), np.flatnonzero(neg)
    assert patched == len(rows) and len(pos_rows) >= 10 and len(neg_rows) >= 10
    other = np.setdiff1d(np.arange(T * n), rows)
    assert torch.equal(ud.aux[other], base.aux[other])
    for k in ("obs_f", "obs_i", "mask_b", "mask_i", "ip"):
        assert torch.equal(getattr(ud, k), getattr(base, k))
    assert torch.equal(ud.aux[:, GU.AUX_W], base.aux[:, GU.AUX_W])
    # advantages: exact constants per kind
    assert (ud.aux[neg_rows, GU.AUX_ADV] == torch.tensor(-A, dtype=ud.aux.dtype)).all()
    assert (ud.aux[pos_rows, GU.AUX_ADV] == torch.tensor(0.7, dtype=ud.aux.dtype)).all()
    # normalisation over the valid rows of neither kind
    a = adv.flatten().double()
    keep = st_ip.flatten(0, 1)[:, IP_VALID].bool() & ~torch.from_numpy(dmask)
    mu, sd = a[keep].mean(), a[keep].std(unbiased=False)
    assert torch.allclose(ud.aux[other, GU.AUX_ADV].double(), ((a - mu) / (sd + 1e-8))[other], atol=1e-5)
    assert abs(float(ud.aux[keep, GU.AUX_ADV].mean())) < 1e-5
    # value target = acting value; old log-prob = independent evaluate of the forced action (both kinds)
    assert torch.allclose(ud.aux[rows, GU.AUX_RET], b_val[rows], atol=1e-5)
    r = torch.as_tensor(rows)
    ip = ud.ip[r]
    with torch.no_grad(), policy.with_ext(None):
        for j in range(len(rows)):
            e = policy.evaluate(P.obs_dict(ud.obs_f[r[j:j + 1]], ud.obs_i[r[j:j + 1]]),
                                P.mask_dict(ud.mask_b[r[j:j + 1]], ud.mask_i[r[j:j + 1]]),
                                {"a_type": ip[j:j + 1, IP_TYPE], "a_sub": ip[j:j + 1, IP_SUB],
                                 "a_ptr": ip[j:j + 1, IP_PTR], "a_ntgt": ip[j:j + 1, IP_NTGT],
                                 "a_tgt": ip[j:j + 1, IP_TGT:IP_TGT + MAX_TGT]})
            assert abs(float(e["logp"][0]) - float(ud.aux[rows[j], GU.AUX_LOGP])) < 1e-5
            assert abs(float(e["value"][0]) - float(ud.aux[rows[j], GU.AUX_RET])) < 1e-5
    # the rollout storage holds the forced actions on both kinds, the sampled ones elsewhere
    sm = sampled.reshape(T * n, -1)
    sti = st_ip.reshape(T * n, -1)
    assert torch.equal(sti[other], sm[other])
    # the diagnostics, split by sign
    assert sl.w_lp_rows == len(pos_rows) and sl.w_lpc_rows == len(neg_rows)
    assert abs(sl.w_lp_forced - float(ud.aux[pos_rows, GU.AUX_LOGP].sum())) < 1e-3
    assert abs(sl.w_lpc_forced - float(ud.aux[neg_rows, GU.AUX_LOGP].sum())) < 1e-3
    assert abs(sl.w_lpc_sampled - float(base.aux[neg_rows, GU.AUX_LOGP].sum())) < 1e-3
    line = sl.log_lines()[1]
    assert "logp + forced" in line and "- forced" in line, line
    # where the forced action is the policy's own sample, the old log-prob is the acting one
    same = rows[~(sti[rows][:, COLS7.tolist()] != sm[rows][:, COLS7.tolist()]).any(-1).numpy()]
    assert len(same) > 0
    assert torch.allclose(ud.aux[same, GU.AUX_LOGP], st_fp.reshape(-1, 3)[same, FP_LOGP], atol=1e-5)


def test_gae_is_per_lane_and_per_episode():
    import graph_update as GU
    g = torch.Generator().manual_seed(0)
    T, n = 12, 5
    rew = torch.rand(T, n, generator=g)
    vals = torch.rand(T, n, generator=g)
    done = torch.zeros(T, n)
    done[4, 2] = 1.0                          # lane 2: an episode ends at t = 4, a demonstration starts at t = 5
    nv = torch.rand(n, generator=g)
    a0, r0 = GU.gae(rew, done, vals, nv, 0.999, 0.95)
    rew2, vals2, nv2 = rew.clone(), vals.clone(), nv.clone()
    rew2[5:, 2] += 3.0
    vals2[5:, 2] -= 2.0
    nv2[2] += 5.0
    a1, r1 = GU.gae(rew2, done, vals2, nv2, 0.999, 0.95)
    keep = [0, 1, 3, 4]
    assert torch.equal(a0[:, keep], a1[:, keep]) and torch.equal(r0[:, keep], r1[:, keep])
    assert torch.equal(a0[:5, 2], a1[:5, 2]) and torch.equal(r0[:5, 2], r1[:5, 2])
    assert not torch.equal(a0[5:, 2], a1[5:, 2])


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------

RUNNER = '''import os, random, sys
pydir = sys.argv[1]
sys.path.insert(0, pydir)
_r = random.Random(987)
os.urandom = lambda n: bytes(_r.getrandbits(8) for _ in range(n))
sys.argv = ["train_v3.py"] + sys.argv[2:]
import train_v3
raise SystemExit(train_v3.main())
'''


def _train(run_dir, total, extra=(), env_json=None, det=False, check=True):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="3")
    args = ["--run-dir", str(run_dir), "--device", "cpu",
            "--total-steps", str(total), "--n-envs", "8", "--rollout-len", "8", "--threads", "2", "--seed", "3",
            "--obs-version", "5", "--d-model", "32", "--n-layers", "1", "--n-heads", "4", "--d-ff", "64",
            "--d-trunk", "64", "--batch", "64", "--micro-batch", "32", "--pv-prior", "64",
            "--amp", "off", "--no-graph", "--eval-every", "1000000000", "--eval-n", "2", "--eval-stakes", "1",
            "--need-commit-gb", "0.5", "--min-commit-gb", "0", "--yield-commit-gb", "0", "--min-ram-gb", "0",
            "--curr-prob", "0", "--lr-warmup-steps", "0", "--ema-decay", "0.9", "--priority", "normal",
            "--env-json", json.dumps(env_json if env_json is not None else {"stake_mix": [1, 0, 0, 0, 0, 0, 0, 1]}),
            *extra]
    if det:
        runner = Path(run_dir).parent / "det_runner.py"
        runner.write_text(RUNNER, encoding="utf-8")
        cmd = [sys.executable, str(runner), str(HERE.parent)] + args
    else:
        cmd = [sys.executable, str(HERE.parent / "train_v3.py")] + args
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    if check:
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


SL_ARGS = ("--same-luck", "--sl-plays", "2", "--sl-margin=-1e9", "--sl-demo-share", "0.5", "--sl-debug")


def test_trainer_smoke_resume_and_refusals(tmp_path):
    run = tmp_path / "a"
    _train(run, 64 * 26, SL_ARGS)
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "same-luck replay: share 0.5 plays 2 margin -1000000000.0 demo lanes 4/8" in log
    sl_lines = [x for x in log.splitlines() if x.startswith("[same-luck]")]
    assert len(sl_lines) == 2, sl_lines
    mech = sl_lines[1]
    assert "aborts 0 end mismatches 0 ret mismatches 0 restore mismatches 0" in mech, mech
    share = float(mech.split("demo rows ")[1].split()[0])
    assert share > 0.0, mech
    demos = list(csv.DictReader(open(run / "same_luck_demos.csv")))
    assert demos and all(d["outcome"] == "ok" for d in demos)
    # the seed pool (every lost game enters it at --curr-prob 0) holds each study seed once: plays 2..K and the
    # demonstrations never reach it
    ck = torch.load(run / "checkpoints" / "final.pt", weights_only=False)
    cnt = Counter(ck["pool"])
    assert cnt and max(cnt.values()) == 1
    # a resume: the feature starts empty
    _train(run, 64 * 28, SL_ARGS + ("--resume", str(run / "checkpoints" / "final.pt")))
    log2 = (run / "train.log").read_text(encoding="utf-8")
    assert "(state not checkpointed: starts empty after this resume)" in log2
    # refusals
    for ej in ({"wall_starts": {"prob": 0.3, "stakes": [8], "antes": [4, 7]}}, {"build_goal_mix": {"none": 1.0}}):
        r = _train(tmp_path / "x", 64, ("--same-luck",), env_json=ej, check=False)
        assert r.returncode != 0 and "--same-luck cannot run with wall_starts or the build-goal keys" in r.stderr


def test_trainer_contrast_and_min_stake(tmp_path):
    """v2 in the trainer: `--sl-contrast` and `--sl-min-stake` (uniform stake mix) with `--sl-debug`: the new log
    fields, 0 exactness counters, contrast replays finished "ok", every study seed of stake >= 5; refusals
    without --same-luck."""
    run = tmp_path / "c"
    _train(run, 64 * 26, SL_ARGS + ("--sl-contrast", "0.5", "--sl-min-stake", "5"),
           env_json={"stake_mix": [1, 1, 1, 1, 1, 1, 1, 1]})
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "demo lanes 4/8 demo advantage 1.0 max steps 3000 min stake 5 contrast advantage -0.5" in log
    sl_lines = [x for x in log.splitlines() if x.startswith("[same-luck]")]
    assert len(sl_lines) == 2, sl_lines
    assert " contrast " in sl_lines[0] and "prefix best/losing" in sl_lines[0], sl_lines[0]
    mech = sl_lines[1]
    assert "aborts 0 end mismatches 0 ret mismatches 0 restore mismatches 0" in mech, mech
    assert "contrasts started" in mech and "stake refusals" in mech and "logp + forced" in mech, mech
    demos = list(csv.DictReader(open(run / "same_luck_demos.csv")))
    assert any(d["kind"] == "contrast" for d in demos) and all(d["outcome"] == "ok" for d in demos)
    plays = list(csv.DictReader(open(run / "same_luck_plays.csv")))
    assert plays and all(int(p["stake"]) >= 5 for p in plays)
    for extra in (("--sl-contrast", "1.0"), ("--sl-min-stake", "5")):
        r = _train(tmp_path / "x", 64, extra, check=False)
        assert r.returncode != 0 and "--sl-contrast and --sl-min-stake need --same-luck" in r.stderr


def _cmp_runs(a: Path, b: Path):
    import re
    timing = re.compile(r"sps\s+[\d,]+ \(roll\s+[\d,]+: act [\d.]+s env [\d.]+s \| upd [\d.]+s\)|\(\d+s\)|in [\d.]+ h")

    def lines(p):
        return [timing.sub("", x) for x in (p / "train.log").read_text(encoding="utf-8").splitlines()
                if x.startswith(("upd", "[eval", "[stakes", "done", "policy parameters", "weight EMA"))]
    assert lines(a) == lines(b)
    for name in ("progress.csv", "eval.csv"):
        ra = (a / name).read_text().splitlines()
        rb = (b / name).read_text().splitlines()
        hdr = ra[0].split(",")
        drop = {i for i, h in enumerate(hdr) if any(t in h for t in ("time", "t_", "sps", "wall", "ram", "commit",
                                                                      "eval_sec"))}
        f = lambda rows: [[c for i, c in enumerate(r.split(",")) if i not in drop] for r in rows]  # noqa: E731
        assert f(ra) == f(rb), name
    ca = torch.load(a / "checkpoints" / "final.pt", weights_only=False)
    cb = torch.load(b / "checkpoints" / "final.pt", weights_only=False)
    assert all(torch.equal(ca["model"][k], cb["model"][k]) for k in ca["model"])
    assert all(torch.equal(x, y) for x, y in zip(ca["ema"], cb["ema"]))
    assert ca["pool"] == cb["pool"]


def test_flag_with_share_zero_is_inert(tmp_path):
    ej = {"stake_mix": [0.5, 0, 0, 0, 0, 0, 0, 0.5]}
    extra = ("--curr-prob", "0.3", "--curr-refresh", "2", "--curr-min", "2", "--eval-every", "512",
             "--endless")
    _train(tmp_path / "off", 1024, extra, env_json=ej, det=True)
    _train(tmp_path / "on", 1024, extra + ("--same-luck", "--sl-share", "0"), env_json=ej, det=True)
    _cmp_runs(tmp_path / "off", tmp_path / "on")
