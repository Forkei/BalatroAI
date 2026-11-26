"""What-if lanes through the Python API (engine-py/src/whatif.rs): exact restore,
deterministic + fair worlds, hold mode, errors. The large-sample fairness proof
is the Rust suite (engine-py/tests/whatif.rs); this checks the bindings and the
packed buffers they write."""

from __future__ import annotations

import numpy as np
import pytest

import balatro_env as be

PK = be.env_spec()["PACKED"]
MB = PK["mask_b"]
CFG = {"obs_version": 4, "auto_order": True, "unlock_mode": "random", "stake": 1}
SIMPLE = (0, 10, 13, 14, 15)           # select_blind, reroll, skip_pack, cash_out, end_shop


def make(n, cfg=CFG, seeds=None):
    vec = be.BalatroVecEnv(n, cfg, threads=2)
    arrays = vec.buffers()
    vec.reset_arrays(seeds or [f"WIF{i:05d}" for i in range(n)])
    return vec, arrays


def actions(arrays, rng):
    """Random simple legal actions from the masks, the best previewed play in a
    round (obs-v4 sub_play), else the fallback row (first legal action);
    deterministic in rng."""
    n = arrays["mask_b"].shape[0]
    tm = arrays["mask_b"][:, MB["action_type_mask"]["offset"]:][:, :17]
    shop = arrays["mask_b"][:, MB["shop_mask"]["offset"]:][:, :MB["shop_mask"]["len"]]
    sp = PK["obs_f"]["sub_play"]
    sub = arrays["obs_f"][:, sp["offset"]:sp["offset"] + sp["len"]].reshape(n, *sp["shape"])
    rows = np.full((n, 7), -1, dtype=np.int64)
    rows[:, 6] = 0
    for i in range(n):
        if tm[i, 2] and (sub[i, :, 0] > 0.5).any():
            rows[i, 0] = 2
            rows[i, 1] = int(np.where(sub[i, :, 0] > 0.5, sub[i, :, 2], -1.0).argmax())
            continue
        opts = [(t, -1) for t in SIMPLE if tm[i, t]]
        opts += [(8, r) for r in np.flatnonzero(shop[i]) if tm[i, 8]]
        if opts and rng.random() < 0.6:
            t, p = opts[rng.integers(len(opts))]
            rows[i, 0], rows[i, 2] = t, p
    return rows


def step(vec, rows):
    return vec.step_arrays(np.ascontiguousarray(rows[:, 0]), np.ascontiguousarray(rows[:, 1]),
                           np.ascontiguousarray(rows[:, 2]), np.ascontiguousarray(rows[:, 3:6]),
                           np.ascontiguousarray(rows[:, 6]))


def row(arrays, i):
    return tuple(np.array(arrays[k][i], copy=True).tobytes() for k in
                 ("obs_f", "obs_i", "mask_b", "mask_i", "reward", "terminated", "truncated",
                  "blind_cleared", "final_ante", "final_won"))


def view(arrays, i):
    return row(arrays, i)[:4]


def test_restore_is_exact():
    n = 4
    vec, arr = make(n)
    vec.set_hold(list(range(n)))
    fresh = [vec.snapshot(i) for i in range(n)]    # finished lanes restart from here
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(12):
        for _ in range(int(rng.integers(1, 15))):
            step(vec, actions(arr, rng))
            dead = [i for i, d in enumerate(vec.held_done()) if d]
            if dead:
                vec.restore(dead, [fresh[i] for i in dead])
        L = int(rng.integers(n))
        before = view(arr, L)
        h = vec.snapshot(L)
        seq, rows = [], []
        for _ in range(20):
            a = actions(arr, rng)
            step(vec, a)
            seq.append(a[L].copy())
            rows.append(row(arr, L))
        vec.restore([L], [h])
        assert view(arr, L) == before
        assert arr["reward"][L] == 0 and arr["terminated"][L] == 0
        for aL, r in zip(seq, rows):
            a = actions(arr, rng)
            a[L] = aL
            step(vec, a)
            assert row(arr, L) == r
        vec.free_snapshots([h])
        checked += 1
    assert checked == 12
    assert vec.num_snapshots == n


def test_worlds_are_deterministic_and_fair():
    vec, arr = make(4)
    vec.set_hold([0, 1, 2, 3])
    fresh0 = vec.snapshot(0)
    rng = np.random.default_rng(7)
    roots = 0
    for _ in range(10):
        for _ in range(int(rng.integers(1, 12))):
            a = actions(arr, rng)
            a[1:, 0] = -1
            step(vec, a)
            if vec.held_done()[0]:
                vec.restore([0], [fresh0])
        root_view = view(arr, 0)
        h = vec.snapshot(0)
        S = int(rng.integers(0, 2**63))
        # lane 3: a variant of the root with other hidden state (world a), re-snapshotted
        vec.restore([3], [h], [int(rng.integers(0, 2**63))])
        assert view(arr, 3) == root_view, "re-sampling changed the observation"
        hv = vec.snapshot(3)
        vec.restore([1, 2, 3], [h, h, hv], [S, S, S])
        for lane in (1, 2, 3):
            assert view(arr, lane) == root_view
        for _ in range(40):
            a = actions(arr, rng)
            a[2] = a[1]
            a[3] = a[1]
            a[0, 0] = -1
            step(vec, a)
            assert row(arr, 1) == row(arr, 2) == row(arr, 3)
            if vec.held_done()[1]:
                break
        vec.restore([0], [h])
        vec.free_snapshots([h, hv])
        roots += 1
    assert roots >= 3


def test_hold_freezes_only_held_lanes():
    seeds = [f"HLD{i:05d}" for i in range(4)]
    plain, ap = make(4, seeds=seeds)
    held, ah = make(4, seeds=seeds)
    held.set_hold([2])
    seed2 = held.current_seeds()[2]
    rng = np.random.default_rng(3)
    ended_at = None
    for t in range(3000):
        a = actions(ap, rng)
        step(plain, a)
        n_done = step(held, a)
        fp = [f for f in plain.take_finished() if f[0] != 2]
        fh = held.take_finished()
        assert fh == fp
        for i in (0, 1, 3):
            assert row(ap, i) == row(ah, i)
        hd = held.held_done()
        if hd[2] and ended_at is None:
            ended_at = t
            frozen = row(ah, 2)
            assert ah["terminated"][2] or ah["truncated"][2]
        elif ended_at is not None:
            r = row(ah, 2)
            assert r[:4] == frozen[:4] and ah["reward"][2] == 0
            assert ah["terminated"][2] or ah["truncated"][2]
        assert held.current_seeds()[2] == seed2
        assert n_done == len(fh) + (1 if ended_at == t else 0)
        if ended_at is not None and t > ended_at + 30:
            break
    assert ended_at is not None
    info = held.lane_info(2)
    assert info["held"] and info["held_done"] and info["done"]
    with pytest.raises(ValueError):
        held.snapshot(2)
    # restore brings it back to life
    h = held.snapshot(0)
    held.restore([2], [h])
    assert not held.held_done()[2]
    assert view(ah, 2) == view(ah, 0)


def test_errors():
    vec, _ = make(2)
    with pytest.raises(ValueError):
        vec.snapshot(5)
    with pytest.raises(ValueError):
        vec.restore([0], [12345])
    h = vec.snapshot(1)
    with pytest.raises(ValueError):
        vec.restore([0, 0], [h, h])
    with pytest.raises(ValueError):
        vec.restore([0], [h], [1, 2])
    with pytest.raises(ValueError):
        vec.set_hold([9])
    vec.clear_snapshots()
    assert vec.num_snapshots == 0
