"""The hand-type push (`reward_type_play`, engine-py/README.md), Python side.

The scored-type facts (Flush through Four Fingers / Smeared Joker, Straight Flush not a Flush, a
rejected play pays nothing, once per play) are proven in engine-py/tests/type_play_reward.rs. Here:

* the key's parsing and refusals;
* an empty map is the same env as no key: every output array equal after every step of a vector-env
  rollout, the per-type counters stay at zero, and the single env's rewards and obs agree;
* the vector env pays what the counters say: per episode, the reward above the keyless twin is
  exactly sum(bonus * plays of the type);
* the single env pays the same bonus;
* snapshot / restore of a lane replays the same reward.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
from randpol import random_actions  # noqa: E402

SPEC = be.env_spec()
NAMES = SPEC["BUILD_GOALS"][1:]            # HAND_TYPES order
BASE = {"obs_version": 5, "unlock_mode": "random", "stake_mix": [1, 1, 1, 1, 1, 1, 1, 1], "max_steps": 3000,
        "auto_order": True}


def _cfg(**kw):
    c = dict(BASE)
    c.update(kw)
    return c


def _rows(vec, rng):
    a = random_actions(P.mask_dict(vec.buffers()["mask_b"], vec.buffers()["mask_i"]), rng)
    return [np.ascontiguousarray(x) for x in a]


def test_key_parsing_and_refusals():
    for ok in ({"flush": 0.5}, {"Flush": 0.5, "Straight Flush": 0.1}, {"straight-flush": 1},
               {"pair": 0.0}, {}, None):
        be.BalatroVecEnv(2, _cfg(reward_type_play=ok))
        be.BalatroEnv(_cfg(reward_type_play=ok))
    for bad in ({"none": 1.0}, {"flushes": 1.0}, {"flush": float("inf")}, {"flush": float("nan")},
                {"flush": "a lot"}, {"flush": 1.0, "Flush": 2.0}, [("flush", 1.0)], 3):
        with pytest.raises(ValueError):
            be.BalatroVecEnv(2, _cfg(reward_type_play=bad))
        with pytest.raises(ValueError):
            be.BalatroEnv(_cfg(reward_type_play=bad))


def _lockstep(cfg_a, cfg_b, steps, n=16, seed="TPA", threads=2, check=None):
    """Two vector envs on the same seeds fed the same actions (drawn from A's masks)."""
    a, b = be.BalatroVecEnv(n, cfg_a, threads=threads), be.BalatroVecEnv(n, cfg_b, threads=threads)
    ba, bb = a.buffers(), b.buffers()
    seeds = [f"{seed}{i:03d}" for i in range(n)]
    a.reset_arrays(seeds)
    b.reset_arrays(seeds)
    rng = np.random.default_rng(5)
    for t in range(steps):
        rows = _rows(a, rng)
        a.step_arrays(*rows)
        b.step_arrays(*rows)
        if check is not None:
            check(t, a, b, ba, bb)
    return a, b, ba, bb


def test_empty_map_is_the_same_env_as_no_key():
    def check(t, a, b, ba, bb):
        assert set(ba) == set(bb)
        for k in ba:
            assert np.array_equal(ba[k], bb[k]), f"step {t}: output {k} differs"
        assert np.array_equal(a.finished_type_plays(), b.finished_type_plays())
        assert not np.asarray(a.finished_type_plays()).any()

    a, b, ba, bb = _lockstep(_cfg(), _cfg(reward_type_play={}), 400, check=check)
    # None means the same
    _lockstep(_cfg(), _cfg(reward_type_play=None), 60, check=check)
    # the single env: the same rewards, flags and obs through the dict API
    e0, e1 = be.BalatroEnv(_cfg(stake_mix=None)), be.BalatroEnv(_cfg(stake_mix=None, reward_type_play={}))
    o0, m0, _ = e0.reset("SINGLEEQ")
    o1, m1, _ = e1.reset("SINGLEEQ")
    rng = np.random.default_rng(9)
    for _ in range(300):
        legal = e0.legal_actions()
        assert legal == e1.legal_actions()
        act = legal[int(rng.integers(len(legal)))]
        r0 = e0.step(act)
        r1 = e1.step(act)
        assert r0[1] == r1[1] and r0[2:4] == r1[2:4]
        for k in r0[0]:
            assert np.array_equal(np.asarray(r0[0][k]), np.asarray(r1[0][k])), k
        if r0[2] or r0[3]:
            o0, m0, _ = e0.reset("SINGLEEQ2")
            o1, m1, _ = e1.reset("SINGLEEQ2")


BONUS = {"flush": 0.5, "pair": 0.25, "high_card": 0.125, "two_pair": 0.0625, "straight": 2.0}


@pytest.mark.parametrize("boss,exact", [("bl_wall", True), (None, False)])
def test_vector_env_pays_what_the_counters_say(boss, exact):
    """With a boss that rejects no play (The Wall) the reward above the keyless twin is exactly
    sum(bonus * plays of the type) per episode. Without a forced boss (The Psychic, The Mouth and The Eye
    appear) the counters also count the plays the boss rejected, which pay nothing: paid <= counters."""
    bonus = np.zeros(12)
    for k, v in BONUS.items():
        bonus[NAMES.index(k)] = v
    acc = {"a": np.zeros(16), "b": np.zeros(16)}
    seen = {"episodes": 0, "flush": 0, "short": 0}

    def check(t, a, b, ba, bb):
        acc["a"] += ba["reward"].astype(np.float64)
        acc["b"] += bb["reward"].astype(np.float64)
        fin = a.take_finished()
        b.take_finished()
        if fin:
            tp = np.asarray(a.finished_type_plays(), dtype=np.int64)
            for i, _played, _nxt in fin:
                want = float(tp[i] @ bonus)
                got = acc["a"][i] - acc["b"][i]
                if exact:
                    assert abs(got - want) < 1e-3, f"lane {i}: paid {got}, counters say {want} ({tp[i]})"
                else:
                    assert -1e-3 <= got <= want + 1e-3, f"lane {i}: paid {got}, counters say {want} ({tp[i]})"
                    seen["short"] += got < want - 1e-3
                assert tp[i].sum() == int(ba["final_plays"][i])
                seen["episodes"] += 1
                seen["flush"] += int(tp[i][NAMES.index("flush")])
                acc["a"][i] = acc["b"][i] = 0.0

    extra = {"force_boss": boss} if boss else {}
    _lockstep(_cfg(reward_type_play=BONUS, **extra), _cfg(**extra), 1500, check=check)
    assert seen["episodes"] >= 20, seen
    if not exact:
        assert seen["short"] > 0, "no episode with a rejected play: the test lost its teeth"


def test_single_env_pays_the_bonus_once_per_play():
    cfg = _cfg(stake_mix=None, reward_type_play={n: 1.0 for n in NAMES}, reward_blind_base=0.0, reward_boss_extra=0.0,
               reward_loss_frac_scale=0.0, reward_win_bonus=0.0)
    env = be.BalatroEnv(cfg)
    env.reset("SINGLEPAY")
    rng = np.random.default_rng(2)
    plays, paid = 0, 0
    for _ in range(400):
        legal = env.legal_actions()
        act = legal[int(rng.integers(len(legal)))]
        _obs, r, term, trunc = env.step(act)[:4]
        if act["type"] == 2:                      # A_PLAY
            plays += 1
            # every type pays 1.0: a play pays exactly 1 unless the boss rejected it
            assert r in (0.0, 1.0), (act, r)
            paid += r == 1.0
        else:
            assert r == 0.0, (act, r)
        if term or trunc:
            env.reset(f"SINGLEPAY{plays}")
    assert plays > 20 and paid > plays // 2


def test_snapshot_restore_replays_the_same_reward():
    n = 6
    vec = be.BalatroVecEnv(n, _cfg(reward_type_play={t: 5.0 for t in NAMES}, stake_mix=None, stake=1), threads=2)
    arr = vec.buffers()
    vec.reset_arrays([f"SNAPP{i:03d}" for i in range(n)])
    vec.set_hold(list(range(n)))
    fresh = [vec.snapshot(i) for i in range(n)]
    rng = np.random.default_rng(4)
    checked = paid = 0
    for _ in range(300):
        rows = _rows(vec, rng)
        L = int(rng.integers(n))
        h = vec.snapshot(L)
        vec.step_arrays(*rows)
        r1, t1 = float(arr["reward"][L]), int(arr["terminated"][L])
        vec.restore([L], [h])
        # the same action for lane L again; the other lanes take the fallback row
        again = [np.array(x, copy=True) for x in rows]
        for i in range(n):
            if i != L:
                again[0][i] = -1
        vec.step_arrays(*[np.ascontiguousarray(x) for x in again])
        r2, t2 = float(arr["reward"][L]), int(arr["terminated"][L])
        assert r1 == r2 and t1 == t2, f"restore changed the reward: {r1} against {r2}"
        checked += 1
        paid += r1 >= 5.0 - 1e-6
        dead = [i for i, d in enumerate(vec.held_done()) if d]
        if dead:
            vec.restore(dead, [fresh[i] for i in dead])
    assert checked == 300 and paid > 20, (checked, paid)
