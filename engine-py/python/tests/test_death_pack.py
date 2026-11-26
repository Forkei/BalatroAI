"""Targeted equivalence test for pack picks and The Death's click order.

The Rust decoder (`vecenv::decode_row`) checks `pack.cards[ptr].center_key ==
"c_death"` on the live game; the Python path (`policy.actions_to_dicts`) checks
the obs `pack_id == DEATH_ID`. Both must keep The Death's two targets in click
order and sort every other target set. The generic equivalence traces rarely
reach pack picks, so this drives a scripted opener: hand-rung starts with a
trivial wall (any play clears the blind) -> cash out -> natural shop -> open
packs -> pick cards with *randomly permuted* targets. The dict env decodes via
`actions_to_dicts`; the array env via `step_arrays`; obs/masks/reward/flags must
be byte-equal at every step. The test also asserts it really hit pack picks with
>= 2 targets in non-ascending order (and, on Death cards, that the order mattered
by construction: Death turns the LEFT card into the RIGHT one).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import balatro_env as be  # noqa: E402
import packed  # noqa: E402
from policy import actions_to_dicts, DEATH_ID  # noqa: E402

SUBSET_INDEX = {tuple(s): k for k, s in enumerate(be.subsets_table())}
A_PLAY, A_PICK_PACK, A_OPEN_PACK, A_SKIP_PACK = 2, 12, 11, 13

OBS_KEYS = list(packed.PACKED["obs_f"]) + list(packed.PACKED["obs_i"])
MASK_KEYS = list(packed.PACKED["mask_b"]) + list(packed.PACKED["mask_i"])
CFG = {"unlock_mode": "full", "stake": 1}
RUNG = [{"kind": "hand", "jokers": [], "ante": 2, "wall": 1.0, "dollars": 60.0}]


def choose(vec, i, obs_ids, rng, stats):
    """One scripted action for env i as the 5-array row encoding."""
    legal = vec.legal_actions(i)
    by_type: dict[int, list[dict]] = {}
    for a in legal:
        by_type.setdefault(a["type"], []).append(a)
    row = dict(t=-1, sub=-1, ptr=-1, tgt=[-1, -1, -1], n=0)

    def simple(t):
        row["t"] = t

    if A_PICK_PACK in by_type:
        picks = by_type[A_PICK_PACK]
        death = [a for a in picks if obs_ids[i, a["index"]] == DEATH_ID]
        if death:
            a = death[int(rng.integers(len(death)))]
        elif rng.random() < 0.85:
            a = picks[int(rng.integers(len(picks)))]
        else:
            simple(A_SKIP_PACK)
            return row
        tg = list(a["targets"])
        rng.shuffle(tg)  # click order is the point
        row.update(t=A_PICK_PACK, ptr=a["index"], n=len(tg))
        row["tgt"] = (tg + [-1, -1, -1])[:3]
        if len(tg) >= 2 and tg != sorted(tg):
            stats["unsorted_picks"] += 1
            stats["unsorted_death" if obs_ids[i, a["index"]] == DEATH_ID else "unsorted_other"] += 1
        stats["picks"] += 1
    elif A_OPEN_PACK in by_type and rng.random() < 0.9:
        a = by_type[A_OPEN_PACK][int(rng.integers(len(by_type[A_OPEN_PACK])))]
        row.update(t=A_OPEN_PACK, ptr=a["index"])
    elif A_PLAY in by_type:
        plays = [a for a in by_type[A_PLAY] if tuple(a["cards"]) in SUBSET_INDEX]
        a = plays[int(rng.integers(len(plays)))]
        row.update(t=A_PLAY, sub=SUBSET_INDEX[tuple(a["cards"])])
    elif 14 in by_type:
        simple(14)
    elif 15 in by_type:
        simple(15)
    elif 0 in by_type:
        simple(0)
    else:
        a = legal[int(rng.integers(len(legal)))]  # anything else: fallback
        stats["other"] += 1
    return row


def run(n=48, steps=500, seed0=777, threads=4, cfg=CFG):
    old = be.BalatroVecEnv(n, cfg)
    new = be.BalatroVecEnv(n, cfg, threads=threads)
    for v in (old, new):
        v.set_rung_curriculum(RUNG, [1.0])
    seeds = [seed0 + i for i in range(n)]
    obs, mask, _ = old.reset(seeds)
    new.reset_arrays(seeds)
    bufs = new.buffers()
    rng = np.random.default_rng(seed0)
    stats = dict(picks=0, unsorted_picks=0, unsorted_death=0, unsorted_other=0, other=0)
    for step in range(steps):
        rows = [choose(old, i, np.asarray(obs["pack_id"]), rng, stats) for i in range(n)]
        a_type = np.array([r["t"] for r in rows], np.int64)
        a_sub = np.array([r["sub"] for r in rows], np.int64)
        a_ptr = np.array([r["ptr"] for r in rows], np.int64)
        a_tgt = np.array([r["tgt"] for r in rows], np.int64).reshape(n, 3)
        a_ntgt = np.array([r["n"] for r in rows], np.int64)
        dicts = actions_to_dicts(a_type, a_sub, a_ptr, a_tgt, a_ntgt,
                                 np.asarray(obs["consumables_id"]), np.asarray(obs["pack_id"]))
        for i, d in enumerate(dicts):
            if d is None:
                dicts[i] = old.legal_actions(i)[0]
        obs, rew, term, trunc, mask, _ = old.step(dicts)
        new.step_arrays(a_type, a_sub, a_ptr, a_tgt, a_ntgt)
        o2, m2 = packed.unpack(bufs, int_dtype=None)
        for k in OBS_KEYS:
            assert np.array_equal(np.asarray(obs[k]), np.asarray(o2[k])), f"step {step}: obs[{k}]"
        for k in MASK_KEYS:
            assert np.array_equal(np.asarray(mask[k]), np.asarray(m2[k])), f"step {step}: mask[{k}]"
        assert np.array_equal(np.asarray(rew).astype(np.float32), bufs["reward"])
        assert np.array_equal(np.asarray(term), bufs["terminated"].astype(bool))
        assert np.array_equal(np.asarray(trunc), bufs["truncated"].astype(bool))
    return stats


def test_death_pack_target_order():
    _check(run())


def test_death_pack_target_order_obs_v4():
    # Same script with obs_version 4 (every v4 field is part of OBS_KEYS, so the
    # dict API and the array API must agree on them byte for byte here too).
    _check(run(cfg=dict(CFG, obs_version=4)))


def _check(stats):
    print(stats)
    # The script must really have exercised multi-target pack picks in
    # non-ascending click order (both Death and non-Death cards).
    assert stats["picks"] >= 20, stats
    assert stats["unsorted_death"] >= 1, stats
    assert stats["unsorted_other"] >= 1, stats


if __name__ == "__main__":
    st = run()
    print(st)
    assert st["unsorted_death"] >= 1 and st["unsorted_other"] >= 1
    print("OK")
