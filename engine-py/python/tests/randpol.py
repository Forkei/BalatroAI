"""A tiny mask-driven random policy emitting the array-API action encoding.

Needs no checkpoint / GPU: it reads the exported masks (the dict-API mask dict
OR ``packed.mask_dict`` views) and produces ``(a_type, a_sub, a_ptr, a_tgt,
a_ntgt)`` int64 arrays. Rows it cannot express safely (targeted pack picks,
targeted consumables, forced-card subsets it fails to hit) are emitted as
``a_type = -1`` fallbacks (the env then plays its first legal action), so a
trace from this policy also exercises the fallback rule heavily.
"""

from __future__ import annotations

import numpy as np

import balatro_env as be

SUBSETS = [tuple(s) for s in be.subsets_table()]
A_PLAY, A_DISCARD = 2, 3
PROGRESS = (0, 14, 15, 13)  # select_blind, cash_out, end_shop, skip_pack


def random_actions(masks: dict, rng: np.random.Generator, p_progress: float = 0.35):
    m = {k: np.asarray(v) for k, v in masks.items()}
    n = m["action_type_mask"].shape[0]
    a_type = np.full(n, -1, np.int64)
    a_sub = np.full(n, -1, np.int64)
    a_ptr = np.full(n, -1, np.int64)
    a_tgt = np.full((n, 3), -1, np.int64)
    a_ntgt = np.zeros(n, np.int64)
    for i in range(n):
        allowed = np.flatnonzero(m["action_type_mask"][i][:16])
        if len(allowed) == 0:
            continue
        prog = [t for t in PROGRESS if t in allowed]
        if prog and rng.random() < p_progress:
            t = int(rng.choice(prog))
        else:
            t = int(rng.choice(allowed))
        if t in (A_PLAY, A_DISCARD):
            lo, hi = m["select_bounds"][i][0 if t == A_PLAY else 1]
            ok_slots = np.flatnonzero(m["card_mask"][i][:8])
            forced = set(np.flatnonzero(m["card_forced_mask"][i]).tolist())
            if len(ok_slots) == 0:
                continue
            hi_eff = min(5, int(hi), len(ok_slots))
            lo_eff = max(1, int(lo))
            if hi_eff < lo_eff:
                continue
            ps = m.get("play_sub_mask")
            if t == A_PLAY and ps is not None and not ps[i].all():
                # a build goal restricts the plays (docs/BUILD_GOALS.md): pick among the allowed subsets
                ok = set(ok_slots.tolist())
                cand = [r for r in np.flatnonzero(ps[i]) if set(SUBSETS[r]) <= ok and forced <= set(SUBSETS[r])
                        and lo_eff <= len(SUBSETS[r]) <= hi_eff]
                if cand:
                    a_type[i], a_sub[i] = t, int(rng.choice(cand))
                continue
            for _ in range(60):
                k = int(rng.integers(lo_eff, hi_eff + 1))
                pick = tuple(sorted(rng.choice(ok_slots, size=k, replace=False).tolist()))
                if forced <= set(pick):
                    a_type[i], a_sub[i] = t, SUBSET_INDEX[pick]
                    break
        elif t in (4, 5, 8, 9, 11) or t in (6, 7, 12):
            key = {4: "joker_mask", 5: "consumable_sell_mask", 8: "shop_mask",
                   9: "shop_buy_and_use_mask", 11: "pack_open_mask"}.get(t)
            if t == 7:  # move_joker
                frm = np.flatnonzero(m["joker_move_mask"][i])
                if len(frm) >= 2:
                    f, to = rng.choice(frm, size=2, replace=False)
                    a_type[i], a_ptr[i], a_tgt[i, 0], a_ntgt[i] = 7, f, to, 1
            elif t == 6:  # use_consumable: only untargeted ones
                use = np.flatnonzero(m["consumable_use_mask"][i])
                un = [u for u in use if tuple(m["use_target_bounds"][i][u]) == (0, 0)]
                if un:
                    a_type[i], a_ptr[i], a_ntgt[i] = 6, int(rng.choice(un)), 0
            elif t == 12:  # pick_pack_card: leave to the fallback rule
                pass
            else:
                idx = np.flatnonzero(m[key][i])
                if len(idx):
                    a_type[i], a_ptr[i] = t, int(rng.choice(idx))
        else:
            a_type[i] = t
    return a_type, a_sub, a_ptr, a_tgt, a_ntgt


SUBSET_INDEX = {s: k for k, s in enumerate(SUBSETS)}
