"""The v1 flat Gymnasium wrapper over the 10-slot hand window.

The first 482 flat indices keep their original meaning (static layout); the 419
window rows (hand slots 8 / 9) are appended after them. Checks: the layout, that
flat masks and the engine agree on legality (every unmasked play / discard is
accepted, every masked-out one that is legal in the engine's own list is reachable
through some flat index), and that a Cerulean Bell card outside the window leaves
a legal flat play (the 8-slot wrapper had none).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_gym as G  # noqa: E402
import policy as PO  # noqa: E402


def test_layout_is_append_only():
    assert G.N_FLAT_V1 == 482 and G.OFF_END_SHOP == 481
    assert G.OFF_PLAY == 2 and G.OFF_DISCARD == 220 and G.OFF_SELL_JOKER == 438
    assert G.OFF_PLAY_EXT == 482 and G.OFF_DISCARD_EXT == 482 + 419 and G.N_FLAT == 1320
    assert G.SUBSETS == PO.SUBSETS and G.N_PLAY == 218 and G.N_EXT == 419


def _env(cfg=None):
    e = G.BalatroGymEnv({"obs_version": 4, "unlock_mode": "fresh", **(cfg or {})})
    e.reset(seed="GYM00001")
    return e


def _flat_of(env, a):
    """The flat index of a real-position legal action (play / discard)."""
    w = env._env.to_window_action(a)
    k = G.SUBSETS.index(tuple(sorted(w["cards"])))
    base = G.OFF_PLAY if a["type"] == 2 else G.OFF_DISCARD
    ext = G.OFF_PLAY_EXT if a["type"] == 2 else G.OFF_DISCARD_EXT
    return base + k if k < G.N_PLAY else ext + k - G.N_PLAY


def test_masks_and_decode_agree_with_the_engine_on_big_hands():
    n_ext_legal = 0
    for i, (boss, hs) in enumerate([("bl_ox", 10), ("bl_house", 9), ("bl_final_bell", 10),
                                    ("bl_final_bell", 12), ("bl_wheel", 10), ("bl_final_bell", 13)] * 3):
        e = _env()
        e._env.reset(f"GYMB{i:04d}")
        e._env.debug_boss_round(boss, hs)
        e._mask = e._env.masks()
        flat = e.action_masks()
        assert flat.shape == (G.N_FLAT,)
        legal = e._env.legal_actions()
        legal_flat = set()
        for a in legal:
            if a["type"] in (2, 3):
                w = e._env.to_window_action(a)
                if max(w["cards"]) >= G.HAND_WINDOW:
                    continue                      # displaced by a Bell swap: not addressable
                legal_flat.add(_flat_of(e, a))
        play_disc = {j for j in np.flatnonzero(flat) if G.OFF_PLAY <= j < G.OFF_SELL_JOKER
                     or G.OFF_PLAY_EXT <= j < G.N_FLAT}
        assert play_disc == legal_flat, (boss, hs, len(play_disc), len(legal_flat))
        n_ext_legal += sum(j >= G.OFF_PLAY_EXT for j in play_disc)
        assert flat.any()
        # every unmasked flat play / discard is accepted by the engine
        for j in sorted(play_disc)[:: max(1, len(play_disc) // 12)]:
            e2 = _env()
            e2._env.reset(f"GYMB{i:04d}")
            e2._env.debug_boss_round(boss, hs)
            e2._mask = e2._env.masks()
            e2.step(int(j))
    assert n_ext_legal > 100


def test_forced_bell_card_outside_the_window_still_has_a_flat_play():
    seen = 0
    for i in range(60):
        e = _env()
        e._env.reset(f"GYMF{i:04d}")
        e._env.debug_boss_round("bl_final_bell", 12 + i % 4)
        e._mask = e._env.masks()
        real = [a for a in e._env.legal_actions() if a["type"] == 2]
        common = set(real[0]["cards"]).intersection(*(set(a["cards"]) for a in real[1:]))
        f = next(iter(common))
        if f < G.HAND_WINDOW:
            continue
        seen += 1
        flat = e.action_masks()
        assert flat[G.OFF_PLAY:G.OFF_DISCARD].any() or flat[G.OFF_PLAY_EXT:G.OFF_DISCARD_EXT].any()
    assert seen >= 5
