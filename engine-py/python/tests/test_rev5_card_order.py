"""The card-arrangement keys through the Python config (the development log section 24).

`obs_version` 5 switches `auto_card_order` and `ordered_targets` on, 3 and 4 leave them off, and an
explicit key always wins. Seen through the observation: a hand with order-sensitive jokers has
`sub_play` rows that differ between the fixed order and the best arrangement.
"""
import numpy as np

import balatro_env as be

# Hanging Chad retriggers the leftmost scoring card, Photograph doubles the first face card,
# Baron / Raised Fist read the held cards: the best arrangement beats the fixed one often.
KIT = {"jokers": ["j_hanging_chad", "j_photograph", "j_baron", "j_raised_fist"]}


def _sub_play(cfg, n=48):
    c = dict(cfg, unlock_mode="full", start_kit=KIT)
    vec = be.BalatroVecEnv(n, c, threads=2)
    bufs = vec.buffers()
    vec.reset_arrays(list(range(1000, 1000 + n)))
    z = np.zeros(n, dtype=np.int64)
    # select the blind (action type 0): the hand is dealt and the previews are built
    vec.step_arrays(z, z, z, np.full((n, be.env_spec()["PACKED"]["MAX_TGT"]), -1, dtype=np.int64), z)
    return bufs["obs_f"].copy()


def test_revision_defaults_and_explicit_keys():
    off4 = _sub_play({"obs_version": 4})
    assert np.array_equal(off4, _sub_play({"obs_version": 4, "auto_card_order": False, "ordered_targets": False}))
    on4 = _sub_play({"obs_version": 4, "auto_card_order": True})
    assert not np.array_equal(off4, on4), "the key must change the previews of order-sensitive hands"

    d5 = _sub_play({"obs_version": 5})
    assert np.array_equal(d5, _sub_play({"obs_version": 5, "auto_card_order": True, "ordered_targets": True}))
    f5 = _sub_play({"obs_version": 5, "auto_card_order": False, "ordered_targets": False})
    assert not np.array_equal(d5, f5), "revision 5 must show the best arrangement by default"
    # revision 3 never has them
    assert np.array_equal(_sub_play({"obs_version": 3}), _sub_play({"obs_version": 3, "auto_card_order": False}))
