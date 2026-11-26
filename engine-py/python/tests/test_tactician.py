"""In-round tactician config keys through the Python API (the solver itself is tested in
engine-py/tests/tactics.rs)."""

import numpy as np
import pytest

import balatro_env as be

A_SELECT_BLIND, A_PLAY, A_DISCARD = 0, 2, 3
BASE = {"obs_version": 4, "auto_order": True}


def _hand_state(cfg, seed="TACTEST1"):
    env = be.BalatroEnv(cfg)
    env.reset(seed)
    env.step({"type": A_SELECT_BLIND})
    return env


def test_bad_values_raise():
    for bad in ({"tactician": "bogus"}, {"tactician_scope": "all"}, {"tactician_k": 0}):
        with pytest.raises(ValueError):
            be.BalatroEnv({**BASE, **bad})


def test_default_has_no_tactician_stats():
    env = _hand_state(BASE)
    assert env.tactics_stats() == []


def test_maxplay_replaces_the_play_and_counts_it():
    env = _hand_state({**BASE, "tactician": "maxplay", "tactician_scope": "plays"})
    # the policy submits a single card; the env executes the best previewed play instead
    _, _, _, _, _, info = env.step({"type": A_PLAY, "cards": [0]})
    assert info["last_play"]["score"] > 0
    ts = np.array(env.tactics_stats(), dtype=np.int64).reshape(6, 6, 16)
    assert ts[..., 0].sum() == 1          # one play/discard decision seen
    assert env.tactics_stats() == [0] * (6 * 6 * 16)   # cleared by the read


def test_scope_plays_leaves_discards_alone_and_vec_env_reports_stats():
    env = _hand_state({**BASE, "tactician": "maxplay", "tactician_scope": "plays"})
    d0 = env.info()["discards_left"]
    env.step({"type": A_DISCARD, "cards": [0]})
    assert env.info()["discards_left"] == d0 - 1

    vec = be.BalatroVecEnv(4, {**BASE, "tactician": "maxplay", "tactician_scope": "hand"}, threads=1)
    assert len(vec.tactics_stats()) == 6 * 6 * 16
    vec_plain = be.BalatroVecEnv(2, BASE, threads=1)
    assert vec_plain.tactics_stats() == []
