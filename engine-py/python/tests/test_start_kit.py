"""`start_kit` env config: parsing, the per-seed kit function, plumbing into
the vec env / evalkit / the trainer's logging and eval config, and replay of a
seed through the hard-seed pool (a replayed seed gets the same kit)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402

SAMPLER = {"prob": 0.5, "n_jokers": [1, 2, 2, 1], "n_vouchers": [3, 1], "n_consumables": [1, 1, 1],
           "dollars_max": 15}
EXPLICIT = {"jokers": ["j_baron", {"id": "j_mime", "edition": "negative", "eternal": True}],
            "vouchers": ["v_paint_brush"], "consumables": ["c_fool"], "dollars": 10}


def first_obs(cfg, seeds):
    vec = be.BalatroVecEnv(len(seeds), cfg, threads=1)
    host, arrays = P.alloc_buffers(len(seeds))
    vec.bind_buffers(arrays)
    vec.reset_arrays(list(seeds))
    return {k: v.copy() for k, v in arrays.items() if k in ("obs_f", "obs_i", "mask_b", "mask_i")}


def test_explicit_kit_is_visible_through_the_ordinary_observation():
    cfg = {"obs_version": 4, "start_kit": EXPLICIT}
    plain = first_obs({"obs_version": 4}, ["KITSEED1"])
    kit = first_obs(cfg, ["KITSEED1"])
    for k in plain:                       # observation / mask SHAPES never change
        assert plain[k].shape == kit[k].shape and plain[k].dtype == kit[k].dtype
    ids = P.PACKED["obs_i"]["jokers_id"]
    j = kit["obs_i"][0, ids["offset"]:ids["offset"] + ids["len"]]
    assert (j > 0).sum() == 2
    assert not np.array_equal(plain["obs_f"], kit["obs_f"])


def test_no_start_kit_key_is_bit_identical():
    a = first_obs({"obs_version": 4}, ["SEEDA", "SEEDB"])
    for cfg in ({"obs_version": 4, "start_kit": None}, {"obs_version": 4, "start_kit": {}}):
        b = first_obs(cfg, ["SEEDA", "SEEDB"])
        for k in a:
            assert np.array_equal(a[k], b[k]), k


def test_bad_configs_are_rejected():
    for bad in (
        {"jokers": ["j_nope"]},
        {"vouchers": ["j_joker"]},
        {"consumables": ["v_hone"]},
        {"jokers": [{"id": "j_joker", "edition": "shiny"}]},
        {"jokers": ["j_joker"], "prob": 0.3},          # explicit + sampler keys
        {"bogus": 1},
        {"jokers": ["j_joker"] * 11},                  # more than the observation shows
        {"consumables": ["c_fool"] * 5},
        {"prob": 0.5, "n_jokers": [0, 0]},             # all-zero weights
        {"prob": -1},
        {"prob": 0.5, "dollars_max": -3},
    ):
        with pytest.raises((ValueError, KeyError)):
            be.BalatroVecEnv(1, {"start_kit": bad}, threads=1)
    be.BalatroVecEnv(1, {"start_kit": EXPLICIT}, threads=1)
    be.BalatroVecEnv(1, {"start_kit": SAMPLER}, threads=1)


def test_kit_for_seed_is_deterministic_labels_episodes_and_matches_the_env():
    seeds = [f"LBL{i:05d}" for i in range(400)]
    kits = [be.start_kit_for_seed(s, SAMPLER, "red") for s in seeds]
    assert kits == [be.start_kit_for_seed(s, SAMPLER, 0) for s in seeds]
    share = sum(k is not None for k in kits) / len(kits)
    assert 0.35 < share < 0.6, share       # prob 0.5 (minus the kits that came out empty)
    # explicit form: the same kit for every seed, echoed in the explicit form
    k = be.start_kit_for_seed("ANY", EXPLICIT)
    assert k["jokers"][1] == {"id": "j_mime", "edition": "negative", "eternal": True}
    assert k["vouchers"] == ["v_paint_brush"] and k["dollars"] == 10
    assert be.start_kit_for_seed("ANY", {}) is None
    # the env plays what the label says: joker count on the first observation
    cfg = {"obs_version": 4, "start_kit": SAMPLER}
    obs = first_obs(cfg, seeds[:64])
    ids = P.PACKED["obs_i"]["jokers_id"]
    n_j = (obs["obs_i"][:, ids["offset"]:ids["offset"] + ids["len"]] > 0).sum(1)
    for i, s in enumerate(seeds[:64]):
        want = 0 if kits[i] is None else len(kits[i]["jokers"])
        assert n_j[i] == want, (s, kits[i])


def test_episode_kit_follows_deck_mix():
    cfg = {"start_kit": {"prob": 1.0, "n_jokers": [0, 0, 0, 0, 0, 0, 1]}, "deck_mix": {"painted": 1.0}}
    k = be.episode_kit("DECKMIX1", cfg)
    assert len(k["jokers"]) == 4           # Painted deck: 4 joker slots caps the sample


def test_replayed_seed_gets_the_same_kit_through_the_seed_pool():
    import train_v3
    cfg = {"obs_version": 4, "start_kit": SAMPLER}
    pool = train_v3.SeedPool(capacity=16, ante_thresh=3)
    lost = [f"POOL{i:04d}" for i in range(12)]
    for s in lost:
        pool.add(s, won=False, final_ante=1, truncated=False)
    assert list(pool.pool) == lost
    first = [be.episode_kit(s, cfg) for s in lost]
    replay = list(pool.pool)               # what a reset would be served
    assert [be.episode_kit(s, cfg) for s in replay] == first
    a = first_obs(cfg, lost)
    b = first_obs(cfg, replay)
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_evalkit_passes_start_kit_through_env_json_unchanged(monkeypatch):
    import evalkit
    seen = {}
    real_env = be.BalatroVecEnv

    class Reached(Exception):
        pass

    def fake_env(n, cfg, threads):
        seen.update(cfg)
        raise Reached

    monkeypatch.setattr(evalkit.be, "BalatroVecEnv", fake_env)
    spec = json.dumps({"obs_version": 4, "start_kit": EXPLICIT})   # what --env-json carries
    with pytest.raises(Reached):
        evalkit.run_panel(None, ["KITSEED1"], device="cpu", env_extra=json.loads(spec))
    assert seen["start_kit"] == EXPLICIT and seen["obs_version"] == 4
    # and the real env accepts exactly that config
    monkeypatch.undo()
    real_env(1, dict(seen), threads=1)


def test_trainer_strips_start_kit_from_the_periodic_eval_config():
    import train_v3
    train_cfg = {"obs_version": 4, "start_kit": SAMPLER, "stake_mix": {"1": 1.0},
                 "deck_mix": {"red": 1.0}, "auto_order": True}
    assert train_v3.eval_env_extra(train_cfg) == {"obs_version": 4, "auto_order": True}
    assert "start_kit" in train_cfg          # the training config itself is untouched


def test_sampler_excludes_ante_shifting_vouchers_unless_asked():
    seeds = [f"SHIFT{i:04d}" for i in range(300)]
    cfg = {"prob": 1.0, "n_vouchers": [0, 0, 0, 1]}
    held = lambda c: {v for s in seeds for v in ((be.start_kit_for_seed(s, c, "red") or {}).get("vouchers", []))}
    assert not held(cfg) & {"v_hieroglyph", "v_petroglyph"}
    assert held({**cfg, "ante_shift_vouchers": True}) & {"v_hieroglyph", "v_petroglyph"}
