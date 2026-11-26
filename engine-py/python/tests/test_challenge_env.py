"""`challenge` / `challenge_mix` env config (the development log 29.26, package 4): parsing, the per-seed
challenge function, the info / per-episode outputs of the dict and the vec env, the exclusion of challenge
episodes from stake / deck mixes, and the unchanged plain path."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402

SPEC = be.env_spec()
IDS = list(SPEC["CHALLENGE_IDS"])


def first_obs(cfg, seeds):
    vec = be.BalatroVecEnv(len(seeds), cfg, threads=1)
    host, arrays = P.alloc_buffers(len(seeds))
    vec.bind_buffers(arrays)
    vec.reset_arrays(list(seeds))
    return {k: v.copy() for k, v in arrays.items() if k in ("obs_f", "obs_i", "mask_b", "mask_i")}


def test_the_twenty_ids_are_listed_in_game_order():
    assert len(IDS) == 20 and IDS[0] == "c_omelette_1" and IDS[-1] == "c_jokerless_1"
    assert len(SPEC["CHALLENGE_NAMES"]) == 20
    assert "final_challenge" in SPEC["PACKED"]["per_env"]


def test_id_name_and_index_name_the_same_challenge():
    cfgs = [{"challenge": "c_rich_1"}, {"challenge": "rich_1"}, {"challenge": "Rich get Richer"}, {"challenge": 2}]
    seen = []
    for c in cfgs:
        env = be.BalatroEnv({"obs_version": 4, **c})
        _, _, info = env.reset("CHSEED01")
        assert info["challenge"] == "c_rich_1" and info["challenge_index"] == 2
        seen.append(env.reset("CHSEED01")[0]["global"].tobytes())
    assert len(set(seen)) == 1


def test_bad_challenge_configs_are_rejected():
    for bad in ({"challenge": "c_nope_9"}, {"challenge": 20}, {"challenge": -1},
                {"challenge": "c_rich_1", "challenge_mix": {"c_rich_1": 1.0}},
                {"challenge_mix": {"c_rich_1": -1.0}}, {"challenge_mix": {"c_rich_1": 0.0}},
                {"challenge_mix": {"nope": 1.0}}, {"challenge_mix": [1.0] * 19}):
        with pytest.raises((ValueError, KeyError)):
            be.BalatroEnv({"obs_version": 4, **bad})
    # a challenge is not a Back: deck / deck_mix keep refusing it
    for bad in ({"deck": "challenge"}, {"deck": "b_challenge"}, {"deck_mix": {"challenge": 1.0}}):
        with pytest.raises((ValueError, KeyError)):
            be.BalatroEnv({"obs_version": 4, **bad})


def test_episode_challenge_is_a_pure_function_of_the_seed_and_the_config():
    cfg = {"obs_version": 5, "challenge_mix": {"c_rich_1": 1.0, "c_xray_1": 1.0, "plain": 2.0}}
    got = [be.episode_challenge(f"SEED{i:04d}", cfg) for i in range(400)]
    assert got == [be.episode_challenge(f"SEED{i:04d}", cfg) for i in range(400)]
    assert set(got) == {"c_rich_1", "c_xray_1", None}
    assert 130 < got.count(None) < 270
    assert be.episode_challenge("ANY", {"challenge": "c_medusa_1"}) == "c_medusa_1"
    assert be.episode_challenge("ANY", {"obs_version": 5}) is None
    # a replayed seed replays its challenge: the env reports what the helper says
    env = be.BalatroEnv(cfg)
    for i in range(30):
        s = f"SEED{i:04d}"
        assert env.reset(s)[2]["challenge"] == be.episode_challenge(s, cfg)


def test_a_challenge_episode_ignores_stake_deck_and_kit_keys():
    base = {"obs_version": 5, "auto_order": True, "challenge": "c_omelette_1"}
    decoy = {**base, "stake": 6, "deck": "blue",
             "stake_mix": [0, 0, 0, 0, 0, 0, 0, 1], "deck_mix": {"plasma": 1.0},
             "start_kit": {"jokers": ["j_baron"], "dollars": 30}}
    a, b = first_obs(base, ["CHALL001", "CHALL002"]), first_obs(decoy, ["CHALL001", "CHALL002"])
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    env = be.BalatroEnv(decoy)
    _, _, info = env.reset("CHALL001")
    assert info["challenge"] == "c_omelette_1"
    assert be.episode_kit("CHALL001", decoy) is None       # the challenge brings its own kit


def test_plain_episodes_are_unchanged_by_the_keys():
    cfg = {"obs_version": 5, "stake": 3, "deck": "blue"}
    a = first_obs(cfg, ["PLAINAAA", "PLAINBBB"])
    for extra in ({"challenge": None}, {"challenge_mix": None}, {"challenge_mix": {"plain": 1.0}}):
        b = first_obs({**cfg, **extra}, ["PLAINAAA", "PLAINBBB"])
        for k in a:
            assert np.array_equal(a[k], b[k]), (extra, k)
    _, _, info = be.BalatroEnv(cfg).reset("PLAINAAA")
    assert info["challenge"] is None and info["challenge_index"] == -1


def test_the_vec_env_reports_the_finished_episodes_challenge():
    n = 6
    cfg = {"obs_version": 4, "max_steps": 40, "challenge_mix": {"c_fragile_1": 1.0, "c_jokerless_1": 1.0, "plain": 1.0}}
    vec = be.BalatroVecEnv(n, cfg, threads=2)
    host, arrays = P.alloc_buffers(n)
    vec.bind_buffers(arrays)
    seeds = [f"VEC{i:05d}" for i in range(n)]
    vec.reset_arrays(seeds)
    drawn = [be.episode_challenge(s, cfg) for s in seeds]
    infos = [vec.lane_info(i) for i in range(n)]
    assert [x["challenge"] for x in infos] == drawn
    seen = set()
    for _ in range(400):
        a_type = np.full(n, -1, np.int64)        # -1 = the env's fallback: its first legal action
        vec.step_arrays(a_type, np.full(n, -1, np.int64), np.full(n, -1, np.int64),
                        np.full((n, 3), -1, np.int64), np.zeros(n, np.int64))
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        for i in np.nonzero(done)[0]:
            seen.add(int(arrays["final_challenge"][i]))
    assert seen <= {IDS.index("c_fragile_1"), IDS.index("c_jokerless_1"), -1}
    assert len(seen) >= 2
