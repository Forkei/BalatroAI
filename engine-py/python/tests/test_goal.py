"""Goal horizons, Python plumbing (the development log "Goal horizons"): config parsing, the
single env's info, the vec env's `final_goal` / `final_goal_reached` arrays, `mix_goal`, and the
evalkit / train_v3 helpers. The game-level semantics (termination, reward, observation columns,
mix determinism) are proven in Rust: engine-py/tests/goal.rs."""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import balatro_env as be  # noqa: E402
import evalkit  # noqa: E402

SPEC = be.env_spec()
GLOBAL = be.env_spec()["PACKED"]["obs_f"]["global"]["offset"]
MIX = {"8": 0.6, "10": 0.15, "12": 0.15, "16": 0.1}


def global_cols(obs):
    g = np.asarray(obs["global"])
    return g[SPEC["G_ANTE"]], g[SPEC["G_WIN_ANTE"]]


# ---- config ---------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, -3])
def test_goal_ante_must_be_positive(bad):
    with pytest.raises(ValueError):
        be.BalatroEnv({"goal_ante": bad})


@pytest.mark.parametrize("bad", [{"8": -1}, {"x": 1.0}, {"0": 1.0}, {"8": 0.0, "10": 0.0},
                                 [[8, -0.5]], {"8": float("nan")}])
def test_goal_ante_mix_rejects_bad_weights_and_keys(bad):
    with pytest.raises(ValueError):
        be.BalatroEnv({"goal_ante_mix": bad})


@pytest.mark.parametrize("ok", [MIX, {8: 0.6, 10: 0.4}, [[8, 0.6], [10, 0.4]], [(12, 1)], {}, [], None])
def test_goal_ante_mix_accepts_dicts_lists_and_empty(ok):
    be.BalatroEnv({"goal_ante_mix": ok})


def test_mix_goal_is_a_pure_function_of_seed_and_mix_whatever_the_format():
    pairs = [[8, 0.6], [10, 0.15], [12, 0.15], [16, 0.1]]
    for i in range(200):
        s = f"G{i:05d}"
        a = be.mix_goal(s, MIX)
        assert a == be.mix_goal(s, pairs) == be.mix_goal(s, {int(k): v for k, v in MIX.items()})
        assert a == be.mix_goal(s, list(reversed(pairs)))      # order of the entries is irrelevant
        assert a in (8, 10, 12, 16)
    shares = Counter(be.mix_goal(f"S{i:05d}", MIX) for i in range(3000))
    for g, w in ((8, 0.6), (10, 0.15), (12, 0.15), (16, 0.1)):
        assert abs(shares[g] / 3000 - w) < 0.04, (g, shares)


# ---- single env ------------------------------------------------------------

def test_single_env_reports_its_goal_and_the_horizon_columns():
    for goal in (3, 8, 12, 16):
        env = be.BalatroEnv({"obs_version": 4, "goal_ante": goal})
        obs, mask, info = env.reset("GOALTEST")
        assert info["goal_ante"] == goal and info["goal_reached"] is False
        ante, win = global_cols(obs)
        assert ante == pytest.approx(1 / goal) and win == pytest.approx(goal / 8)
        assert env.info()["goal_ante"] == goal


def test_default_env_is_the_old_env():
    plain = be.BalatroEnv({"obs_version": 4})
    obs, _, info = plain.reset("GOALTEST")
    assert info["goal_ante"] == 8
    ante, win = global_cols(obs)
    assert ante == pytest.approx(1 / 8) and win == 1.0
    eight = be.BalatroEnv({"obs_version": 4, "goal_ante": 8})
    obs8, _, _ = eight.reset("GOALTEST")
    for k in obs:
        assert np.array_equal(np.asarray(obs[k]), np.asarray(obs8[k])), k


def test_mix_env_draws_the_mix_goal_and_clone_restore_keeps_it():
    env = be.BalatroEnv({"obs_version": 4, "goal_ante_mix": MIX})
    for i in range(40):
        s = f"M{i:05d}"
        _, _, info = env.reset(s)
        assert info["goal_ante"] == be.mix_goal(s, MIX)
    st = env.clone_state()
    env.reset("OTHER001")
    env.restore_state(st)
    assert env.info()["goal_ante"] == be.mix_goal("M00039", MIX)


# ---- vec env ---------------------------------------------------------------

def test_vec_arrays_carry_the_goal_and_are_in_the_spec():
    P = SPEC["PACKED"]
    assert "final_goal" in P["per_env"] and "final_goal_reached" in P["per_env"]
    assert P["dtypes"]["final_goal"] == "int32" and P["dtypes"]["final_goal_reached"] == "uint8"
    n = 12
    v = be.BalatroVecEnv(n, {"obs_version": 4, "goal_ante_mix": MIX}, threads=2)
    seeds = [f"V{i:05d}" for i in range(n)]
    v.reset_arrays(seeds)
    b = v.buffers()
    assert [int(g) for g in b["final_goal"]] == [be.mix_goal(s, MIX) for s in seeds]
    assert not b["final_goal_reached"].any()
    # the dict API agrees (info of a finished env carries the goal of the episode that ended)
    v2 = be.BalatroVecEnv(2, {"goal_ante": 12}, threads=1)
    obs, mask, infos = v2.reset(["V1", "V2"])
    assert [i["goal_ante"] for i in infos] == [12, 12]


def test_vec_env_without_goal_key_labels_goal_8():
    v = be.BalatroVecEnv(4, {"obs_version": 4}, threads=1)
    v.reset_arrays(["A1", "A2", "A3", "A4"])
    assert list(v.buffers()["final_goal"]) == [8, 8, 8, 8]


# ---- evalkit ----------------------------------------------------------------

def _rows(goal, finals, won):
    return [dict(seed=f"s{i}", won=w, final_ante=a, blinds=0, steps=1, moves=0, truncated=0,
                 last_blind="", goal=goal) for i, (a, w) in enumerate(zip(finals, won))]


def test_depth_shares_and_goal_report():
    rows = _rows(12, [5, 9, 10, 12, 13, 17], [0, 0, 0, 0, 1, 1])
    ds = evalkit.depth_shares(rows)
    assert ds == {9: 5 / 6, 10: 4 / 6, 12: 3 / 6, 16: 1 / 6}
    bg = evalkit.by_goal(rows)
    assert bg[12]["n"] == 6 and bg[12]["reached"] == pytest.approx(2 / 6)
    lines = evalkit.goal_report(rows)
    assert any("reached ante >=" in x for x in lines) and any("G=12" in x for x in lines)


def test_goal_report_is_silent_for_default_goal_runs_and_old_rows():
    assert evalkit.goal_report(_rows(8, [3, 9], [0, 1])) == []
    old = [dict(seed="s", won=1, final_ante=9, blinds=1, steps=1, moves=0, truncated=0, last_blind="")]
    assert evalkit.goal_report(old) == []
    assert evalkit.by_goal(old) == {}


def test_rows_roundtrip_with_and_without_goal(tmp_path):
    rows = _rows(12, [5, 13], [0, 1])
    evalkit.write_rows(rows, tmp_path / "g.csv")
    back = evalkit.read_rows(tmp_path / "g.csv")
    assert [r["goal"] for r in back] == [12, 12] and [r["won"] for r in back] == [0, 1]
    old = [{k: v for k, v in r.items() if k != "goal"} for r in rows]
    evalkit.write_rows(old, tmp_path / "o.csv")
    assert "goal" not in open(tmp_path / "o.csv").readline()
    assert evalkit.paired(evalkit.read_rows(tmp_path / "o.csv"), back)["n"] == 2


class _StubPolicy:
    """Always asks for the fallback (first legal action): enough to run the env to the step cap."""

    def with_ext(self, ext):
        import contextlib
        return contextlib.nullcontext()

    def act_packed(self, obs, masks, greedy, k_tokens=None):
        import torch
        from policy import IP_COLS
        n = obs["hand"].shape[0]
        return torch.full((n, IP_COLS), -1, dtype=torch.int64), None


def test_run_panel_rows_carry_the_goal_only_when_it_can_differ_from_8():
    import torch
    seeds = [f"P{i:03d}" for i in range(6)]
    kw = dict(device=torch.device("cpu"), amp_dtype=None, threads=2, chunk=6, step_cap=30, guard_moves=-1)
    rows, _ = evalkit.run_panel(_StubPolicy(), seeds, env_extra={"obs_version": 4}, **kw)
    assert all("goal" not in r for r in rows)
    rows, _ = evalkit.run_panel(_StubPolicy(), seeds, env_extra={"obs_version": 4, "goal_ante": 8}, **kw)
    assert all("goal" not in r for r in rows), "an explicit goal of 8 keeps the old columns"
    rows, _ = evalkit.run_panel(_StubPolicy(), seeds, env_extra={"obs_version": 4, "goal_ante": 12}, **kw)
    assert [r["goal"] for r in rows] == [12] * 6
    rows, _ = evalkit.run_panel(_StubPolicy(), seeds, env_extra={"obs_version": 4, "goal_ante_mix": MIX}, **kw)
    assert [r["goal"] for r in rows] == [be.mix_goal(r["seed"], MIX) for r in rows]
    assert all(r["won"] == 0 for r in rows)


# ---- train_v3 ----------------------------------------------------------------

def test_train_v3_goal_helpers():
    import train_v3
    assert "goal_ante_mix" in train_v3.TRAIN_ONLY_ENV_KEYS and "goal_ante" not in train_v3.TRAIN_ONLY_ENV_KEYS
    arrays = {"final_won": np.array([1, 0], np.uint8), "final_goal_reached": np.array([0, 1], np.uint8)}
    assert train_v3.goal_reached(arrays, 0) is False and train_v3.goal_reached(arrays, 1) is True
    # an older build without the new array falls back to the engine's win
    assert train_v3.goal_reached({"final_won": np.array([1], np.uint8)}, 0) is True
    line = train_v3.goal_line([(8, True, 9), (8, False, 5), (12, False, 10), (12, True, 13), (12, True, 13)])
    assert line.startswith("[goals] ")
    assert "G8 share 0.400 reached 0.500 ante 7.00 (n 2)" in line
    assert "G12 share 0.600 reached 0.667 ante 12.00 (n 3)" in line


def test_rung_curriculum_below_an_explicit_goal_is_rejected():
    import pytest
    start6 = [{"kind": "start", "ante": 6, "win_ante": 10}]
    vec = be.BalatroVecEnv(2, {"obs_version": 4, "goal_ante": 3}, threads=1)
    with pytest.raises(ValueError, match="goal ante 3"):
        vec.set_rung_curriculum(start6, [0.5])
    plain = be.BalatroVecEnv(2, {"obs_version": 4}, threads=1)
    plain.set_rung_curriculum(start6, [0.5])
    ok = be.BalatroVecEnv(2, {"obs_version": 4, "goal_ante": 10}, threads=1)
    ok.set_rung_curriculum(start6, [0.5])
