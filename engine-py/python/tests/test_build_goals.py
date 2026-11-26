"""Build goals (docs/BUILD_GOALS.md), Python side.

* the config keys: parsing, refusals, the spec entries, the new obs / mask fields and outputs;
* the env under a goal: the `g_build` one-hot, `play_sub_mask` consistent with the type mask, plays
  of the goal's type, `set_build_goals`, `build_goals`, `finished_type_plays`, the single env;
* warm-start exactness: a net with the zero-initialised build branch loaded from weights without it
  computes exactly the same log-probabilities, entropies, values and greedy actions, for the goal
  none and (zero weights) for any goal under the same masks; for the goal none whatever the
  branch's weights; also for v6a 200M when the checkpoint is on disk;
* the trainer's bookkeeping (goal episodes out of the means and the pool, `[builds]` lines, the
  evaluation without a goal) and a tiny CPU trainer run with a switching goal mix;
* evalkit: a fixed goal, `auto` (the value head's choice, checked against an independent
  computation), refusals, the default rows without build columns.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
from randpol import random_actions  # noqa: E402

SPEC = be.env_spec()
NAMES = SPEC["BUILD_GOALS"]
N_SUB = SPEC["N_SUB"]
V6A = HERE.parents[2] / "training" / "local" / "v6a" / "checkpoints" / "model_200M.pt"
ALL_MIX = {g: 1.0 for g in NAMES}


def _cfg(**kw):
    c = {"obs_version": 5, "unlock_mode": "random", "stake_mix": [1, 1, 1, 1, 1, 1, 1, 1], "max_steps": 3000,
         "auto_order": True}
    c.update(kw)
    return c


def _tiny_policy(build=False, seed=0):
    from policy import BalatroPolicy
    torch.manual_seed(seed)
    return BalatroPolicy(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_trunk=64, obs_v4=True, obs_r5=True,
                         pv_prior=64.0, build_goals=build)


def test_config_keys_spec_and_refusals():
    assert NAMES[0] == "none" and len(NAMES) == 13 and NAMES[-1] == "high_card" and NAMES[11] == "pair"
    pk = SPEC["PACKED"]
    assert pk["obs_f"]["g_build"]["len"] == 12 and list(pk["obs_f"])[-1] == "g_build"
    assert pk["mask_b"]["play_sub_mask"]["len"] == N_SUB and list(pk["mask_b"])[-1] == "play_sub_mask"
    for k in ("final_build", "final_build_end", "final_build_switches", "final_plays", "final_build_plays",
              "build_point"):
        assert k in P.PER_ENV
    be.BalatroVecEnv(2, _cfg(build_goal="none"))
    be.BalatroVecEnv(2, _cfg(build_goal="Two Pair"))                       # spaces / case accepted
    be.BalatroVecEnv(2, _cfg(build_goal_mix={"none": 1, "flush": 1}, build_goal_switch=0.15))
    be.BalatroEnv(_cfg(build_goal="flush"))                                  # the single env too
    for bad in (dict(build_goal="flushes"), dict(build_goal="pair", build_goal_mix={"none": 1}),
                dict(build_goal_switch=0.1), dict(build_goal="pair", build_goal_switch=0.1),
                dict(build_goal_mix={"none": 1}, build_goal_switch=1.5), dict(build_goal_mix={"pear": 1}),
                dict(build_goal_mix={"pair": 0, "none": 0}), dict(build_goal_mix={"pair": -1}),
                dict(build_goal_mix=["pair"]), dict(build_goal="pair", tactician="maxplay")):
        with pytest.raises(ValueError):
            be.BalatroVecEnv(2, _cfg(**bad))
    # without the keys: no set_build_goals
    v = be.BalatroVecEnv(2, _cfg())
    v.reset_arrays(["A", "B"])
    with pytest.raises(ValueError):
        v.set_build_goals([0], ["pair"])


def _policy_rollout(cfg, steps, n=8, pol=None, seed=0, check=None):
    pol = pol or _tiny_policy()
    vec = be.BalatroVecEnv(n, cfg, threads=2)
    host, arrays = P.alloc_buffers(n, pin_memory=False)
    vec.bind_buffers(arrays)
    vec.reset_arrays([f"BG{seed}_{i}" for i in range(n)])
    ends = []
    for _ in range(steps):
        obs = P.obs_dict(host["obs_f"], host["obs_i"])
        masks = P.mask_dict(host["mask_b"], host["mask_i"])
        if check is not None:
            check(vec, arrays, obs, masks)
        with torch.no_grad():
            ip, _ = pol.act_packed(obs, masks, greedy=False)
        ip = ip.numpy()
        from policy import IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE
        vec.step_arrays(*[np.ascontiguousarray(x) for x in (ip[:, IP_TYPE], ip[:, IP_SUB], ip[:, IP_PTR],
                                                             ip[:, IP_TGT:IP_TGT + 3], ip[:, IP_NTGT])])
        tp = vec.finished_type_plays()
        for i, played, _nxt in vec.take_finished():
            ends.append(dict(seed=played, start=int(arrays["final_build"][i]), end=int(arrays["final_build_end"][i]),
                             switches=int(arrays["final_build_switches"][i]), plays=int(arrays["final_plays"][i]),
                             bplays=int(arrays["final_build_plays"][i]), types=np.array(tp[i])))
    return vec, arrays, ends


def test_env_under_a_goal_obs_masks_and_counters():
    from policy import A_DISCARD, A_PLAY
    seen = {"rows": 0, "only": 0, "noplay": 0}

    def check(vec, arrays, obs, masks):
        gb = np.asarray(obs["g_build"])
        assert (gb[:, NAMES.index("flush") - 1] == 1).all() and gb.sum() == gb.shape[0]
        at = np.asarray(masks["action_type_mask"])
        ps = np.asarray(masks["play_sub_mask"])
        st = [vec.lane_info(i)["state"] for i in range(at.shape[0])]
        for i, s in enumerate(st):
            if s != "SelectingHand":
                assert ps[i].all()
                continue
            seen["rows"] += 1
            if not at[i, A_PLAY]:
                assert at[i, A_DISCARD] and not ps[i].any()
                seen["noplay"] += 1
            elif not ps[i].all():
                assert ps[i].any()
                seen["only"] += 1

    vec, arrays, ends = _policy_rollout(_cfg(build_goal="flush"), 400, check=check)
    assert seen["rows"] > 200 and seen["only"] > 0 and seen["noplay"] > 0, seen
    assert (vec.build_goals() == NAMES.index("flush")).all()
    assert ends, "no episode ended"
    for e in ends:
        assert e["start"] == e["end"] == NAMES.index("flush") and e["switches"] == 0
        assert e["types"].sum() == e["plays"] and e["types"][NAMES.index("flush") - 1] == e["bplays"]
    # set_build_goals rewrites the rows of the lanes named, nothing else
    before = arrays["obs_f"].copy()
    vec.set_build_goals([1, 3], ["pair", 0])
    gbf = P.PACKED["obs_f"]["g_build"]
    g = arrays["obs_f"][:, gbf["offset"]:gbf["offset"] + gbf["len"]]
    assert g[1, NAMES.index("pair") - 1] == 1 and g[1].sum() == 1 and g[3].sum() == 0
    assert np.array_equal(arrays["obs_f"][[0, 2, 4]], before[[0, 2, 4]])
    assert list(vec.build_goals()[:4]) == [7, 11, 7, 0]
    with pytest.raises(ValueError):
        vec.set_build_goals([1, 1], ["pair", "pair"])
    with pytest.raises(ValueError):
        vec.set_build_goals([0], ["flushes"])
    # the single env: info carries the goal and the counters
    env = be.BalatroEnv(_cfg(build_goal="pair", stake_mix=None))
    obs, mask, info = env.reset("SINGLE1")
    assert info["build_goal"] == "pair" and info["build_point"] is True and obs["g_build"][NAMES.index("pair") - 1] == 1
    assert mask["play_sub_mask"].all()


def test_switching_mix_with_the_random_policy():
    rng = np.random.default_rng(3)
    n = 16
    vec = be.BalatroVecEnv(n, _cfg(build_goal_mix=ALL_MIX, build_goal_switch=0.5), threads=2)
    host, arrays = P.alloc_buffers(n, pin_memory=False)
    vec.bind_buffers(arrays)
    vec.reset_arrays([f"SW{i}" for i in range(n)])
    ends = []
    for _ in range(2500):
        acts = random_actions(P.mask_dict(arrays["mask_b"], arrays["mask_i"]), rng)
        vec.step_arrays(*[np.ascontiguousarray(a) for a in acts])
        for i, _p, _n in vec.take_finished():
            ends.append((int(arrays["final_build"][i]), int(arrays["final_build_end"][i]),
                         int(arrays["final_build_switches"][i])))
    assert len(ends) > 30
    assert len({e[0] for e in ends}) >= 8
    assert all((e[0] != e[1]) <= (e[2] > 0) for e in ends)     # a different end goal means a switch


# ---------------------------------------------------------------------------
# warm-start exactness
# ---------------------------------------------------------------------------

def _batch(cfg, n=48, steps=120, seed=0):
    """Rows of a random-policy rollout (every 10th step), as packed host arrays."""
    rng = np.random.default_rng(seed)
    vec = be.BalatroVecEnv(n, cfg, threads=2)
    host, arrays = P.alloc_buffers(n, pin_memory=False)
    vec.bind_buffers(arrays)
    vec.reset_arrays([f"WS{seed}_{i}" for i in range(n)])
    keep = {k: [] for k in ("obs_f", "obs_i", "mask_b", "mask_i")}
    for t in range(steps):
        if t % 10 == 9:
            for k in keep:
                keep[k].append(arrays[k].copy())
        acts = random_actions(P.mask_dict(arrays["mask_b"], arrays["mask_i"]), rng)
        vec.step_arrays(*[np.ascontiguousarray(a) for a in acts])
    return {k: torch.from_numpy(np.concatenate(v)) for k, v in keep.items()}


def _outputs(pol, b, actions=None):
    obs = P.obs_dict(b["obs_f"], b["obs_i"])
    masks = P.mask_dict(b["mask_b"], b["mask_i"])
    with torch.no_grad():
        if actions is None:
            return pol.forward(obs, masks, greedy=True)
        return pol.forward(obs, masks, actions=actions)


def _same(a, b, keys=("logp", "entropy", "value")):
    for k in keys:
        assert torch.equal(a[k], b[k]), (k, (a[k] - b[k]).abs().max())


def test_warm_start_is_exact_for_none_and_for_any_goal_under_the_same_masks():
    old = _tiny_policy(build=False, seed=1)
    new = _tiny_policy(build=True, seed=2)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert missing == ["build_glob.weight"] and not unexpected
    assert not new.build_glob.weight.abs().any()
    b = _batch(_cfg(build_goal_mix=ALL_MIX, build_goal_switch=0.5))
    gbf = P.PACKED["obs_f"]["g_build"]
    goal_rows = b["obs_f"][:, gbf["offset"]:gbf["offset"] + gbf["len"]].sum(1) > 0
    assert goal_rows.any() and (~goal_rows).any()
    g_old = _outputs(old, b)
    g_new = _outputs(new, b)
    for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt"):
        assert torch.equal(g_old[k], g_new[k]), k
    acts = {k: g_old[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    _same(_outputs(old, b, acts), _outputs(new, b, acts))
    _same(g_old, g_new)
    # trained (nonzero) build weights: the goal none is still exactly the old net
    with torch.no_grad():
        new.build_glob.weight.normal_(0, 0.5)
    e_old, e_new = _outputs(old, b, acts), _outputs(new, b, acts)
    none = ~goal_rows
    for k in ("logp", "entropy", "value"):
        assert torch.equal(e_old[k][none], e_new[k][none]), k
    assert not torch.equal(e_old["value"][goal_rows], e_new["value"][goal_rows])


@pytest.mark.skipif(not V6A.exists(), reason="v6a 200M checkpoint not on disk")
def test_v6a_loads_into_the_build_net_with_identical_outputs():
    import evalkit
    torch.set_num_threads(4)
    a = evalkit.load_policy(str(V6A), torch.device("cpu"), 5)
    b = evalkit.load_policy(str(V6A), torch.device("cpu"), 5, build_goals=True)
    assert not a.build_goals and b.build_goals and not b.build_glob.weight.abs().any()
    batch = _batch(_cfg(build_goal_mix=ALL_MIX, build_goal_switch=0.5), n=16, steps=60, seed=5)
    ga, gb = _outputs(a, batch), _outputs(b, batch)
    for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt"):
        assert torch.equal(ga[k], gb[k]), k
    _same(ga, gb)


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------

def _fake_arrays(n, **cols):
    a = {k: np.zeros(n, dtype=np.int32) for k in ("final_ante", "final_restart", "final_stake", "final_build",
                                                   "final_build_end", "final_build_switches", "final_plays",
                                                   "final_build_plays")}
    a.update(reward=np.zeros(n, np.float32), blind_cleared=np.zeros(n, np.uint8),
             terminated=np.ones(n, np.uint8), truncated=np.zeros(n, np.uint8),
             final_won=np.zeros(n, np.uint8), final_goal_reached=np.zeros(n, np.uint8))
    for k, v in cols.items():
        a[k][:] = v
    return a


def test_trainer_bookkeeping_keeps_goal_episodes_apart():
    import train_v3 as T
    n = 5
    arrays = _fake_arrays(n, final_ante=[3, 9, 6, 9, 4], final_stake=[1, 8, 2, 5, 7], final_build=[0, 7, 0, 11, 0],
                          final_build_end=[0, 7, 10, 11, 0], final_build_switches=[0, 0, 1, 0, 0],
                          final_plays=[10, 30, 20, 25, 12], final_build_plays=[0, 12, 5, 25, 0],
                          final_goal_reached=[0, 1, 0, 1, 0])
    st = T.EpisodeStats(n, build_on=True)
    st.step(arrays)
    # plain games: lanes 0 and 4 (lane 2 started without a goal but switched to two_pair)
    assert st.n_episodes == 2 and st.n_goal_eps == 3 and list(st.q["ante"]) == [3, 4]
    assert [T.plain_episode(arrays, i) for i in range(n)] == [True, False, False, False, True]
    lines = T.build_lines(st, np.array([0] * 10 + [7, 3]))
    assert lines[0].startswith("[builds] last 5 full-game ends: none 0.600 flush 0.200 pair 0.200")
    assert "goal changed in 0.200" in lines[0]
    fl = next(x for x in lines if x.startswith("[builds] flush:"))
    assert "win 1.000 (n 1)" in fl and "s5-8 1.000 (n 1)" in fl and "goal plays 0.400" in fl
    no = next(x for x in lines if x.startswith("[builds] none:"))
    assert "top type pair 0.700" in no and "share 0.600" in no
    assert "by end goal: two_pair win 0.000 (n 1)" in lines[-1]
    # without build_on (no build keys) nothing changes: every episode is a plain one
    st0 = T.EpisodeStats(n)
    st0.step(arrays)
    assert st0.n_episodes == 5 and not st0.bq
    for k in ("build_goal", "build_goal_mix", "build_goal_switch"):
        assert k in T.TRAIN_ONLY_ENV_KEYS
    assert T.eval_env_extra({"build_goal_mix": {"none": 1}, "build_goal_switch": 0.1, "obs_version": 5}) == \
        {"obs_version": 5}


def test_plain_games_are_decided_by_the_seed_not_by_the_outcome():
    """`final_build_plain` (the env's seed-only decision) rules the means: a none-start game that would
    switch at an ante it never reached is NOT plain (else short lost games stay plain more often than won
    ones); a post-win switch leaves a plain game plain. Env side: plain games never had a goal up to the
    goal ante, and plain = start none for a mix without switching."""
    import train_v3 as T
    n = 4
    arrays = _fake_arrays(n, final_ante=[3, 4, 11, 9], final_build=[0, 0, 0, 7], final_build_end=[0, 0, 7, 7],
                          final_build_switches=[0, 0, 1, 0], final_goal_reached=[0, 0, 1, 1])
    arrays["final_build_plain"] = np.array([1, 0, 1, 0], np.int32)
    st = T.EpisodeStats(n, build_on=True)
    st.step(arrays)
    assert [T.plain_episode(arrays, i) for i in range(n)] == [True, False, True, False]
    assert st.n_episodes == 2 and list(st.q["ante"]) == [3, 11] and st.n_goal_eps == 2
    # the env: 0.15 switching over a half-none mix, random policy, endless
    cfg = _cfg(build_goal_mix={"none": 1, "flush": 1}, build_goal_switch=0.5, endless=True)
    n = 16
    vec = be.BalatroVecEnv(n, cfg, threads=2)
    host, arr = P.alloc_buffers(n, pin_memory=False)
    vec.bind_buffers(arr)
    vec.reset_arrays([f"PL{i}" for i in range(n)])
    rng = np.random.default_rng(3)
    goal_before_g = np.zeros(n, bool)
    plain_ends = goal_ends = 0
    for _ in range(1500):
        prog = vec.lane_progress()
        cur = vec.build_goals()
        goal_before_g |= (cur != 0) & (np.asarray(prog["ante"]) <= 8)
        masks = P.mask_dict(arr["mask_b"], arr["mask_i"])
        a = random_actions(masks, rng)
        vec.step_arrays(*a)
        for i, _played, _nxt in vec.take_finished():
            if arr["final_build_plain"][i]:
                plain_ends += 1
                assert arr["final_build"][i] == 0 and not goal_before_g[i]
            else:
                goal_ends += 1
            goal_before_g[i] = False
    assert plain_ends > 5 and goal_ends > 5, (plain_ends, goal_ends)


def _train(run_dir, total, env_json, extra=()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, str(HERE.parent / "train_v3.py"), "--run-dir", str(run_dir), "--device", "cpu",
           "--total-steps", str(total), "--n-envs", "4", "--rollout-len", "8", "--threads", "1",
           "--obs-version", "5", "--d-model", "32", "--n-layers", "1", "--n-heads", "4", "--d-ff", "64",
           "--d-trunk", "64", "--batch", "32", "--micro-batch", "32", "--pv-prior", "64",
           "--amp", "off", "--no-graph", "--eval-every", "1000000000", "--eval-n", "2", "--eval-stakes", "1",
           "--need-commit-gb", "0.5", "--min-commit-gb", "0", "--yield-commit-gb", "0", "--min-ram-gb", "0",
           "--curr-prob", "0.3", "--curr-refresh", "2", "--curr-min", "1", "--lr-warmup-steps", "0",
           "--env-json", json.dumps(env_json), *extra]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return (Path(run_dir) / "train.log").read_text(encoding="utf-8")


def test_trainer_runs_with_a_switching_goal_mix(tmp_path):
    env_json = {"stake_mix": [1, 0, 0, 0, 0, 0, 0, 1], "endless": True,
                "build_goal_mix": {"none": 0.5, "flush": 0.2, "two_pair": 0.2, "high_card": 0.1},
                "build_goal_switch": 0.3}
    log = _train(tmp_path / "g", 32 * 50, env_json)
    assert "build goals: env" in log and "the net reads the goal through its build branch" in log
    b = [x for x in log.splitlines() if x.startswith("[builds]")]
    assert len(b) >= 4, log[-2000:]
    assert re.search(r"\[builds\] none: share [0-9.]+ win", log)
    assert re.search(r"\[eval @1,600\] DEV-2 stake 1", log)          # the final evaluation, without a goal
    ck = torch.load(tmp_path / "g" / "checkpoints" / "final.pt", weights_only=False)
    assert "build_glob.weight" in ck["model"]
    # warm start from it without the keys: the branch is kept (it is in the checkpoint), no [builds] lines
    log2 = _train(tmp_path / "h", 64, {"stake_mix": [1, 0, 0, 0, 0, 0, 0, 0]},
                  ("--init-model", str(tmp_path / "g" / "checkpoints" / "final.pt")))
    assert "(0 new tensors left at their initial values)" in log2 and "[builds]" not in log2


# ---------------------------------------------------------------------------
# evalkit
# ---------------------------------------------------------------------------

def test_evalkit_fixed_goal_auto_and_refusals():
    import evalkit
    from policy import FP_VALUE
    pol = _tiny_policy(build=True, seed=4)
    with torch.no_grad():
        pol.build_glob.weight.normal_(0, 1.0)
    dev = torch.device("cpu")
    seeds = [f"EK{i}" for i in range(6)]
    extra = {"obs_version": 5, "auto_order": True, "max_steps": 400}
    rows, st = evalkit.run_panel(pol, seeds, device=dev, stake=1, amp_dtype=None, threads=2, step_cap=300,
                                 env_extra=extra, build_goal="pair", greedy=False)
    assert all(r["build"] == "pair" and r["build_end"] == "pair" and r["build_seq"] == "" for r in rows)
    assert all(r["plays"] >= r["build_plays"] >= 0 for r in rows)
    assert sum(st["type_plays"].values()) == sum(r["plays"] for r in rows)
    assert any(line.startswith("  build pair:") for line in evalkit.build_report(rows, st))
    cands = ("none", "pair", "flush", "high_card")
    rows_a, _ = evalkit.run_panel(pol, seeds, device=dev, stake=1, amp_dtype=None, threads=2, step_cap=300,
                                  env_extra=extra, build_goal="auto", build_candidates=cands)
    assert all(r["build_seq"].startswith("1:") for r in rows_a)
    # the first choice is the value head's argmax on the first observation, computed independently
    v = be.BalatroVecEnv(len(seeds), dict(extra, unlock_mode="random", stake=1, build_goal="none"), threads=1)
    host, arrays = P.alloc_buffers(len(seeds), pin_memory=False)
    v.bind_buffers(arrays)
    v.reset_arrays(seeds)
    gbf = P.PACKED["obs_f"]["g_build"]
    vals = []
    for c in cands:
        of = arrays["obs_f"].copy()
        of[:, gbf["offset"]:gbf["offset"] + gbf["len"]] = 0
        if c != "none":
            of[:, gbf["offset"] + NAMES.index(c) - 1] = 1
        with torch.no_grad():
            _, fp = pol.act_packed(P.obs_dict(torch.from_numpy(of), torch.from_numpy(arrays["obs_i"])),
                                   P.mask_dict(torch.from_numpy(arrays["mask_b"]),
                                               torch.from_numpy(arrays["mask_i"])), True)
        vals.append(fp[:, FP_VALUE].numpy())
    vals = np.stack(vals, 1)
    want = [cands[int(j)] for j in np.argmax(vals >= vals.max(1, keepdims=True) - 1e-4, axis=1)]
    got = [r["build_seq"].split()[0].split(":")[1] for r in sorted(rows_a, key=lambda r: seeds.index(r["seed"]))]
    assert got == want
    # refusals; the default rows carry no build column
    with pytest.raises(ValueError):
        evalkit.run_panel(pol, seeds[:1], device=dev, env_extra=dict(extra, build_goal="pair"), build_goal="flush")
    with pytest.raises(ValueError):
        evalkit.run_panel(pol, seeds[:1], device=dev, env_extra=extra, build_goal="pairs")
    rows0, st0 = evalkit.run_panel(pol, seeds[:2], device=dev, amp_dtype=None, threads=1, step_cap=50,
                                   env_extra=extra)
    assert "build" not in rows0[0] and "type_plays" not in st0
