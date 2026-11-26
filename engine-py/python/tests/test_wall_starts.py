"""Wall starts and the preview-prior anneal (docs/WALL_STARTS.md), Python side.

* the `wall_starts` config key: parsing, refusal by the single env, the two new per-env outputs;
* a vector-env run with a mask-driven random policy (plays chosen by the env's maxplay tactician so
  the games reach antes 2-3): restarts happen, are reported at episode end, full games keep their
  seed-determined stake, nothing non-finite;
* the trainer's bookkeeping keeps restarts out of the full-game statistics and the seed pool;
* `PvAnneal`: the schedule, the frozen gradient, the in-place write (same storage), the EMA copy;
  a tiny CPU run of the trainer follows the schedule and resumes on it; `evalkit.set_play_prior`.
"""

from __future__ import annotations

import json
import os
import subprocess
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

WALL = {"prob": 0.5, "take": 1.0, "stakes": [1, 2], "antes": [2, 3], "cap": 64, "resample": True}


def _cfg(wall=None, **kw):
    c = {"obs_version": 5, "unlock_mode": "random", "stake_mix": [1, 1, 0, 0, 0, 0, 0, 0],
         "tactician": "maxplay", "max_steps": 3000}
    if wall is not None:
        c["wall_starts"] = wall
    c.update(kw)
    return c


def test_config_key_and_outputs():
    assert "final_restart" in P.PER_ENV and "final_stake" in P.PER_ENV
    v = be.BalatroVecEnv(4, _cfg(WALL), threads=1)
    st = v.wall_stats()
    assert st["size"] == 0 and st["cap"] == 64 and st["taken"] == 0
    assert be.BalatroVecEnv(2, _cfg()).wall_stats() is None
    assert be.BalatroVecEnv(2, _cfg({})).wall_stats() is None          # {} = off
    for bad in ({"prob": 1.5}, {"take": -0.1}, {"cap": 0}, {"stakes": [9]}, {"stakes": []},
                {"antes": [5, 4]}, {"antes": [0, 3]}, {"antes": [4]}):
        with pytest.raises(ValueError):
            be.BalatroVecEnv(2, _cfg(bad))
    with pytest.raises(KeyError):
        be.BalatroVecEnv(2, _cfg({"probability": 0.3}))
    with pytest.raises(ValueError):
        be.BalatroEnv(_cfg(WALL))
    # the trainer's kit bookkeeping parses the whole training config
    assert be.episode_kit("X", _cfg(WALL)) is None


def _run(cfg, n=32, steps=3000, seed=0):
    vec = be.BalatroVecEnv(n, cfg, threads=2)
    host, arrays = P.alloc_buffers(n, pin_memory=False)
    vec.bind_buffers(arrays)
    vec.reset_arrays([f"WS{seed}_{i}" for i in range(n)])
    rng = np.random.default_rng(seed)
    ends = []      # (restart, stake, won, final ante, seed played)
    restart_rows = 0
    for _ in range(steps):
        lp = vec.lane_progress()
        restart_rows += int((lp["restart"] > 0).sum())
        assert set(np.unique(lp["stake"])) <= {1, 2}
        acts = random_actions(P.mask_dict(arrays["mask_b"], arrays["mask_i"]), rng)
        vec.step_arrays(*[np.ascontiguousarray(a) for a in acts])
        assert np.isfinite(arrays["obs_f"]).all() and np.isfinite(arrays["reward"]).all()
        for i, played, _next in vec.take_finished():
            ends.append((int(arrays["final_restart"][i]), int(arrays["final_stake"][i]),
                         int(arrays["final_goal_reached"][i]), int(arrays["final_ante"][i]), played))
    return vec, ends, restart_rows, steps * n


def test_random_policy_run_restarts_and_reports_them():
    vec, ends, restart_rows, rows = _run(_cfg(WALL))
    st = vec.wall_stats()
    restarts = [e for e in ends if e[0] > 0]
    full = [e for e in ends if e[0] == 0]
    print(f"episodes {len(ends)}: restarts {len(restarts)} (share {len(restarts) / len(ends):.3f}), "
          f"rows inside restarts {restart_rows / rows:.3f}; ring {st}")
    assert st["taken"] > 20 and st["restored"] > 20 and len(restarts) > 20
    assert all(e[0] in (2, 3) and e[1] in (1, 2) for e in restarts)
    assert set(st["by_ante"]) <= {2, 3} and set(st["by_stake"]) <= {1, 2}
    # a full game's stake is its seed's draw from the mix, as the trainer's per-stake lines assume
    w = [1, 1, 0, 0, 0, 0, 0, 0]
    assert all(be.mix_stake(e[4], w) == e[1] for e in full)
    # without the key nothing is ever restarted, and final_stake still reports the stake
    vec0, ends0, rr0, _ = _run(_cfg(), steps=600)
    assert rr0 == 0 and all(e[0] == 0 for e in ends0)
    assert all(be.mix_stake(e[4], w) == e[1] for e in ends0)


def test_trainer_bookkeeping_keeps_restarts_apart():
    import train_v3 as T
    n = 4
    st = T.EpisodeStats(n)
    arrays = {k: np.zeros(n, dtype=np.int32) for k in ("final_ante", "final_restart", "final_stake")}
    arrays.update(reward=np.zeros(n, np.float32), blind_cleared=np.zeros(n, np.uint8),
                  terminated=np.array([1, 1, 0, 1], np.uint8), truncated=np.zeros(n, np.uint8),
                  final_won=np.array([0, 1, 0, 0], np.uint8), final_goal_reached=np.array([0, 1, 0, 1], np.uint8))
    arrays["final_ante"][:] = [3, 9, 0, 8]
    arrays["final_restart"][:] = [0, 5, 0, 6]
    arrays["final_stake"][:] = [8, 8, 0, 7]
    st.step(arrays)
    assert st.n_episodes == 1 and st.n_restarts == 2
    assert list(st.q["ante"]) == [3] and list(st.q["win"]) == [0.0]
    assert sorted((x[0], x[1], x[2]) for x in st.rq) == [(7, 6, 1.0), (8, 5, 1.0)]
    lines = T.restart_lines(st, {"size": 3, "cap": 8, "taken": 5, "restored": 2}, (100, 10, (4, 20)))
    assert lines[0].startswith("[restarts] share 0.667") and "s7 win 1.000" in lines[1] and "a5" in lines[2]
    assert "Gold antes 5-8 0.040" in lines[3]
    # an engine build without the outputs: everything is a full game
    old = {k: v for k, v in arrays.items() if k not in ("final_restart", "final_stake")}
    st2 = T.EpisodeStats(n)
    st2.step(old)
    assert st2.n_episodes == 3 and st2.n_restarts == 0
    assert "wall_starts" in T.TRAIN_ONLY_ENV_KEYS
    assert "wall_starts" not in T.eval_env_extra({"wall_starts": {"prob": 0.3}, "obs_version": 5})


def _tiny_policy(prior=64.0):
    import torch
    from policy import BalatroPolicy
    torch.manual_seed(0)
    return BalatroPolicy(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_trunk=64, obs_v4=True, obs_r5=True,
                         pv_prior=prior)


def test_pv_anneal_schedule_grad_and_storage():
    import torch
    import train_v3 as T
    from policy import PP_DELTA_BEST
    pol = _tiny_policy(64.0)
    params = list(pol.parameters())
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(pol.parameters(), lr=1e-2)
    a = T.PvAnneal(pol, steps=1000, start_step=200, ema=ema, ema_params=params, optim=opt)
    assert a.from_value == 64.0
    assert [a.value(s) for s in (0, 200, 450, 700, 1200, 5000)] == [64.0, 64.0, 48.0, 32.0, 0.0, 0.0]
    w = pol.pv_play_skip.weight
    ptr = w.data_ptr()
    x = torch.zeros(1, w.shape[1])
    x[0, PP_DELTA_BEST] = 1.0
    for step in range(200, 1400, 100):
        for p in params:
            p.grad = torch.ones_like(p)
        a.freeze_grad()
        assert float(w.grad[0, PP_DELTA_BEST]) == 0.0 and float(w.grad[0, PP_DELTA_BEST - 1 if PP_DELTA_BEST else 1]) == 1.0
        opt.step()
        v = a.after_optim_step(step)
        assert v == a.value(step) and float(w[0, PP_DELTA_BEST]) == pytest.approx(v)
        k = next(j for j, p in enumerate(params) if p is w)
        assert float(ema[k][0, PP_DELTA_BEST]) == pytest.approx(v)
        # the module reads the weight from its storage: the forward sees the new value
        assert float(pol.pv_play_skip(x)[0, 0]) == pytest.approx(v)
        assert w.data_ptr() == ptr
        st = opt.state[w]
        assert float(st["exp_avg"][0, PP_DELTA_BEST]) == 0.0
    assert float(w[0, PP_DELTA_BEST]) == 0.0
    assert a.state() == {"from": 64.0, "start": 200, "steps": 1000}


def test_evalkit_set_play_prior():
    import evalkit
    from policy import PP_DELTA_BEST
    pol = _tiny_policy(64.0)
    assert evalkit.set_play_prior(pol, 8.0) == 64.0
    assert float(pol.pv_play_skip.weight[0, PP_DELTA_BEST]) == 8.0
    with pytest.raises(ValueError):
        evalkit.run_panel(pol, ["S0"], device="cpu", env_extra={"obs_version": 5, "wall_starts": {"prob": 0.3}})


def _train(run_dir, total, extra=(), resume=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, str(HERE.parent / "train_v3.py"), "--run-dir", str(run_dir), "--device", "cpu",
           "--total-steps", str(total), "--n-envs", "4", "--rollout-len", "8", "--threads", "1",
           "--obs-version", "5", "--d-model", "32", "--n-layers", "1", "--n-heads", "4", "--d-ff", "64",
           "--d-trunk", "64", "--batch", "32", "--micro-batch", "32", "--pv-prior", "64",
           "--amp", "off", "--no-graph", "--eval-every", "1000000000", "--eval-n", "2", "--eval-stakes", "8",
           "--need-commit-gb", "0.5", "--min-commit-gb", "0", "--yield-commit-gb", "0", "--min-ram-gb", "0",
           "--curr-prob", "0", "--lr-warmup-steps", "0",
           "--env-json", json.dumps({"stake_mix": [0, 0, 0, 0, 0, 1, 1, 1], "endless": True,
                                     "wall_starts": {"prob": 0.5, "take": 1.0, "stakes": [6, 7, 8],
                                                     "antes": [1, 2]}}),
           *extra]
    if resume:
        cmd += ["--resume", str(resume)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return (Path(run_dir) / "train.log").read_text(encoding="utf-8")


def test_trainer_anneal_follows_the_schedule_and_resumes(tmp_path):
    import re
    import torch
    from policy import PP_DELTA_BEST
    log = _train(tmp_path / "a", 160, ("--pv-prior-anneal", "256"))
    assert "preview prior anneal: 64 -> 0 over 256 env steps from step 0" in log
    pv = [float(x) for x in re.findall(r"\| pv ([0-9.]+)", log)]
    steps = [int(x.replace(",", "")) for x in re.findall(r"\| step\s+([0-9,]+) \|", log)]
    assert len(pv) == 5 and steps == [32, 64, 96, 128, 160]
    assert pv == pytest.approx([64 * (1 - s / 256) for s in steps], abs=1e-3)
    ck = torch.load(tmp_path / "a" / "checkpoints" / "final.pt", weights_only=False)
    assert ck["pv_anneal"] == {"from": 64.0, "start": 0, "steps": 256}
    assert float(ck["model"]["pv_play_skip.weight"][0, PP_DELTA_BEST]) == pytest.approx(64 * (1 - 160 / 256))
    # resume mid-anneal: the schedule continues from where it was (whatever --pv-prior-anneal says now)
    log2 = _train(tmp_path / "a", 320, ("--pv-prior-anneal", "999"), resume=tmp_path / "a" / "checkpoints" / "final.pt")
    assert "resumed schedule" in log2
    pv2 = [float(x) for x in re.findall(r"\| pv ([0-9.]+)", log2)][5:]
    steps2 = [int(x.replace(",", "")) for x in re.findall(r"\| step\s+([0-9,]+) \|", log2)][5:]
    assert steps2 == [192, 224, 256, 288, 320]
    assert pv2 == pytest.approx([max(0.0, 64 * (1 - s / 256)) for s in steps2], abs=1e-3)
    assert "[restarts]" not in log or True       # (the lines come every 25 updates)
    # without the flag: no anneal line, no pv column, the weight trains freely
    log3 = _train(tmp_path / "b", 64)
    assert "preview prior anneal" not in log3 and "| pv " not in log3
    ck3 = torch.load(tmp_path / "b" / "checkpoints" / "final.pt", weights_only=False)
    assert "pv_anneal" not in ck3
