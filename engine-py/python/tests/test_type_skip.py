"""The type skip connection (docs/TYPE_SKIP.md): global vector -> action-type logits.

* the module: built only when asked for; without it the state_dict is unchanged; its last layer starts
  at zero (weight and bias), its input width is the spec's GLOBAL_LEN;
* exactness: a net with the zero-initialised branch loaded from weights without it gives IDENTICAL
  (torch.equal) greedy actions, log-probabilities, entropies and values, on rollout rows of several
  stakes and on the first states of games (the ante-1 Small Blind Select), through `forward` (greedy and
  stored actions), `act_packed`, bf16 autocast on CPU, and the legacy reference path; also for S8 150M
  loaded both ways through `evalkit.load_policy` when the checkpoint is on disk;
* with nonzero branch weights only the action-type distribution moves: values are identical, and so are
  the sub-action choices given the same action type;
* the trainer: `--type-skip` on a warm start (`--init-model`) and on `--resume` from a checkpoint without
  the branch ("4 new tensors left at their initial values"), a checkpoint with the branch rebuilds it
  without the flag.
"""

from __future__ import annotations

import json
import os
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
import os
S8 = Path(os.environ.get("BALATRO_TEST_CKPT", "S8_150M.pt"))  # optional trained checkpoint; the test skips without it
TS_KEYS = ["type_skip.0.weight", "type_skip.0.bias", "type_skip.2.weight", "type_skip.2.bias"]
KEYS = ("obs_f", "obs_i", "mask_b", "mask_i")
ACT = ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")


def _tiny(type_skip=False, seed=0, **kw):
    from policy import BalatroPolicy
    torch.manual_seed(seed)
    arch = dict(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_trunk=64, obs_v4=True, obs_r5=True, pv_prior=64.0)
    arch.update(kw)
    return BalatroPolicy(**arch, **({"type_skip": True} if type_skip else {}))


def _cfg(stake, **kw):
    c = {"obs_version": 5, "unlock_mode": "random", "stake": stake, "max_steps": 3000, "auto_order": True}
    c.update(kw)
    return c


def _rows(stakes=(1, 4, 6, 8), n=16, steps=100, every=10, seed=0, cfg=_cfg):
    """First states (the ante-1 Small Blind Select) and every `every`-th state of a random-policy rollout,
    for each stake, as packed tensors."""
    keep = {k: [] for k in KEYS}
    for st in stakes:
        rng = np.random.default_rng(seed + st)
        vec = be.BalatroVecEnv(n, cfg(st), threads=2)
        host, arrays = P.alloc_buffers(n, pin_memory=False)
        vec.bind_buffers(arrays)
        vec.reset_arrays([f"TS{seed}_{st}_{i}" for i in range(n)])
        for t in range(steps):
            if t % every == 0:
                for k in keep:
                    keep[k].append(arrays[k].copy())
            acts = random_actions(P.mask_dict(arrays["mask_b"], arrays["mask_i"]), rng)
            vec.step_arrays(*[np.ascontiguousarray(a) for a in acts])
    return {k: torch.from_numpy(np.concatenate(v)) for k, v in keep.items()}


def _fwd(pol, b, actions=None, amp=False):
    obs = P.obs_dict(b["obs_f"], b["obs_i"])
    masks = P.mask_dict(b["mask_b"], b["mask_i"])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        if actions is None:
            return pol.forward(obs, masks, greedy=True)
        return pol.forward(obs, masks, actions=actions)


def _packed(pol, b, greedy=True):
    obs = P.obs_dict(b["obs_f"], b["obs_i"])
    masks = P.mask_dict(b["mask_b"], b["mask_i"])
    return pol.act_packed(obs, masks, greedy=greedy)


def _assert_identical(a, b, keys=ACT + ("valid", "logp", "entropy", "value")):
    for k in keys:
        assert torch.equal(a[k], b[k]), (k, (a[k].double() - b[k].double()).abs().max())


def _pair(old):
    new = _tiny(type_skip=True, seed=99)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert sorted(missing) == sorted(TS_KEYS) and not unexpected
    return new


def test_module_only_when_asked_and_zero_last_layer():
    from policy import GLOBAL_LEN, TYPE_SKIP_HIDDEN
    a, b = _tiny(seed=1), _tiny(type_skip=True, seed=1)
    assert not a.has_type_skip and not hasattr(a, "type_skip")
    assert not any(k.startswith("type_skip") for k in a.state_dict())
    assert sorted(set(b.state_dict()) - set(a.state_dict())) == sorted(TS_KEYS)
    assert GLOBAL_LEN == SPEC["GLOBAL_LEN"]
    assert b.type_skip[0].in_features == GLOBAL_LEN and b.type_skip[0].out_features == TYPE_SKIP_HIDDEN
    assert b.type_skip[2].out_features == b.n_types
    assert not b.type_skip[2].weight.abs().any() and not b.type_skip[2].bias.abs().any()
    # every other parameter of the same seed starts identical (the branch is built last)
    sa, sb = a.state_dict(), b.state_dict()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    # its parameters are the last ones (optimizer state / EMA lists of a run without it keep their order)
    names = [n for n, _ in b.named_parameters()]
    assert names[-4:] == TS_KEYS and names[:-4] == [n for n, _ in a.named_parameters()]


def test_zero_branch_is_exact_on_rollout_rows_of_several_stakes():
    old = _tiny(seed=1)
    new = _pair(old)
    b = _rows()
    g_old, g_new = _fwd(old, b), _fwd(new, b)
    _assert_identical(g_old, g_new)
    acts = {k: g_old[k] for k in ACT}
    _assert_identical(_fwd(old, b, acts), _fwd(new, b, acts), ("logp", "entropy", "value"))
    # sampled actions with stored types: other actions than the greedy ones
    torch.manual_seed(5)
    s = old.forward(P.obs_dict(b["obs_f"], b["obs_i"]), P.mask_dict(b["mask_b"], b["mask_i"]))
    acts2 = {k: s[k].detach() for k in ACT}
    _assert_identical(_fwd(old, b, acts2), _fwd(new, b, acts2), ("logp", "entropy", "value"))
    # the packed acting path and bf16 autocast on CPU
    for greedy in (True,):
        ia, fa = _packed(old, b, greedy)
        ib, fb = _packed(new, b, greedy)
        assert torch.equal(ia, ib) and torch.equal(fa, fb)
    _assert_identical(_fwd(old, b, amp=True), _fwd(new, b, amp=True))
    _assert_identical(_fwd(old, b, acts, amp=True), _fwd(new, b, acts, amp=True), ("logp", "entropy", "value"))


def test_nonzero_branch_moves_only_the_action_type():
    old = _tiny(seed=1)
    new = _pair(old)
    with torch.no_grad():
        new.type_skip[2].weight.normal_(0, 0.5)
        new.type_skip[2].bias.normal_(0, 0.5)
    b = _rows(stakes=(2, 7), steps=60)
    g_old = _fwd(old, b)
    acts = {k: g_old[k] for k in ACT}
    e_old, e_new = _fwd(old, b, acts), _fwd(new, b, acts)
    assert torch.equal(e_old["value"], e_new["value"])
    assert not torch.equal(e_old["logp"], e_new["logp"])
    # the sub-action choices given the action type are the old net's: force the new greedy types on the old net
    g_new = _fwd(new, b)
    assert torch.equal(g_old["value"], g_new["value"])
    assert not torch.equal(g_old["a_type"], g_new["a_type"])
    from policy import A_END_SHOP
    T0 = P.PACKED["mask_b"]["action_type_mask"]["offset"]
    nt = old.n_types
    mb = b["mask_b"].clone()
    keep = torch.zeros(mb.shape[0], nt, dtype=mb.dtype)
    keep[torch.arange(mb.shape[0]), g_new["a_type"]] = 1
    mb[:, T0:T0 + nt] &= keep
    forced = _fwd(old, dict(b, mask_b=mb))
    ok = g_new["valid"].bool() & (g_new["a_type"] != A_END_SHOP)
    for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt"):
        assert torch.equal(forced[k][ok], g_new[k][ok]), k


def test_legacy_path_carries_the_branch_and_is_exact_at_zero():
    """The legacy reference path (nets without obs v4) adds the branch too."""
    old = _tiny(seed=3, obs_v4=False, obs_r5=False, pv_prior=0.0)
    new = _tiny(type_skip=True, seed=4, obs_v4=False, obs_r5=False, pv_prior=0.0)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert sorted(missing) == sorted(TS_KEYS) and not unexpected
    b = _rows(stakes=(1, 8), steps=60, cfg=lambda st: {"obs_version": 3, "unlock_mode": "random", "stake": st})
    obs = P.obs_dict(b["obs_f"], b["obs_i"])
    masks = P.mask_dict(b["mask_b"], b["mask_i"])
    with torch.no_grad():
        la = old.forward_legacy(obs, masks, greedy=True)
        lb = new.forward_legacy(obs, masks, greedy=True)
        _assert_identical(la, lb)
        acts = {k: la[k] for k in ACT}
        _assert_identical(old.forward_legacy(obs, masks, actions=acts), new.forward_legacy(obs, masks, actions=acts),
                          ("logp", "entropy", "value"))
        new.type_skip[2].bias.normal_(0, 1.0)
        lc = new.forward_legacy(obs, masks, actions=acts)
        sc = new.forward(obs, masks, actions=acts)
        assert not torch.equal(lc["logp"], la["logp"])
        assert torch.allclose(lc["logp"], sc["logp"], atol=1e-4) and torch.equal(lc["value"], la["value"])


@pytest.mark.skipif(not S8.exists(), reason="S8 150M checkpoint not on disk")
def test_s8_loads_into_the_type_skip_net_with_identical_outputs():
    import evalkit
    torch.set_num_threads(3)
    a = evalkit.load_policy(str(S8), torch.device("cpu"), 5)
    b = evalkit.load_policy(str(S8), torch.device("cpu"), 5, type_skip=True)
    assert not a.has_type_skip and b.has_type_skip
    assert not b.type_skip[2].weight.abs().any() and not b.type_skip[2].bias.abs().any()
    batch = _rows(stakes=(1, 5, 7, 8), n=12, steps=60, every=10, seed=7)
    ga, gb = _fwd(a, batch), _fwd(b, batch)
    _assert_identical(ga, gb)
    acts = {k: ga[k] for k in ACT}
    _assert_identical(_fwd(a, batch, acts), _fwd(b, batch, acts), ("logp", "entropy", "value"))
    ia, fa = _packed(a, batch)
    ib, fb = _packed(b, batch)
    assert torch.equal(ia, ib) and torch.equal(fa, fb)
    # a checkpoint holding the branch is rebuilt with it by load_policy, and its weights are used
    with torch.no_grad():
        b.type_skip[2].bias[1] = 3.0
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ts.pt"
        torch.save({"model": b.state_dict()}, p)
        c = evalkit.load_policy(str(p), torch.device("cpu"), 5)
    assert c.has_type_skip and float(c.type_skip[2].bias[1].detach()) == 3.0


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------

def _train(run_dir, total, extra=()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, str(HERE.parent / "train_v3.py"), "--run-dir", str(run_dir), "--device", "cpu",
           "--total-steps", str(total), "--n-envs", "4", "--rollout-len", "8", "--threads", "1",
           "--obs-version", "5", "--d-model", "32", "--n-layers", "1", "--n-heads", "4", "--d-ff", "64",
           "--d-trunk", "64", "--batch", "32", "--micro-batch", "32", "--pv-prior", "64",
           "--amp", "off", "--no-graph", "--eval-every", "1000000000", "--eval-n", "2", "--eval-stakes", "1",
           "--need-commit-gb", "0.5", "--min-commit-gb", "0", "--yield-commit-gb", "0", "--min-ram-gb", "0",
           "--curr-prob", "0", "--lr-warmup-steps", "0", "--ema-decay", "0.9",
           "--env-json", json.dumps({"stake_mix": [1, 0, 0, 0, 0, 0, 0, 1]}), *extra]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return (Path(run_dir) / "train.log").read_text(encoding="utf-8")


def test_trainer_flag_warm_start_and_resume(tmp_path):
    log0 = _train(tmp_path / "a", 64)
    assert "type skip connection" not in log0
    ck0 = torch.load(tmp_path / "a" / "checkpoints" / "final.pt", weights_only=False)
    assert not any(k.startswith("type_skip") for k in ck0["model"])
    # warm start with the flag from a checkpoint without the branch
    log1 = _train(tmp_path / "b", 64, ("--type-skip", "--init-model", str(tmp_path / "a" / "checkpoints" / "final.pt")))
    assert "type skip connection: global vector -> action-type logits (new" in log1
    assert "(4 new tensors left at their initial values)" in log1
    ck1 = torch.load(tmp_path / "b" / "checkpoints" / "final.pt", weights_only=False)
    assert all(k in ck1["model"] for k in TS_KEYS)
    assert ck1["model"]["type_skip.2.weight"].abs().sum() > 0          # it trained
    # resume with the flag from a run saved without the branch (Adam moments and EMA of the others kept)
    log2 = _train(tmp_path / "a", 128, ("--type-skip", "--resume", str(tmp_path / "a" / "checkpoints" / "final.pt")))
    assert "type skip connection added on resume (4 new tensors left at their initial values)" in log2
    assert "resumed from" in log2
    ck2 = torch.load(tmp_path / "a" / "checkpoints" / "final.pt", weights_only=False)
    assert all(k in ck2["model"] for k in TS_KEYS) and len(ck2["ema"]) == len(ck0["ema"]) + 4
    # a checkpoint with the branch: rebuilt without the flag (warm start and resume)
    log3 = _train(tmp_path / "c", 64, ("--init-model", str(tmp_path / "b" / "checkpoints" / "final.pt")))
    assert "(from the start checkpoint)" in log3 and "(0 new tensors left at their initial values)" in log3
    log4 = _train(tmp_path / "b", 128, ("--resume", str(tmp_path / "b" / "checkpoints" / "final.pt")))
    assert "(from the start checkpoint)" in log4 and "added on resume" not in log4
