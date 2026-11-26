"""Descriptor ("reading") branch of the policy (CPU, synthetic tables on real states).

1. A net with the branch, carrying the weights of a net without it, computes
   exactly the same function (additive, zero-initialised).
2. With the branch live, act() and evaluate() agree, the tables move the
   policy, and items without a descriptor (padding id 0) contribute nothing.
3. The tables ride in the checkpoint: evalkit.load_policy rebuilds the net
   from the state dict alone.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evalkit  # noqa: E402
import policy as PO  # noqa: E402
from policy import BalatroPolicy  # noqa: E402
from test_policy_v4 import _add_v4, _states  # noqa: E402

KW = dict(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_trunk=128)


def _tables(rng, d_cat=40, d_bl=12):
    cat = rng.standard_normal((PO.CATALOG + 1, d_cat)).astype(np.float32)
    cat[0] = 0.0                      # padding id
    cat[-1] = 0.0
    cat[5] = 0.0                      # an item the tables say nothing about
    bl = rng.standard_normal((PO.N_BLINDS + 1, d_bl)).astype(np.float32)
    bl[0] = 0.0
    return {"catalog": cat, "blind": bl}


def _live(pol, scale=0.3):
    with torch.no_grad():
        for n_, prm in pol.named_parameters():
            if n_.startswith(("desc_", "v4_", "pv_")):
                prm.add_(torch.randn_like(prm) * scale)


def test_desc_zero_init_equals_base():
    torch.manual_seed(0)
    o, m, rng = _states()
    o4 = _add_v4(o, rng)
    p0 = BalatroPolicy(obs_v4=True, pv_prior=32.0, **KW)
    p1 = BalatroPolicy(obs_v4=True, pv_prior=32.0, desc=_tables(rng), **KW)
    missing, unexpected = p1.load_state_dict(p0.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("desc_", "DESC_")) for k in missing), missing
    a0 = p0.act(o4, m, greedy=True)
    a1 = p1.act(o4, m, greedy=True)
    for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt"):
        assert torch.equal(a0[k], a1[k]), k
    assert torch.equal(a0["logp"], a1["logp"]) and torch.equal(a0["value"], a1["value"])


def test_desc_live_act_evaluate_consistent_and_tables_matter():
    torch.manual_seed(1)
    o, m, rng = _states(seed=500)
    o4 = _add_v4(o, rng)
    # the short random rollout rarely owns jokers: give every state two, and a
    # shop row, so the catalog table is exercised (the policy only needs the
    # tokens; the masks stay as the env produced them)
    B = o4["hand"].shape[0]
    jid = o4["jokers_id"].clone()
    jid[:, :2] = torch.from_numpy(rng.integers(6, PO.CATALOG - 1, (B, 2)))
    jok = o4["jokers"].clone()
    jok[:, :2, PO.J_PRESENT] = 1.0
    sid = o4["shop_id"].clone()
    sid[:, 0] = torch.from_numpy(rng.integers(6, PO.CATALOG - 1, B))
    shop = o4["shop"].clone()
    shop[:, 0, PO.S_PRESENT] = 1.0
    o4.update(jokers_id=jid, jokers=jok, shop_id=sid, shop=shop)
    tabs = _tables(rng)
    p = BalatroPolicy(obs_v4=True, desc=tabs, **KW)
    _live(p)
    for greedy in (False, True):
        a = p.act(o4, m, greedy=greedy)
        acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
        e = p.evaluate(o4, m, acts)
        assert torch.allclose(a["logp"], e["logp"], atol=1e-4)
        assert torch.allclose(a["value"], e["value"], atol=1e-5)
    # packed acting path agrees with the dict path
    ip, fp = p.act_packed(o4, m, greedy=True)
    assert torch.equal(ip[:, PO.IP_TYPE], a["a_type"])
    assert torch.allclose(fp[:, PO.FP_LOGP], a["logp"], atol=1e-4)
    # different tables -> different function (the states hold jokers / shop rows)
    assert (o4["jokers_id"] > 0).any() or (o4["shop_id"] > 0).any()
    with torch.no_grad():
        v_before = p.evaluate(o4, m, acts)["value"].clone()
        p.DESC_CAT.mul_(-1.0)
        p.DESC_BLIND.mul_(-1.0)
        v_after = p.evaluate(o4, m, acts)["value"]
    assert not torch.allclose(v_before, v_after)


def test_rows_without_descriptor_contribute_nothing():
    torch.manual_seed(2)
    rng = np.random.default_rng(2)
    p = BalatroPolicy(obs_v4=True, desc=_tables(rng), **KW)
    _live(p)
    with torch.no_grad():
        e_cat = p.desc_cat(p.DESC_CAT) * p.DESC_CAT_NZ
        e_bl = p.desc_blind(p.DESC_BLIND) * p.DESC_BLIND_NZ
    assert torch.count_nonzero(e_cat[0]) == 0 and torch.count_nonzero(e_cat[5]) == 0
    assert torch.count_nonzero(e_cat[-1]) == 0 and torch.count_nonzero(e_bl[0]) == 0
    assert torch.count_nonzero(e_cat[6]) > 0 and torch.count_nonzero(e_bl[1]) > 0


def test_checkpoint_carries_the_tables(tmp_path):
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    tabs = _tables(rng, d_cat=33, d_bl=9)
    p = BalatroPolicy(obs_v4=True, desc=tabs, **KW)
    _live(p)
    f = tmp_path / "ck.pt"
    torch.save({"model": p.state_dict(), "config": {"n_heads": 4}}, f)
    q = evalkit.load_policy(str(f), torch.device("cpu"))
    assert q.has_desc and q.obs_v4
    assert torch.equal(q.DESC_CAT, torch.from_numpy(tabs["catalog"]))
    assert torch.equal(q.DESC_BLIND, torch.from_numpy(tabs["blind"]))
    o, m, rng2 = _states(n=32, steps=25, seed=900)
    o4 = _add_v4(o, rng2)
    a, b = p.act(o4, m, greedy=True), q.act(o4, m, greedy=True)
    assert torch.equal(a["a_type"], b["a_type"]) and torch.allclose(a["logp"], b["logp"], atol=1e-6)
