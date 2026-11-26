"""Policy obs-v4 branches (CPU, synthetic v4 fields on real v3 states).

1. A v4 net carrying v3 weights computes exactly the v3 function (the v4
   branches are additive and zero-initialised) -> v3 checkpoints warm-start.
2. With non-zero v4 weights, act() and evaluate() agree on log-prob / value and
   sampled actions stay inside the masks.
3. The "best play among kept cards" closure equals a brute force.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import policy as PO  # noqa: E402
from policy import BalatroPolicy, SUBSETS  # noqa: E402

W = PO.SPEC_V4
NS = PO.N_SUB          # 637 rows of the nested hand-window table


def _states(n=96, steps=40, seed=0):
    """Real v3 obs/masks from a random-legal rollout (first legal action)."""
    vec = be.BalatroVecEnv(n, {"unlock_mode": "random"}, threads=2)
    bufs = vec.buffers()
    vec.reset_arrays(list(range(seed, seed + n)))
    rng = np.random.default_rng(seed)
    pol = BalatroPolicy(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_trunk=128)
    for _ in range(steps):
        o = P.obs_dict(torch.from_numpy(bufs["obs_f"].copy()), torch.from_numpy(bufs["obs_i"].copy()))
        m = P.mask_dict(torch.from_numpy(bufs["mask_b"].copy()), torch.from_numpy(bufs["mask_i"].copy()))
        ip, _ = pol.act_packed(o, m)
        a = ip.numpy()
        vec.step_arrays(*[np.ascontiguousarray(x) for x in (
            a[:, PO.IP_TYPE], a[:, PO.IP_SUB], a[:, PO.IP_PTR],
            a[:, PO.IP_TGT:PO.IP_TGT + PO.MAX_TGT], a[:, PO.IP_NTGT])])
    o = P.obs_dict(torch.from_numpy(bufs["obs_f"].copy()), torch.from_numpy(bufs["obs_i"].copy()))
    m = P.mask_dict(torch.from_numpy(bufs["mask_b"].copy()), torch.from_numpy(bufs["mask_i"].copy()))
    return o, m, rng


def _add_v4(o, rng):
    """Synthetic v4 extras with the documented column semantics."""
    B = o["hand"].shape[0]
    sp = np.zeros((B, NS, W["sub_play"]), dtype=np.float32)
    ok = rng.random((B, NS)) < 0.7
    ok[rng.random(B) < 0.3] = False                      # states without a preview
    sp[..., PO.SP_OK] = ok
    sp[..., PO.SP_TYPE] = rng.integers(0, 12, (B, NS))
    sp[..., PO.SP_LSCORE] = rng.random((B, NS)) * 1.5
    sp[..., PO.SP_LCHIPS] = rng.random((B, NS))
    sp[..., PO.SP_LMULT] = rng.random((B, NS))
    sp[..., PO.SP_DOLLARS:] = rng.random((B, NS, W["sub_play"] - PO.SP_DOLLARS))
    sp *= ok[..., None]
    o = dict(o)
    o["sub_play"] = torch.from_numpy(sp)
    gpv = rng.random((B, W["g_pv"])).astype(np.float32)
    gpv[:, PO.GPV_BEST_TYPE] = rng.integers(0, 12, B)
    o["g_pv"] = torch.from_numpy(gpv)
    for k, shape in (("shop_x", (B, 9, W["shop_x"])), ("pack_x", (B, 5, W["pack_x"])),
                     ("jokers_x", (B, 10, W["jokers_x"])), ("g_x", (B, W["g_x"]))):
        o[k] = torch.from_numpy(rng.random(shape).astype(np.float32))
    return o


def test_v4_zero_init_equals_v3():
    torch.manual_seed(0)
    o, m, rng = _states()
    o4 = _add_v4(o, rng)
    kw = dict(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_trunk=128)
    p3 = BalatroPolicy(**kw)
    p4 = BalatroPolicy(obs_v4=True, **kw)
    missing, unexpected = p4.load_state_dict(p3.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("v4_", "pv_")) for k in missing), (missing, unexpected)
    a = p3.act(o, m, greedy=True)
    acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    e3 = p3.evaluate(o, m, acts)
    e4 = p4.evaluate(o4, m, acts)
    for k in ("logp", "entropy", "value"):
        assert torch.allclose(e3[k], e4[k], atol=1e-5), k
    g4 = p4.act(o4, m, greedy=True)
    assert torch.equal(g4["a_type"], a["a_type"]) and torch.equal(g4["a_sub"], a["a_sub"])


def test_v4_act_evaluate_consistent_and_legal():
    torch.manual_seed(1)
    o, m, rng = _states(seed=500)
    o4 = _add_v4(o, rng)
    p4 = BalatroPolicy(obs_v4=True, pv_prior=32.0, pv_prior_discard=8.0, d_model=64,
                       n_layers=2, n_heads=4, d_ff=128, d_trunk=128)
    with torch.no_grad():                     # make every v4 branch live
        for n_, prm in p4.named_parameters():
            if n_.startswith(("v4_", "pv_")):
                prm.add_(torch.randn_like(prm) * 0.3)
    for greedy in (False, True):
        a = p4.act(o4, m, greedy=greedy)
        acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
        e = p4.evaluate(o4, m, acts)
        assert torch.allclose(a["logp"], e["logp"], atol=1e-4)
        assert torch.allclose(a["value"], e["value"], atol=1e-5)
        play_m, disc_m = p4._subset_masks_static(m)
        t, sub = a["a_type"], a["a_sub"]
        rows = torch.arange(len(t))
        is_p, is_d = t == PO.A_PLAY, t == PO.A_DISCARD
        assert play_m[rows[is_p], sub[is_p]].all() and disc_m[rows[is_d], sub[is_d]].all()
    # the preview must actually move the play distribution
    o_zero = dict(o4)
    o_zero["sub_play"] = torch.zeros_like(o4["sub_play"])
    assert not torch.allclose(p4.evaluate(o4, m, acts)["logp"], p4.evaluate(o_zero, m, acts)["logp"])


def test_kept_best_closure_matches_bruteforce():
    rng = np.random.default_rng(3)
    B = 6
    p4 = BalatroPolicy(obs_v4=True, d_model=32, n_layers=1, n_heads=4, d_ff=64, d_trunk=64)
    o = {"hand": torch.zeros(B, 16, PO.F_CARD), "g_x": torch.zeros(B, W["g_x"])}
    sp = np.zeros((B, NS, W["sub_play"]), dtype=np.float32)
    ok = rng.random((B, NS)) < 0.6
    sp[..., PO.SP_OK] = ok
    sp[..., PO.SP_LSCORE] = rng.random((B, NS)) * ok
    o["sub_play"] = torch.from_numpy(sp)
    o["g_pv"] = torch.zeros(B, W["g_pv"])
    o["hand"][:, :PO.HAND_WINDOW, PO.C_PRESENT] = 1.0
    pv = p4._pv_derive(o)
    kept = pv["f_d"][..., 1].numpy()
    sets = [set(s) for s in SUBSETS]
    for b in range(B):
        for d, D in enumerate(sets):
            want = max([sp[b, k, PO.SP_LSCORE] for k, S in enumerate(sets)
                        if ok[b, k] and not (S & D)], default=0.0)
            assert abs(kept[b, d] - want) < 1e-6, (b, d, kept[b, d], want)
    # card_loss: best minus best without the card, scaled x4 and clamped
    best = (sp[..., PO.SP_LSCORE]).max(-1)
    for b in range(B):
        for c in range(PO.HAND_WINDOW):
            excl = max([sp[b, k, PO.SP_LSCORE] for k, S in enumerate(sets)
                        if ok[b, k] and c not in S], default=0.0)
            want = float(np.clip(4.0 * (best[b] - excl), 0.0, 1.0)) * float(ok[b].any())
            assert abs(pv["hand_pv"][b, c, 1].item() - want) < 1e-5


def test_evaluate_tolerates_hand_targets_beyond_joker_slots():
    """Regression (2026-11-20 training crash): evaluate() of a use_consumable /
    pick_pack row whose first hand target is slot >= 10 must not index the
    10-wide move-joker `to` head out of range, and other rows are unaffected."""
    torch.manual_seed(2)
    o, m, _ = _states(n=64, steps=30, seed=900)
    pol = BalatroPolicy(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_trunk=128)
    a = pol.act(o, m, greedy=False)
    acts = {k: a[k].clone() for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    ref = pol.evaluate(o, m, acts)
    not_move = acts["a_type"] != PO.A_MOVE_J
    acts["a_tgt"][not_move, 0] = 15          # a hand slot no joker index can reach
    out = pol.evaluate(o, m, acts)           # raised IndexError / device assert before the fix
    plain = not_move & (acts["a_type"] != PO.A_USE_C) & (acts["a_type"] != PO.A_PICK_PACK)
    assert torch.allclose(out["logp"][plain], ref["logp"][plain], atol=1e-6)
    assert torch.isfinite(out["logp"]).all()
