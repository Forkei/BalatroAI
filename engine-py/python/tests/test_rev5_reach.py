"""Env revision 5, reach and capacity, on the Python side (CPU).

1. A revision-4 net loaded into the revision-5 policy computes the same function on boards
   that already hold more cards than the play window (11-12 cards: the reach action is masked
   for it, the rows past the old capacities are empty).
2. The reach head: sampled actions are valid reaches (an outside card, a window card), the
   stored action replays to the same log-probability, and the real env executes them
   (packed array API) and shows the rearranged hand.
3. Capacity: a synthetic board that fills the rows past the old capacities (20 hand cards, 24
   jokers, 16 consumables, 8 Voucher-Tag vouchers: some of each past the old capacities) is seen, counted (token buckets) and
   addressed: sell_joker reaches joker 15 (and the last of the row, 23), use_consumable reaches
   consumable 7 (and the last, 15) with a target on hand token 25.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import policy as PO  # noqa: E402
from policy import BalatroPolicy, load_r4_checkpoint  # noqa: E402

SPEC = be.env_spec()
X5 = SPEC["X5"]
KW = dict(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_trunk=128)
ACT_KEYS = ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")
CFG = {"obs_version": 5, "deck": "b_painted", "start_kit": {"vouchers": ["v_palette"]}}


def _snap(bufs):
    o = P.obs_dict(torch.from_numpy(bufs["obs_f"].copy()), torch.from_numpy(bufs["obs_i"].copy()))
    m = P.mask_dict(torch.from_numpy(bufs["mask_b"].copy()), torch.from_numpy(bufs["mask_i"].copy()))
    return o, m


def _step(vec, ip):
    a = ip.numpy()
    vec.step_arrays(*[np.ascontiguousarray(x) for x in (
        a[:, PO.IP_TYPE], a[:, PO.IP_SUB], a[:, PO.IP_PTR],
        a[:, PO.IP_TGT:PO.IP_TGT + PO.MAX_TGT], a[:, PO.IP_NTGT])])


def _long_hand_rows(n=48, seed=0, steps=3):
    """A vec env of long-hand games (Painted deck + Palette: 11-12 cards), stepped until
    SelectingHand: returns (vec, bufs, obs, masks)."""
    vec = be.BalatroVecEnv(n, CFG, threads=2)
    bufs = vec.buffers()
    vec.reset_arrays(list(range(seed, seed + n)))
    pol = BalatroPolicy(obs_v4=True, obs_r5=True, **KW)
    for _ in range(steps):
        o, m = _snap(bufs)
        ip, _ = pol.act_packed(o, m)
        _step(vec, ip)
    return vec, bufs, *_snap(bufs)


def test_r4_net_gives_the_same_function_on_boards_beyond_the_window():
    torch.manual_seed(0)
    _, _, o, m = _long_hand_rows(seed=100)
    held = (o["hand"][..., PO.C_PRESENT] > 0.5).sum(-1)
    assert (held > PO.HAND_WINDOW).any(), "the test needs boards with cards outside the window"
    assert (m["action_type_mask"][:, PO.A_REACH] <= (held > PO.HAND_WINDOW)).all(), "reach only with a card outside"
    p4 = BalatroPolicy(obs_v4=True, pv_prior=32.0, **KW)
    with torch.no_grad():
        for prm in p4.parameters():
            prm.add_(torch.randn_like(prm) * 0.05)
    p5 = BalatroPolicy(obs_v4=True, obs_r5=True, pv_prior=32.0, **KW)
    load_r4_checkpoint(p5, p4.state_dict())
    m5 = dict(m)
    am = m["action_type_mask"].clone()
    am[:, 17:] = False                       # the old net has neither reroll_boss nor reach
    m5["action_type_mask"] = am
    assert not o["x5"][:, :X5["G"]].any() and not o["x5_id"].any(), "hands of at most 16 cards leave the x5 rows empty"
    assert o["x5"][:, X5["G"] + X5["G_OUTSIDE"]].gt(0).any(), "only the global columns (outside count, reach budget) are live"
    a = p4.act(o, m5, greedy=True)
    acts = {k: a[k] for k in ACT_KEYS}
    e4, e5 = p4.evaluate(o, m5, acts), p5.evaluate(o, m5, acts)
    for k in ("logp", "entropy", "value"):
        assert torch.allclose(e4[k], e5[k], atol=1e-5), (k, (e4[k] - e5[k]).abs().max())
    g5 = p5.act(o, m5, greedy=True)
    for k in ("a_type", "a_sub", "a_ptr", "a_ntgt"):
        assert torch.equal(a[k], g5[k]), k


def test_reach_is_sampled_replayed_and_executed_by_the_env():
    torch.manual_seed(1)
    vec, bufs, o, m = _long_hand_rows(seed=200)
    p5 = BalatroPolicy(obs_v4=True, obs_r5=True, **KW)
    reach_legal = m["action_type_mask"][:, PO.A_REACH]
    assert reach_legal.any(), "rows with a hand longer than the window"
    # push the type logits towards reach so that it is sampled often
    with torch.no_grad():
        p5.type_head.bias[PO.A_REACH] = 8.0
    a = p5.act(o, m, greedy=False)
    sel = a["a_type"] == PO.A_REACH
    assert sel.any() and (sel <= reach_legal).all(), "reach is sampled only where it is legal"
    assert (a["a_ntgt"][sel] == 2).all()
    held = (o["hand"][..., PO.C_PRESENT] > 0.5)
    fm = m["card_forced_mask"]
    for i in torch.nonzero(sel).flatten().tolist():
        p, s = int(a["a_tgt"][i, 0]), int(a["a_tgt"][i, 1])
        assert p >= PO.HAND_WINDOW and held[i, p], (i, p)
        assert s < PO.HAND_WINDOW and held[i, s] and not fm[i, s], (i, s)
    acts = {k: a[k] for k in ACT_KEYS}
    e = p5.evaluate(o, m, acts)
    assert torch.allclose(a["logp"], e["logp"], atol=1e-4), (a["logp"] - e["logp"]).abs().max()
    assert torch.allclose(a["entropy"], e["entropy"], atol=1e-4)
    # the env executes them: the hand token of window slot s now shows what slot p showed
    ip, _ = p5.act_packed(o, m)
    at = ip.numpy()
    rows = np.nonzero(at[:, PO.IP_TYPE] == PO.A_REACH)[0]
    before = o["hand"].clone()
    left0 = o["x5"][:, X5["G"] + X5["G_REACH_LEFT"]].clone()
    _step(vec, ip)
    o2, m2 = _snap(bufs)
    assert rows.size
    for i in rows[:8]:
        p, s = int(at[i, PO.IP_TGT]), int(at[i, PO.IP_TGT + 1])
        assert torch.equal(o2["hand"][i, s], before[i, p]), (i, p, s)
        assert torch.equal(o2["hand"][i, p], before[i, s])
        # the budget shown to the net went down by one
        assert abs(float(o2["x5"][i, X5["G"] + X5["G_REACH_LEFT"]]) - (float(left0[i]) - 0.2)) < 1e-6
    # replaying the whole stored action through evaluate on the NEXT state would be off-policy;
    # a reach never changes the number of cards held
    assert ((o2["hand"][..., PO.C_PRESENT] > 0.5).sum(-1)[rows] == (before[..., PO.C_PRESENT] > 0.5).sum(-1)[rows]).all()
    # keep reaching: the budget runs out after five and the mask follows
    for _ in range(6):
        o, m = _snap(bufs)
        a = p5.act(o, m, greedy=False)
        ip, _ = p5.act_packed(o, m)
        _step(vec, ip)
    o, m = _snap(bufs)
    left = o["x5"][:, X5["G"] + X5["G_REACH_LEFT"]]
    assert (m["action_type_mask"][:, PO.A_REACH][left == 0] == 0).all(), "a spent budget masks reach"


def _synthetic_board(B=4):
    """A real revision-5 row with the rows past the old capacities filled in by hand."""
    _, _, o, m = _long_hand_rows(n=B, seed=300, steps=3)
    o = {k: v.clone() for k, v in o.items()}
    m = {k: v.clone() for k, v in m.items()}
    x5, x5id = o["x5"], o["x5_id"]
    # 20 hand cards in all: tokens 16..19 past the old row
    for r in range(4):
        base = X5["HAND"] + r * SPEC["F_CARD"]
        x5[:, base + PO.C_PRESENT] = 1.0
        x5[:, base + PO.C_RANK + 3 + r] = 1.0
        x5[:, base + PO.C_SUIT + r % 4] = 1.0
    m["mask_x5"][:, X5["M_CARD"]:X5["M_CARD"] + 4] = True
    # jokers 10..15
    cat = be.catalog_id("j_joker")
    for r in range(X5["JOK_X5"]):
        x5[:, X5["JOKERS"] + r * SPEC["F_JOKER"] + PO.J_PRESENT] = 1.0
        x5id[:, X5["ID_JOKERS"] + r] = cat
    m["mask_x5"][:, X5["M_JOKER_SELL"]:X5["M_JOKER_SELL"] + X5["JOK_X5"]] = True
    # consumables 4..7
    cid = be.catalog_id("c_strength")
    for r in range(X5["CONS_X5"]):
        x5[:, X5["CONS"] + r * SPEC["F_CONS"] + PO.CO_PRESENT] = 1.0
        x5id[:, X5["ID_CONS"] + r] = cid
    m["mask_x5"][:, X5["M_CONS_SELL"]:X5["M_CONS_SELL"] + X5["CONS_X5"]] = True
    m["mask_x5"][:, X5["M_CONS_USE"]:X5["M_CONS_USE"] + X5["CONS_X5"]] = True
    m["use_target_bounds_x5"][:] = torch.tensor([1, 1])
    # voucher rows 2..: 6 more vouchers
    vid = be.catalog_id("v_overstock_norm")
    for r in range(X5["VOUCH_X5"]):
        x5[:, X5["SHOP"] + r * SPEC["F_SHOP"] + PO.S_PRESENT] = 1.0
        x5id[:, X5["ID_SHOP"] + r] = vid
    m["mask_x5"][:, X5["M_SHOP_BUY"]:X5["M_SHOP_BUY"] + X5["VOUCH_X5"]] = True
    return o, m


def test_synthetic_big_board_is_counted_and_addressed():
    torch.manual_seed(3)
    o, m = _synthetic_board()
    onp = {k: v.numpy() for k, v in o.items()}
    base_count = PO.token_counts_np({**onp, "x5": np.zeros_like(onp["x5"])})
    cnt = PO.token_counts_np(onp)
    assert (cnt - base_count == 4 + X5["JOK_X5"] + X5["CONS_X5"] + X5["VOUCH_X5"]).all(), (cnt, base_count)
    assert PO.pick_k(int(cnt.max()), PO.R5_LAYOUT.k_buckets) in PO.R5_LAYOUT.k_buckets
    p5 = BalatroPolicy(obs_v4=True, obs_r5=True, **KW)
    # the encoder sees every extra token: a change in joker 15 moves the trunk
    om, mm = p5._merge_r5(o, m)
    assert om["jokers"].shape[1] == 24 and om["consumables"].shape[1] == 16 and om["hand"].shape[1] == 32
    assert om["shop"].shape[1] == 15 and mm["shop_mask"].shape[1] == 15 and mm["use_target_bounds"].shape[1] == 16
    with torch.no_grad():
        for n_, prm in p5.named_parameters():
            if n_.startswith(("r5_", "v4_")):
                prm.add_(torch.randn_like(prm) * 0.2)
    base = p5._encode(om, True, None)[1]
    o2 = dict(o)
    x = o["x5"].clone()
    x[:, X5["JOKERS"] + 5 * SPEC["F_JOKER"] + PO.J_ED] = 2.0
    o2["x5"] = x
    om2, _ = p5._merge_r5(o2, m)
    assert not torch.allclose(base, p5._encode(om2, True, None)[1])
    # compaction keeps the result: the largest bucket and the dense path agree
    kk = PO.pick_k(int(cnt.max()), p5.k_buckets)
    a = p5.act(o, m, greedy=True)
    ak = p5.act(o, m, greedy=True, k_tokens=kk)
    assert torch.equal(a["a_type"], ak["a_type"]) and torch.allclose(a["value"], ak["value"], atol=1e-5)
    # sell_joker can pick joker 15 and the last joker of the row (23): only that joker is legal
    for row in (5, X5["JOK_X5"] - 1):
        m1 = {k: v.clone() for k, v in m.items()}
        m1["action_type_mask"][:] = False
        m1["action_type_mask"][:, PO.A_SELL_J] = True
        m1["joker_mask"][:] = False
        m1["mask_x5"][:, X5["M_JOKER_SELL"]:X5["M_JOKER_SELL"] + X5["JOK_X5"]] = False
        m1["mask_x5"][:, X5["M_JOKER_SELL"] + row] = True
        r = p5.act(o, m1, greedy=False)
        assert (r["a_type"] == PO.A_SELL_J).all() and (r["a_ptr"] == SPEC["MAX_JOKERS"] + row).all()
        e = p5.evaluate(o, m1, {k: r[k] for k in ACT_KEYS})
        assert torch.allclose(r["logp"], e["logp"], atol=1e-4)
    # use_consumable on consumable 7 and on the last one (15), with a target on hand token 25 (the only legal card)
    for row in (3, X5["CONS_X5"] - 1):
        m2 = {k: v.clone() for k, v in m.items()}
        m2["action_type_mask"][:] = False
        m2["action_type_mask"][:, PO.A_USE_C] = True
        m2["consumable_use_mask"][:] = False
        m2["mask_x5"][:, X5["M_CONS_USE"]:X5["M_CONS_USE"] + X5["CONS_X5"]] = False
        m2["mask_x5"][:, X5["M_CONS_USE"] + row] = True
        o3 = {k: v.clone() for k, v in o.items()}
        o3["hand"][..., PO.C_PRESENT] = 0.0        # only the x5 hand cards can be targeted
        o3["x5"][:, X5["HAND"] + 9 * SPEC["F_CARD"] + PO.C_PRESENT] = 1.0     # token 16 + 9 = 25
        for r_ in range(9):
            o3["x5"][:, X5["HAND"] + r_ * SPEC["F_CARD"] + PO.C_PRESENT] = 0.0
        r = p5.act(o3, m2, greedy=False)
        assert (r["a_type"] == PO.A_USE_C).all() and (r["a_ptr"] == SPEC["MAX_CONS"] + row).all()
        assert (r["a_ntgt"] == 1).all() and (r["a_tgt"][:, 0] == 25).all(), r["a_tgt"]
        e = p5.evaluate(o3, m2, {k: r[k] for k in ACT_KEYS})
        assert torch.allclose(r["logp"], e["logp"], atol=1e-4)
    # buy the 8th voucher (shop row 14)
    m3 = {k: v.clone() for k, v in m.items()}
    m3["action_type_mask"][:] = False
    m3["action_type_mask"][:, PO.A_BUY] = True
    m3["shop_mask"][:] = False
    m3["mask_x5"][:, X5["M_SHOP_BUY"]:X5["M_SHOP_BUY"] + X5["VOUCH_X5"]] = False
    m3["mask_x5"][:, X5["M_SHOP_BUY"] + 5] = True
    r = p5.act(o, m3, greedy=False)
    assert (r["a_type"] == PO.A_BUY).all() and (r["a_ptr"] == SPEC["N_SHOP"] + 5).all()
    # a net without obs_r5 ignores the extra rows and still runs (they are not its tokens)
    p4 = BalatroPolicy(obs_v4=True, **KW)
    p4.act(o, m, greedy=True)


def test_reach_logprob_does_not_depend_on_the_token_bucket():
    """Review 24.9: a reach row has no pack, so its target context used to be pack token 0 (absent) plus the
    reach vector. Under token compaction an absent token is exactly 0; in the dense K=93 path it is whatever
    attention left there, so a reach acted at one K and updated at another got different log-probs."""
    torch.manual_seed(5)
    _, _, o, m = _long_hand_rows(seed=400)
    p5 = BalatroPolicy(obs_v4=True, obs_r5=True, **KW)
    with torch.no_grad():
        p5.type_head.bias[PO.A_REACH] = 8.0
        p5.r5_reach.normal_(0.0, 0.5)             # a trained reach vector is not zero
        for prm in p5.parameters():
            prm.add_(torch.randn_like(prm) * 0.02)
    a = p5.act(o, m, greedy=False)
    sel = a["a_type"] == PO.A_REACH
    assert sel.any()
    acts = {k: a[k] for k in ACT_KEYS}
    cnt = PO.token_counts_np({k: v.numpy() for k, v in o.items()}) if hasattr(PO, "token_counts_np") else None
    k_small = PO.pick_k(int(cnt.max()), p5.k_buckets) if cnt is not None else 32
    big = max(p5.k_buckets)
    assert k_small < big
    e_small = p5.evaluate(o, m, acts, k_tokens=k_small)
    e_dense = p5.evaluate(o, m, acts, k_tokens=big)
    d = (e_small["logp"] - e_dense["logp"]).abs()[sel]
    assert float(d.max()) < 1e-4, f"reach logp differs between K={k_small} and K={big}: {float(d.max()):.4g}"
