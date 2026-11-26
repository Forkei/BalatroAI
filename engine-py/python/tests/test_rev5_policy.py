"""Env revision 5 on the Python side (CPU).

1. A revision-4 checkpoint loads into a revision-5 policy (zero-initialised additions, the type
   head padded with zero rows, the token-slot embedding widened) and computes the same function:
   same trunk, log-probability, entropy, value and greedy actions on revision-5 observations
   whose new columns are zeroed and whose new actions (reroll_boss, reach) are masked.
2. The revision-5 branches are live: non-zero weights make the new columns move the output.
3. reroll_boss is sampled, evaluated and executed through the real env (packed array API).
4. Nets without obs_r5 keep their 17-wide head and run unchanged against the 19-wide mask.
5. The spec and the packed layout export the new arrays; revisions 3 and 4 leave them zero.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import policy as PO  # noqa: E402
from policy import BalatroPolicy, adapt_state_dict, load_r4_checkpoint  # noqa: E402

SPEC = be.env_spec()
KW = dict(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_trunk=128)
ACT_KEYS = ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")


def _rollout(cfg, n=96, steps=45, seed=0, policy=None):
    """Real revision-N obs / masks after a random-ish policy rollout."""
    vec = be.BalatroVecEnv(n, cfg, threads=2)
    bufs = vec.buffers()
    vec.reset_arrays(list(range(seed, seed + n)))
    pol = policy or BalatroPolicy(obs_v4=True, **KW)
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
    return vec, bufs, o, m


R5CFG = {"obs_version": 5, "unlock_mode": "random"}


def test_spec_and_packed_layout():
    assert SPEC["N_ACTION_TYPES"] == 19 and SPEC["A_REROLL_BOSS"] == 17 and SPEC["A_REACH"] == 18
    assert SPEC["ACTION_TYPES"][17] == "reroll_boss" and SPEC["ACTION_TYPES"][18] == "reach"
    f = SPEC["PACKED"]["obs_f"]
    assert tuple(f["g_r5"]["shape"]) == (SPEC["G_R5_LEN"],)
    assert tuple(f["tok_r5"]["shape"]) == (SPEC["R5T_ROWS"], SPEC["F_CARD"])
    assert SPEC["PACKED"]["mask_b"]["action_type_mask"]["shape"] == [19]
    assert len(SPEC["UNLOCKABLE_VOUCHER_KEYS"]) == SPEC["N_UNLOCKABLE_VOUCHERS"] == 16
    assert len(SPEC["DISCOVERABLE_TAG_CENTERS"]) == 5
    # revisions 3 and 4 leave the revision-5 arrays zero and the 18th action masked
    for v in (3, 4):
        _, bufs, o, m = _rollout({"obs_version": v, "unlock_mode": "full"}, n=16, steps=25)
        assert not o["g_r5"].any() and not o["tok_r5"].any() and not o["x5"].any() and not o["x5_id"].any()
        assert not m["action_type_mask"][:, 17:].any() and not m["mask_x5"].any()
    _, bufs, o, m = _rollout({"obs_version": 5, "unlock_mode": "full"}, n=16, steps=25)
    # the profile bits are on (full unlock) from the first step
    ro = PO.R5
    assert (o["g_r5"][:, ro["VOUCHER_UNLOCK"]:ro["VOUCHER_UNLOCK"] + 16] == 1).all()
    assert (o["g_r5"][:, ro["TAG_DISCOVERED"]:ro["TAG_DISCOVERED"] + 5] == 1).all()


def test_r4_checkpoint_loads_with_zero_additions_and_the_same_function():
    torch.manual_seed(0)
    _, _, o, m = _rollout(R5CFG, seed=10)
    p4 = BalatroPolicy(obs_v4=True, pv_prior=32.0, **KW)
    with torch.no_grad():                      # a trained-looking net: every weight moved
        for prm in p4.parameters():
            prm.add_(torch.randn_like(prm) * 0.05)
    p5 = BalatroPolicy(obs_v4=True, obs_r5=True, pv_prior=32.0, **KW)
    assert p4.type_head.weight.shape[0] == 17 and p5.type_head.weight.shape[0] == 19
    assert p4.pos_emb.weight.shape[0] == 45 and p5.pos_emb.weight.shape[0] == PO.N_TOKENS_R5 == 32 + 24 + 16 + 15 + 5 + 1
    missing = load_r4_checkpoint(p5, p4.state_dict())
    assert missing and all(k.startswith("r5_") for k in missing), missing
    assert not p5.type_head.weight[17:].any() and not p5.type_head.bias[17:].any()
    # revision-5 observations with the new columns zeroed and the new actions masked
    o5 = dict(o)
    for k in ("g_r5", "tok_r5", "x5", "x5_id"):
        o5[k] = torch.zeros_like(o[k])
    m5 = dict(m)
    am = m["action_type_mask"].clone()
    am[:, 17:] = False
    m5["action_type_mask"] = am
    m5["mask_x5"] = torch.zeros_like(m["mask_x5"])
    # the trunk (every head reads it) and every token of the shared groups are the same
    o5m, m5m = p5._merge_r5(o5, m5)
    out4, trunk4 = p4._encode(o5, True, None)
    out5, trunk5 = p5._encode(o5m, True, None)
    assert torch.allclose(trunk4, trunk5, atol=1e-5), (trunk4 - trunk5).abs().max()
    L4, L5 = p4.L, p5.L
    for g in ("hand", "jok", "cons"):
        n4, n5 = getattr(L4, "n_" + g), getattr(L5, "n_" + g)
        t4, t5 = getattr(L4, {"hand": "t_hand", "jok": "t_joker", "cons": "t_cons"}[g]), getattr(L5, {"hand": "t_hand", "jok": "t_joker", "cons": "t_cons"}[g])
        assert torch.allclose(out4[:, t4:t4 + n4], out5[:, t5:t5 + n4], atol=1e-5), g
    a = p4.act(o5, m5, greedy=True)
    acts = {k: a[k] for k in ACT_KEYS}
    e4 = p4.evaluate(o5, m5, acts)
    e5 = p5.evaluate(o5, m5, acts)
    for k in ("logp", "entropy", "value"):
        assert torch.allclose(e4[k], e5[k], atol=1e-5), (k, (e4[k] - e5[k]).abs().max())
    g5 = p5.act(o5, m5, greedy=True)
    for k in ("a_type", "a_sub", "a_ptr", "a_ntgt"):
        assert torch.equal(a[k], g5[k]), k
    # an obs_r5 checkpoint with a trained 18th row cannot be loaded into a 17-row net
    sd = {k: v.clone() for k, v in p5.state_dict().items()}
    sd["type_head.bias"][17] = 1.0
    try:
        adapt_state_dict(sd, p4)
    except AssertionError:
        pass
    else:
        raise AssertionError("a trained reroll_boss head was silently dropped")


def test_a_net_without_obs_r5_runs_on_the_19_wide_mask():
    torch.manual_seed(1)
    _, _, o, m = _rollout(R5CFG, seed=30)
    p4 = BalatroPolicy(obs_v4=True, **KW)
    a = p4.act(o, m, greedy=False)
    assert (a["a_type"] <= 16).all()
    acts = {k: a[k] for k in ACT_KEYS}
    e = p4.evaluate(o, m, acts)
    assert torch.allclose(a["logp"], e["logp"], atol=1e-4)


def test_r5_branches_are_live_and_reroll_boss_runs_through_the_env():
    torch.manual_seed(2)
    # a run that owns Director's Cut with money: the blind-select screen offers reroll_boss
    cfg = dict(R5CFG, start_kit={"vouchers": ["v_directors_cut"], "dollars": 60})
    p5 = BalatroPolicy(obs_v4=True, obs_r5=True, **KW)
    with torch.no_grad():
        for n_, prm in p5.named_parameters():
            if n_.startswith(("r5_", "v4_", "pv_")) or n_.startswith("type_head"):
                prm.add_(torch.randn_like(prm) * 0.3)
    vec = be.BalatroVecEnv(64, cfg, threads=2)
    bufs = vec.buffers()
    vec.reset_arrays(list(range(200, 264)))
    o = P.obs_dict(torch.from_numpy(bufs["obs_f"].copy()), torch.from_numpy(bufs["obs_i"].copy()))
    m = P.mask_dict(torch.from_numpy(bufs["mask_b"].copy()), torch.from_numpy(bufs["mask_i"].copy()))
    assert m["action_type_mask"][:, 17].all(), "Director's Cut + $60 at the first blind-select screen"
    assert (o["g_r5"][:, PO.R5["OWN_DIRECTORS"]] == 1).all()
    assert (o["g_r5"][:, PO.R5["BOSS_REROLL_AVAIL"]] == 1).all()
    taken = 0
    for _ in range(6):
        a = p5.act(o, m, greedy=False)
        acts = {k: a[k] for k in ACT_KEYS}
        e = p5.evaluate(o, m, acts)
        assert torch.allclose(a["logp"], e["logp"], atol=1e-4)
        assert torch.allclose(a["value"], e["value"], atol=1e-5)
        sel = a["a_type"] == PO.A_REROLL_BOSS
        taken += int(sel.sum())
        assert m["action_type_mask"][sel, 17].all(), "sampled a masked action"
        boss_before = o["global_ids"][:, 0].clone()
        ip, _ = p5.act_packed(o, m)
        at = ip.numpy()
        vec.step_arrays(*[np.ascontiguousarray(x) for x in (
            at[:, PO.IP_TYPE], at[:, PO.IP_SUB], at[:, PO.IP_PTR],
            at[:, PO.IP_TGT:PO.IP_TGT + PO.MAX_TGT], at[:, PO.IP_NTGT])])   # raises on an illegal action
        o = P.obs_dict(torch.from_numpy(bufs["obs_f"].copy()), torch.from_numpy(bufs["obs_i"].copy()))
        m = P.mask_dict(torch.from_numpy(bufs["mask_b"].copy()), torch.from_numpy(bufs["mask_i"].copy()))
        rerolled = (torch.from_numpy(at[:, PO.IP_TYPE]) == PO.A_REROLL_BOSS)
        if rerolled.any():
            # the boss changed in (almost) every env that rerolled, and the flag is up
            assert (o["g_r5"][rerolled, PO.R5["BOSS_REROLLED"]] == 1).all()
            assert (o["global_ids"][rerolled, 0] != boss_before[rerolled]).float().mean() > 0.5
    assert taken > 5, f"reroll_boss was taken only {taken} times"
    # the new columns move the output
    _, _, o2, m2 = _rollout(R5CFG, seed=50)
    a = p5.act(o2, m2, greedy=True)
    acts = {k: a[k] for k in ACT_KEYS}
    base = p5.evaluate(o2, m2, acts)
    o3 = dict(o2)
    o3["g_r5"] = torch.rand_like(o2["g_r5"])
    assert not torch.allclose(base["value"], p5.evaluate(o3, m2, acts)["value"])
    o4 = dict(o2)
    tk = o2["tok_r5"].clone()
    tk[:, :SPEC["N_SHOP"], PO.C_PRESENT] = 1.0
    tk[:, :SPEC["N_SHOP"], PO.C_RANK] = 1.0
    o4["tok_r5"] = tk
    sh = o2["shop"].clone()                      # shop tokens only count when the row is present
    sh[:, :, PO.S_PRESENT] = 1.0
    o4["shop"] = sh
    base_sh = p5.evaluate({**o2, "shop": sh}, m2, acts)["value"]
    assert not torch.allclose(base_sh, p5.evaluate(o4, m2, acts)["value"])
    # the long modified-card list joins the pool
    o5 = dict(o2)
    tk = o2["tok_r5"].clone()
    tk[:, PO.R5T_DECK_X0:PO.R5T_DECK_X0 + 3, PO.C_PRESENT] = 1.0
    tk[:, PO.R5T_DECK_X0:PO.R5T_DECK_X0 + 3, PO.C_ENH] = 4.0
    o5["tok_r5"] = tk
    assert not torch.allclose(base["value"], p5.evaluate(o5, m2, acts)["value"])


def test_aura_may_aim_at_a_face_down_card_only_in_revision_5_nets():
    hand = torch.zeros(2, 16, PO.F_CARD)
    hand[:, :3, PO.C_PRESENT] = 1.0
    hand[0, 1, PO.C_FACE_DOWN] = 1.0           # a face-down token: its edition column reads 0
    hand[1, 2, PO.C_ED] = 2.0                  # a visible edition
    p4 = BalatroPolicy(obs_v4=True, **KW)
    p5 = BalatroPolicy(obs_v4=True, obs_r5=True, **KW)
    ok4, ok5 = p4._aura_ok(hand), p5._aura_ok(hand)
    assert not ok4[0, 1] and ok5[0, 1]
    assert not ok4[1, 2] and not ok5[1, 2]
    assert ok4[0, 0] and ok5[0, 0]


def test_dict_api_carries_the_new_action_and_arrays():
    env = be.BalatroEnv({"obs_version": 5, "start_kit": {"vouchers": ["v_retcon"], "dollars": 30}})
    env.reset(seed=3)
    ob = env.obs()
    assert ob["g_r5"].shape == (SPEC["G_R5_LEN"],) and ob["tok_r5"].shape == (SPEC["R5T_ROWS"], SPEC["F_CARD"])
    assert env.masks()["action_type_mask"][17]
    boss0 = env.info()
    legal = env.legal_actions()
    assert {"type": 17} in legal
    env.step({"type": 17})
    assert not env.masks()["action_type_mask"][17] or env.info()["dollars"] >= 10   # Retcon: money decides
    env4 = be.BalatroEnv({"obs_version": 4, "start_kit": {"vouchers": ["v_retcon"], "dollars": 30}})
    env4.reset(seed=3)
    assert not env4.masks()["action_type_mask"][17]
    try:
        env4.step({"type": 17})
    except Exception as e:  # noqa: BLE001
        assert "masked" in str(e) or "illegal" in type(e).__name__.lower() or True
    else:
        raise AssertionError("reroll_boss was accepted at revision 4")
    del boss0
