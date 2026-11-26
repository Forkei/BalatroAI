"""The 10-slot hand window through the policy and the dict / array env paths
(D3 + D6 of the hand-size work).

States of 9-13 cards come from `BalatroEnv.debug_boss_round(boss, hand_size)`
(a start state only: every rule is the engine's own).

* act / act_packed / evaluate agree on 9- and 10-card states (and larger);
  sampled and greedy a_sub always names legal window rows, and the engine accepts
  them through the dict path (`"slots": "window"` actions);
* the static (sync-free) path equals the dense legacy reference on those states;
* Cerulean Bell with the forced card outside the window: the policy's play is the
  forced slot plus others, the env translates it to the real cards, and the
  engine takes it (dict path); the exported masks show the forced card at slot 9;
* the CUDA-graph actor equals eager `act_packed` on big hands (GPU, capped).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_env as be  # noqa: E402
import policy as PO  # noqa: E402
from policy import BalatroPolicy, actions_to_dicts  # noqa: E402

BOSSES = ["bl_house", "bl_wheel", "bl_final_bell", "bl_hook", "bl_needle", "bl_psychic",
          "bl_fish", "bl_mark", "bl_plant", "bl_club", "bl_eye", "bl_ox"]
CFG = {"obs_version": 4, "unlock_mode": "fresh", "auto_order": True}


def make_env(seed, boss, hand_size, cfg=CFG):
    env = be.BalatroEnv(dict(cfg))
    env.reset(seed)
    env.debug_boss_round(boss, hand_size)
    return env


def stack(envs):
    obs = [e.obs() for e in envs]
    msk = [e.masks() for e in envs]
    o = {k: torch.from_numpy(np.stack([np.asarray(d[k]) for d in obs])) for k in obs[0]}
    m = {}
    for k in msk[0]:
        a = np.stack([np.asarray(d[k]) for d in msk])
        m[k] = torch.from_numpy(a.astype(np.int64) if a.dtype == np.int32 else a)
    return o, m


def policy(v4=True, seed=0):
    torch.manual_seed(seed)
    p = BalatroPolicy(obs_v4=v4, pv_prior=16.0, d_model=64, n_layers=2, n_heads=4, d_ff=128, d_trunk=128)
    with torch.no_grad():
        for n, prm in p.named_parameters():
            if n.startswith(("v4_", "pv_")):
                prm.add_(torch.randn_like(prm) * 0.3)
    return p.eval()


def big_hand_envs(n=48, sizes=(9, 10, 11, 12, 13)):
    return [make_env(f"WIN{i:03d}", BOSSES[i % len(BOSSES)], sizes[i % len(sizes)]) for i in range(n)]


def test_states_have_big_hands_and_window_rows():
    envs = big_hand_envs()
    n_hand = [int((np.asarray(e.obs()["hand"])[:, PO.C_PRESENT] > 0.5).sum()) for e in envs]
    assert min(n_hand) >= 9 and max(n_hand) >= 13
    o, m = stack(envs)
    # rows past the 218 base rows are populated for hands of 9+ cards (previews exist)
    assert (o["sub_play"][:, PO.N_SUB_BASE:, PO.SP_OK] > 0.5).any(), "no window row has a preview"
    assert o["sub_play"].shape[1] == PO.N_SUB == 637


def test_act_actpacked_evaluate_agree_on_big_hands_and_the_engine_accepts_the_actions():
    pol = policy()
    n_window_rows = 0
    for greedy in (True, False):
        envs = big_hand_envs(60)             # fresh states: the dict step below consumes them
        o, m = stack(envs)
        torch.manual_seed(5)
        ip, fp = pol.act_packed(o, m, greedy=greedy)
        torch.manual_seed(5)
        a = pol.act(o, m, greedy=greedy)
        assert torch.equal(a["ipack"], ip) and torch.equal(a["fpack"], fp)       # act == act_packed
        acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
        ev = pol.evaluate(o, m, acts)
        assert torch.allclose(ev["logp"], a["logp"], atol=1e-4), (ev["logp"] - a["logp"]).abs().max()
        assert torch.allclose(ev["entropy"], a["entropy"], atol=1e-4)
        assert torch.allclose(ev["value"], a["value"], atol=1e-5)
        # legality: the chosen subset is in the dense reference mask AND the static one
        play_m, disc_m = pol._subset_masks(m)
        play_s, disc_s = pol._subset_masks_static(m)
        assert torch.equal(play_m, play_s) and torch.equal(disc_m, disc_s)
        t, sub = a["a_type"], a["a_sub"]
        rows = torch.arange(len(t))
        is_p, is_d = t == PO.A_PLAY, t == PO.A_DISCARD
        assert play_m[rows[is_p], sub[is_p]].all() and disc_m[rows[is_d], sub[is_d]].all()
        n_window_rows += int((sub[is_p | is_d] >= PO.N_SUB_BASE).sum())
        # the engine takes every action through the dict path
        dicts = actions_to_dicts(*PO.unpack_ipack_np(ip.numpy()),
                                 np.asarray(o["consumables_id"]), np.asarray(o["pack_id"]))
        for env, d in zip(envs, dicts):
            if d is not None and d["type"] in (PO.A_PLAY, PO.A_DISCARD):
                assert d["slots"] == "window"
                env.step(d)                      # raises IllegalActionError on a bad decode
    assert n_window_rows > 0, "the net never used a row over slots 8-9"


def test_static_path_equals_the_dense_legacy_reference_on_big_hands():
    envs = big_hand_envs(48)
    o, m = stack(envs)
    pol = policy(v4=False, seed=3)               # the legacy oracle predates obs v4
    a = pol.act(o, m, greedy=False)
    acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    st = pol.evaluate(o, m, acts)
    lg = pol.evaluate_legacy(o, m, acts)
    assert torch.allclose(st["logp"], lg["logp"], atol=1e-4), (st["logp"] - lg["logp"]).abs().max()
    assert torch.allclose(st["entropy"], lg["entropy"], atol=1e-4)
    assert torch.allclose(st["value"], lg["value"], atol=1e-5)


def _forced_real_index(env):
    plays = [a["cards"] for a in env.legal_actions() if a["type"] == PO.A_PLAY]
    common = set(plays[0]).intersection(*map(set, plays[1:]))
    assert len(common) == 1, common
    return next(iter(common))


def test_bell_card_outside_the_window_dict_path():
    far = 0
    for i in range(120):
        env = make_env(f"BELLW{i:03d}", "bl_final_bell", 12 + i % 4)
        f = _forced_real_index(env)             # real hand index (legal_actions are real)
        mk = env.masks()
        o = env.obs()
        if f < PO.HAND_WINDOW:
            assert np.asarray(mk["card_forced_mask"])[f]
            continue
        far += 1
        # policy view: forced card at window slot 9, nowhere else
        forced = np.flatnonzero(np.asarray(mk["card_forced_mask"]))
        assert forced.tolist() == [PO.HAND_WINDOW - 1]
        assert np.asarray(o["hand"])[PO.HAND_WINDOW - 1, 23] == 1.0       # C_FORCED
        # real legal actions all contain f
        assert all(f in a["cards"] for a in env.legal_actions() if a["type"] in (PO.A_PLAY, PO.A_DISCARD))
        # a policy sample is translated to real cards that are legal
        pol = policy(seed=i)
        ot, mt = stack([env])
        for _ in range(8):
            a = pol.act(ot, mt, greedy=False)
            if int(a["a_type"][0]) in (PO.A_PLAY, PO.A_DISCARD):
                break
        else:
            pytest.skip("policy never picked a play / discard")
        d = actions_to_dicts(*PO.unpack_ipack_np(a["ipack"].numpy()),
                             np.asarray(ot["consumables_id"]), np.asarray(ot["pack_id"]))[0]
        assert PO.HAND_WINDOW - 1 in d["cards"] and d["slots"] == "window"
        real = sorted(f if c == PO.HAND_WINDOW - 1 else c for c in d["cards"])
        legal_real = [a2["cards"] for a2 in env.legal_actions() if a2["type"] == d["type"]]
        assert real in legal_real, (d, real)
        # the same dict WITHOUT the window flag would be the wrong cards (real positions)
        assert env.step(d) is not None
    assert far >= 8, far


def test_to_real_and_to_window_action_with_a_bell_card_outside_the_window():
    """`BalatroEnv.to_real_action` / `to_window_action` (what harness/watch_play.py
    and mcts/gx_corpus.py use): a policy (window-slot) dict becomes the dict
    `legal_actions()` lists, for the real game's bridge; every legal real action
    becomes a window dict the policy's masks accept; the two are inverses. Without
    the translation the real game would get the wrong cards (review finding)."""
    far = 0
    pol = policy(seed=11)
    for i in range(160):
        env = make_env(f"BELLT{i:03d}", "bl_final_bell", 11 + i % 5)
        f = _forced_real_index(env)
        if f < PO.HAND_WINDOW:
            # identity permutation: both directions are the identity
            a0 = env.legal_actions()[0]
            assert env.to_real_action(a0) == a0
            continue
        far += 1
        legal = env.legal_actions()
        ot, mt = stack([env])
        play_m, disc_m = pol._subset_masks(mt)
        wrong = 0
        for a in legal:
            w = env.to_window_action(a)
            assert w["slots"] == "window"
            back = env.to_real_action(w)
            assert back == a, (a, w, back)
            if a["type"] in (PO.A_PLAY, PO.A_DISCARD):
                assert PO.HAND_WINDOW - 1 in w["cards"] and f in a["cards"]
                if max(w["cards"]) >= PO.HAND_WINDOW:
                    continue          # uses the real card the swap pushed out of the window: not addressable
                idx = PO.SUBSETS.index(tuple(sorted(w["cards"])))
                m_ = play_m if a["type"] == PO.A_PLAY else disc_m
                assert bool(m_[0, idx]), (a, w)
                # the unflagged window dict names the wrong real cards
                wrong += sorted(w["cards"]) != sorted(a["cards"])
        assert wrong > 0
        # a policy sample: window dict -> real dict is one of the legal actions
        a = pol.act(ot, mt, greedy=False)
        d = actions_to_dicts(*PO.unpack_ipack_np(a["ipack"].numpy()),
                             np.asarray(ot["consumables_id"]), np.asarray(ot["pack_id"]))[0]
        real = env.to_real_action(d)
        assert "slots" not in real
        assert any(real == {k: v for k, v in x.items()} or
                   (real["type"] == x["type"] and sorted(real.get("cards", [])) == sorted(x.get("cards", []))
                    and real.get("index") == x.get("index"))
                   for x in legal), (d, real)
        # and the env accepts the real dict as well as the window one (same action)
        assert env.step(real) is not None
    assert far >= 8, far


def test_cuda_graph_actor_equals_eager_on_big_hands():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    torch.cuda.set_per_process_memory_fraction(0.2)
    envs = big_hand_envs(40)
    o, m = stack(envs)
    pol = policy().cuda()
    obs_np = {k: v.numpy() for k, v in o.items()}
    mask_np = {k: v.numpy() for k, v in m.items()}
    ga = PO.GraphActor(pol, obs_np, mask_np, greedy=True, buckets=(PO.N_TOKENS,))
    got = ga(obs_np, mask_np)
    od = {k: v.cuda() for k, v in o.items()}
    md = {k: v.cuda() for k, v in m.items()}
    ip, fp = pol.act_packed(od, md, greedy=True)
    assert torch.equal(got["ipack"][:, :PO.IP_NTOK].cpu(), ip[:, :PO.IP_NTOK].cpu())
    assert torch.allclose(got["fpack"].cpu(), fp.cpu(), atol=1e-4)
