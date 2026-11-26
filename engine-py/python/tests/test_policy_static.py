"""Exact-equivalence tests: static sync-free BalatroPolicy path vs the legacy
reference (forward_legacy) on real env states.

Run (from engine-py/, venv with balatro_env built; checkpoint must match the
current obs layout, GLOBAL_LEN 359):

    .venv-wt\\Scripts\\python.exe python\\tests\\test_policy_static.py \
        --ckpt path\\to\\stakemix3_best_g359.pt [--n-states 24000]

Checks (all fp32, autocast off, TF32 off unless noted):
  1. evaluate(): new vs legacy logp/entropy/value on actions sampled by the
     LEGACY path, every row incl. fallback (valid==0) and every action type
     (type-forced sampling guarantees >=200 samples per modelled type).
  1b. gradients of a composite loss through both evaluate paths agree.
  2. act(greedy=True): identical actions to legacy greedy (ties reported).
  3. act(sample) drives >=50k real env steps: zero IllegalActionError, fallback
     count <= legacy, new-act logp == new-evaluate == legacy-evaluate.
  4. sampling distribution: old vs new per-type / per-action frequencies on the
     same states agree within sampling noise (z-scores / chi-square).
  5. bf16 autocast: heads fp32; |logp_act - logp_evaluate| before vs after.
  6. no CUDA sync inside act()/evaluate() (set_sync_debug_mode=error).
  8. compacted encoder (k_tokens): exact vs legacy, grads, bucketed graphs.
  7. CUDA-graph act (GraphActor): greedy == eager, replays resample, logp ok,
     >=50k graph-driven env steps with zero IllegalActionError.
Exit code 0 iff every hard requirement passes.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

PYDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PYDIR))
sys.path.insert(0, str(PYDIR.parent.parent))  # repo root for mcts.common

import balatro_env as be  # noqa: E402
import policy as P  # noqa: E402
from policy import (BalatroPolicy, actions_to_dicts, MAX_TGT,  # noqa: E402
                    GraphActor, StaticBatch, unpack_ipack_np)
from train_v2 import OBS_SPECS, MASK_SPECS, to_torch, fill_fallbacks  # noqa: E402

assert be.env_spec()["GLOBAL_LEN"] == 359, "wrong balatro_env (stale conda module?)"

TYPE_NAMES = ["select", "skip", "play", "discard", "sell_joker", "sell_cons",
              "use_cons", "move_joker", "buy", "buy_use", "reroll", "open_pack",
              "pick_pack", "skip_pack", "cash_out", "end_shop", "rearrange"]
TOL = 1e-4
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def load_ckpt_policy(path: str, device) -> BalatroPolicy:
    sys.path.insert(0, str(PYDIR.parent.parent))
    from mcts.common import load_policy
    pol = load_policy(path, device)
    for p in pol.parameters():
        p.requires_grad_(True)
    return pol


def sel(d: dict, idx: torch.Tensor) -> dict:
    return {k: v[idx] for k, v in d.items()}


def cat_dicts(ds: list[dict]) -> dict:
    return {k: torch.cat([d[k] for d in ds], 0) for k in ds[0]}


# --------------------------------------------------------------------------
# state collection
# --------------------------------------------------------------------------

SEEK_PRIO = {
    # restrict the (random) policy to the first legal type in this list
    "packs": [P.A_PICK_PACK, P.A_OPEN_PACK, P.A_USE_C],
    "cons": [P.A_USE_C, P.A_PICK_PACK, P.A_BUY_USE, P.A_OPEN_PACK, P.A_SELL_C],
    "joker": [P.A_MOVE_J, P.A_SELL_J, P.A_BUY],
}


def restrict_types(masks: dict, prio: list[int], p_apply: float, gen, device) -> dict:
    atm = masks["action_type_mask"] & torch.from_numpy(P.MODELED_TYPES).to(device)
    chosen = torch.zeros_like(atm)
    remaining = torch.ones(atm.shape[0], dtype=torch.bool, device=device)
    for t in prio:
        has = atm[:, t] & remaining
        chosen[:, t] = has
        remaining = remaining & ~has
    apply = (torch.rand(atm.shape[0], device=device, generator=gen) < p_apply)
    new_atm = torch.where((chosen.any(-1) & apply).unsqueeze(-1), chosen,
                          masks["action_type_mask"])
    m = dict(masks)
    m["action_type_mask"] = new_atm
    return m


@torch.no_grad()
def collect_states(ckpt_pol, rand_pol, n_states: int, device, seed: int = 0):
    """Roll out a mix of the checkpoint policy and an untrained (near-uniform)
    policy on several vec envs (stakes 1/5/8, unlock random). Per row, the
    action comes from the random policy with prob eps (eps differs per vec) so
    deep states (checkpoint) and broad coverage both occur; "seeker" vecs bias
    the random policy toward packs / consumables / joker moves so those heads
    get enough natural samples. Returns CPU dicts (obs, masks)."""
    rng = random.Random(seed)
    # (stake, eps, n_envs, seek)
    cfgs = [(1, 0.0, 128, None), (5, 0.35, 128, None), (8, 0.7, 128, None),
            (8, 0.15, 96, None), (1, 0.0, 192, "packs"), (2, 0.0, 192, "packs"),
            (3, 0.0, 192, "packs"), (4, 0.0, 128, "cons"), (8, 1.0, 64, "joker")]
    vecs = [be.BalatroVecEnv(n, {"unlock_mode": "random", "stake": st})
            for st, _, n, _ in cfgs]
    st = []
    for v, (_, _, n, _) in zip(vecs, cfgs):
        o, m, _ = v.reset([rng.getrandbits(31) for _ in range(n)])
        st.append((o, m))
    obs_acc, mask_acc = [], []
    total = 0
    fb = [0]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    while total < n_states:
        for vi, (v, (stake, eps, n, seek)) in enumerate(zip(vecs, cfgs)):
            o, m = st[vi]
            ot = to_torch(o, OBS_SPECS, device)
            mt = to_torch(m, MASK_SPECS, device)
            if seek == "joker":
                mt_act = restrict_types(mt, SEEK_PRIO[seek], 0.75, gen, device)
                out = rand_pol.act(ot, mt_act)
            elif seek:
                # checkpoint policy keeps the run alive (reaches shops); the
                # type mask is narrowed to packs/consumables when available.
                mt_act = restrict_types(mt, SEEK_PRIO[seek], 0.9, gen, device)
                out = ckpt_pol.act_legacy(ot, mt_act)
            else:
                oc = ckpt_pol.act_legacy(ot, mt)
                if eps > 0:
                    orr = rand_pol.act(ot, mt)
                    pick = torch.rand(n, device=device, generator=gen) < eps
                    out = {k: torch.where(pick.view(-1, *([1] * (oc[k].dim() - 1))),
                                          orr[k], oc[k]) for k in
                           ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
                else:
                    out = oc
            obs_acc.append({k: x.cpu() for k, x in ot.items()})
            mask_acc.append({k: x.cpu() for k, x in mt.items()})
            total += n
            dicts = actions_to_dicts(
                out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
                out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
                out["a_ntgt"].cpu().numpy(),
                np.asarray(o["consumables_id"]), np.asarray(o["pack_id"]))
            fill_fallbacks(dicts, v, fb)
            o2, _r, _t, _tr, m2, _i = v.step(dicts)
            st[vi] = (o2, m2)
    return cat_dicts(obs_acc), cat_dicts(mask_acc)


TARGETED = ["c_aura", "c_death", "c_strength", "c_magician", "c_empress",
            "c_heirophant", "c_hanged_man", "c_star", "c_moon", "c_sun",
            "c_world", "c_lovers", "c_chariot", "c_justice", "c_devil",
            "c_tower", "c_talisman", "c_deja_vu", "c_trance", "c_medium",
            "c_cryptid", "c_fool", "c_hermit", "c_temperance", "c_pluto"]


def build_targeted_states(device, per_key: int = 24, seed: int = 99):
    """Real engine states built with debug_build: SelectingHand with 1-2
    consumables (every targeted tarot/spectral incl. Aura and Death) in a random
    hand and joker set, so use_consumable's autoregressive target head (and its
    bound/aura constraints) is exercised on valid states."""
    rng = random.Random(seed)
    suits = ["spades", "hearts", "clubs", "diamonds"]
    enhs = ["none", "none", "none", "bonus", "mult", "wild", "glass", "steel",
            "gold", "lucky"]
    jokers_pool = ["j_joker", "j_greedy_joker", "j_mime", "j_blueprint", "j_baron",
                   "j_half", "j_banner", "j_scary_face", "j_dna"]
    obs_l, mask_l = [], []
    for key in TARGETED:
        for r in range(per_key):
            env = be.BalatroEnv({"stake": rng.choice([1, 8]), "unlock_mode": "full"})
            env.reset(f"TG{rng.getrandbits(24):06x}")
            env.step({"type": 0})
            hand = [(rng.randint(2, 14), rng.choice(enhs), rng.choice(suits))
                    for _ in range(8)]
            cons = [key] + ([rng.choice(TARGETED)] if rng.random() < 0.4 else [])
            jk = rng.sample(jokers_pool, rng.randint(0, 4))
            try:
                env.debug_build(jk, hand, rng.randint(1, 4), cons)
            except Exception as e:  # noqa
                print("  debug_build failed", key, str(e)[:100])
                continue
            obs_l.append(env.obs())
            mask_l.append(env.masks())
    ob = {k: np.stack([np.asarray(o[k]) for o in obs_l]) for k in OBS_SPECS}
    mk = {k: np.stack([np.asarray(m[k]) for m in mask_l]) for k in MASK_SPECS}
    cpu = torch.device("cpu")
    return to_torch(ob, OBS_SPECS, cpu), to_torch(mk, MASK_SPECS, cpu)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def to_dev(d: dict, device):
    return {k: v.to(device) for k, v in d.items()}


@torch.no_grad()
def legacy_and_new_eval(pol, obs, masks, acts):
    return pol.evaluate_legacy(obs, masks, acts), pol.evaluate(obs, masks, acts)


def type_forced_masks(masks: dict, t: int) -> dict:
    m = dict(masks)
    atm = torch.zeros_like(masks["action_type_mask"])
    atm[:, t] = masks["action_type_mask"][:, t]
    m["action_type_mask"] = atm
    return m


def row_labels(a_type: torch.Tensor) -> np.ndarray:
    return a_type.cpu().numpy()


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------

@torch.no_grad()
def test_encoder(pol, obs_c, device, n=512):
    print("\n=== 0. encoder: static SDPA blocks vs legacy nn.TransformerEncoder vs fp64 reference ===")
    import copy
    o = to_dev(sel(obs_c, torch.arange(n)), device)
    toks, present = pol._tokens(o)
    p64 = copy.deepcopy(pol).double().eval()
    ref = p64._attend_static(toks.double(), present)
    errs = {}
    for mode in ("train", "eval"):
        pol.train(mode == "train")
        errs[f"legacy[{mode}]"] = float((pol._attend_legacy(toks, present).double() - ref)[present].abs().max())
    errs["static"] = float((pol._attend_static(toks, present).double() - ref)[present].abs().max())
    pol.train()
    for k, v in errs.items():
        print(f"  max |{k} - fp64 reference| over present tokens = {v:.2e}")
    d = float((pol._attend_legacy(toks, present) - pol._attend_static(toks, present))[present].abs().max())
    print(f"  max |static - legacy[train]| = {d:.2e}  (legacy[eval] uses the fused fast path: tanh-GELU)")
    check("0. static encoder == legacy train-mode encoder (1e-4)", d < TOL)
    check("0. static encoder within 1e-4 of fp64 truth", errs["static"] < TOL)


def test_evaluate_equiv(pol, obs_c, mask_c, device, chunk=1024, per_type=400):
    print("\n=== 1. evaluate(): static vs legacy on legacy-sampled actions ===")
    n = obs_c["hand"].shape[0]
    g = torch.Generator().manual_seed(1)

    # ---- natural samples + type-forced samples --------------------------
    batches = []   # (obs, masks, tag)
    perm = torch.randperm(n, generator=g)
    for i in range(0, n, chunk):
        idx = perm[i:i + chunk]
        batches.append((sel(obs_c, idx), sel(mask_c, idx), "natural"))
    legal_counts = {}
    for t in range(P.N_TYPES):
        if not P.MODELED_TYPES[t]:
            continue
        rows = mask_c["action_type_mask"][:, t].nonzero().squeeze(-1)
        legal_counts[t] = int(rows.numel())
        if rows.numel() == 0:
            continue
        pick = rows[torch.randperm(rows.numel(), generator=g)[:per_type * 3]]
        batches.append((sel(obs_c, pick), type_forced_masks(sel(mask_c, pick), t),
                        f"forced:{TYPE_NAMES[t]}"))

    # fallback rows (valid == 0): no modelled action available
    fbrows = torch.randperm(n, generator=g)[:600]
    mfb = sel(mask_c, fbrows)
    mfb["action_type_mask"] = torch.zeros_like(mfb["action_type_mask"])
    batches.append((sel(obs_c, fbrows), mfb, "forced:fallback"))
    mrear = sel(mask_c, fbrows)
    ar = torch.zeros_like(mrear["action_type_mask"])
    ar[:, P.A_REARRANGE] = True
    mrear["action_type_mask"] = ar
    batches.append((sel(obs_c, fbrows), mrear, "forced:rearrange-only"))

    stats = {"logp": 0.0, "entropy": 0.0, "value": 0.0}
    per_type_max = {}
    counts = {t: {"natural": 0, "forced": 0} for t in range(P.N_TYPES)}
    sub = dict(use_tgt=0, pick_tgt=0, aura=0, death=0, move=0, fallback=0,
               tgt_rows=0)
    n_rows = 0
    bad_rows = 0
    field_mismatch = 0
    torch.manual_seed(123)
    for obs, masks, tag in batches:
        for s in range(0, obs["hand"].shape[0], chunk):
            ii = torch.arange(s, min(s + chunk, obs["hand"].shape[0]))
            o = to_dev(sel(obs, ii), device)
            m = to_dev(sel(masks, ii), device)
            # several independent samples per state to widen coverage
            for rep in range(2 if tag != "natural" else 1):
                with torch.no_grad():
                    a = pol.act_legacy(o, m)
                acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
                ev_l, ev_n = legacy_and_new_eval(pol, o, m, acts)
                for k in stats:
                    d = (ev_l[k] - ev_n[k]).abs()
                    stats[k] = max(stats[k], float(d.max()))
                    if k == "logp":
                        dd = d.cpu().numpy()
                        at = a["a_type"].cpu().numpy()
                        for t in np.unique(at):
                            per_type_max[int(t)] = max(per_type_max.get(int(t), 0.0),
                                                       float(dd[at == t].max()))
                        bad_rows += int((dd > TOL).sum())
                # output-field agreement (a_type etc. are replayed from `acts`)
                for k in ("a_type", "a_sub", "a_ptr", "a_ntgt", "a_tgt", "valid"):
                    if not torch.equal(ev_l[k], ev_n[k]):
                        field_mismatch += 1
                at = a["a_type"].cpu().numpy()
                key = "natural" if tag == "natural" else "forced"
                for t in range(P.N_TYPES):
                    counts[t][key] += int((at == t).sum())
                sub["fallback"] += int((at == -1).sum())
                sub["move"] += int((at == P.A_MOVE_J).sum())
                nt = a["a_ntgt"].cpu().numpy()
                sub["use_tgt"] += int(((at == P.A_USE_C) & (nt > 0)).sum())
                sub["pick_tgt"] += int(((at == P.A_PICK_PACK) & (nt > 0)).sum())
                ptr = a["a_ptr"].clamp(min=0)
                cid = o["consumables_id"].gather(1, ptr.clamp(max=P.MAX_CONS - 1).unsqueeze(1)).squeeze(1)
                pid = o["pack_id"].gather(1, ptr.clamp(max=P.MAX_PACK - 1).unsqueeze(1)).squeeze(1)
                isu = (a["a_type"] == P.A_USE_C)
                isp = (a["a_type"] == P.A_PICK_PACK)
                sub["aura"] += int(((isu & (cid == P.AURA_ID)) | (isp & (pid == P.AURA_ID))).sum())
                sub["death"] += int(((isu & (cid == P.DEATH_ID)) | (isp & (pid == P.DEATH_ID))).sum())
                n_rows += at.shape[0]

    print(f"  rows compared: {n_rows}")
    print("  per-type sample counts (natural / type-forced) and max|dlogp|:")
    ok_cov = True
    for t in range(P.N_TYPES):
        if not P.MODELED_TYPES[t]:
            continue
        tot = counts[t]["natural"] + counts[t]["forced"]
        flag = "" if tot >= 200 else "   <-- UNDER 200"
        if tot < 200:
            ok_cov = False
        print(f"    {TYPE_NAMES[t]:11s} legal_states={legal_counts.get(t, 0):6d} "
              f"natural={counts[t]['natural']:6d} forced={counts[t]['forced']:6d} "
              f"max|dlogp|={per_type_max.get(t, float('nan')):.2e}{flag}")
    print(f"    fallback(valid=0) rows={sub['fallback']}  "
          f"max|dlogp|={per_type_max.get(-1, float('nan')):.2e}")
    print(f"  sub-cases: move_joker={sub['move']} use_cons_with_targets={sub['use_tgt']} "
          f"pick_pack_with_targets={sub['pick_tgt']} aura={sub['aura']} death={sub['death']}")
    print(f"  max abs diff: logp={stats['logp']:.3e} entropy={stats['entropy']:.3e} "
          f"value={stats['value']:.3e}; rows over tol(logp)={bad_rows}; "
          f"replayed-field mismatches={field_mismatch}")
    check("1. evaluate logp within 1e-4 on every row", stats["logp"] < TOL)
    check("1. evaluate entropy within 1e-4 on every row", stats["entropy"] < TOL)
    check("1. evaluate value within 1e-4 on every row", stats["value"] < TOL)
    check("1. replayed action fields identical", field_mismatch == 0)
    check("1. >=200 samples per modelled action type", ok_cov)
    check("1. targets/aura/death/move/fallback rows exercised",
          sub["use_tgt"] > 0 and sub["pick_tgt"] > 0 and sub["aura"] > 0
          and sub["death"] > 0 and sub["move"] > 0 and sub["fallback"] > 0,
          f"({sub})")


def test_grad_equiv(pol, obs_c, mask_c, device, n=1024):
    print("\n=== 1b. gradients through evaluate(): static vs legacy ===")
    idx = torch.randperm(obs_c["hand"].shape[0], generator=torch.Generator().manual_seed(5))[:n]
    o, m = to_dev(sel(obs_c, idx), device), to_dev(sel(mask_c, idx), device)
    with torch.no_grad():
        a = pol.act_legacy(o, m)
    acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    grads = []
    for fn, ckpt in ((pol.evaluate_legacy, False), (pol.evaluate, False),
                      (pol.evaluate, True)):
        pol.zero_grad(set_to_none=True)
        pol.grad_checkpoint = ckpt
        ev = fn(o, m, acts)
        w = a["valid"].float()
        loss = (ev["logp"] * w).sum() / n + 0.01 * (ev["entropy"] * w).sum() / n \
            + 0.5 * (ev["value"] ** 2).mean()
        loss.backward()
        pol.grad_checkpoint = False
        grads.append({k: p.grad.detach().clone() for k, p in pol.named_parameters()
                      if p.grad is not None})
    # activation-checkpointed static path must give the same grads as plain static
    dck = max(float((grads[1][k] - grads[2][k]).norm() / (grads[1][k].norm() + 1e-6))
              for k in grads[1] if float(grads[1][k].norm()) > 1e-4)
    check("1b. grad_checkpoint=True grads == static grads (rel-L2 < 1e-5)",
          dck < 1e-5, f"(worst {dck:.2e})")
    grads = grads[:2]
    worst, wname = 0.0, ""
    tot_d = tot_n = 0.0
    only_static = sorted(set(grads[1]) - set(grads[0]))
    only_old = sorted(set(grads[0]) - set(grads[1]))
    # the old path leaves grad=None for heads with no selected rows in the batch
    # (static: exact zeros). Compare with missing grads taken as zero.
    named = dict(pol.named_parameters())
    for k in set(grads[0]) | set(grads[1]):
        z = torch.zeros_like(named[k])
        a_, b_ = grads[0].get(k, z), grads[1].get(k, z)
        # abs floor: shift-invariant params (pointer k.bias) have true grad 0
        diff = float((a_ - b_).norm())
        rel = diff / (float(a_.norm()) + 1e-6)
        tot_d += diff ** 2
        tot_n += float(a_.norm()) ** 2
        # only count params whose gradient is not numerically negligible
        if rel > worst and float(a_.norm()) > 1e-4:
            worst, wname = rel, k
    print(f"  params with grads: old {len(grads[0])}, static {len(grads[1])} "
          f"(static-only, zero/None in old: {len(only_static)}); worst rel-L2 diff {worst:.2e} at {wname}")
    check("1b. no param gets grad in old path but not static", not only_old, str(only_old)[:200])
    glob = math.sqrt(tot_d / max(tot_n, 1e-30))
    print(f"  global rel-L2 diff over all params = {glob:.2e}")
    check("1b. global grad rel-L2 diff < 1e-4", glob < 1e-4)
    check("1b. per-param grad rel-L2 diff < 5e-3 (params with |g|>1e-4)", worst < 5e-3)
    pol.zero_grad(set_to_none=True)


def test_greedy(pol, obs_c, mask_c, device, chunk=1024):
    print("\n=== 2. greedy: static vs legacy ===")
    n = obs_c["hand"].shape[0]
    mism, ties, rows = 0, 0, 0
    fields = ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")
    for s in range(0, n, chunk):
        idx = torch.arange(s, min(s + chunk, n))
        o, m = to_dev(sel(obs_c, idx), device), to_dev(sel(mask_c, idx), device)
        with torch.no_grad():
            al = pol.act_legacy(o, m, greedy=True)
            an = pol.act(o, m, greedy=True)
            diff = torch.zeros(len(idx), dtype=torch.bool, device=device)
            for k in fields:
                d = al[k] != an[k]
                diff |= d.view(len(idx), -1).any(-1)
            rows += len(idx)
            k_ = int(diff.sum())
            if k_:
                mism += k_
                dd = diff.nonzero().squeeze(-1)
                sub_o, sub_m = sel(o, dd), sel(m, dd)
                eva = pol.evaluate_legacy(sub_o, sub_m, {k: al[k][dd] for k in fields})
                evb = pol.evaluate_legacy(sub_o, sub_m, {k: an[k][dd] for k in fields})
                # exact tie in composite logp => argmax tie-break difference
                ties += int(((eva["logp"] - evb["logp"]).abs() < TOL).sum())
    print(f"  rows={rows}  action mismatches={mism}  of which argmax-ties (|dlogp|<1e-4)={ties}")
    check("2. greedy identical (non-tie mismatches == 0)", mism - ties == 0,
          f"(mismatch={mism}, ties={ties})")


@torch.no_grad()
def drive(pol_act, n_steps_target: int, device, check_pol=None, seed=7,
          stakes=((8, 256), (3, 256)), inject_fb: float = 0.0):
    """Run real envs with pol_act(obs_t, mask_t)->out dict. Returns counters.
    check_pol: if given, also compares out['logp'] against the new evaluate and
    the legacy evaluate of the same actions (max abs diffs).
    inject_fb: fraction of rows whose action_type_mask is zeroed before the policy
    sees it, forcing the valid==0 fallback path (the env still has legal actions,
    fill_fallbacks picks one). Real states never produce natural fallbacks, so
    this is what makes the fallback accounting non-vacuous."""
    rng = random.Random(seed)
    inj_rng = np.random.default_rng(seed + 1)
    n_injected = 0
    inj_missed = 0      # injected rows that did NOT come back a_type == -1
    ntok_hist = np.zeros(P.N_TOKENS + 1, dtype=np.int64)
    vecs = [be.BalatroVecEnv(n, {"unlock_mode": "random", "stake": s}) for s, n in stakes]
    state = []
    for v, (_, n) in zip(vecs, stakes):
        o, m, _ = v.reset([rng.getrandbits(31) for _ in range(n)])
        state.append((o, m))
    steps = 0
    illegal = 0
    fb = [0]
    d_new = d_old = d_ent = 0.0
    n_cmp = 0
    t_type = np.zeros(P.N_TYPES + 1, dtype=np.int64)
    while steps < n_steps_target:
        for vi, v in enumerate(vecs):
            o, m = state[vi]
            ot = to_torch(o, OBS_SPECS, device)
            mt = to_torch(m, MASK_SPECS, device)
            inj = None
            if inject_fb > 0:
                inj = inj_rng.random(ot["hand"].shape[0]) < inject_fb
                if inj.any():
                    keep = torch.from_numpy(~inj).to(device)
                    mt["action_type_mask"] = mt["action_type_mask"] & keep.unsqueeze(-1)                         if mt["action_type_mask"].dtype == torch.bool else                         mt["action_type_mask"] * keep.unsqueeze(-1).to(mt["action_type_mask"].dtype)
                    n_injected += int(inj.sum())
            out = pol_act(ot, mt)
            if check_pol is not None:
                acts = {k: out[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
                ev_n = check_pol.evaluate(ot, mt, acts)
                ev_l = check_pol.evaluate_legacy(ot, mt, acts)
                d_new = max(d_new, float((out["logp"] - ev_n["logp"]).abs().max()))
                d_old = max(d_old, float((out["logp"] - ev_l["logp"]).abs().max()))
                d_ent = max(d_ent, float((ev_n["entropy"] - ev_l["entropy"]).abs().max()))
                n_cmp += ot["hand"].shape[0]
            a_type = out["a_type"].cpu().numpy()
            np.add.at(t_type, a_type + 1, 1)
            if "n_tok" in out:
                np.add.at(ntok_hist, out["n_tok"].cpu().numpy(), 1)
            if inj is not None and inj.any():
                inj_missed += int((a_type[inj] != -1).sum())
            dicts = actions_to_dicts(
                a_type, out["a_sub"].cpu().numpy(), out["a_ptr"].cpu().numpy(),
                out["a_tgt"].cpu().numpy(), out["a_ntgt"].cpu().numpy(),
                np.asarray(o["consumables_id"]), np.asarray(o["pack_id"]))
            fill_fallbacks(dicts, v, fb)
            try:
                o2, _r, _t, _tr, m2, _i = v.step(dicts)
            except be.IllegalActionError as e:  # noqa
                illegal += 1
                print("  IllegalActionError:", str(e)[:200])
                o2, m2, _ = v.reset()
            state[vi] = (o2, m2)
            steps += len(dicts)
    return dict(steps=steps, illegal=illegal, fallback=fb[0], d_new_eval=d_new,
                d_legacy_eval=d_old, d_entropy=d_ent, n_cmp=n_cmp, type_counts=t_type,
                injected=n_injected, inj_missed=inj_missed, ntok_hist=ntok_hist)


def test_drive(pol, device, n_steps):
    print(f"\n=== 3. legality / logp consistency over >= {n_steps} real env steps ===")
    t0 = time.time()
    r_new = drive(lambda o, m: pol.act(o, m), n_steps, device, check_pol=pol)
    print(f"  new   : steps={r_new['steps']} illegal={r_new['illegal']} fallback={r_new['fallback']} "
          f"max|logp_act - logp_eval_new|={r_new['d_new_eval']:.2e} "
          f"max|logp_act - logp_eval_legacy|={r_new['d_legacy_eval']:.2e} "
          f"max|ent_new - ent_legacy|={r_new['d_entropy']:.2e} ({time.time()-t0:.0f}s)")
    r_old = drive(lambda o, m: pol.act_legacy(o, m), n_steps, device)
    print(f"  legacy: steps={r_old['steps']} illegal={r_old['illegal']} fallback={r_old['fallback']}")
    # fallback-injected drive (2% of rows get an all-false action_type_mask): the
    # fallback path must trigger on exactly those rows for BOTH paths, the env
    # must accept the fill_fallbacks action, and logp of the other rows must stay
    # consistent with evaluate.
    r_fn = drive(lambda o, m: pol.act(o, m), 12800, device, check_pol=pol, seed=9, inject_fb=0.02)
    r_fl = drive(lambda o, m: pol.act_legacy(o, m), 12800, device, seed=9, inject_fb=0.02)
    print(f"  fallback-injected drive: new injected={r_fn['injected']} fallback={r_fn['fallback']} "
          f"missed={r_fn['inj_missed']} illegal={r_fn['illegal']} | legacy injected={r_fl['injected']} "
          f"fallback={r_fl['fallback']} missed={r_fl['inj_missed']} illegal={r_fl['illegal']}")
    check("3. injected fallbacks: every injected row -> a_type -1 and counted (new)",
          r_fn["injected"] > 100 and r_fn["inj_missed"] == 0 and r_fn["fallback"] == r_fn["injected"],
          f"(injected {r_fn['injected']}, fallback {r_fn['fallback']}, missed {r_fn['inj_missed']})")
    check("3. injected fallbacks: new == legacy fallback count, zero illegal",
          r_fn["fallback"] == r_fl["fallback"] and r_fn["illegal"] == 0 and r_fl["illegal"] == 0)
    check("3. injected fallbacks: act logp == evaluate (new / legacy) on the same rows",
          r_fn["d_new_eval"] < TOL and r_fn["d_legacy_eval"] < TOL,
          f"({r_fn['d_new_eval']:.1e} / {r_fn['d_legacy_eval']:.1e})")
    nh = r_new["ntok_hist"]
    cum = np.cumsum(nh) / max(nh.sum(), 1)
    print(f"  token occupancy over the driven env steps (stake 8/3, ckpt policy): max n_tok={int(np.nonzero(nh)[0].max())}, "
          f"p99={int(np.searchsorted(cum, 0.99))}, p99.9={int(np.searchsorted(cum, 0.999))}; "
          f"fraction of ROWS above K=16/24/32: " + " ".join(f"{float(1 - cum[k]):.4f}" for k in (16, 24, 32)))
    tc = r_new["type_counts"]
    print("  new-act type histogram: " + ", ".join(
        f"{('fallback' if i == 0 else TYPE_NAMES[i-1])}={int(c)}" for i, c in enumerate(tc) if c))
    check("3. steps >= 50000", r_new["steps"] >= 50000)
    check("3. zero IllegalActionError (new)", r_new["illegal"] == 0)
    fb_rate_new = r_new["fallback"] / r_new["steps"]
    fb_rate_old = r_old["fallback"] / r_old["steps"]
    check("3. fallback rate not higher than legacy", fb_rate_new <= fb_rate_old + 1e-9 or r_new["fallback"] <= r_old["fallback"],
          f"(new {r_new['fallback']}/{r_new['steps']}, legacy {r_old['fallback']}/{r_old['steps']})")
    check("3. act logp == new evaluate (1e-4)", r_new["d_new_eval"] < TOL)
    check("3. act logp == legacy evaluate (1e-4)", r_new["d_legacy_eval"] < TOL)
    check("3. entropy new == legacy on driven states (1e-4)", r_new["d_entropy"] < TOL)


@torch.no_grad()
def test_distribution(pol, obs_c, mask_c, device, n_states=600, m_samples=300):
    print(f"\n=== 4. sampling distribution old vs new ({n_states} states x {m_samples} samples) ===")
    g = torch.Generator().manual_seed(11)
    idx = torch.randperm(obs_c["hand"].shape[0], generator=g)[:n_states]
    o1, m1 = to_dev(sel(obs_c, idx), device), to_dev(sel(mask_c, idx), device)

    def sample_all(fn):
        outs = []
        for _ in range(m_samples):
            a = fn(o1, m1)
            outs.append(torch.cat([a["a_type"].unsqueeze(-1), a["a_sub"].unsqueeze(-1),
                                   a["a_ptr"].unsqueeze(-1), a["a_ntgt"].unsqueeze(-1),
                                   a["a_tgt"]], -1).cpu())
        return torch.stack(outs, 1).numpy()      # (S, M, 4+MAX_TGT)

    torch.manual_seed(0)
    old = sample_all(lambda o, m: pol.act_legacy(o, m))
    torch.manual_seed(1)
    new = sample_all(lambda o, m: pol.act(o, m))
    # (a) per-type marginal, pooled over states
    n_tot = old.shape[0] * old.shape[1]
    worst_z = 0.0
    print("  type          old_freq  new_freq   z")
    for t in range(-1, P.N_TYPES):
        po = float((old[..., 0] == t).sum()) / n_tot
        pn = float((new[..., 0] == t).sum()) / n_tot
        if po + pn == 0:
            continue
        pbar = (po + pn) / 2
        z = (pn - po) / math.sqrt(max(pbar * (1 - pbar), 1e-12) * 2 / n_tot)
        worst_z = max(worst_z, abs(z))
        print(f"  {('fallback' if t == -1 else TYPE_NAMES[t]):11s} {po:9.5f} {pn:9.5f} {z:+6.2f}")
    # (b) per-state homogeneity chi-square on the FULL action identity
    chi_sum, dof_sum = 0.0, 0
    for s in range(old.shape[0]):
        ko = [tuple(r) for r in old[s]]
        kn = [tuple(r) for r in new[s]]
        cats = {}
        for k in ko:
            cats.setdefault(k, [0, 0])[0] += 1
        for k in kn:
            cats.setdefault(k, [0, 0])[1] += 1
        # merge cells with expected < 5 into one bucket
        big = [v for v in cats.values() if (v[0] + v[1]) / 2 >= 5]
        small = [sum(v[0] for v in cats.values() if (v[0] + v[1]) / 2 < 5),
                 sum(v[1] for v in cats.values() if (v[0] + v[1]) / 2 < 5)]
        rows = big + ([small] if small[0] + small[1] >= 10 else [])
        if len(rows) < 2:
            continue
        chi = 0.0
        for a_, b_ in rows:
            e = (a_ + b_) / 2
            chi += (a_ - e) ** 2 / e + (b_ - e) ** 2 / e
        chi_sum += chi
        dof_sum += len(rows) - 1
    zc = (chi_sum - dof_sum) / math.sqrt(2 * dof_sum) if dof_sum else 0.0
    print(f"  full-action homogeneity: chi2={chi_sum:.1f} dof={dof_sum} -> z={zc:+.2f} "
          f"(0 +- ~1 expected if identical distributions)")
    check("4. per-type marginals agree (|z|<4.5 each)", worst_z < 4.5, f"(worst |z|={worst_z:.2f})")
    check("4. full-action chi-square homogeneity (|z|<4.5)", abs(zc) < 4.5, f"(z={zc:+.2f})")


@torch.no_grad()
def test_bf16(pol, obs_c, mask_c, device, n=4096, bs_act=512, mb_eval=2048):
    print("\n=== 5. bf16 autocast: |logp_act - logp_evaluate| (act in batches of "
          f"{bs_act}, evaluate on shuffled minibatches of {mb_eval}) ===")
    dev_t = device.type
    idx = torch.randperm(obs_c["hand"].shape[0], generator=torch.Generator().manual_seed(21))[:n]
    o, m = to_dev(sel(obs_c, idx), device), to_dev(sel(mask_c, idx), device)
    res = {}
    for name, act_fn, ev_fn in (("legacy", pol.act_legacy, pol.evaluate_legacy),
                                ("static", pol.act, pol.evaluate)):
        outs = []
        with torch.autocast(device_type=dev_t, dtype=torch.bfloat16):
            for s in range(0, n, bs_act):
                sl = torch.arange(s, s + bs_act, device=device)
                outs.append(act_fn(sel(o, sl), sel(m, sl)))
        a = {k: torch.cat([x[k] for x in outs], 0) for k in
             ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt", "logp", "value")}
        perm = torch.randperm(n, device=device, generator=None)
        lp_ev = torch.zeros(n, device=device)
        v_ev = torch.zeros(n, device=device)
        with torch.autocast(device_type=dev_t, dtype=torch.bfloat16):
            for s in range(0, n, mb_eval):
                ii = perm[s:s + mb_eval]
                ev = ev_fn(sel(o, ii), sel(m, ii), {k: a[k][ii] for k in
                           ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")})
                lp_ev[ii] = ev["logp"].float()
                v_ev[ii] = ev["value"].float()
        d = (a["logp"].float() - lp_ev).abs()
        dv = (a["value"].float() - v_ev).abs()
        res[name] = (float(d.max()), float(d.mean()), float(d.quantile(0.99)),
                     float(dv.max()))
        print(f"  {name:7s}: max|dlogp|={res[name][0]:.3e} mean={res[name][1]:.3e} "
              f"p99={res[name][2]:.3e}   max|dvalue|={res[name][3]:.3e}")
    # heads run fp32: logits/log_softmax dtype check
    with torch.autocast(device_type=dev_t, dtype=torch.bfloat16):
        o2 = pol.act(sel(o, torch.arange(8, device=device)), sel(m, torch.arange(8, device=device)))
    check("5. bf16: new logp/entropy/value are float32", all(
        o2[k].dtype == torch.float32 for k in ("logp", "entropy", "value")))
    check("5. bf16: static noise <= legacy noise (max|dlogp|)", res["static"][0] <= res["legacy"][0] + 1e-9,
          f"(static {res['static'][0]:.3e} vs legacy {res['legacy'][0]:.3e})")


def test_sync_free(pol, obs_c, mask_c, device):
    print("\n=== 6. sync-free / static-shape ===")
    if device.type != "cuda":
        print("  (skipped on cpu)")
        return
    idx = torch.arange(256)
    o, m = to_dev(sel(obs_c, idx), device), to_dev(sel(mask_c, idx), device)
    with torch.no_grad():
        pol.act(o, m)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            pol.act(o, m)
            pol.act(o, m, greedy=True)
            a = pol.act(o, m)
            pol.evaluate(o, m, {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")})
            ok, msg = True, ""
        except RuntimeError as e:
            ok, msg = False, str(e)[:200]
        finally:
            torch.cuda.set_sync_debug_mode("default")
    check("6. act()/evaluate() raise no CUDA sync (set_sync_debug_mode=error)", ok, msg)


def test_graph(pol, obs_c, mask_c, device, n_env_steps=51200, N=512):
    print("\n=== 7. CUDA-graph act (GraphActor): correctness, resampling, legality ===")
    if device.type != "cuda":
        print("  (skipped on cpu)")
        return
    # diverse rows (the cache head is all fresh-run blind-select states)
    pick = torch.randperm(obs_c["hand"].shape[0], generator=torch.Generator().manual_seed(17))[:N]
    onp = {k: v[pick].numpy() for k, v in obs_c.items()}
    mnp = {k: v[pick].numpy() for k, v in mask_c.items()}
    for amp in (None, torch.bfloat16):
        tag = "fp32" if amp is None else "bf16"
        gsample = GraphActor(pol, onp, mnp, amp_dtype=amp, greedy=False)
        ggreedy = GraphActor(pol, onp, mnp, amp_dtype=amp, greedy=True)
        o_dev = to_dev({k: v[pick] for k, v in obs_c.items()}, device)
        m_dev = to_dev({k: v[pick] for k, v in mask_c.items()}, device)
        with torch.no_grad(), torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            eager_g = pol.act(o_dev, m_dev, greedy=True)
        gg = ggreedy(onp, mnp)
        same = all(torch.equal(gg[k], eager_g[k]) for k in
                   ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt", "valid"))
        d_val = float((gg["value"] - eager_g["value"]).abs().max())
        check(f"7[{tag}]. graph greedy == eager greedy (all fields)", same, f"(max|dvalue|={d_val:.2e})")
        # resampling: consecutive replays on identical input must differ
        # Statistical criterion (a fixed floor is state-mix dependent): the replay-to-replay
        # change rate of each head must match the rate between two independent EAGER samples
        # of the same rows (binomial-sigma tolerance), and be non-zero.
        R = 16
        keys3 = ("a_type", "a_sub", "a_ptr")
        gsample(onp, mnp)
        gr = [{k: gsample.replay()[k].clone() for k in keys3} for _ in range(R + 1)]
        with torch.no_grad(), torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            er = [{k: pol.act(o_dev, m_dev)[k].clone() for k in keys3} for _ in range(R + 1)]
        ok_rs, parts = True, []
        for k in keys3:
            g_rate = float(np.mean([(gr[i][k] != gr[i + 1][k]).float().mean().item() for i in range(R)]))
            e_rate = float(np.mean([(er[i][k] != er[i + 1][k]).float().mean().item() for i in range(R)]))
            sig = math.sqrt(max(e_rate * (1 - e_rate), 1e-6) / (N * R)) * 2 + 1e-3  # x2: rows are correlated
            ok_k = g_rate > 0 and abs(g_rate - e_rate) < 5 * sig
            ok_rs &= ok_k
            parts.append(f"{k[2:]} graph {g_rate:.3f} / eager {e_rate:.3f} (tol {5 * sig:.3f})")
        print(f"  [{tag}] replay-to-replay change rate vs eager: " + "; ".join(parts))
        check(f"7[{tag}]. graph replays resample like eager (change rate within 5 sigma of eager)", ok_rs)
        # logp from the graph == evaluate of the same actions
        out = gsample.replay()
        acts = {k: out[k].clone() for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
        with torch.no_grad(), torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            ev = pol.evaluate(o_dev, m_dev, acts)
        d = float((out["logp"] - ev["logp"]).abs().max())
        check(f"7[{tag}]. graph logp == evaluate logp", d < (TOL if amp is None else 5e-3), f"(max|d|={d:.2e})")

    # distribution: 200 replays of the same batch vs 200 eager samples (fp32)
    gs = GraphActor(pol, onp, mnp, amp_dtype=None, greedy=False)
    gs(onp, mnp)
    rep = 200
    with torch.no_grad():
        ge = torch.stack([torch.cat([gs.replay()[k].clone().view(N, -1).float() for k in
                                     ("a_type", "a_sub", "a_ptr")], -1) for _ in range(rep)], 1).cpu().numpy()
        ee = torch.stack([torch.cat([pol.act(o_dev, m_dev)[k].view(N, -1).float() for k in
                                     ("a_type", "a_sub", "a_ptr")], -1) for _ in range(rep)], 1).cpu().numpy()
    worst = 0.0
    for t in range(-1, P.N_TYPES):
        pg = float((ge[..., 0] == t).mean())
        pe = float((ee[..., 0] == t).mean())
        if pg + pe == 0:
            continue
        pb = (pg + pe) / 2
        z = (pg - pe) / math.sqrt(max(pb * (1 - pb), 1e-12) * 2 / ge[..., 0].size)
        worst = max(worst, abs(z))
    # per-row homogeneity on (type, sub, ptr)
    chi = dof = 0
    for r in range(N):
        ka = {}
        for x in ge[r]:
            ka.setdefault(tuple(x), [0, 0])[0] += 1
        for x in ee[r]:
            ka.setdefault(tuple(x), [0, 0])[1] += 1
        big = [v for v in ka.values() if sum(v) / 2 >= 5]
        sm = [sum(v[0] for v in ka.values() if sum(v) / 2 < 5), sum(v[1] for v in ka.values() if sum(v) / 2 < 5)]
        rows_ = big + ([sm] if sum(sm) >= 10 else [])
        if len(rows_) < 2:
            continue
        for a_, b_ in rows_:
            e_ = (a_ + b_) / 2
            chi += (a_ - e_) ** 2 / e_ + (b_ - e_) ** 2 / e_
        dof += len(rows_) - 1
    zc = (chi - dof) / math.sqrt(2 * dof) if dof else 0.0
    print(f"  graph-vs-eager sampling ({rep} draws x {N} rows): worst per-type |z|={worst:.2f}; chi2={chi:.0f} dof={dof} z={zc:+.2f}")
    check("7. graph sampling distribution == eager (|z|<4.5)", worst < 4.5 and abs(zc) < 4.5)
    del gs

    # drive real envs with the graph actor (bf16, as the trainer would)
    rng = random.Random(3)
    vec = be.BalatroVecEnv(N, {"unlock_mode": "random", "stake": 8})
    o, m, _ = vec.reset([rng.getrandbits(31) for _ in range(N)])
    ga = GraphActor(pol, o, m, amp_dtype=torch.bfloat16)
    steps = illegal = 0
    fb = [0]
    t0 = time.time()
    while steps < n_env_steps:
        out = ga(o, m)
        ip = out["ipack"].cpu().numpy()
        dicts = actions_to_dicts(*unpack_ipack_np(ip), np.asarray(o["consumables_id"]),
                                 np.asarray(o["pack_id"]))
        fill_fallbacks(dicts, vec, fb)
        try:
            o, _r, _t, _tr, m, _i = vec.step(dicts)
        except be.IllegalActionError as e:  # noqa
            illegal += 1
            print("  IllegalActionError:", str(e)[:200])
            o, m, _ = vec.reset()
        steps += N
    print(f"  graph-driven env steps={steps} illegal={illegal} fallback={fb[0]} ({time.time()-t0:.0f}s, "
          f"{steps/(time.time()-t0):.0f} steps/s incl. env)")
    check("7. graph actor drives >=50k env steps with zero IllegalActionError", steps >= 50000 and illegal == 0)


@torch.no_grad()
def test_compact(pol, obs_c, mask_c, device, per_k=4096):
    print("\n=== 8. compacted encoder (k_tokens=K): exact vs legacy on rows with n_tok <= K ===")
    from policy import token_counts_np, K_BUCKETS, pick_k
    cnt = torch.from_numpy(token_counts_np({k: v.numpy() for k, v in obs_c.items()
                                            if k in ("hand", "jokers", "consumables", "shop", "pack")}))
    print(f"  present tokens/row: mean {cnt.float().mean():.1f}, p99 {cnt.float().quantile(0.99):.0f}, max {int(cnt.max())} (of {P.N_TOKENS})")
    o0 = to_dev(sel(obs_c, torch.arange(2048)), device)
    n_dev = pol.act(o0, to_dev(sel(mask_c, torch.arange(2048)), device))["n_tok"].cpu()
    check("8. host token_counts_np == device n_tok", torch.equal(n_dev, cnt[:2048].long()))
    g = torch.Generator().manual_seed(8)
    for K in K_BUCKETS[:-1]:
        rows = (cnt <= K).nonzero().squeeze(-1)
        rows = rows[torch.randperm(rows.numel(), generator=g)[:per_k]]
        worst = {"logp": 0.0, "entropy": 0.0, "value": 0.0}
        greedy_mismatch = 0
        n_rows = 0
        for s0 in range(0, rows.numel(), 1024):
            ii = rows[s0:s0 + 1024]
            o, m = to_dev(sel(obs_c, ii), device), to_dev(sel(mask_c, ii), device)
            a = pol.act_legacy(o, m)
            acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
            ev_l = pol.evaluate_legacy(o, m, acts)
            ev_k = pol.evaluate(o, m, acts, k_tokens=K)
            for k in worst:
                worst[k] = max(worst[k], float((ev_l[k] - ev_k[k]).abs().max()))
            gl = pol.act_legacy(o, m, greedy=True)
            gk = pol.act(o, m, greedy=True, k_tokens=K)
            greedy_mismatch += int(sum((gl[k] != gk[k]).view(len(ii), -1).any(-1) for k in acts).gt(0).sum())
            sk = pol.act(o, m, k_tokens=K)
            ev_s = pol.evaluate(o, m, {k: sk[k] for k in acts}, k_tokens=K)
            worst["logp"] = max(worst["logp"], float((sk["logp"] - ev_s["logp"]).abs().max()))
            n_rows += len(ii)
            assert int(sk["n_tok"].max()) <= K
        print(f"  K={K:2d}: rows={n_rows} (n_tok<=K) max|d| logp={worst['logp']:.2e} entropy={worst['entropy']:.2e} "
              f"value={worst['value']:.2e}; greedy mismatches={greedy_mismatch}")
        check(f"8. K={K}: evaluate/act equal legacy within 1e-4", max(worst.values()) < TOL)
        check(f"8. K={K}: greedy identical", greedy_mismatch == 0)
    # misuse guard: an undersized K on rows that overflow it must be caught by
    # check_k_tokens, and a sufficient K must pass
    from policy import check_k_tokens
    over = (cnt > 16).nonzero().squeeze(-1)[:256]
    if over.numel():
        oo, mm = to_dev(sel(obs_c, over), device), to_dev(sel(mask_c, over), device)
        a_bad = pol.act(oo, mm, k_tokens=16)
        try:
            check_k_tokens(a_bad, 16)
            raised = False
        except ValueError:
            raised = True
        check("8. check_k_tokens flags k_tokens < max n_tok", raised, f"({over.numel()} rows with n_tok>16)")
        check_k_tokens(pol.act(oo, mm, k_tokens=pick_k(int(cnt[over].max()))), pick_k(int(cnt[over].max())))
    else:
        print("  (no rows with n_tok > 16 in corpus; misuse-guard check skipped)")
    # gradients through the compacted encoder
    rows = (cnt <= 24).nonzero().squeeze(-1)
    rows = rows[torch.randperm(rows.numel(), generator=g)][:1024]
    o, m = to_dev(sel(obs_c, rows), device), to_dev(sel(mask_c, rows), device)
    a = pol.act_legacy(o, m)
    acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    gr = []
    with torch.enable_grad():
        for kt in (None, 24):
            pol.zero_grad(set_to_none=True)
            ev = pol.evaluate(o, m, acts, k_tokens=kt)
            w = a["valid"].float()
            ((ev["logp"] * w).sum() + 0.01 * (ev["entropy"] * w).sum() + 0.5 * (ev["value"] ** 2).sum()).backward()
            gr.append({k: p.grad.detach().clone() for k, p in pol.named_parameters() if p.grad is not None})
    dd = max(float((gr[0][k] - gr[1][k]).norm() / (gr[0][k].norm() + 1e-6)) for k in gr[0] if float(gr[0][k].norm()) > 1e-4)
    pol.zero_grad(set_to_none=True)
    check("8. K=24 grads == full-token grads (rel-L2 < 1e-4)", dd < 1e-4, f"(worst {dd:.2e})")
    # graph actor with buckets: greedy identical to eager full + bucket choice
    pick = rows[:512]
    onp = {k: v[pick].numpy() for k, v in obs_c.items()}
    mnp = {k: v[pick].numpy() for k, v in mask_c.items()}
    ga = GraphActor(pol, onp, mnp, amp_dtype=None, greedy=True)
    og, mg = to_dev(sel(obs_c, pick), device), to_dev(sel(mask_c, pick), device)
    ref = pol.act(og, mg, greedy=True)
    out = ga(onp, mnp)
    same = all(torch.equal(out[k], ref[k]) for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt", "valid"))
    print(f"  GraphActor chose bucket K={ga.last_k} for a batch with max n_tok={int(cnt[pick].max())}")
    check("8. GraphActor(bucketed) greedy == eager full-token greedy", same and ga.last_k < P.N_TOKENS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("BALATRO_CKPT", ""))
    ap.add_argument("--n-states", type=int, default=24000)
    ap.add_argument("--drive-steps", type=int, default=51200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache", default="", help="optional .pt cache for the collected states")
    ap.add_argument("--tf32", action="store_true",
                    help="enable TF32 matmuls (train_v2 setting); the 1e-4 equivalence checks are meant for TF32 off")
    ap.add_argument("--only", default="", help="comma list of test numbers, e.g. 1,2")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.set_float32_matmul_precision("high" if args.tf32 else "highest")
    assert args.ckpt, "pass --ckpt"
    pol = load_ckpt_policy(args.ckpt, device)
    # Reference mode = train(): the trainer's rollout/update path. (In eval()
    # + no_grad nn.TransformerEncoder takes PyTorch's fused fast path, which
    # uses tanh-approximate GELU and so computes a slightly DIFFERENT function;
    # see test_encoder.)
    pol.train()
    print(f"policy: {P.count_params(pol):,} params; device {device}")
    # same state_dict keys as before (non-persistent constants only)
    n_keys = len(pol.state_dict())
    print(f"state_dict keys: {n_keys}")
    torch.manual_seed(0)
    rand_pol = BalatroPolicy().to(device).eval()

    if args.cache and Path(args.cache).exists():
        obs_c, mask_c = torch.load(args.cache)
        print(f"loaded cached states from {args.cache}")
    else:
        t0 = time.time()
        obs_c, mask_c = collect_states(pol, rand_pol, args.n_states, device)
        tg_o, tg_m = build_targeted_states(device)
        obs_c = cat_dicts([obs_c, tg_o])
        mask_c = cat_dicts([mask_c, tg_m])
        print(f"collected {obs_c['hand'].shape[0]} states ({tg_o['hand'].shape[0]} targeted) in {time.time()-t0:.0f}s")
        if args.cache:
            torch.save((obs_c, mask_c), args.cache)
    only = set(args.only.split(",")) if args.only else None

    def want(i):
        return only is None or str(i) in only

    if want(0):
        test_encoder(pol, obs_c, device)
    if want(1):
        test_evaluate_equiv(pol, obs_c, mask_c, device)
        test_grad_equiv(pol, obs_c, mask_c, device)
    if want(2):
        test_greedy(pol, obs_c, mask_c, device)
    if want(3):
        test_drive(pol, device, args.drive_steps)
    if want(4):
        test_distribution(pol, obs_c, mask_c, device)
    if want(5):
        test_bf16(pol, obs_c, mask_c, device)
    if want(6):
        test_sync_free(pol, obs_c, mask_c, device)
    if want(7):
        test_graph(pol, obs_c, mask_c, device)
    if want(8):
        test_compact(pol, obs_c, mask_c, device)
    print("\n==== SUMMARY ====")
    if FAILS:
        print("FAILED:", *FAILS, sep="\n  ")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
