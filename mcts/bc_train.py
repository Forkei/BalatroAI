"""Expert-iteration update: AWAC-style advantage-weighted distillation.

Purely OUTCOME-driven (no tactic prescription). For each discovered
(obs, action):

  return G   = z(depth) + z(win) + z(engine-score)          # outcome only
  baseline V = frozen prior's value head at that state
  advantage  = z(G) - z(V)
  weight     = clip( exp(advantage / beta), 0, wmax )        # AWAC weighting

Loss = AWAC-weighted -logp(action|obs)  +  kappa * KL-anchor to the frozen
prior (imitate the prior's greedy mode), so the update improves on
high-advantage discovered decisions WITHOUT collapsing the greedy argmax
(the failure mode of naive full-corpus BC).

Also repairs the rare pick_pack target-ordering samples (which otherwise score
logp=-1e9) by brute-forcing the target permutation, so no winning data is lost.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "engine-py", "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import load_policy, OBS_SPECS, MASK_SPECS  # noqa: E402


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


@torch.no_grad()
def _prior_forward(prior, obs, mask, act, dev, amp, chunk=4096):
    """Chunked frozen-prior pass: per-sample logp, value, and greedy-action
    struct (for the KL anchor)."""
    P = act["a_type"].shape[0]
    lp = torch.empty(P, device=dev)
    val = torch.empty(P, device=dev)
    g = {k: torch.empty_like(v) for k, v in act.items()}
    for b0 in range(0, P, chunk):
        s = slice(b0, b0 + chunk)
        mo = {k: v[s] for k, v in obs.items()}
        mm = {k: v[s] for k, v in mask.items()}
        ma = {k: v[s] for k, v in act.items()}
        with torch.autocast(device_type=dev.type, dtype=amp, enabled=amp is not None):
            ev = prior.evaluate(mo, mm, ma)
            go = prior.act(mo, mm, greedy=True)
        lp[s] = ev["logp"].float()
        val[s] = ev["value"].float()
        g["a_type"][s] = go["a_type"]
        g["a_sub"][s] = go["a_sub"]
        g["a_ptr"][s] = go["a_ptr"]
        g["a_tgt"][s] = go["a_tgt"]
        g["a_ntgt"][s] = go["a_ntgt"]
    return lp, val, g


def _repair_pick_pack(prior, obs, mask, act, base_lp, dev, amp):
    """Brute-force the target permutation for samples the head can't reproduce
    (base logp very negative). Tiny set; keeps winning data."""
    bad = torch.where(base_lp < -100.0)[0].tolist()
    fixed = 0
    for i in bad:
        n = int(act["a_ntgt"][i].item())
        if n <= 1:
            continue
        tgt = act["a_tgt"][i, :n].tolist()
        best_lp, best_perm = base_lp[i].item(), None
        mo = {k: v[i:i + 1] for k, v in obs.items()}
        mm = {k: v[i:i + 1] for k, v in mask.items()}
        for perm in itertools.permutations(tgt):
            cand = act["a_tgt"][i].clone()
            cand[:n] = torch.tensor(perm, device=dev)
            ma = {"a_type": act["a_type"][i:i + 1], "a_sub": act["a_sub"][i:i + 1],
                  "a_ptr": act["a_ptr"][i:i + 1], "a_tgt": cand[None],
                  "a_ntgt": act["a_ntgt"][i:i + 1]}
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=amp,
                                                 enabled=amp is not None):
                lp = prior.evaluate(mo, mm, ma)["logp"].float().item()
            if lp > best_lp:
                best_lp, best_perm = lp, perm
        if best_perm is not None:
            act["a_tgt"][i, :n] = torch.tensor(best_perm, device=dev)
            base_lp[i] = best_lp
            fixed += 1
    still_bad = int((base_lp < -100.0).sum().item())
    return fixed, still_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="scratchpad/gx_corpus.npz")
    ap.add_argument("--init", default="training/priors/run9_gold_latest.pt",
                    help="net to start from AND anchor to (prev round's net)")
    ap.add_argument("--out", default="scratchpad/bc_net.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--beta", type=float, default=1.0, help="AWAC temperature")
    ap.add_argument("--wmax", type=float, default=20.0, help="weight clip")
    ap.add_argument("--kappa", type=float, default=0.5, help="KL-anchor strength")
    ap.add_argument("--min-ante", type=float, default=3.0,
                    help="drop trajectories shallower than this (pure noise)")
    ap.add_argument("--top-frac", type=float, default=1.0,
                    help="CONCENTRATED recipe: keep only the top fraction of "
                         "samples by outcome return G (depth/win/score) -- plus "
                         "ALL winning samples -- and drop the diluted rest. "
                         "1.0 = full AWAC corpus (default).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", default="bf16", choices=["off", "bf16", "fp16"])
    a = ap.parse_args()

    dev = torch.device(a.device)
    amp = {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[a.amp]
    z = np.load(a.corpus)
    P = int(z["a_type"].shape[0])

    obs = {k: torch.as_tensor(np.asarray(z["obs_" + k])).to(dev, dt)
           for k, dt in OBS_SPECS.items()}
    mask = {k: torch.as_tensor(np.asarray(z["mask_" + k])).to(dev, dt)
            for k, dt in MASK_SPECS.items()}
    act = {"a_" + s: torch.as_tensor(z["a_" + s]).to(dev, torch.long)
           for s in ["type", "sub", "ptr", "tgt", "ntgt"]}
    g_ante = torch.as_tensor(z["g_ante"]).to(dev, torch.float32)
    g_won = torch.as_tensor(z["g_won"]).to(dev, torch.float32)
    g_score = torch.as_tensor(z["g_score"]).to(dev, torch.float32)

    ck = torch.load(a.init, map_location=dev, weights_only=False)
    cfg = ck.get("config", {}) or {}
    pol = load_policy(a.init, dev)
    prior = load_policy(a.init, dev)
    for p in prior.parameters():
        p.requires_grad_(False)
    prior.eval()

    # frozen-prior stats: logp (for repair), value baseline, greedy anchor action
    base_lp, V, greedy_act = _prior_forward(prior, obs, mask, act, dev, amp)
    fixed, still_bad = _repair_pick_pack(prior, obs, mask, act, base_lp, dev, amp)
    print(f"pick_pack repair: fixed={fixed} still_bad={still_bad}", flush=True)

    # ---- AWAC advantage weights (outcome-only) ----
    G = _z(g_ante) + 2.0 * _z(g_won) + _z(torch.log1p(g_score))
    adv = _z(G) - _z(V)
    w = torch.clamp(torch.exp(adv / a.beta), 0.0, a.wmax)
    keep = (g_ante >= a.min_ante) & (base_lp > -100.0)
    # CONCENTRATED recipe: restrict to the top-fraction of samples by outcome
    # return G (keeping every winning sample regardless), so the update learns
    # from the BEST discovered play instead of being diluted by mediocre lines.
    if a.top_frac < 1.0:
        elig = keep & (base_lp > -100.0)
        n_elig = int(elig.sum().item())
        if n_elig > 0:
            thr = torch.quantile(G[elig], 1.0 - a.top_frac)
            keep = keep & ((G >= thr) | (g_won > 0.5))
        print(f"top-frac={a.top_frac}: eligible={n_elig} "
              f"-> kept={int(keep.sum().item())} (thr G={thr.item():.3f})",
              flush=True)
    w = w * keep.float()
    n_keep = int((w > 0).sum().item())
    wpos = w[w > 0]
    print(f"corpus P={P} keep={n_keep} wins={int(g_won.sum())} "
          f"mean_depth={float(g_ante.mean()):.2f} "
          f"w[min/med/max]={wpos.min():.2f}/{wpos.median():.2f}/{w.max():.2f}",
          flush=True)

    pol.train()
    optim = torch.optim.Adam(pol.parameters(), lr=a.lr, eps=1e-5)
    idx_all = np.arange(P)
    t0 = time.time()
    for ep in range(a.epochs):
        np.random.shuffle(idx_all)
        bcs, ancs, valids = [], [], []
        for b0 in range(0, P, a.batch):
            mb = torch.as_tensor(idx_all[b0:b0 + a.batch], device=dev)
            wm = w[mb]
            if wm.sum() <= 0:
                continue
            mo = {k: v[mb] for k, v in obs.items()}
            mm = {k: v[mb] for k, v in mask.items()}
            ma = {k: v[mb] for k, v in act.items()}
            gma = {k: greedy_act[k][mb] for k in act}
            with torch.autocast(device_type=dev.type, dtype=amp, enabled=amp is not None):
                ev = pol.evaluate(mo, mm, ma)
                ea = pol.evaluate(mo, mm, gma)
            logp = ev["logp"].float()
            valid = ev["valid"].float()
            weff = wm * valid
            bc = -(weff * logp).sum() / weff.sum().clamp(min=1.0)
            anchor = -(ea["valid"].float() * ea["logp"].float()).mean()
            loss = bc + a.kappa * anchor
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            optim.step()
            bcs.append(bc.item()); ancs.append(anchor.item())
            valids.append(valid.mean().item())
        print(f"epoch {ep:2d}: bc={np.mean(bcs):.4f} anchor={np.mean(ancs):.4f} "
              f"valid={np.mean(valids):.4f} [{time.time()-t0:.0f}s]", flush=True)

    pol.eval()
    torch.save({"model": pol.state_dict(), "config": cfg,
                "bc_corpus": a.corpus, "bc_pairs": P, "bc_keep": n_keep}, a.out)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
