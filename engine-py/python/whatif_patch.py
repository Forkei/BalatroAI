"""One policy-improvement step from a measured what-if: teach the net an action it never takes.

`skip_study.py` showed (S8, Gold, 2 x 4,000 seeds) that skipping the ante-1 Small blind pays about
+10 points of win rate when its tag is Investment, and that the net does not do it. This script
moves only the action-type head (`type_head`, a linear map on the trunk) so that the net chooses
the measured-better action in the measured context, and nothing else changes:

  1. play panel seeds greedily with the net; at every step record the trunk vector that enters
     `type_head` (forward hook), the legal action types and the context read from the observation;
  2. positives = Blind Select states that match the context (stakes, antes, blind, tags) with the
     target action legal; anchors = a sample of ALL other decision states;
  3. fit a copy of `type_head`: cross-entropy to the target action on the positives plus
     KL(old || new) of the masked action-type distribution on the anchors;
  4. write a checkpoint with the new `type_head` (everything else byte-identical) and report, on
     held-out games, how often the new head picks the target in context and how often its greedy
     action type differs from the old one out of context.

The panel seeds used here (SOLVE 8000+) are disjoint from the evaluation panel (SOLVE 0-3999).

Usage:
  python whatif_patch.py --ckpt S8.pt --out S8_skipinv.pt --stakes 8 --antes 1 --blind small \
      --tags investment --collect-stakes 1,4,6,8 --n 1500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as E  # noqa: E402
from skip_study import A_SELECT, A_SKIP, G, G_ANTE, G_ON_DECK, G_STATE, G_TAG_BIG, G_TAG_SMALL, T, TAGS  # noqa: E402

G_STAKE = 274


class Recorder:
    """Mask-hook slot of evalkit + forward hook of type_head: one record per (step, lane)."""

    def __init__(self, n_types, anchor_share, rng):
        self.n_types, self.share, self.rng = n_types, anchor_share, rng
        self.ctx = None
        self.closed = None
        self.rows = []     # (trunk [k, d] float32, mask [k, n_types] bool, ctx [k, 6] int)

    def mask_hook(self, arrays, _a, _b):
        of, mb = arrays["obs_f"], arrays["mask_b"]
        ended = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        self.closed = ended.copy() if self.closed is None else (self.closed | ended)
        g = of[:, G:G + 359]
        small, big = g[:, G_ON_DECK] > 0.5, g[:, G_ON_DECK + 1] > 0.5
        ts, tb = g[:, G_TAG_SMALL:G_TAG_SMALL + 24], g[:, G_TAG_BIG:G_TAG_BIG + 24]
        tag = np.where(small, ts.argmax(1), tb.argmax(1))
        has = np.where(small, ts.max(1), tb.max(1)) > 0.5
        ctx = np.stack([
            (g[:, G_STATE] > 0.5).astype(np.int64),                       # 0: at Blind Select
            np.rint(g[:, G_ANTE] * 8.0).astype(np.int64),                 # 1: ante
            np.where(small, 0, np.where(big, 1, 2)),                      # 2: blind on deck
            np.where(has, tag, -1),                                       # 3: tag on offer
            np.rint(g[:, G_STAKE] * 8.0).astype(np.int64),                # 4: stake
            (~self.closed).astype(np.int64),                              # 5: the panel game is still running
        ], 1)
        self.ctx = (ctx, mb[:, T:T + self.n_types].astype(bool).copy())

    def fwd_hook(self, _mod, inp, _out):
        if self.ctx is None:
            return
        ctx, mask = self.ctx
        trunk = inp[0].detach().float().cpu().numpy()
        if trunk.shape[0] != ctx.shape[0]:
            return
        live = ctx[:, 5] > 0
        keep = live & ((ctx[:, 0] > 0) | (self.rng.random(len(live)) < self.share))
        if keep.any():
            self.rows.append((trunk[keep], mask[keep], ctx[keep]))
        self.ctx = None

    def stacked(self):
        return tuple(np.concatenate([r[i] for r in self.rows]) for i in range(3))


def collect(pol, stakes, n, first, threads, device, share, seed):
    rec = Recorder(pol.n_types, share, np.random.default_rng(seed))
    h = pol.type_head.register_forward_hook(rec.fwd_hook)
    for st in stakes:
        rec.closed = None
        E.refuse_stickered_offers = rec.mask_hook
        seeds = E.panel_seeds("SOLVE", n, first)
        E.run_panel(pol, seeds, device=device, stake=st, unlock="random", greedy=True, guard_moves=-1,
                    amp_dtype=torch.bfloat16 if device.type == "cuda" else None, threads=threads,
                    chunk=len(seeds), refuse_stickers=("whatif-patch",), env_extra=E.eval_env_extra("", pol))
    h.remove()
    return rec.stacked()


def in_context(ctx, mask, a):
    return ((ctx[:, 0] > 0) & np.isin(ctx[:, 1], a.antes_l) & (ctx[:, 2] == a.blind_i) & np.isin(ctx[:, 3], a.tags_l)
            & np.isin(ctx[:, 4], a.stakes_l) & mask[:, A_SKIP] & mask[:, A_SELECT])


def masked(logits, mask):
    return logits.masked_fill(~mask, -1e9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stakes", default="8", help="stakes of the context (comma list)")
    ap.add_argument("--antes", default="1")
    ap.add_argument("--blind", default="small", choices=["small", "big"])
    ap.add_argument("--tags", default="investment")
    ap.add_argument("--collect-stakes", default="1,4,6,8", help="stakes played to collect positives and anchors")
    ap.add_argument("--n", type=int, default=1500, help="games per collected stake (fit) ")
    ap.add_argument("--n-test", type=int, default=800, help="held-out games per collected stake")
    ap.add_argument("--first", type=int, default=8000)
    ap.add_argument("--anchor-share", type=float, default=0.04)
    ap.add_argument("--anchor-weight", type=float, default=20.0)
    ap.add_argument("--near-weight", type=float, default=20.0,
                    help="weight of the KL on the Blind Select states outside the context")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.stakes_l = [int(x) for x in a.stakes.split(",")]
    a.antes_l = [int(x) for x in a.antes.split(",")]
    a.tags_l = [TAGS.index(t) for t in a.tags.split(",")]
    a.blind_i = 0 if a.blind == "small" else 1
    device = torch.device(a.device)
    pol = E.load_policy(a.ckpt, device, 5)
    cst = [int(x) for x in a.collect_stakes.split(",")]

    tr, mk, cx = collect(pol, cst, a.n, a.first, a.threads, device, a.anchor_share, 1)
    tr2, mk2, cx2 = collect(pol, cst, a.n_test, a.first + a.n, a.threads, device, a.anchor_share, 2)
    pos, pos2 = in_context(cx, mk, a), in_context(cx2, mk2, a)
    print(f"collected {len(tr):,} rows ({int(pos.sum())} in context) for the fit, {len(tr2):,} ({int(pos2.sum())}) held out")
    if pos.sum() < 20:
        raise SystemExit("too few in-context states to fit")

    head = pol.type_head
    W0, b0 = head.weight.detach().float().clone(), head.bias.detach().float().clone()
    W, b = W0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    X = torch.from_numpy(tr).to(device)
    M = torch.from_numpy(mk).to(device)
    P = torch.from_numpy(pos).to(device)
    NEAR = torch.from_numpy((cx[:, 0] > 0) & ~pos).to(device)
    with torch.no_grad():
        old_logp = F.log_softmax(masked(X @ W0.T + b0, M), -1)
    opt = torch.optim.Adam([W, b], lr=a.lr)
    for it in range(a.steps):
        logp = F.log_softmax(masked(X @ W.T + b, M), -1)
        ce = -logp[P, A_SKIP].mean()
        klr = (old_logp.exp() * (old_logp - logp)).sum(-1)
        kl = klr[~P].mean()
        kl_near = klr[NEAR].mean()      # the other Blind Select states: same place, other tags / stakes / antes
        loss = ce + a.anchor_weight * kl + a.near_weight * kl_near
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 300 == 0 or it == a.steps - 1:
            print(f"  step {it:4d}  ce(in context) {ce.item():.4f}  kl(anchors) {kl.item():.6f}  kl(other blind selects) {kl_near.item():.6f}")

    def report(name, trn, mkn, posn):
        Xn, Mn = torch.from_numpy(trn).to(device), torch.from_numpy(mkn).to(device)
        with torch.no_grad():
            lo = masked(Xn @ W0.T + b0, Mn)
            ln = masked(Xn @ W.T + b, Mn)
        ao, an = lo.argmax(-1).cpu().numpy(), ln.argmax(-1).cpu().numpy()
        p_new = F.softmax(ln, -1)[:, A_SKIP].cpu().numpy()
        p_old = F.softmax(lo, -1)[:, A_SKIP].cpu().numpy()
        out = ~posn
        print(f"  {name}: in context n {int(posn.sum())}: greedy picks the target {float((an[posn] == A_SKIP).mean()):.3f} "
              f"(before {float((ao[posn] == A_SKIP).mean()):.3f}), mean p {p_new[posn].mean():.3f} (before {p_old[posn].mean():.3f}) | "
              f"out of context n {int(out.sum())}: greedy type changed {float((an[out] != ao[out]).mean()):.5f}, "
              f"of which to skip {float(((an[out] == A_SKIP) & (ao[out] != A_SKIP)).mean()):.5f}")
        return an, ao

    report("fit rows", tr, mk, pos)
    an, ao = report("held out", tr2, mk2, pos2)
    # where does the new head skip out of context on held-out rows?
    wrong = (~pos2) & (an == A_SKIP) & (ao != A_SKIP)
    if wrong.any():
        c = cx2[wrong]
        keys, counts = np.unique(c[:, [1, 2, 3, 4]], axis=0, return_counts=True)
        print("  new skips out of context on held-out rows (ante, blind, tag, stake: count):")
        for k, n in sorted(zip(map(tuple, keys), counts), key=lambda kv: -kv[1])[:12]:
            print(f"    ante {k[0]} {'small' if k[1] == 0 else 'big'} {TAGS[k[2]] if k[2] >= 0 else '-'} stake {k[3]}: {n}")

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd["type_head.weight"] = W.detach().cpu().to(sd["type_head.weight"].dtype)
    sd["type_head.bias"] = b.detach().cpu().to(sd["type_head.bias"].dtype)
    torch.save(ck, a.out)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
