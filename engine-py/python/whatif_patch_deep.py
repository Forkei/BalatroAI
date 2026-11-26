"""Teach the net one measured what-if through all of its layers (the deep version of whatif_patch.py),
or, with --adapter-only, through the type skip connection alone (docs/TYPE_SKIP.md).

Measured with skip_study.py (the development log 29.8): at stakes 5 to 8, skipping the ante-1 Small blind
when its tag is Investment is worth 9 to 17 points of win rate, and the net never does it. The
action-type head alone cannot learn it (the tag is not readable at its input), so this script
fine-tunes the whole net for a few hundred small steps on three kinds of stored states:

  positives  first state of a game (the ante-1 Small Blind Select) at the context stakes with the
             context tag on offer: cross-entropy to the target action (skip);
  near       every other first state (other tags, other stakes): KL(old || new) of the action-type
             distribution, so that the move stays tied to its context;
  far        states sampled from whole games of the old net at every stake: KL of the action-type
             distribution, log-likelihood of the old net's own greedy action, and the old value.

It then reports on held-out seeds how often the new net skips in and out of context and how often
its greedy action differs from the old net's on far states, and writes the checkpoint. The panel
evaluation (evalkit / skip_study) is the real test and is run separately.

--adapter-only: the net gets the type skip connection (`policy.type_skip`, a small MLP from the raw
global observation vector added to the action-type logits; added zero-initialised when the checkpoint
has none) and ONLY its parameters are trained; everything else is frozen, so the encoder, the trunk,
the sub-action heads and the value are untouched by construction. Since nothing upstream changes, the
old action-type logits `type_head(trunk)`, the effective type mask and the global vector are computed
once per stored state and the branch is fitted on those (thousands of full-batch steps in seconds):

  loss = CE(skip) on the in-context first states
       + w_near * KL(old || new) on the other first states and on the states right after a skip
         there (the Big Blind Select the new net will reach; the old net decides there)
       + w_far  * KL(old || new) on the far states (Blind Select states always kept, others sampled),
         in-context states excluded.

The report adds, on held-out near and far states, the share of rows whose greedy action TYPE changed
and the largest absolute change of a legal action type's log-probability, out of context; the held-out
far line ("same greedy action type / same full action") is computed with the patched net's real forward
pass. The checkpoint is the input checkpoint plus the branch's weights (every other tensor unchanged).

Seeds: SOLVE 8000+ for the fit, 14000+ held out; far states 20000+ (fit) and 22000+ (held out), each plus
--seed-shift in adapter mode; the evaluation panel is SOLVE 0-3999.

Usage:
  python whatif_patch_deep.py --ckpt S8.pt --out S8_inv.pt --stakes 5,6,7,8 --tag investment
  python whatif_patch_deep.py --ckpt S8.pt --out S8_inv_adapter.pt --adapter-only --device cpu \\
      --n-first 600 --n-first-held 600 --n-far 40 --n-far-held 20 --threads 3 --torch-threads 3 --cache-bs 128
  (--cache-bs 128 keeps that run under 1.4 GB of RAM on a CPU; the default 512 went past 1.9 GB.
   --seed-shift N moves every seed range by N, for a rerun on other data.)
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as E  # noqa: E402
import packed as P  # noqa: E402
from policy import A_DISCARD, A_PLAY, GLOBAL_LEN, NEG_INF, unpack_act  # noqa: E402,F401
from skip_study import A_SELECT, A_SKIP, G, G_ANTE, G_ON_DECK, G_STATE, G_TAG_BIG, G_TAG_SMALL, T, TAGS  # noqa: E402

be = E.be
KEYS = ("obs_f", "obs_i", "mask_b", "mask_i")
ACT_KEYS = ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt", "valid")


def env_cfg(pol, stake):
    cfg = {"unlock_mode": "random", "stake": stake}
    cfg.update(E.eval_env_extra("", pol))
    cfg["obs_version"] = 5
    return cfg


def _tag_small(of):
    ts = of[:, G + G_TAG_SMALL:G + G_TAG_SMALL + 24]
    return np.where(ts.max(1) > 0.5, ts.argmax(1), -1)


def first_states(pol, stakes, n, first, threads, after_skip=False):
    """Rows of the first decision of n games per stake, with (stake, small-blind tag). after_skip: also
    the rows right after skipping there (lanes where skip is legal), ctx column 2 = 1 for those."""
    rows = {k: [] for k in KEYS}
    ctx = []
    for st in stakes:
        seeds = E.panel_seeds("SOLVE", n, first)
        vec = be.BalatroVecEnv(n, env_cfg(pol, st), threads=threads)
        host, arrays = P.alloc_buffers(n)
        vec.bind_buffers(arrays)
        vec.reset_arrays(seeds)
        for k in KEYS:
            rows[k].append(arrays[k].copy())
        tag = _tag_small(arrays["obs_f"])
        ctx.append(np.stack([np.full(n, st), tag, np.zeros(n, np.int64)], 1))
        if after_skip:
            can = arrays["mask_b"][:, T + A_SKIP] > 0
            a_type = np.where(can, A_SKIP, A_SELECT).astype(np.int64)
            z = np.zeros(n, np.int64)
            vec.step_arrays(a_type, z.copy(), z.copy(), np.zeros((n, P.MAX_TGT), np.int64), z.copy())
            for k in KEYS:
                rows[k].append(arrays[k][can].copy())
            ctx.append(np.stack([np.full(int(can.sum()), st), tag[can], np.ones(int(can.sum()), np.int64)], 1))
        del vec
    return {k: np.concatenate(v) for k, v in rows.items()}, np.concatenate(ctx)


class RowSampler:
    """evalkit mask-hook slot: copies a random share of the live lanes' rows at every step
    (keep_select: and every Blind Select row of a live lane)."""

    def __init__(self, share, seed, keep_select=False):
        self.share, self.rng = share, np.random.default_rng(seed)
        self.keep_select = keep_select
        self.rows = {k: [] for k in KEYS}
        self.closed = None

    def __call__(self, arrays, _a, _b):
        ended = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        self.closed = ended.copy() if self.closed is None else (self.closed | ended)
        pick = self.rng.random(len(ended)) < self.share
        if self.keep_select:
            pick |= arrays["obs_f"][:, G + G_STATE] > 0.5
        keep = ~self.closed & pick
        if keep.any():
            for k in KEYS:
                self.rows[k].append(arrays[k][keep].copy())

    def take(self):
        out = {k: np.concatenate(v) if v else None for k, v in self.rows.items()}
        self.rows = {k: [] for k in KEYS}
        return out


def far_states(pol, stakes, n, first, threads, device, share, seed, keep_select=False, per_stake=None):
    """States of whole greedy games of the net at each stake. per_stake(stake, rows) -> anything: called
    after each stake with that stake's rows (then dropped); the default keeps and concatenates them."""
    smp = RowSampler(share, seed, keep_select)
    out = []
    for st in stakes:
        smp.closed = None
        E.refuse_stickered_offers = smp
        seeds = E.panel_seeds("SOLVE", n, first)
        E.run_panel(pol, seeds, device=device, stake=st, unlock="random", greedy=True, guard_moves=-1,
                    amp_dtype=torch.bfloat16 if device.type == "cuda" else None, threads=threads,
                    chunk=len(seeds), refuse_stickers=("whatif",), env_extra=E.eval_env_extra("", pol))
        rows = smp.take()
        out.append(rows if per_stake is None else per_stake(st, rows))
    if per_stake is None:
        return {k: np.concatenate([r[k] for r in out]) for k in KEYS}
    return out


class TypeTap:
    """Forward hooks: keeps the raw action-type logits of the last forward (type_head, plus the type
    skip connection when the net has one)."""

    def __init__(self, pol):
        self.out = None

        def head(_m, _i, o):
            self.out = o

        def skip(_m, _i, o):
            self.out = self.out + o

        self.h = [pol.type_head.register_forward_hook(head)]
        if getattr(pol, "has_type_skip", False):
            self.h.append(pol.type_skip.register_forward_hook(skip))


def fwd(pol, tap, rows, idx, device, actions=None, greedy=True):
    t = {k: torch.from_numpy(rows[k][idx]).to(device) for k in KEYS}
    o = pol.forward(P.obs_dict(t["obs_f"], t["obs_i"]), P.mask_dict(t["mask_b"], t["mask_i"]), actions=actions, greedy=greedy)
    tm = t["mask_b"][:, T:T + pol.n_types].bool()
    type_logp = F.log_softmax(tap.out.float().masked_fill(~tm, -1e9), -1)
    return o, type_logp


@torch.no_grad()
def old_outputs(pol, tap, rows, device, bs=1024):
    n = len(rows["obs_f"])
    tl, acts, val = [], [], []
    for i in range(0, n, bs):
        idx = np.arange(i, min(n, i + bs))
        o, type_logp = fwd(pol, tap, rows, idx, device)
        tl.append(type_logp.cpu())
        acts.append({k: o[k].cpu() for k in ACT_KEYS})
        val.append(o["value"].float().cpu())
    return torch.cat(tl), {k: torch.cat([a[k] for a in acts]) for k in acts[0]}, torch.cat(val)


# ---------------------------------------------------------------------------
# --adapter-only
# ---------------------------------------------------------------------------

def type_mask(pol, obs, masks):
    """The action-type mask the policy samples from (`BalatroPolicy._heads_static`, stage 1)."""
    if pol.obs_r5:
        obs, masks = pol._merge_r5(obs, masks)
    play_m, disc_m = pol._subset_masks_static(masks)
    tm = (masks["action_type_mask"][:, :pol.n_types] & pol.MODELED.unsqueeze(0)).clone()
    tm[:, A_PLAY] &= play_m.any(-1)
    tm[:, A_DISCARD] &= disc_m.any(-1)
    valid = tm.any(-1)
    return tm | (~valid.unsqueeze(-1) & pol.END_SHOP_COL)


class HeadTap:
    def __init__(self, pol):
        self.out = None
        self.h = pol.type_head.register_forward_hook(lambda _m, _i, o: setattr(self, "out", o))


@torch.no_grad()
def cache_rows(pol, htap, rows, device, bs=512, keep_actions=False):
    """Per row: global vector, old action-type logits type_head(trunk), effective type mask, the net's
    greedy action type (checked against the cached logits + the branch as it is now)."""
    n = len(rows["obs_f"])
    out = {"glob": [], "base": [], "tm": [], "a_type": []}
    acts = []
    for i in range(0, n, bs):
        t = {k: torch.from_numpy(rows[k][i:i + bs]).to(device) for k in KEYS}
        obs, masks = P.obs_dict(t["obs_f"], t["obs_i"]), P.mask_dict(t["mask_b"], t["mask_i"])
        o = pol.forward(obs, masks, greedy=True)
        base = htap.out.float()
        glob = obs["global"].float()          # the same strided view the policy reads
        tm = type_mask(pol, obs, masks)
        lg = base + pol.type_skip(glob)
        assert torch.equal(lg.masked_fill(~tm, NEG_INF).argmax(-1), o["a_type"]), "cached type logits disagree with the net"
        out["glob"].append(glob.cpu().clone())
        out["base"].append(base.cpu())
        out["tm"].append(tm.cpu())
        out["a_type"].append(o["a_type"].cpu())
        if keep_actions:
            acts.append({k: o[k].cpu() for k in ACT_KEYS})
    res = {k: torch.cat(v) for k, v in out.items()}
    if keep_actions:
        res["acts"] = {k: torch.cat([a[k] for a in acts]) for k in ACT_KEYS}
    return res


def cat_caches(cs):
    cs = [c for c in cs if c is not None and len(c["glob"])]
    return {k: torch.cat([c[k] for c in cs]) for k in ("glob", "base", "tm", "a_type")}


def sub(c, m):
    m = torch.as_tensor(m)
    return {k: v[m] for k, v in c.items() if k in ("glob", "base", "tm", "a_type")}


def type_logp(branch, c, device):
    lg = c["base"].to(device) + branch(c["glob"].to(device))
    return F.log_softmax(lg.masked_fill(~c["tm"].to(device), NEG_INF), -1)


def kl_old_new(lp_old, lp_new, tm):
    """KL(old || new) per row over the legal action types."""
    d = torch.where(tm, lp_old.exp() * (lp_old - lp_new), torch.zeros_like(lp_new))
    return d.sum(-1)


def far_ctx(rows, stake):
    """(stake, small-blind tag, in_first_place) of far rows: in_first_place = at the ante-1 Small Blind
    Select with skip and select legal."""
    of, mb = rows["obs_f"], rows["mask_b"]
    g = of[:, G:G + GLOBAL_LEN]
    place = ((g[:, G_STATE] > 0.5) & (g[:, G_ON_DECK] > 0.5) & (np.rint(g[:, G_ANTE] * 8.0) == 1)
             & (mb[:, T + A_SKIP] > 0) & (mb[:, T + A_SELECT] > 0))
    return np.stack([np.full(len(of), stake), _tag_small(of), place.astype(np.int64)], 1)


def adapter_main(a) -> int:
    t0 = time.time()
    device = torch.device(a.device)
    ctx_stakes = [int(x) for x in a.stakes.split(",")]
    tag = TAGS.index(a.tag)
    all_stakes = list(range(1, 9))
    pol = E.load_policy(a.ckpt, device, 5, type_skip=True)
    pol.eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    branch = pol.type_skip
    for p in branch.parameters():
        p.requires_grad_(True)
    print(f"type skip connection: {'from the checkpoint' if branch[2].weight.abs().any() else 'new (zero last layer)'}; "
          f"trained parameters {sum(p.numel() for p in branch.parameters()):,} of {sum(p.numel() for p in pol.parameters()):,}")
    w0 = {k: v.detach().clone() for k, v in pol.state_dict().items() if not k.startswith("type_skip.")}
    htap = HeadTap(pol)

    def first(n, first_seed):
        cs, xs = [], []
        for st in all_stakes:
            rows, cx = first_states(pol, [st], n, first_seed, a.threads, after_skip=True)
            cs.append(cache_rows(pol, htap, rows, device, bs=a.cache_bs))
            xs.append(cx)
        return cat_caches(cs), np.concatenate(xs)

    sh = a.seed_shift
    fit, fctx = first(a.n_first, 8000 + sh)
    held, hctx = first(a.n_first_held, 14000 + sh)
    print(f"  first states cached ({time.time() - t0:.0f}s)")

    def far(n, first_seed, seed, keep_full):
        def per(st, rows):
            if rows["obs_f"] is None:
                return None
            c = cache_rows(pol, htap, rows, device, bs=a.cache_bs, keep_actions=keep_full)
            c["ctx"] = torch.from_numpy(far_ctx(rows, st))
            if keep_full:
                c["rows"] = rows
            return c
        return far_states(pol, all_stakes, n, first_seed, a.threads, device, a.far_share, seed, keep_select=True, per_stake=per)

    far_fit = far(a.n_far, 20000 + sh, 1 + sh, False)
    print(f"  far states (fit) cached ({time.time() - t0:.0f}s)")
    far_held = far(a.n_far_held, 22000 + sh, 2 + sh, True)
    print(f"  far states (held out) cached ({time.time() - t0:.0f}s)")

    def in_ctx(cx, c):
        tmn = c["tm"].numpy()
        return (np.isin(cx[:, 0], ctx_stakes) & (cx[:, 1] == tag) & (cx[:, 2] == 0)
                & tmn[:, A_SKIP] & tmn[:, A_SELECT])

    def far_in_ctx(c):
        cx = c["ctx"].numpy()
        return np.isin(cx[:, 0], ctx_stakes) & (cx[:, 1] == tag) & (cx[:, 2] == 1)

    ff = cat_caches(far_fit)
    ff_in = np.concatenate([far_in_ctx(c) for c in far_fit if c is not None])
    far_out = sub(ff, ~ff_in)
    pos, posh = in_ctx(fctx, fit), in_ctx(hctx, held)
    P_, N_ = sub(fit, pos), sub(fit, ~pos)
    n_after = int((fctx[:, 2] == 1).sum())
    print(f"first states: {len(fctx):,} for the fit ({int(pos.sum())} in context; {n_after:,} of them right after a skip), "
          f"{len(hctx):,} held out ({int(posh.sum())}); far states: {len(ff['glob']):,} for the fit "
          f"({int(ff_in.sum())} in context, left out) / {sum(len(c['glob']) for c in far_held if c is not None):,} held out")
    if pos.sum() < 10:
        raise SystemExit("too few in-context states to fit")

    branch0 = copy.deepcopy(branch).requires_grad_(False)     # the branch as loaded (zero output if new)
    with torch.no_grad():
        old_near = type_logp(branch, N_, device)
        old_far = type_logp(branch, far_out, device)
        old_held = type_logp(branch, held, device)
    opt = torch.optim.Adam(branch.parameters(), lr=a.adapter_lr, weight_decay=0.0)
    rng = np.random.default_rng(0)
    n_far = len(far_out["glob"])
    tm_near, tm_far = N_["tm"].to(device), far_out["tm"].to(device)
    far_sel = (far_out["glob"][:, G_STATE] > 0.5).to(device)      # the Blind Select rows among the far states
    worst = lambda v: v.topk(min(a.worst_k, len(v))).values.mean()
    for it in range(a.adapter_steps):
        lp_p = type_logp(branch, P_, device)
        ce = -lp_p[:, A_SKIP].mean()
        klr_near = kl_old_new(old_near, type_logp(branch, N_, device), tm_near)
        kl_near = klr_near.mean() + worst(klr_near)
        if a.far_batch and a.far_batch < n_far:
            j = torch.from_numpy(rng.choice(n_far, a.far_batch, replace=False))
            klr_far = kl_old_new(old_far[j], type_logp(branch, sub(far_out, j), device), tm_far[j])
            sel = far_sel[j.to(device)]
        else:
            klr_far = kl_old_new(old_far, type_logp(branch, far_out, device), tm_far)
            sel = far_sel
        # the mean alone lets a few rows move a lot (new skips at later blinds, docs/TYPE_SKIP.md 7):
        # add the mean over the Blind Select rows and the mean of the worst rows
        kl_far = klr_far.mean() + worst(klr_far)
        kl_sel = klr_far[sel].mean() if bool(sel.any()) else klr_far.sum() * 0.0
        loss = ce + a.w_near * kl_near + a.w_far * kl_far + a.w_select * kl_sel
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % max(1, a.adapter_steps // 6) == 0 or it == a.adapter_steps - 1:
            print(f"  step {it:4d}  ce {ce.item():.4f}  kl near {kl_near.item():.6f}  kl far {kl_far.item():.6f}")
    for p in branch.parameters():
        p.requires_grad_(False)
    # nothing but the branch moved
    for k, v in pol.state_dict().items():
        if not k.startswith("type_skip."):
            assert torch.equal(v, w0[k]), k

    with torch.no_grad():
        new_held = type_logp(branch, held, device).cpu()
    old_held = old_held.cpu()
    ps_new, ps_old = new_held[:, A_SKIP].exp().numpy(), old_held[:, A_SKIP].exp().numpy()
    gs_new = (new_held.argmax(-1) == A_SKIP).numpy()
    old_g = (old_held.argmax(-1) == A_SKIP).numpy()
    first_only = hctx[:, 2] == 0
    print("held-out first states: share where the greedy action type is skip (mean p(skip)), new net | old net")
    for st in all_stakes:
        m_in = first_only & (hctx[:, 0] == st) & (hctx[:, 1] == tag)
        m_out = first_only & (hctx[:, 0] == st) & (hctx[:, 1] != tag)
        print(f"  stake {st}: {a.tag} n {int(m_in.sum()):4d}: {gs_new[m_in].mean():.3f} ({ps_new[m_in].mean():.3f}) | {old_g[m_in].mean():.3f} ({ps_old[m_in].mean():.3f})"
              f"    other tags n {int(m_out.sum()):4d}: {gs_new[m_out].mean():.4f} ({ps_new[m_out].mean():.4f}) | {old_g[m_out].mean():.4f} ({ps_old[m_out].mean():.4f})")

    def changes(name, lp_old, lp_new, tm, m):
        tmm = tm[m]
        d = torch.where(tmm, (lp_new[m] - lp_old[m]).abs(), torch.zeros_like(lp_new[m]))
        ch = (lp_new[m].argmax(-1) != lp_old[m].argmax(-1)).float()
        tos = ((lp_new[m].argmax(-1) == A_SKIP) & (lp_old[m].argmax(-1) != A_SKIP)).float()
        dp = torch.where(tmm, (lp_new[m].exp() - lp_old[m].exp()).abs(), torch.zeros_like(lp_new[m]))
        mx = float(d.max()) if d.numel() else 0.0
        print(f"  {name} (n {int(m.sum())}): greedy action type changed {ch.mean().item() if len(ch) else 0:.5f} "
              f"({int(ch.sum())} rows, {int(tos.sum())} of them to skip), max |change of a legal type log-prob| {mx:.4f} "
              f"(mean {float(d.sum() / max(int(tmm.sum()), 1)):.6f}), max |change of a type probability| "
              f"{float(dp.max()) if dp.numel() else 0.0:.5f}")
        return mx

    print("out of context, held out:")
    out_first = torch.from_numpy(~posh & first_only)
    out_after = torch.from_numpy(hctx[:, 2] == 1)
    changes("first states out of context (other tags / stakes)", old_held, new_held, held["tm"], out_first)
    changes("states right after a skip at the first state", old_held, new_held, held["tm"], out_after)
    in_held = torch.from_numpy(posh)
    print(f"  in context (n {int(in_held.sum())}): greedy skip {gs_new[posh].mean():.3f} (before {old_g[posh].mean():.3f}), "
          f"mean p(skip) {ps_new[posh].mean():.3f} (before {ps_old[posh].mean():.3f})")

    fh = cat_caches(far_held)
    fh_in = np.concatenate([far_in_ctx(c) for c in far_held if c is not None])
    with torch.no_grad():
        o_fh = type_logp(branch0, fh, device).cpu()
        n_fh = type_logp(branch, fh, device).cpu()
    changes("far states out of context", o_fh, n_fh, fh["tm"], torch.from_numpy(~fh_in))
    # where the out-of-context greedy changes are: (stake, place, tag on offer, old type -> new type)
    fh_ctx = np.concatenate([c["ctx"].numpy() for c in far_held if c is not None])
    gl = fh["glob"].numpy()
    moved = np.nonzero(~fh_in & (n_fh.argmax(-1) != o_fh.argmax(-1)).numpy())[0]
    if len(moved):
        from collections import Counter
        cnt = Counter()
        for i in moved:
            g = gl[i]
            ante = int(np.rint(g[G_ANTE] * 8.0))
            if g[G_STATE] > 0.5:
                small = g[G_ON_DECK] > 0.5
                big = g[G_ON_DECK + 1] > 0.5
                ts = g[G_TAG_SMALL:G_TAG_SMALL + 24] if small else g[G_TAG_BIG:G_TAG_BIG + 24]
                tg = TAGS[int(ts.argmax())] if (small or big) and ts.max() > 0.5 else "-"
                place = f"ante {ante} {'Small' if small else 'Big' if big else 'Boss'} Select, tag {tg}"
            else:
                place = f"ante {ante}, not a Blind Select"
            cnt[(int(fh_ctx[i, 0]), place, int(o_fh[i].argmax()), int(n_fh[i].argmax()))] += 1
        print("  where (stake, place, old type -> new type: rows):")
        for (st_, place, ty0, ty1), k in sorted(cnt.items()):
            print(f"    stake {st_}, {place}, {ty0} -> {ty1}: {k}")
    if fh_in.any():
        print(f"  far states in context (n {int(fh_in.sum())}): greedy skip {float((n_fh[fh_in].argmax(-1) == A_SKIP).float().mean()):.3f} "
              f"(before {float((o_fh[fh_in].argmax(-1) == A_SKIP).float().mean()):.3f})")
    # the existing line, from the patched net's real forward pass on the held-out far rows
    same_t = same_a = n_ok = 0
    cons = True
    for c in far_held:
        if c is None:
            continue
        rows, old = c["rows"], c["acts"]
        new = cache_rows(pol, htap, rows, device, bs=a.cache_bs, keep_actions=True)["acts"]
        ok = old["valid"].bool()
        st = (new["a_type"] == old["a_type"])[ok]
        sa = ((new["a_type"] == old["a_type"]) & (new["a_sub"] == old["a_sub"]) & (new["a_ptr"] == old["a_ptr"])
              & (new["a_tgt"] == old["a_tgt"]).all(-1))[ok]
        same_t += int(st.sum())
        same_a += int(sa.sum())
        n_ok += int(ok.sum())
        lg = c["base"] + branch(c["glob"].to(device)).cpu()
        cons &= bool(torch.equal(lg.masked_fill(~c["tm"], NEG_INF).argmax(-1), new["a_type"]))
    print(f"held-out far states (n {n_ok}): same greedy action type {same_t / max(n_ok, 1):.4f}, same full action {same_a / max(n_ok, 1):.4f}"
          f"   (real forward of the patched net; cached logits agree: {cons})")

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    pre = "_orig_mod." if any(k.startswith("_orig_mod.") for k in sd) else ""
    for k, v in pol.state_dict().items():
        if k.startswith("type_skip."):
            sd[pre + k] = v.detach().cpu().clone()
    if isinstance(ck, dict):
        ck["type_skip_patch"] = dict(stakes=ctx_stakes, tag=a.tag, n_first=a.n_first, n_far=a.n_far, seed_shift=a.seed_shift,
                                     steps=a.adapter_steps, lr=a.adapter_lr, w_near=a.w_near, w_far=a.w_far)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stakes", default="5,6,7,8", help="stakes of the context")
    ap.add_argument("--tag", default="investment")
    ap.add_argument("--n-first", type=int, default=3000, help="first states per stake (fit)")
    ap.add_argument("--n-first-held", type=int, default=1500, help="first states per stake (held out)")
    ap.add_argument("--n-far", type=int, default=300, help="whole games per stake for the far states")
    ap.add_argument("--n-far-held", type=int, default=100, help="whole games per stake for the held-out far states")
    ap.add_argument("--far-share", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--w-near", type=float, default=30.0)
    ap.add_argument("--w-far", type=float, default=30.0)
    ap.add_argument("--w-bc", type=float, default=1.0)
    ap.add_argument("--w-value", type=float, default=10.0)
    ap.add_argument("--adapter-only", action="store_true",
                    help="train only the type skip connection (added zero-initialised if absent); see the module doc")
    ap.add_argument("--adapter-steps", type=int, default=3000)
    ap.add_argument("--adapter-lr", type=float, default=1e-3)
    ap.add_argument("--far-batch", type=int, default=0, help="adapter: far rows per step (0 = all)")
    ap.add_argument("--w-select", type=float, default=300.0,
                    help="adapter: weight of the KL on the Blind Select rows of the far states")
    ap.add_argument("--worst-k", type=int, default=200,
                    help="adapter: the mean KL of the worst K anchor rows is added to each anchor term")
    ap.add_argument("--cache-bs", type=int, default=512,
                    help="adapter: rows per forward pass when caching (lower it to bound the RAM on a CPU)")
    ap.add_argument("--seed-shift", type=int, default=0,
                    help="adapter: added to every SOLVE seed start (8000 / 14000 / 20000 / 22000) and to the far-state "
                         "sampler seeds, for a rerun on other data")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    if a.adapter_only:
        return adapter_main(a)
    device = torch.device(a.device)
    ctx_stakes = [int(x) for x in a.stakes.split(",")]
    tag = TAGS.index(a.tag)
    all_stakes = list(range(1, 9))
    pol = E.load_policy(a.ckpt, device, 5)
    pol.eval()
    tap = TypeTap(pol)

    fit, fctx = first_states(pol, all_stakes, a.n_first, 8000, a.threads)
    held, hctx = first_states(pol, all_stakes, a.n_first_held, 14000, a.threads)
    far = far_states(pol, all_stakes, a.n_far, 20000, a.threads, device, a.far_share, 1)
    farh = far_states(pol, all_stakes, a.n_far_held, 22000, a.threads, device, a.far_share, 2)
    is_pos = lambda c, rows: (np.isin(c[:, 0], ctx_stakes) & (c[:, 1] == tag)
                              & (rows["mask_b"][:, T + A_SKIP] > 0) & (rows["mask_b"][:, T + A_SELECT] > 0))
    pos, posh = is_pos(fctx, fit), is_pos(hctx, held)
    print(f"first states: {len(fctx):,} for the fit ({int(pos.sum())} in context), {len(hctx):,} held out ({int(posh.sum())}); "
          f"far states: {len(far['obs_f']):,} / {len(farh['obs_f']):,}")

    old_first_tl, _, old_first_v = old_outputs(pol, tap, fit, device)
    old_far_tl, old_far_act, old_far_v = old_outputs(pol, tap, far, device)
    old_held_tl, _, _ = old_outputs(pol, tap, held, device)
    old_farh_tl, old_farh_act, _ = old_outputs(pol, tap, farh, device)

    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    rng = np.random.default_rng(0)
    pos_idx, near_idx = np.nonzero(pos)[0], np.nonzero(~pos)[0]
    n_far = len(far["obs_f"])
    for it in range(a.steps):
        ip = rng.choice(pos_idx, 64)
        inr = rng.choice(near_idx, 192)
        ifr = rng.choice(n_far, 256)
        i1 = np.concatenate([ip, inr])
        o1, tl1 = fwd(pol, tap, fit, i1, device)
        ce = -tl1[:64, A_SKIP].mean()
        o_tl = old_first_tl[inr].to(device)
        kl_near = (o_tl.exp() * (o_tl - tl1[64:])).sum(-1).mean()
        v1 = ((o1["value"].float() - old_first_v[i1].to(device)) ** 2).mean()
        acts = {k: v[ifr].to(device) for k, v in old_far_act.items()}
        o2, tl2 = fwd(pol, tap, far, ifr, device, actions=acts)
        o_tl2 = old_far_tl[ifr].to(device)
        kl_far = (o_tl2.exp() * (o_tl2 - tl2)).sum(-1).mean()
        ok = acts["valid"].bool()
        bc = -(o2["logp"].float()[ok]).mean()
        v2 = ((o2["value"].float() - old_far_v[ifr].to(device)) ** 2).mean()
        loss = ce + a.w_near * kl_near + a.w_far * kl_far + a.w_bc * bc + a.w_value * (v1 + v2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
        if it % 100 == 0 or it == a.steps - 1:
            print(f"  step {it:4d}  ce {ce.item():.4f}  kl near {kl_near.item():.5f}  kl far {kl_far.item():.5f}  "
                  f"bc {bc.item():.4f}  value {v1.item() + v2.item():.6f}")

    new_held_tl, _, _ = old_outputs(pol, tap, held, device)
    ps_new, ps_old = new_held_tl[:, A_SKIP].exp().numpy(), old_held_tl[:, A_SKIP].exp().numpy()
    gs_new = (new_held_tl.argmax(-1) == A_SKIP).numpy()
    print("held-out first states: share where the greedy action type is skip (mean p(skip)), new net | old net")
    for st in all_stakes:
        m_in = (hctx[:, 0] == st) & (hctx[:, 1] == tag)
        m_out = (hctx[:, 0] == st) & (hctx[:, 1] != tag)
        old_g = (old_held_tl.argmax(-1) == A_SKIP).numpy()
        print(f"  stake {st}: {a.tag} n {int(m_in.sum()):4d}: {gs_new[m_in].mean():.3f} ({ps_new[m_in].mean():.3f}) | {old_g[m_in].mean():.3f} ({ps_old[m_in].mean():.3f})"
              f"    other tags n {int(m_out.sum()):4d}: {gs_new[m_out].mean():.4f} ({ps_new[m_out].mean():.4f}) | {old_g[m_out].mean():.4f} ({ps_old[m_out].mean():.4f})")
    new_farh_tl, new_farh_act, _ = old_outputs(pol, tap, farh, device)
    ok = old_farh_act["valid"].bool()
    same_type = (new_farh_act["a_type"] == old_farh_act["a_type"])[ok].float().mean().item()
    same_all = ((new_farh_act["a_type"] == old_farh_act["a_type"]) & (new_farh_act["a_sub"] == old_farh_act["a_sub"])
                & (new_farh_act["a_ptr"] == old_farh_act["a_ptr"]) & (new_farh_act["a_tgt"] == old_farh_act["a_tgt"]).all(-1))[ok].float().mean().item()
    print(f"held-out far states (n {int(ok.sum())}): same greedy action type {same_type:.4f}, same full action {same_all:.4f}")

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    new = pol.state_dict()
    for k in sd:
        if k in new:
            sd[k] = new[k].detach().cpu().to(sd[k].dtype)
    torch.save(ck, a.out)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
