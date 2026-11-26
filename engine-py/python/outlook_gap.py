"""Is there an information gap between the net's value estimate and a scoring OUTLOOK? 

The idea: give the net the odds of its hands and "the amount of points it can get for now / the next
blinds". This script measures whether such outlook numbers, computed only from what the player sees, predict
what happens next better than the net's own value head already does. CPU only, no training.

1. COLLECT. Play panel games with the net, GREEDY (evalkit SOLVE panel, Red deck, random unlocks, the env keys of
   evalkit.eval_env_extra). Snapshot, without looking ahead:
     bs    the first decision of every Blind Select of antes 1..5 (one per (ante, blind on deck));
     shop  the first decision of every shop visit whose ante is 1..4 (the shop entered from RoundEval);
     buy   at every shop decision (antes 1..6) where the net BUYS a joker (action buy and the joker count rises):
           a snapshot just before the buy (`buy_pre`) and just after it (`buy_post`).
   Per position: the value head's estimate (fpack[:, 2] of the greedy forward at that state), ante, blind on
   deck, dollars, jokers, the net's action; at the end of the game: blinds cleared after the position, won.
2. OUTLOOK, static pass (no policy). For every position and k < K: restore the snapshot into fair world k
   (`vec.restore(.., world_seeds)` = `Game::determinize`: draw order and hidden future redrawn from what the
   player sees), then drive the game to the first hand of the coming blind with fixed actions: Shop -> end_shop,
   Blind Select -> select the blind on deck, an open pack before it -> skip_pack. At that first SelectingHand
   state read the observation's own preview: g_pv[1] = best log2(1+score)/16 over the previewed plays (the exact
   luck-free preview, best card order, the boss's effect included), g_pv[3] = the requirement (round chips are
   0), g_pv[13] = hands. Per redraw: B = best score, R = requirement, H = hands.
     out      = mean_k log10(B_k * H_k / R_k)         ("pace" outlook, 0 = the best first hand repeated H times
                                                       exactly meets the requirement)
     p_pace   = mean_k [B_k * H_k >= R_k]
     lb_q10/50/90 = quantiles of log10 B_k
   A redraw whose first hand shows no preview (face-down cards: The House, The Mark, The Fish) is left out; a
   position with none is imputed (kind x ante mean) and flagged.
3. OUTLOOK, round pass (policy, k < K_r). The same fair worlds, then the net plays the coming round GREEDILY:
     out_d    = mean_k log10(B'_k * H_k / R_k), B' = the best preview seen in the hand states up to and including
                the net's first play (i.e. after the discards the net chose before playing)
     p_mc     = fraction of the K_r fair worlds in which the net clears the coming blind (a rollout estimate,
                the reference for "the outlook of the current blind" computed by search)
   Sanity: the round pass's static numbers equal the static pass's for the same (position, k) (same world seed).
4. ANALYSIS (sklearn): per kind, logistic regressions cross-validated over GAMES (GroupKFold 5), targets
   y1 = the coming blind is cleared, y2 = at least two more blinds are cleared (a win counts as both),
   won = the run is won (the value head's own objective).
   Out-of-fold log-loss and AUC, paired bootstrap over games for the differences; partial correlation of the
   outlook with the outcome given the value (cubic in the value); by ante. Purchases: change in outlook against
   change in value. The independent check (docs/OUTLOOK_GAP.md) added value baselines that get a fair chance
   (`FLEX_MODELS`: spline logistic `Vx` and gradient boosting `G` on value, ante, blind, money, jokers), each
   outlook model compared with its own family's base, and the gain split by value half.

  python outlook_gap.py --ckpt model_650M.pt --stake 8 --games 300 --K 32 --K-roll 8 --out-dir D
  python outlook_gap.py --out-dir D --analyse
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ST_BS, ST_SH, ST_RE, ST_SHOP, ST_PACK, ST_OVER = range(6)   # spec.rs G_STATE one-hot order
A_SELECT, A_PLAY, A_BUY, A_SKIP_PACK, A_END_SHOP = 0, 2, 8, 13, 15
G_STATE, G_ON_DECK, G_JOKER_COUNT, G_HAND_LEVELS = 0, 6, 31, 57
PV_VALID, PV_BEST, PV_REMAINING, PV_HANDS, PV_DISCARDS = 0, 1, 3, 13, 14
SALT = 0x4F55_544C_4F4F_4B31                                 # "OUTLOOK1"
M64 = (1 << 64) - 1
LOG10_2 = np.log10(2.0)


def splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def world_seed(stake: int, pid: int, k: int) -> int:
    return splitmix(SALT ^ splitmix((stake << 40) + pid * 0x100000001B3 + k))


def lg16_to_log10(x: float) -> float:
    """g_pv columns store log2(1+v)/16 -> log10(v) (v >= 1 here)."""
    return float(np.log10(max(np.exp2(16.0 * float(x)) - 1.0, 1.0)))


# ---------------------------------------------------------------------------
# Policy (evalkit / luck_share static CPU path), returning the value too
# ---------------------------------------------------------------------------

class Actor:
    def __init__(self, ckpt: str, torch_threads: int):
        import torch
        import evalkit
        import packed as P
        from policy import IP_NTGT, IP_SUB, IP_PTR, IP_TGT, IP_TYPE, K_BUCKETS, MAX_TGT, \
            needy_count_np, pick_ext, pick_k, token_counts_np
        self.torch, self.P = torch, P
        self.pick_k, self.pick_ext = pick_k, pick_ext
        self.needy_count_np, self.token_counts_np = needy_count_np, token_counts_np
        self.cols = (IP_TYPE, IP_SUB, IP_PTR, IP_TGT, IP_NTGT, MAX_TGT)
        self.K_BUCKETS = K_BUCKETS
        torch.set_num_threads(max(1, torch_threads))
        self.pol = evalkit.load_policy(ckpt, torch.device("cpu"), 5)
        self.pol.eval()
        self.n_rows = 0
        self.t = 0.0

    def act(self, arrays: dict, idx: np.ndarray):
        """Greedy actions of rows `idx` -> ([len, 7] a_type, a_sub, a_ptr, tgt0..2, ntgt;  [len] value)."""
        torch, P = self.torch, self.P
        t0 = time.perf_counter()
        IP_TYPE, IP_SUB, IP_PTR, IP_TGT, IP_NTGT, MAX_TGT = self.cols
        of, oi = arrays["obs_f"][idx], arrays["obs_i"][idx]
        mb, mi = arrays["mask_b"][idx], arrays["mask_i"][idx]
        oh = P.obs_dict(of, oi)
        k = self.pick_k(int(self.token_counts_np(oh).max()), getattr(self.pol, "k_buckets", self.K_BUCKETS))
        t = {name: torch.from_numpy(np.ascontiguousarray(x)) for name, x in
             (("obs_f", of), ("obs_i", oi), ("mask_b", mb), ("mask_i", mi))}
        with torch.no_grad(), self.pol.with_ext(self.pick_ext(self.needy_count_np(oh), len(idx))):
            ipk, fpk = self.pol.act_packed(P.obs_dict(t["obs_f"], t["obs_i"]), P.mask_dict(t["mask_b"], t["mask_i"]),
                                           True, k_tokens=k)
        ip = ipk.numpy()
        out = np.empty((len(idx), 7), dtype=np.int64)
        out[:, 0] = ip[:, IP_TYPE]
        out[:, 1] = ip[:, IP_SUB]
        out[:, 2] = ip[:, IP_PTR]
        out[:, 3:6] = ip[:, IP_TGT:IP_TGT + MAX_TGT]
        out[:, 6] = ip[:, IP_NTGT]
        self.n_rows += len(idx)
        self.t += time.perf_counter() - t0
        return out, fpk.numpy()[:, 2].astype(np.float64)


def step_rows(vec, rows: np.ndarray) -> None:
    vec.step_arrays(np.ascontiguousarray(rows[:, 0]), np.ascontiguousarray(rows[:, 1]),
                    np.ascontiguousarray(rows[:, 2]), np.ascontiguousarray(rows[:, 3:6]),
                    np.ascontiguousarray(rows[:, 6]))


def idle_rows(n: int) -> np.ndarray:
    rows = np.full((n, 7), -1, dtype=np.int64)
    rows[:, 6] = 0
    return rows


# ---------------------------------------------------------------------------
# Phase 1: greedy games, positions
# ---------------------------------------------------------------------------

def collect(vec, arrays, actor, args, seeds, off, log):
    L = vec.num_envs
    gl, pv, jk = off["global"], off["g_pv"], off["jokers"]
    sig_sl = [(off["jokers"], 160), (off["deck_remaining"], 52), (off["deck_aux"], 19), (off["deck_mods"], 1040),
              (gl + G_HAND_LEVELS, 72), (gl + G_ON_DECK, 3), (gl + 17, 1)]
    positions, games = [], []
    t0, steps_total = time.time(), 0
    for c0 in range(0, len(seeds), L):
        cs = seeds[c0:c0 + L]
        n = len(cs)
        vec.reset_arrays(cs + [cs[0]] * (L - n))
        vec.set_hold(list(range(L)), True)
        active = np.zeros(L, dtype=bool)
        active[:n] = True
        steps = np.zeros(L, dtype=np.int64)
        cleared = np.zeros(L, dtype=np.int64)
        prev_state = np.full(L, -1)
        taken = [set() for _ in range(L)]
        pend_post: dict[int, dict] = {}                  # lane -> buy_pre position waiting for its post value
        last_sig = [None] * L
        sig_changes = np.zeros(L, dtype=np.int64)
        offhand_steps = np.zeros(L, dtype=np.int64)
        gpos: list[list[int]] = [[] for _ in range(L)]
        while active.any():
            idx = np.nonzero(active)[0]
            acts, val = actor.act(arrays, idx)
            state = arrays["obs_f"][:, gl:gl + 6].argmax(1)
            on_deck = arrays["obs_f"][:, gl + G_ON_DECK:gl + G_ON_DECK + 3].argmax(1)
            ante = vec.lane_progress()["ante"]
            jc = arrays["obs_f"][:, gl + G_JOKER_COUNT].copy()
            buy_lanes = []
            for j, i in enumerate(idx):
                i = int(i)
                if i in pend_post:                       # the state right after a joker purchase
                    pre = pend_post.pop(i)
                    p = dict(pid=len(positions), kind="buy_post", pair=pre["pid"], game=c0 + i, seed=cs[i],
                             handle=vec.snapshot(i), ante=int(ante[i]), on_deck=int(on_deck[i]), step=int(steps[i]),
                             cleared_before=int(cleared[i]), value=float(val[j]), net_action=int(acts[j, 0]),
                             state=int(state[i]))
                    pre["pair"] = p["pid"]
                    positions.append(p)
                    gpos[i].append(p["pid"])
                kind = None
                if state[i] == ST_BS and 1 <= ante[i] <= 5 and (int(ante[i]), int(on_deck[i])) not in taken[i]:
                    taken[i].add((int(ante[i]), int(on_deck[i])))
                    kind = "bs"
                elif state[i] == ST_SHOP and prev_state[i] == ST_RE and 1 <= ante[i] <= 4:
                    kind = "shop"
                if kind is not None:
                    info = vec.lane_info(i)
                    p = dict(pid=len(positions), kind=kind, game=c0 + i, seed=cs[i], handle=vec.snapshot(i),
                             ante=int(info["ante"]), round=int(info["round"]), on_deck=int(on_deck[i]),
                             step=int(steps[i]), dollars=float(info["dollars"]), n_jokers=int(info["n_jokers"]),
                             cleared_before=int(cleared[i]), value=float(val[j]), net_action=int(acts[j, 0]))
                    positions.append(p)
                    gpos[i].append(p["pid"])
                if state[i] == ST_SHOP and acts[j, 0] == A_BUY and 1 <= ante[i] <= 6:
                    buy_lanes.append((i, j))
                if state[i] in (ST_SHOP, ST_BS):         # cost model: outlook inputs changed since the last
                    # Shop / Blind Select state (jokers with their state, deck, hand levels, blind on deck, ante)
                    offhand_steps[i] += 1
                    h = hashlib.blake2b(b"".join(arrays["obs_f"][i, o:o + ln].tobytes() for o, ln in sig_sl),
                                        digest_size=8).digest()
                    if h != last_sig[i]:
                        sig_changes[i] += 1
                        last_sig[i] = h
            pre_snaps = {}
            for i, j in buy_lanes:
                info = vec.lane_info(i)
                pre_snaps[i] = (vec.snapshot(i), j, info)
            prev_state = np.where(active, state, prev_state)
            rows = idle_rows(L)
            rows[idx] = acts
            step_rows(vec, rows)
            steps += active
            steps_total += len(idx)
            cleared += (active & (arrays["blind_cleared"] > 0)).astype(np.int64)
            jc_after = arrays["obs_f"][:, gl + G_JOKER_COUNT]
            done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
            for i, (h, j, info) in pre_snaps.items():
                if jc_after[i] > jc[i] + 1e-6 and not done[i]:
                    p = dict(pid=len(positions), kind="buy_pre", game=c0 + i, seed=cs[i], handle=h,
                             ante=int(info["ante"]), round=int(info["round"]), on_deck=int(on_deck[i]),
                             step=int(steps[i]) - 1, dollars=float(info["dollars"]), n_jokers=int(info["n_jokers"]),
                             cleared_before=int(cleared[i]), value=float(val[j]), net_action=A_BUY, state=ST_SHOP)
                    positions.append(p)
                    gpos[i].append(p["pid"])
                    pend_post[i] = p
                else:
                    vec.free_snapshots([h])
            capped = active & ~done & (steps >= args.step_cap)
            for i in np.nonzero(active & (done | capped))[0]:
                i = int(i)
                reached = arrays["final_goal_reached" if "final_goal_reached" in arrays else "final_won"][i]
                won = int(bool(reached) and not capped[i])
                g = dict(game=c0 + i, seed=cs[i], won=won, final_ante=int(arrays["final_ante"][i]),
                         cleared=int(cleared[i]), steps=int(steps[i]), trunc=int(bool(capped[i])),
                         offhand_steps=int(offhand_steps[i]), sig_changes=int(sig_changes[i]))
                games.append(g)
                for pid in gpos[i]:
                    p = positions[pid]
                    p["after"] = int(cleared[i]) - p["cleared_before"]
                    p["won"] = won
                    p["final_ante"] = g["final_ante"]
                    p["y1"] = int(p["after"] >= 1 or won)
                    p["y2"] = int(p["after"] >= 2 or won)
                pend_post.pop(i, None)
            active &= ~(done | capped)
        log(f"[collect] games {c0 + n}/{len(seeds)}  positions {len(positions)}  "
            f"{steps_total / max(time.time() - t0, 1e-9):,.0f} steps/s")
    # a buy_pre whose game ended on the purchase step has no post: drop the pairing
    for p in positions:
        if p["kind"] == "buy_pre" and "pair" not in p:
            p["pair"] = -1
    return positions, games, dict(steps=steps_total, wall_s=time.time() - t0)


# ---------------------------------------------------------------------------
# Phase 2: outlook passes
# ---------------------------------------------------------------------------

def outlook_pass(vec, arrays, actor, jobs, pos_by_pid, off, stake, *, roll, step_cap, log, tag):
    """jobs: list of (pid, k). roll=False: static (fixed actions to the first hand of the coming blind).
    roll=True: then the net plays the round greedily. -> list of records."""
    L = vec.num_envs
    gl, pv = off["global"], off["g_pv"]
    vec.set_hold(list(range(L)), True)
    lane: list = [None] * L
    out = []
    qi = 0
    tm = dict(restore=0.0, step=0.0, py=0.0, policy=0.0, lane_steps=0, restores=0, iters=0)
    t0 = t_log = time.time()

    def assign(lanes):
        nonlocal qi
        ls, hs, ws = [], [], []
        for ln in lanes:
            if qi >= len(jobs):
                lane[ln] = None
                continue
            pid, k = jobs[qi]
            qi += 1
            lane[ln] = dict(pid=pid, k=k, steps=0, static=None, best_seen=-1.0, first_play=None, pre_steps=0)
            p = pos_by_pid[pid]
            # a purchase pair shares its fair worlds (common random numbers: the outlook change is the joker's,
            # not the redraws')
            wkey = p["pair"] if p["kind"] == "buy_post" and p.get("pair", -1) >= 0 else pid
            ls.append(int(ln)); hs.append(p["handle"]); ws.append(world_seed(stake, wkey, k))
        if ls:
            ta = time.perf_counter()
            vec.restore(ls, hs, ws)
            tm["restore"] += time.perf_counter() - ta
            tm["restores"] += len(ls)

    def finish(ln, **kw):
        j = lane[ln]
        rec = dict(pid=j["pid"], k=j["k"], pre_steps=j["pre_steps"])
        if j["static"] is not None:
            rec.update(j["static"])
        if roll:
            rec["first_play_lb"] = j["first_play"]
        rec.update(kw)
        out.append(rec)
        lane[ln] = None

    assign(range(L))
    while any(j is not None for j in lane):
        tp = time.perf_counter()
        tm["iters"] += 1
        state = arrays["obs_f"][:, gl:gl + 6].argmax(1)
        atm = arrays["mask_b"][:, 0:19]
        rows = idle_rows(L)
        pol = []
        freed = []
        for ln in range(L):
            j = lane[ln]
            if j is None:
                continue
            st = state[ln]
            if st == ST_SH:
                g = arrays["obs_f"][ln, pv:pv + 24]
                lb = lg16_to_log10(g[PV_BEST]) if g[PV_VALID] > 0.5 else -1.0
                if j["static"] is None:
                    j["static"] = dict(ok=int(g[PV_VALID] > 0.5), lb=lb, lr=lg16_to_log10(g[PV_REMAINING]),
                                       hands=int(round(float(g[PV_HANDS]) * 4)),
                                       discards=int(round(float(g[PV_DISCARDS]) * 4)))
                    if not roll:
                        finish(ln); freed.append(ln)
                        continue
                if lb > j["best_seen"]:
                    j["best_seen"] = lb
                if j["steps"] >= step_cap:
                    finish(ln, cleared=-1); freed.append(ln)
                    continue
                pol.append(ln)
            elif j["static"] is not None:                # left the hand during the rollout without a flag
                finish(ln, cleared=int(st in (ST_RE, ST_SHOP))); freed.append(ln)
            elif st == ST_SHOP and atm[ln, A_END_SHOP]:
                rows[ln, 0] = A_END_SHOP; j["pre_steps"] += 1
            elif st == ST_BS and atm[ln, A_SELECT]:
                rows[ln, 0] = A_SELECT; j["pre_steps"] += 1
            elif st == ST_PACK and atm[ln, A_SKIP_PACK]:
                rows[ln, 0] = A_SKIP_PACK; j["pre_steps"] += 1
            elif j["pre_steps"] > 12:
                finish(ln, bad=f"stuck in state {int(st)}"); freed.append(ln)
            else:
                finish(ln, bad=f"state {int(st)} with no scripted action"); freed.append(ln)
        tm["py"] += time.perf_counter() - tp
        if pol:
            ta = time.perf_counter()
            acts, _ = actor.act(arrays, np.array(pol))
            tm["policy"] += time.perf_counter() - ta
            for r, ln in enumerate(pol):
                rows[ln] = acts[r]
                j = lane[ln]
                if acts[r, 0] == A_PLAY and j["first_play"] is None:
                    j["first_play"] = j["best_seen"]
                j["steps"] += 1
        busy = [ln for ln in range(L) if lane[ln] is not None and (rows[ln, 0] >= 0)]
        if busy:
            # idle lanes (no job, or finished above) get the env's fallback action: harmless, never read
            ta = time.perf_counter()
            step_rows(vec, rows)
            tm["step"] += time.perf_counter() - ta
            tm["lane_steps"] += len(busy)
            if roll:
                done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
                for ln in pol:
                    if lane[ln] is None:
                        continue
                    if arrays["blind_cleared"][ln] > 0:
                        finish(ln, cleared=1); freed.append(ln)
                    elif done[ln]:
                        finish(ln, cleared=0); freed.append(ln)
        if freed:
            assign(freed)
        now = time.time()
        if now - t_log >= 30:
            dt = now - t0
            log(f"[{tag}] {len(out)}/{len(jobs)}  {len(out) / dt:,.1f} jobs/s  "
                f"ETA {(len(jobs) - len(out)) / max(len(out) / dt, 1e-9) / 60:.1f} min")
            t_log = now
    tm["wall"] = time.time() - t0
    tm["jobs"] = len(out)
    log(f"[{tag}] done: {len(out)} jobs in {tm['wall']:.0f}s; restore {tm['restore']:.2f}s ({tm['restores']}), "
        f"env step {tm['step']:.2f}s ({tm['iters']} iterations, {tm['lane_steps']} lane-steps), "
        f"policy {tm['policy']:.1f}s, python {tm['py']:.1f}s")
    return out, tm


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def features(positions: list[dict], static: list[dict], rolls: list[dict]) -> dict:
    """pid -> outlook features (aggregated over redraws)."""
    by_s: dict[int, list] = {}
    for r in static:
        by_s.setdefault(r["pid"], []).append(r)
    by_r: dict[int, list] = {}
    for r in rolls:
        by_r.setdefault(r["pid"], []).append(r)
    feats = {}
    for p in positions:
        f = dict(n_s=0, n_ok=0)
        rs = [r for r in by_s.get(p["pid"], []) if "bad" not in r and r.get("ok") is not None]
        ok = [r for r in rs if r["ok"]]
        f["n_s"], f["n_ok"] = len(rs), len(ok)
        if ok:
            lb = np.array([r["lb"] for r in ok])
            pace = np.array([r["lb"] + np.log10(max(r["hands"], 1)) - r["lr"] for r in ok])
            f.update(out=float(pace.mean()), out_sd=float(pace.std()), p_pace=float((pace >= 0).mean()),
                     p_one=float((lb >= np.array([r["lr"] for r in ok])).mean()),
                     lb_mean=float(lb.mean()), lb_q10=float(np.quantile(lb, 0.1)), lb_q50=float(np.quantile(lb, 0.5)),
                     lb_q90=float(np.quantile(lb, 0.9)), lr=float(np.mean([r["lr"] for r in ok])),
                     hands=float(np.mean([r["hands"] for r in ok])), discards=float(np.mean([r["discards"] for r in ok])))
        rr = [r for r in by_r.get(p["pid"], []) if "bad" not in r and r.get("cleared", -1) >= 0]
        if rr:
            f["n_r"] = len(rr)
            f["p_mc"] = float(np.mean([r["cleared"] for r in rr]))
            d = [r["first_play_lb"] + np.log10(max(r["hands"], 1)) - r["lr"] for r in rr
                 if r.get("first_play_lb") is not None and r["first_play_lb"] >= 0]
            if d:
                f["out_d"] = float(np.mean(d))
        feats[p["pid"]] = f
    return feats


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _design(rows, cols, impute):
    X = []
    for r in rows:
        x = []
        for c in cols:
            v = r.get(c)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                v = impute[c](r)
            x.append(v)
        X.append(x)
    return np.array(X, dtype=np.float64)


def cv_predict(X, y, groups, folds=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ug)
    fold_of = {g: i % folds for i, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        if te.sum() == 0:
            continue
        if len(np.unique(y[tr])) < 2:
            pred[te] = y[tr].mean()
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return np.clip(pred, 1e-6, 1 - 1e-6)


def cv_predict_lin(X, y, groups, folds=5, seed=0):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ug = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(ug)
    fold_of = {g: i % folds for i, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        if te.sum() == 0:
            continue
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


FLEX_BASE = ["v1", "ante", "on_deck", "lmoney", "njk"]


def flex_X(rows, extra, impute):
    """Independent check: value-alone baselines that are given a fair chance. Columns: the value, ante, blind
    on deck, log money, joker count, then the value x ante interactions (one slope per ante), then `extra`."""
    base = _design(rows, FLEX_BASE + list(extra), impute)
    v, ante = base[:, 0], base[:, 1]
    inter = np.column_stack([v * (ante == a) for a in range(1, 9)])
    return np.column_stack([base[:, :5], inter, base[:, 5:]])


def make_flex_logit(n_extra):
    """Logistic regression on a cubic spline of the value (quantile knots), one-hot ante and blind on deck,
    value x ante slopes, money, jokers (+ the extra columns, standardised)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
    ct = ColumnTransformer([
        ("spl", SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear"), [0]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [1, 2]),
        ("num", StandardScaler(), [3, 4] + list(range(5, 13 + n_extra))),
    ], sparse_threshold=0.0)
    return make_pipeline(ct, StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def make_gbm(_n_extra):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def cv_predict_model(X, y, groups, factory, folds=5, seed=0):
    """cv_predict with a model factory (same game folds as cv_predict for the same seed)."""
    ug = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(ug)
    fold_of = {g: i % folds for i, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        if te.sum() == 0:
            continue
        if len(np.unique(y[tr])) < 2:
            pred[te] = y[tr].mean()
            continue
        m = factory()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return np.clip(pred, 1e-6, 1 - 1e-6)


# (name, baseline name, model family, outlook columns)
FLEX_MODELS = [
    ("Vx", "Vx", "logit", []),
    ("Vx+O", "Vx", "logit", ["out", "p_pace"]),
    ("Vx+O+Od", "Vx", "logit", ["out", "p_pace", "out_d"]),
    ("Vx+MC", "Vx", "logit", ["p_mc"]),
    ("Vx+O+Od+MC", "Vx", "logit", ["out", "p_pace", "out_d", "p_mc"]),
    ("G", "G", "gbm", []),
    ("G+O+Od", "G", "gbm", ["out", "p_pace", "out_d"]),
    ("G+O+Od+MC", "G", "gbm", ["out", "p_pace", "out_d", "p_mc"]),
]


def r2(y, p):
    return float(1.0 - np.mean((y - p) ** 2) / np.var(y)) if np.var(y) > 0 else float("nan")


def logloss(y, p):
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def boot_groups(groups, B, rng):
    ug = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in ug}
    for _ in range(B):
        pick = rng.choice(ug, len(ug))
        yield np.concatenate([members[g] for g in pick])


def poly_v(v):
    return np.stack([v, v ** 2, v ** 3], 1)


def partial_corr(y, x, v, groups, B, rng):
    def pc(ix):
        Z = np.column_stack([np.ones(len(ix)), poly_v(v[ix])])
        ry = y[ix] - Z @ np.linalg.lstsq(Z, y[ix], rcond=None)[0]
        rx = x[ix] - Z @ np.linalg.lstsq(Z, x[ix], rcond=None)[0]
        if ry.std() == 0 or rx.std() == 0:
            return np.nan
        return float(np.corrcoef(ry, rx)[0, 1])
    pt = pc(np.arange(len(y)))
    bs = [pc(ix) for ix in boot_groups(groups, B, rng)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return pt, float(lo), float(hi)


MODELS = [
    ("V", ["v1", "v2", "v3"]),
    ("V+O", ["v1", "v2", "v3", "out", "p_pace"]),
    ("V+O+Od", ["v1", "v2", "v3", "out", "p_pace", "out_d"]),
    ("V+O+Od+MC", ["v1", "v2", "v3", "out", "p_pace", "out_d", "p_mc"]),
    ("O", ["out", "p_pace"]),
    ("O+Od+MC", ["out", "p_pace", "out_d", "p_mc"]),
    ("C", ["v1", "v2", "v3", "ante", "lmoney", "njk"]),
    ("C+O+Od", ["v1", "v2", "v3", "ante", "lmoney", "njk", "out", "p_pace", "out_d"]),
]


def analyse(positions, feats, B=1000, seed=0, log=print):
    rng = np.random.default_rng(seed)
    rows = []
    for p in positions:
        if "y1" not in p or p["kind"] not in ("bs", "shop"):
            continue
        f = feats.get(p["pid"], {})
        r = dict(pid=p["pid"], game=p["game"], kind=p["kind"], ante=p["ante"], y1=p["y1"], y2=p["y2"], won=p["won"],
                 v1=p["value"], v2=p["value"] ** 2, v3=p["value"] ** 3, lmoney=np.log1p(max(p.get("dollars", 0), 0)),
                 njk=p.get("n_jokers", 0), on_deck=p.get("on_deck", 0), missing=int(f.get("n_ok", 0) == 0))
        for c in ("out", "p_pace", "out_d", "p_mc", "out_sd", "lb_mean", "lr"):
            r[c] = f.get(c)
        rows.append(r)
    rep = dict(n_rows=len(rows))
    tables = {}
    by_pid_all = {p["pid"]: p for p in positions}
    for kind in ("bs", "shop"):
        R = [r for r in rows if r["kind"] == kind]
        if len(R) < 50:
            continue
        # imputation: kind x ante mean of the column (missing outlooks), global mean as the fallback
        impute = {}
        for c in ("out", "p_pace", "out_d", "p_mc"):
            by_a = {}
            for r in R:
                if r[c] is not None:
                    by_a.setdefault(r["ante"], []).append(r[c])
            allv = [r[c] for r in R if r[c] is not None]
            mean_all = float(np.mean(allv)) if allv else 0.0
            means = {a: float(np.mean(v)) for a, v in by_a.items()}
            impute[c] = (lambda means, mean_all: lambda r: means.get(r["ante"], mean_all))(means, mean_all)
        groups = np.array([r["game"] for r in R])
        antes = np.array([r["ante"] for r in R])
        miss = np.array([r["missing"] for r in R])
        v = np.array([r["v1"] for r in R])
        outc = _design(R, ["out"], impute)[:, 0]
        tk = {}
        for tgt in ("y1", "y2", "won"):              # won: the value head's own objective (independent check)
            y = np.array([r[tgt] for r in R], dtype=np.float64)
            preds = {name: cv_predict(_design(R, cols, impute), y, groups, seed=seed) for name, cols in MODELS}
            base = preds["V"]
            res = {}
            boots = list(boot_groups(groups, B, rng))
            for name in preds:
                p = preds[name]
                ll, au = logloss(y, p), auc(y, p)
                dll = [logloss(y[ix], p[ix]) - logloss(y[ix], base[ix]) for ix in boots]
                dau = [auc(y[ix], p[ix]) - auc(y[ix], base[ix]) for ix in boots]
                res[name] = dict(ll=ll, auc=au, dll=ll - logloss(y, base), dll_lo=float(np.percentile(dll, 2.5)),
                                 dll_hi=float(np.percentile(dll, 97.5)), dauc=au - auc(y, base),
                                 dauc_lo=float(np.nanpercentile(dau, 2.5)), dauc_hi=float(np.nanpercentile(dau, 97.5)))
            # independent check: the gains against value baselines that are given a fair chance (flexible in
            # the value, ante, blind on deck, money, jokers), each outlook model against ITS OWN family's base
            fpred = {}
            for name, _b, fam, extra in FLEX_MODELS:
                X = flex_X(R, extra, impute)
                fac = (lambda n=len(extra): make_flex_logit(n)) if fam == "logit" else (lambda: make_gbm(0))
                fpred[name] = cv_predict_model(X, y, groups, fac, seed=seed)
            fres = {}
            for name, bname, _f, _e in FLEX_MODELS:
                p, b = fpred[name], fpred[bname]
                dll = [logloss(y[ix], p[ix]) - logloss(y[ix], b[ix]) for ix in boots]
                dau = [auc(y[ix], p[ix]) - auc(y[ix], b[ix]) for ix in boots]
                fres[name] = dict(base=bname, ll=logloss(y, p), auc=auc(y, p), dll=logloss(y, p) - logloss(y, b),
                                  dll_lo=float(np.percentile(dll, 2.5)), dll_hi=float(np.percentile(dll, 97.5)),
                                  dauc=auc(y, p) - auc(y, b), dauc_lo=float(np.nanpercentile(dau, 2.5)),
                                  dauc_hi=float(np.nanpercentile(dau, 97.5)),
                                  dll_vs_V=logloss(y, p) - logloss(y, base))
            fby = []
            for a in sorted(set(antes.tolist())):
                ix = np.nonzero(antes == a)[0]
                if len(ix) < 30 or len(np.unique(y[ix])) < 2:
                    continue
                sub_b = [ix[b_] for b_ in boot_groups(groups[ix], B, rng)]
                d = dict(ante=a, n=len(ix), base=float(y[ix].mean()))
                for name, bname in (("Vx+O+Od", "Vx"), ("Vx+MC", "Vx")):
                    p, b = fpred[name], fpred[bname]
                    dl = [logloss(y[s], p[s]) - logloss(y[s], b[s]) for s in sub_b]
                    d[name] = dict(dll=logloss(y[ix], p[ix]) - logloss(y[ix], b[ix]),
                                   lo=float(np.percentile(dl, 2.5)), hi=float(np.percentile(dl, 97.5)),
                                   ll_base=logloss(y[ix], b[ix]))
                fby.append(d)
            # where the gain sits: the value split at its median within each ante
            hi = np.zeros(len(R), bool)
            for a in np.unique(antes):
                m = antes == a
                hi[m] = v[m] >= np.median(v[m])
            fhalf = []
            for lab, msk in (("top", hi), ("bottom", ~hi)):
                ix = np.nonzero(msk)[0]
                p, b = fpred["Vx+O+Od"], fpred["Vx"]
                dl = [logloss(y[ix][s], p[ix][s]) - logloss(y[ix][s], b[ix][s]) for s in boot_groups(groups[ix], B, rng)]
                fhalf.append(dict(half=lab, n=len(ix), rate=float(y[ix].mean()),
                                  won=float(np.mean([R[i]["won"] for i in ix])),
                                  dll=logloss(y[ix], p[ix]) - logloss(y[ix], b[ix]),
                                  lo=float(np.percentile(dl, 2.5)), hi=float(np.percentile(dl, 97.5))))
            # value + the outlooks vs value + context (ante, money, jokers) + outlooks
            pcs = {}
            for c in ("out", "p_pace", "out_d", "p_mc"):
                x = _design(R, [c], impute)[:, 0]
                pcs[c] = partial_corr(y, x, v, groups, B, rng)
            by_ante = []
            for a in sorted(set(antes.tolist())):
                ix = np.nonzero(antes == a)[0]
                if len(ix) < 30 or len(np.unique(y[ix])) < 2:
                    by_ante.append(dict(ante=a, n=len(ix), base=float(y[ix].mean()) if len(ix) else float("nan")))
                    continue
                g = groups[ix]
                sub_b = [ix[b] for b in boot_groups(g, B, rng)]
                d = {}
                for name in ("V+O", "V+O+Od", "V+O+Od+MC"):
                    p = preds[name]
                    dl = [logloss(y[b], p[b]) - logloss(y[b], base[b]) for b in sub_b]
                    d[name] = dict(dll=logloss(y[ix], p[ix]) - logloss(y[ix], base[ix]),
                                   lo=float(np.percentile(dl, 2.5)), hi=float(np.percentile(dl, 97.5)))
                pc = partial_corr(y[ix], outc[ix], v[ix], g, B, rng)
                by_ante.append(dict(ante=a, n=len(ix), base=float(y[ix].mean()), ll_V=logloss(y[ix], base[ix]),
                                    auc_V=auc(y[ix], base[ix]), auc_VO=auc(y[ix], preds["V+O"][ix]),
                                    auc_VOd=auc(y[ix], preds["V+O+Od"][ix]), d=d, pc_out=pc))
            tk[tgt] = dict(n=len(R), games=int(len(np.unique(groups))), base=float(y.mean()),
                           missing=int(miss.sum()), models=res, partial=pcs, by_ante=by_ante,
                           flex=fres, flex_by_ante=fby, flex_by_value_half=fhalf,
                           entropy=logloss(y, np.full(len(y), y.mean())))
        # number of blinds cleared after the position (linear, CV R^2 over games)
        y = np.array([float(p_["after"]) for p_ in (by_pid_all[r["pid"]] for r in R)])
        lin = {name: cv_predict_lin(_design(R, cols, impute), y, groups, seed=seed)
               for name, cols in MODELS if name in ("V", "V+O", "V+O+Od", "V+O+Od+MC", "O")}
        boots = list(boot_groups(groups, B, rng))
        tk["after"] = {name: dict(r2=r2(y, p), dr2=r2(y, p) - r2(y, lin["V"]),
                                  lo=float(np.percentile([r2(y[ix], p[ix]) - r2(y[ix], lin["V"][ix]) for ix in boots], 2.5)),
                                  hi=float(np.percentile([r2(y[ix], p[ix]) - r2(y[ix], lin["V"][ix]) for ix in boots], 97.5)))
                       for name, p in lin.items()}
        tables[kind] = tk
    rep["tables"] = tables
    return rep


def purchase_analysis(positions, feats, B=1000, seed=1):
    rng = np.random.default_rng(seed)
    by = {p["pid"]: p for p in positions}
    pairs = []
    for p in positions:
        if p["kind"] != "buy_pre" or p.get("pair", -1) < 0 or "y1" not in p:
            continue
        q = by[p["pair"]]
        fp, fq = feats.get(p["pid"], {}), feats.get(q["pid"], {})
        if fp.get("out") is None or fq.get("out") is None:
            continue
        pairs.append(dict(game=p["game"], ante=p["ante"], dv=q["value"] - p["value"], dout=fq["out"] - fp["out"],
                          dpp=fq["p_pace"] - fp["p_pace"], v_pre=p["value"], v_post=q["value"], out_post=fq["out"],
                          out_pre=fp["out"], y1=q["y1"], y2=q["y2"], won=q["won"]))
    if len(pairs) < 30:
        return dict(n=len(pairs))
    g = np.array([r["game"] for r in pairs])
    dv = np.array([r["dv"] for r in pairs])
    do = np.array([r["dout"] for r in pairs])
    from scipy.stats import spearmanr

    def corr(ix):
        return float(np.corrcoef(dv[ix], do[ix])[0, 1]), float(spearmanr(dv[ix], do[ix]).correlation)
    pt = corr(np.arange(len(pairs)))
    bs = np.array([corr(ix) for ix in boot_groups(g, B, rng)])
    out = dict(n=len(pairs), games=int(len(np.unique(g))), mean_dv=float(dv.mean()), mean_dout=float(do.mean()),
               frac_dout_pos=float((do > 0).mean()), frac_dv_pos=float((dv > 0).mean()),
               sd_dout=float(do.std()), sd_dv=float(dv.std()),
               pearson=pt[0], pearson_lo=float(np.percentile(bs[:, 0], 2.5)),
               pearson_hi=float(np.percentile(bs[:, 0], 97.5)),
               spearman=pt[1], spearman_lo=float(np.percentile(bs[:, 1], 2.5)),
               spearman_hi=float(np.percentile(bs[:, 1], 97.5)))
    # does the outlook change predict the outcome beyond the value after the purchase?
    for tgt in ("y1", "y2", "won"):
        y = np.array([r[tgt] for r in pairs], dtype=np.float64)
        vpost = np.array([r["v_post"] for r in pairs])
        X0 = poly_v(vpost)
        X1 = np.column_stack([X0, np.array([r["out_post"] for r in pairs]), do])
        p0, p1 = cv_predict(X0, y, g), cv_predict(X1, y, g)
        dl = [logloss(y[ix], p1[ix]) - logloss(y[ix], p0[ix]) for ix in boot_groups(g, B, rng)]
        pc = partial_corr(y, do, vpost, g, B, rng)
        out[tgt] = dict(base=float(y.mean()), ll_V=logloss(y, p0), ll_VO=logloss(y, p1),
                        dll=logloss(y, p1) - logloss(y, p0), lo=float(np.percentile(dl, 2.5)),
                        hi=float(np.percentile(dl, 97.5)), auc_V=auc(y, p0), auc_VO=auc(y, p1), pc_dout=pc)
    # the value change against the change of the deck's scoring: does a larger outlook gain come with a larger
    # value gain, binned
    qs = np.quantile(do, [0, 0.25, 0.5, 0.75, 1.0])
    bins = []
    for a, b in zip(qs[:-1], qs[1:]):
        ix = np.nonzero((do >= a) & (do <= b))[0]
        bins.append(dict(lo=float(a), hi=float(b), n=len(ix), mean_dout=float(do[ix].mean()),
                         mean_dv=float(dv[ix].mean()), y2=float(np.mean([pairs[i]["y2"] for i in ix]))))
    out["bins"] = bins
    return out


# ---------------------------------------------------------------------------

def fmt_tables(rep, pur, log):
    names = [m for m, _ in MODELS]
    for kind, tk in rep["tables"].items():
        if "after" in tk:
            log(f"\n== {kind} / blinds cleared after the position: CV R^2 " + ", ".join(
                f"{n} {d['r2']:.3f} (d {d['dr2']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}])"
                for n, d in tk["after"].items()))
        for tgt, d in tk.items():
            if tgt == "after":
                continue
            log(f"\n== {kind} / {tgt}: n {d['n']} positions, {d['games']} games, base rate {d['base']:.3f}, "
                f"outlook missing {d['missing']}")
            log("| model | log-loss | d log-loss vs V [95%] | AUC | d AUC vs V [95%] |")
            log("|---|---:|---:|---:|---:|")
            for n in names:
                m = d["models"][n]
                log(f"| {n} | {m['ll']:.4f} | {m['dll']:+.4f} [{m['dll_lo']:+.4f}, {m['dll_hi']:+.4f}] | "
                    f"{m['auc']:.3f} | {m['dauc']:+.3f} [{m['dauc_lo']:+.3f}, {m['dauc_hi']:+.3f}] |")
            if "flex" in d:
                log("independent check, flexible value baselines (Vx: spline logit of value + ante + blind + money "
                    "+ jokers + value x ante; G: gradient boosting on the same); d against its own base:")
                log("| model | base | log-loss | d log-loss [95%] | AUC | d AUC [95%] |")
                log("|---|---|---:|---:|---:|---:|")
                for n, m in d["flex"].items():
                    log(f"| {n} | {m['base']} | {m['ll']:.4f} | {m['dll']:+.4f} [{m['dll_lo']:+.4f}, "
                        f"{m['dll_hi']:+.4f}] | {m['auc']:.3f} | {m['dauc']:+.3f} [{m['dauc_lo']:+.3f}, "
                        f"{m['dauc_hi']:+.3f}] |")
                log("| ante | n | base | ll Vx | d ll Vx+O+Od [95%] | d ll Vx+MC [95%] |")
                log("|---|---:|---:|---:|---:|---:|")
                for a in d["flex_by_ante"]:
                    log(f"| {a['ante']} | {a['n']} | {a['base']:.3f} | {a['Vx+O+Od']['ll_base']:.4f} | " + " | ".join(
                        f"{a[n]['dll']:+.4f} [{a[n]['lo']:+.4f}, {a[n]['hi']:+.4f}]" for n in ("Vx+O+Od", "Vx+MC"))
                        + " |")
                log(f"base-rate log-loss {d['entropy']:.4f}, Vx explains {d['entropy'] - d['flex']['Vx']['ll']:.4f}; "
                    "Vx+O+Od by value half (median within ante): " + "; ".join(
                        f"{h['half']} n {h['n']} rate {h['rate']:.3f} win {h['won']:.3f} d ll {h['dll']:+.4f} "
                        f"[{h['lo']:+.4f}, {h['hi']:+.4f}]" for h in d["flex_by_value_half"]))
            log("partial correlation with the outcome given the value (cubic): " + ", ".join(
                f"{c} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" for c, x in d["partial"].items()))
            log("| ante | n | base | AUC V | AUC V+O | AUC V+O+Od | d ll V+O [95%] | d ll V+O+Od [95%] | "
                "d ll V+O+Od+MC [95%] | partial r(out) [95%] |")
            log("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for a in d["by_ante"]:
                if "d" not in a:
                    log(f"| {a['ante']} | {a['n']} | {a['base']:.3f} | - | - | - | - | - | - | - |")
                    continue
                dd = a["d"]
                log(f"| {a['ante']} | {a['n']} | {a['base']:.3f} | {a['auc_V']:.3f} | {a['auc_VO']:.3f} | "
                    f"{a['auc_VOd']:.3f} | " + " | ".join(
                        f"{dd[n]['dll']:+.4f} [{dd[n]['lo']:+.4f}, {dd[n]['hi']:+.4f}]"
                        for n in ("V+O", "V+O+Od", "V+O+Od+MC")) +
                    f" | {a['pc_out'][0]:+.3f} [{a['pc_out'][1]:+.3f}, {a['pc_out'][2]:+.3f}] |")
    if pur:
        log(f"\n== purchases: {json.dumps(pur, indent=None, default=float)}")


def write_jsonl(path: Path, recs) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--unlock", default="random")
    ap.add_argument("--panel", default="SOLVE")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--K", type=int, default=32, help="fair redraws per position, static pass")
    ap.add_argument("--K-roll", type=int, default=8, help="fair redraws per position played by the net (round pass)")
    ap.add_argument("--lanes", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--step-cap", type=int, default=4000)
    ap.add_argument("--round-cap", type=int, default=80)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(s: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if not args.analyse:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        t_all = time.time()
        import torch  # noqa: F401
        import balatro_env as be
        import evalkit
        try:
            from resguard import lower_priority
            lower_priority()
        except Exception:  # noqa: BLE001
            pass
        actor = Actor(args.ckpt, args.torch_threads)
        cfg = {"unlock_mode": args.unlock, "stake": args.stake, "deck": "red"}
        cfg.update(evalkit.eval_env_extra("", actor.pol) or {})
        log(f"env config {cfg}  ckpt {args.ckpt}  games {args.games}  K {args.K}  K_roll {args.K_roll}")
        packed = be.env_spec()["PACKED"]
        off = {k: v["offset"] for k, v in packed["obs_f"].items()}
        L = args.lanes
        vec = be.BalatroVecEnv(L, cfg, threads=args.threads)
        _host, arrays = actor.P.alloc_buffers(L, pin_memory=False)
        vec.bind_buffers(arrays)
        seeds = evalkit.panel_seeds(args.panel, args.games, args.first)
        positions, games, cst = collect(vec, arrays, actor, args, seeds, off, log)
        nk = {}
        for p in positions:
            nk[p["kind"]] = nk.get(p["kind"], 0) + 1
        log(f"[collect] {len(positions)} positions {nk}; {len(games)} games, won {sum(g['won'] for g in games)}; "
            f"{cst['wall_s']:.0f}s")
        write_jsonl(out / "games.jsonl", games)
        write_jsonl(out / "positions.jsonl", [{k: v for k, v in p.items() if k != "handle"} for p in positions])
        by_pid = {p["pid"]: p for p in positions}
        jobs_s = [(p["pid"], k) for p in positions for k in range(args.K)]
        stat, tm_s = outlook_pass(vec, arrays, actor, jobs_s, by_pid, off, args.stake, roll=False,
                                  step_cap=args.round_cap, log=log, tag="static")
        write_jsonl(out / "static.jsonl", stat)
        jobs_r = [(p["pid"], k) for p in positions if p["kind"] in ("bs", "shop") for k in range(args.K_roll)]
        rolls, tm_r = outlook_pass(vec, arrays, actor, jobs_r, by_pid, off, args.stake, roll=True,
                                   step_cap=args.round_cap, log=log, tag="round")
        write_jsonl(out / "rolls.jsonl", rolls)
        vec.clear_snapshots()
        # sanity: the round pass's static numbers equal the static pass's for the same (pid, k)
        sk = {(r["pid"], r["k"]): (r.get("ok"), r.get("lb"), r.get("lr"), r.get("hands")) for r in stat}
        same = sum(sk.get((r["pid"], r["k"])) == (r.get("ok"), r.get("lb"), r.get("lr"), r.get("hands"))
                   for r in rolls)
        summ = dict(ckpt=args.ckpt, env=cfg, stake=args.stake, games=args.games, K=args.K, K_roll=args.K_roll,
                    positions=nk, collect=cst, static_timing=tm_s, round_timing=tm_r,
                    sanity_round_static_equal=[same, len(rolls)],
                    static_bad=sum("bad" in r for r in stat), round_bad=sum("bad" in r for r in rolls),
                    round_capped=sum(r.get("cleared") == -1 for r in rolls),
                    games_summary=dict(n=len(games), won=sum(g["won"] for g in games),
                                       steps_mean=float(np.mean([g["steps"] for g in games])),
                                       offhand_steps_mean=float(np.mean([g["offhand_steps"] for g in games])),
                                       sig_changes_mean=float(np.mean([g["sig_changes"] for g in games]))),
                    wall_s=time.time() - t_all, policy_rows=actor.n_rows, policy_s=actor.t)
        (out / "summary.json").write_text(json.dumps(summ, indent=1))
        log(f"sanity: round-pass static numbers equal the static pass in {same}/{len(rolls)} redraws; "
            f"bad static {summ['static_bad']}, bad round {summ['round_bad']}, capped rounds {summ['round_capped']}")
    positions = read_jsonl(out / "positions.jsonl")
    stat = read_jsonl(out / "static.jsonl")
    rolls = read_jsonl(out / "rolls.jsonl")
    feats = features(positions, stat, rolls)
    rep = analyse(positions, feats, B=args.boot, log=log)
    pur = purchase_analysis(positions, feats, B=args.boot)
    summ = json.loads((out / "summary.json").read_text())
    summ["report"] = rep
    summ["purchases"] = pur
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    write_jsonl(out / "features.jsonl", [dict(pid=k, **v) for k, v in feats.items()])
    fmt_tables(rep, pur, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
