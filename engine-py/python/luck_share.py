"""How much of the outcome variance a critic faces is LUCK (docs/LUCK_SHARE.md).

The PPO critic V(s) sees only what the player sees, so the advantage of a decision carries the
variance of everything still to come: the policy's own future sampling AND the hidden future of the
game (deck order, shops, packs, bosses). A critic given the hidden future (an input-dependent baseline)
removes the second part. This script measures how large that part is.

1. Play games from panel seeds (evalkit SOLVE panel, Red deck, random unlocks, no endless) with
   SAMPLED actions (the policy's distribution, no move guard, as the trainer samples). Snapshot
   decision points chosen without looking ahead: the first decision of the first Blind Select of
   antes 1, 2, 3, 4, 6 (when reached), and one hand-selection state per game (the T-th hand-selection
   decision, T drawn uniformly in [0, --hand-tmax) from the seed before the game starts; no snapshot
   when the game has fewer).
2. From every snapshot: K continuations in the SAME world (exact restore) and K continuations each in
   its OWN fair world (restore with a world seed: the player's view is identical, the hidden future
   redrawn), all with independently sampled actions, to the end of the game. Per continuation: won,
   final ante, and (hand-selection snapshots) whether the current blind was cleared.
3. Per (kind, ante): E[Var_fair] (unbiased within-state variance across fair worlds, averaged over
   states: policy noise + luck), E[Var_same] (across same-world continuations: policy noise only),
   luck share = 1 - E[Var_same] / E[Var_fair], ratio E[Var_fair] / E[Var_same]; percentile bootstrap
   over states.

Sanity checks (printed, stored in summary.json):
  (a) GREEDY: K same-world continuations of one snapshot end identically (won, final ante, steps);
      the states are spread round-robin over the (kind, ante) cells.
  (b) after every restore (exact and fair) the lane's packed row (obs_f, obs_i, mask_b, mask_i)
      equals the row at the snapshot; differing fields are named.
  (c) GREEDY: the K fair worlds of one snapshot do not all end identically on most states.

CPU only. Outputs go to --out-dir (states.jsonl, rollouts.jsonl, summary.json).

  python luck_share.py --ckpt S8_150M.pt --stake 8 --games 200 --K 8 --out-dir D
  python luck_share.py --out-dir D --analyse          (re-analyse stored rows, numpy only)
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

ST_BLIND_SELECT, ST_SELECTING_HAND = 0, 1          # spec.rs G_STATE one-hot order
BS_ANTES = (1, 2, 3, 4, 6)
SALT_WORLD = 0x4C55_434B_5348_5231                 # "LUCKSHR1"
SALT_HAND = 0x4C55_434B_4841_4E44                  # "LUCKHAND"
M64 = (1 << 64) - 1
A_MOVE_J = 7


def splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def world_seed(stake: int, sid: int, k: int) -> int:
    return splitmix(SALT_WORLD ^ splitmix((stake << 40) + sid * 0x100000001B3 + k))


def hand_target(seed: str, stake: int, tmax: int) -> int:
    h = int.from_bytes(hashlib.blake2b(f"{SALT_HAND}:{stake}:{seed}".encode(), digest_size=8).digest(), "little")
    return h % tmax


# ---------------------------------------------------------------------------
# Policy on the active rows of a packed vec env (evalkit.run_panel's static path, CPU)
# ---------------------------------------------------------------------------

class Actor:
    def __init__(self, ckpt: str, torch_threads: int, amp: str):
        import torch
        import evalkit
        import packed as P
        from policy import IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE, K_BUCKETS, MAX_TGT, \
            needy_count_np, pick_ext, pick_k, token_counts_np
        self.torch, self.P, self.evalkit = torch, P, evalkit
        self.pick_k, self.pick_ext = pick_k, pick_ext
        self.needy_count_np, self.token_counts_np = needy_count_np, token_counts_np
        self.cols = (IP_TYPE, IP_SUB, IP_PTR, IP_TGT, IP_NTGT, MAX_TGT)
        self.K_BUCKETS = K_BUCKETS
        torch.set_num_threads(max(1, torch_threads))
        self.device = torch.device("cpu")
        self.pol = evalkit.load_policy(ckpt, self.device, 5)
        self.pol.eval()
        self.amp = torch.bfloat16 if amp == "bf16" else None

    def act(self, arrays: dict, idx: np.ndarray, greedy: bool) -> np.ndarray:
        """Actions of rows `idx` -> [len(idx), 7] (a_type, a_sub, a_ptr, tgt0..2, ntgt)."""
        torch, P = self.torch, self.P
        IP_TYPE, IP_SUB, IP_PTR, IP_TGT, IP_NTGT, MAX_TGT = self.cols
        of, oi = arrays["obs_f"][idx], arrays["obs_i"][idx]
        mb, mi = arrays["mask_b"][idx], arrays["mask_i"][idx]
        oh = P.obs_dict(of, oi)
        k = self.pick_k(int(self.token_counts_np(oh).max()), getattr(self.pol, "k_buckets", self.K_BUCKETS))
        t = {name: torch.from_numpy(np.ascontiguousarray(x)) for name, x in
             (("obs_f", of), ("obs_i", oi), ("mask_b", mb), ("mask_i", mi))}
        with torch.no_grad(), torch.autocast("cpu", dtype=self.amp or torch.bfloat16, enabled=self.amp is not None), \
                self.pol.with_ext(self.pick_ext(self.needy_count_np(oh), len(idx))):
            ipk, _ = self.pol.act_packed(P.obs_dict(t["obs_f"], t["obs_i"]), P.mask_dict(t["mask_b"], t["mask_i"]),
                                         greedy, k_tokens=k)
        ip = ipk.numpy()
        out = np.empty((len(idx), 7), dtype=np.int64)
        out[:, 0] = ip[:, IP_TYPE]
        out[:, 1] = ip[:, IP_SUB]
        out[:, 2] = ip[:, IP_PTR]
        out[:, 3:6] = ip[:, IP_TGT:IP_TGT + MAX_TGT]
        out[:, 6] = ip[:, IP_NTGT]
        return out


def step_rows(vec, rows: np.ndarray) -> None:
    vec.step_arrays(np.ascontiguousarray(rows[:, 0]), np.ascontiguousarray(rows[:, 1]),
                    np.ascontiguousarray(rows[:, 2]), np.ascontiguousarray(rows[:, 3:6]),
                    np.ascontiguousarray(rows[:, 6]))


def full_rows(n: int, idx: np.ndarray, acts: np.ndarray) -> np.ndarray:
    rows = np.full((n, 7), -1, dtype=np.int64)
    rows[:, 6] = 0
    rows[idx] = acts
    return rows


ROW_KEYS = ("obs_f", "obs_i", "mask_b", "mask_i")


def lane_row(arrays: dict, i: int) -> dict:
    return {k: arrays[k][i].copy() for k in ROW_KEYS}


def row_diff(arrays: dict, i: int, ref: dict, packed: dict) -> list[str]:
    """Names of the packed fields where lane i's row differs from `ref` ([] = identical)."""
    bad = []
    for k in ROW_KEYS:
        a, b = arrays[k][i], ref[k]
        if np.array_equal(a, b) or (a.dtype.kind == "f" and np.array_equal(a, b, equal_nan=True)):
            continue
        for name, fs in packed[k].items():
            sl = slice(fs["offset"], fs["offset"] + fs["len"])
            x, y = a[sl], b[sl]
            if not (np.array_equal(x, y) or (x.dtype.kind == "f" and np.array_equal(x, y, equal_nan=True))):
                bad.append(f"{k}.{name}")
    return bad


# ---------------------------------------------------------------------------
# Phase 1: play the panel, take snapshots
# ---------------------------------------------------------------------------

def collect(vec, arrays, actor, args, cfg_stake: int, seeds: list[str], gl_off: int, log):
    """-> list of state dicts (sid, handle, seed, kind, ante, ...) and the snapshot rows {sid: row}."""
    L = vec.num_envs
    states, rows_at = [], {}
    t0, steps_total = time.time(), 0
    for c0 in range(0, len(seeds), L):
        cs = seeds[c0:c0 + L]
        n = len(cs)
        vec.reset_arrays(cs + [cs[0]] * (L - n))
        vec.set_hold(list(range(L)), True)
        active = np.zeros(L, dtype=bool)
        active[:n] = True
        taken = [set() for _ in range(L)]
        hand_seen = np.zeros(L, dtype=np.int64)
        tgt = np.array([hand_target(s, cfg_stake, args.hand_tmax) for s in cs] + [-1] * (L - n))
        steps = np.zeros(L, dtype=np.int64)
        while active.any():
            state = arrays["obs_f"][:, gl_off:gl_off + 6].argmax(1)
            ante = vec.lane_progress()["ante"]
            for i in np.nonzero(active)[0]:
                kind = None
                if state[i] == ST_BLIND_SELECT and int(ante[i]) in BS_ANTES and int(ante[i]) not in taken[i]:
                    taken[i].add(int(ante[i]))
                    kind = "blind_select"
                elif state[i] == ST_SELECTING_HAND:
                    if hand_seen[i] == tgt[i]:
                        kind = "hand"
                    hand_seen[i] += 1
                if kind is None:
                    continue
                info = vec.lane_info(int(i))
                sid = len(states)
                states.append(dict(sid=sid, handle=vec.snapshot(int(i)), seed=cs[i], game=int(c0 + i), kind=kind,
                                   ante=int(info["ante"]), round=int(info["round"]), step=int(steps[i]),
                                   dollars=float(info["dollars"]), n_jokers=int(info["n_jokers"]),
                                   blind_states=info["blind_states"]))
                rows_at[sid] = lane_row(arrays, int(i))
            idx = np.nonzero(active)[0]
            acts = actor.act(arrays, idx, greedy=False)
            step_rows(vec, full_rows(L, idx, acts))
            steps += active
            steps_total += len(idx)
            done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
            active &= ~(done | (steps >= args.step_cap))
        log(f"[collect] games {c0 + n}/{len(seeds)}  states {len(states)}  "
            f"{steps_total / max(time.time() - t0, 1e-9):,.0f} steps/s  hand decisions/game in this chunk: "
            f"mean {hand_seen[:n].mean():.1f} median {np.median(hand_seen[:n]):.0f}")
    return states, rows_at, dict(steps=steps_total, wall_s=time.time() - t0)


# ---------------------------------------------------------------------------
# Phase 2: continuations
# ---------------------------------------------------------------------------

def rollouts(vec, arrays, actor, jobs, states_by_sid, rows_at, packed, stake, *, greedy, step_cap, deadline,
             log, tag, on_done=None):
    """jobs: list of (sid, mode, k), mode 'same' / 'fair'. -> (results list, restore check stats)."""
    L = vec.num_envs
    vec.set_hold(list(range(L)), True)
    lane_job: list = [None] * L
    steps = np.zeros(L, dtype=np.int64)
    cleared = np.zeros(L, dtype=np.int64)
    results = []
    chk = dict(restores=0, same=0, fair=0, mismatched=0, fields={})
    qi = 0
    t0 = t_log = time.time()
    n_steps = 0

    def assign(lanes):
        nonlocal qi
        ex_l, ex_h, fa_l, fa_h, fa_w = [], [], [], [], []
        for lane in lanes:
            if qi >= len(jobs) or (deadline and time.time() > deadline):
                lane_job[lane] = None
                continue
            sid, mode, k = jobs[qi]
            qi += 1
            lane_job[lane] = (sid, mode, k)
            steps[lane] = cleared[lane] = 0
            h = states_by_sid[sid]["handle"]
            if mode == "same":
                ex_l.append(int(lane)); ex_h.append(h)
            else:
                fa_l.append(int(lane)); fa_h.append(h); fa_w.append(world_seed(stake, sid, k))
        if ex_l:
            vec.restore(ex_l, ex_h)
        if fa_l:
            vec.restore(fa_l, fa_h, fa_w)
        for lane in ex_l + fa_l:
            sid, mode, _ = lane_job[lane]
            bad = row_diff(arrays, lane, rows_at[sid], packed)
            chk["restores"] += 1
            chk[mode] += 1
            if bad:
                chk["mismatched"] += 1
                for b in bad:
                    key = f"{mode}:{b}"
                    chk["fields"][key] = chk["fields"].get(key, 0) + 1

    assign(range(L))
    while any(j is not None for j in lane_job):
        active = np.array([j is not None for j in lane_job])
        idx = np.nonzero(active)[0]
        acts = actor.act(arrays, idx, greedy=greedy)
        step_rows(vec, full_rows(L, idx, acts))
        steps += active
        n_steps += len(idx)
        cleared |= (active & (arrays["blind_cleared"] > 0)).astype(np.int64)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        capped = active & ~done & (steps >= step_cap)
        fin = np.nonzero(active & (done | capped))[0]
        for lane in fin:
            sid, mode, k = lane_job[lane]
            reached = arrays["final_goal_reached" if "final_goal_reached" in arrays else "final_won"][lane]
            won = int(bool(reached) and not capped[lane])      # as evalkit.run_panel
            rec = dict(sid=sid, mode=mode, k=k, won=won, ante=int(arrays["final_ante"][lane]),
                       cleared=int(bool(cleared[lane]) or bool(won)), steps=int(steps[lane]),
                       trunc=int(bool(arrays["truncated"][lane]) or bool(capped[lane])))
            results.append(rec)
            if on_done is not None:
                on_done(rec)
        if len(fin):
            assign(fin)
        now = time.time()
        if now - t_log >= 30:
            dt = now - t0
            log(f"[{tag}] {len(results)}/{len(jobs)} continuations  {n_steps / dt:,.0f} steps/s  "
                f"{n_steps / max(len(results), 1):.0f} steps/continuation  "
                f"ETA {(len(jobs) - len(results)) / max(len(results) / dt, 1e-9) / 60:.1f} min")
            t_log = now
    dt = time.time() - t0
    log(f"[{tag}] done: {len(results)} continuations, {n_steps:,} steps in {dt:.0f}s ({n_steps / max(dt, 1e-9):,.0f}/s)")
    return results, chk, dict(steps=n_steps, wall_s=dt, jobs=len(results))


# ---------------------------------------------------------------------------
# Analysis (numpy only)
# ---------------------------------------------------------------------------

def per_state(states: list[dict], results: list[dict], K: int):
    """-> {sid: {'same': {metric: array}, 'fair': {...}}} for states with all K + K continuations."""
    by: dict[int, dict] = {}
    for r in results:
        by.setdefault(r["sid"], {"same": [], "fair": []})[r["mode"]].append(r)
    out = {}
    for s in states:
        d = by.get(s["sid"])
        if not d or len(d["same"]) < K or len(d["fair"]) < K:
            continue
        out[s["sid"]] = {m: {met: np.array([x[key] for x in sorted(d[m], key=lambda z: z["k"])[:K]], dtype=np.float64)
                             for met, key in (("win", "won"), ("ante", "ante"), ("cleared", "cleared"))}
                         for m in ("same", "fair")}
    return out


def cell_stats(ps: dict, sids: list[int], metric: str, B: int, rng: np.random.Generator) -> dict:
    vf = np.array([ps[s]["fair"][metric].var(ddof=1) for s in sids])
    vs = np.array([ps[s]["same"][metric].var(ddof=1) for s in sids])
    mf = np.array([ps[s]["fair"][metric].mean() for s in sids])
    ms = np.array([ps[s]["same"][metric].mean() for s in sids])
    n = len(sids)

    def stats(ix):
        a, b = vf[ix].mean(), vs[ix].mean()
        return np.array([mf[ix].mean(), ms[ix].mean(), a, b,
                         1.0 - b / a if a > 0 else np.nan, a / b if b > 0 else np.inf])

    point = stats(np.arange(n))
    boots = np.array([stats(rng.integers(0, n, n)) for _ in range(B)])
    with np.errstate(invalid="ignore"):
        lo = np.nanpercentile(np.where(np.isinf(boots), np.nan, boots), 2.5, axis=0)
        hi = np.nanpercentile(np.where(np.isinf(boots), np.nan, boots), 97.5, axis=0)
    ninf = int(np.isinf(boots[:, 5]).sum())
    if ninf > B * 0.025:                           # the upper ratio bound is unbounded
        hi[5] = np.inf
    names = ("mean_fair", "mean_same", "var_fair", "var_same", "luck_share", "ratio")
    return dict(n=n, **{k: float(point[j]) for j, k in enumerate(names)},
                **{k + "_lo": float(lo[j]) for j, k in enumerate(names)},
                **{k + "_hi": float(hi[j]) for j, k in enumerate(names)})


def cells(states: list[dict]):
    """(label, kind, predicate on state) of the report cells."""
    out = [(f"blind select, ante {a}", "blind_select", (lambda a: lambda s: s["kind"] == "blind_select"
                                                         and s["ante"] == a)(a)) for a in BS_ANTES]
    for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8)):
        out.append((f"hand selection, antes {lo}-{hi}", "hand",
                    (lambda lo, hi: lambda s: s["kind"] == "hand" and lo <= s["ante"] <= hi)(lo, hi)))
    out.append(("hand selection, all", "hand", lambda s: s["kind"] == "hand"))
    return out


def world_gap(states: list[dict], ps: dict, metric: str, kinds: tuple, B: int, rng: np.random.Generator) -> dict:
    """Consistency of the world sampling: mean over states of mean(same) - mean(fair) (0 in expectation when
    the fair world is a draw from the true posterior). Percentile bootstrap over GAMES: the states of one game
    share its real world, so they are not independent (a bootstrap over states is too narrow)."""
    ss = [s for s in states if s["sid"] in ps and s["kind"] in kinds]
    if not ss:
        return dict(n=0)
    g = np.array([ps[s["sid"]]["same"][metric].mean() - ps[s["sid"]]["fair"][metric].mean() for s in ss])
    games = np.array([s["game"] for s in ss])
    ug = np.unique(games)
    members = [np.nonzero(games == u)[0] for u in ug]
    boots = np.array([g[np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))])].mean()
                      for _ in range(B)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(n=len(ss), games=len(ug), gap=float(g.mean()), gap_lo=float(lo), gap_hi=float(hi))


def analyse(states: list[dict], results: list[dict], K: int, B: int = 2000, seed: int = 0) -> dict:
    ps = per_state(states, results, K)
    rng = np.random.default_rng(seed)
    rep = []
    for label, kind, pred in cells(states):
        sids = [s["sid"] for s in states if pred(s) and s["sid"] in ps]
        row = dict(cell=label, kind=kind, n=len(sids))
        if len(sids) >= 5:
            for metric in ("win", "ante") + (("cleared",) if kind == "hand" else ()):
                row[metric] = cell_stats(ps, sids, metric, B, rng)
        rep.append(row)
    # after the cells, so the cells' bootstrap draws are those of the version without this
    gaps = {m: world_gap(states, ps, m, kinds, B, rng)
            for m, kinds in (("win", ("blind_select", "hand")), ("ante", ("blind_select", "hand")),
                             ("cleared", ("hand",)))}
    trunc = sum(r["trunc"] for r in results)
    return dict(cells=rep, world_gap=gaps, n_states_complete=len(ps), n_states=len(states),
                n_continuations=len(results), truncated=trunc)


def fmt_ci(d: dict, k: str, f: str = "{:.3f}") -> str:
    v, lo, hi = d[k], d[k + "_lo"], d[k + "_hi"]
    fh = "inf" if np.isinf(hi) else f.format(hi)
    return f"{f.format(v)} [{f.format(lo)}, {fh}]"


def table(rep: dict) -> list[str]:
    lines = []
    for metric, title in (("win", "won (0/1)"), ("ante", "final ante"), ("cleared", "current blind cleared (0/1)")):
        lines.append(f"\n{title}\n")
        lines.append("| snapshot | states | mean (fair) | mean (same) | E[Var_fair] | E[Var_same] | luck share [95%] | "
                     "Var_fair / Var_same [95%] |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for c in rep["cells"]:
            d = c.get(metric)
            if d is None:
                if metric == "cleared" and c["kind"] != "hand":
                    continue
                lines.append(f"| {c['cell']} | {c['n']} | - | - | - | - | - | - |")
                continue
            f = "{:.3f}" if metric != "ante" else "{:.2f}"
            lines.append(f"| {c['cell']} | {d['n']} | {f.format(d['mean_fair'])} | {f.format(d['mean_same'])} | "
                         f"{d['var_fair']:.4f} | {d['var_same']:.4f} | {fmt_ci(d, 'luck_share')} | "
                         f"{fmt_ci(d, 'ratio', '{:.2f}')} |")
    gaps = rep.get("world_gap") or {}
    if gaps:
        lines.append("\nmean(same) - mean(fair) per state, bootstrap over games (0 expected)\n")
        for m, d in gaps.items():
            if d.get("n"):
                lines.append(f"  {m}: {d['gap']:+.4f} [{d['gap_lo']:+.4f}, {d['gap_hi']:+.4f}]  "
                             f"({d['n']} states, {d['games']} games)")
    return lines


# ---------------------------------------------------------------------------
# Sanity (a) and (c): greedy continuations
# ---------------------------------------------------------------------------

def sanity_pick(states: list[dict], n: int) -> list[int]:
    """`n` states round-robin over the (kind, ante) groups, earliest games first: the greedy checks then cover
    restores deep into a run (the first Blind Select states by sid are all ante 1 at step 0)."""
    groups: dict = {}
    for s in states:
        groups.setdefault((s["kind"], s["ante"]), []).append(s["sid"])
    order = [groups[k] for k in sorted(groups)]
    out, j = [], 0
    while len(out) < n and any(j < len(g) for g in order):
        for g in order:
            if j < len(g) and len(out) < n:
                out.append(g[j])
        j += 1
    return out


def sanity_greedy(results: list[dict]) -> dict:
    by: dict[int, dict] = {}
    for r in results:
        by.setdefault(r["sid"], {"same": [], "fair": []})[r["mode"]].append((r["won"], r["ante"], r["steps"], r["cleared"]))
    n = len(by)
    same_ident = sum(len(set(d["same"])) == 1 for d in by.values())
    fair_diff = sum(len(set(d["fair"])) > 1 for d in by.values())
    fair_diff_outcome = sum(len({x[:2] for x in d["fair"]}) > 1 for d in by.values())
    bad = [sid for sid, d in by.items() if len(set(d["same"])) != 1]
    return dict(states=n, same_identical=same_ident, same_not_identical_sids=bad,
                fair_differ_any=fair_diff, fair_differ_won_or_ante=fair_diff_outcome)


# ---------------------------------------------------------------------------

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
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--K", type=int, default=8, help="continuations per state per mode (same world / fair worlds)")
    ap.add_argument("--lanes", type=int, default=256)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--torch-threads", type=int, default=3)
    ap.add_argument("--amp", default="off", choices=["off", "bf16"])
    ap.add_argument("--hand-tmax", type=int, default=40,
                    help="the hand-selection snapshot is the T-th hand decision, T uniform in [0, hand-tmax)")
    ap.add_argument("--step-cap", type=int, default=4000)
    ap.add_argument("--sanity-states", type=int, default=24)
    ap.add_argument("--sanity-K", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop assigning continuations after this")
    ap.add_argument("--seed", type=int, default=1234, help="torch seed of the sampled actions")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--analyse", action="store_true", help="only re-analyse the stored rows")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(s: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if args.analyse:
        states = read_jsonl(out / "states.jsonl")
        results = read_jsonl(out / "rollouts.jsonl")
        summ = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
        rep = analyse(states, results, summ.get("K", args.K), args.boot)
        summ["report"] = rep
        (out / "summary.json").write_text(json.dumps(summ, indent=1))
        for line in table(rep):
            log(line)
        return 0

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    t_all = time.time()
    import torch
    import balatro_env as be
    import evalkit
    try:
        from resguard import lower_priority
        lower_priority()
    except Exception:  # noqa: BLE001
        pass
    torch.manual_seed(args.seed)
    actor = Actor(args.ckpt, args.torch_threads, args.amp)
    extra = evalkit.eval_env_extra("", actor.pol)            # obs_version 5 + auto_order, as evalkit
    cfg = {"unlock_mode": args.unlock, "stake": args.stake}
    cfg.update(extra or {})
    log(f"env config {cfg}  ckpt {args.ckpt}  K={args.K} games={args.games} lanes={args.lanes}")
    packed = be.env_spec()["PACKED"]
    gl_off = packed["obs_f"]["global"]["offset"]
    L = args.lanes
    vec = be.BalatroVecEnv(L, cfg, threads=args.threads)
    _host, arrays = actor.P.alloc_buffers(L, pin_memory=False)
    vec.bind_buffers(arrays)
    row_bytes = sum(arrays[k][0].nbytes for k in ROW_KEYS)
    log(f"packed row {row_bytes / 1024:.1f} KB")

    seeds = evalkit.panel_seeds(args.panel, args.games, args.first)
    states, rows_at, col_stats = collect(vec, arrays, actor, args, args.stake, seeds, gl_off, log)
    by_sid = {s["sid"]: s for s in states}
    write_jsonl(out / "states.jsonl", [{k: v for k, v in s.items() if k != "handle"} for s in states])
    nk = {}
    for s in states:
        key = f"{s['kind']}:{s['ante']}"
        nk[key] = nk.get(key, 0) + 1
    log(f"[collect] {len(states)} states: {dict(sorted(nk.items()))}  ({col_stats['wall_s']:.0f}s)")

    # sanity (a) / (c): greedy, states spread over the (kind, ante) groups
    san_sids = sanity_pick(states, args.sanity_states)
    san_cov: dict = {}
    for sid in san_sids:
        key = f"{by_sid[sid]['kind']}:{by_sid[sid]['ante']}"
        san_cov[key] = san_cov.get(key, 0) + 1
    log(f"[sanity] {len(san_sids)} states: {dict(sorted(san_cov.items()))}")
    san_jobs = [(sid, m, k) for sid in san_sids for m in ("same", "fair") for k in range(args.sanity_K)]
    san_res, san_chk, san_st = rollouts(vec, arrays, actor, san_jobs, by_sid, rows_at, packed, args.stake,
                                        greedy=True, step_cap=args.step_cap, deadline=0, log=log, tag="sanity")
    sg = sanity_greedy(san_res)
    write_jsonl(out / "sanity_rollouts.jsonl", san_res)

    # main: sampled continuations
    # game by game, so that a --max-minutes cut drops whole games (the last panel seeds), never the late
    # antes of every game
    jobs = [(s["sid"], m, k) for s in sorted(states, key=lambda s: (s["game"], s["sid"]))
            for m in ("same", "fair") for k in range(args.K)]
    deadline = time.time() + args.max_minutes * 60 if args.max_minutes else 0
    res_f = open(out / "rollouts.jsonl", "w")

    def on_done(rec):
        res_f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    results, chk, ro_st = rollouts(vec, arrays, actor, jobs, by_sid, rows_at, packed, args.stake, greedy=False,
                                   step_cap=args.step_cap, deadline=deadline, log=log, tag="rollouts",
                                   on_done=on_done)
    res_f.close()
    vec.clear_snapshots()

    # restore check (b) over every restore of both phases
    rb = dict(restores=san_chk["restores"] + chk["restores"], same=san_chk["same"] + chk["same"],
              fair=san_chk["fair"] + chk["fair"], mismatched=san_chk["mismatched"] + chk["mismatched"],
              fields={})
    for d in (san_chk["fields"], chk["fields"]):
        for k, v in d.items():
            rb["fields"][k] = rb["fields"].get(k, 0) + v

    rep = analyse(states, results, args.K, args.boot)
    wall = time.time() - t_all
    summ = dict(ckpt=args.ckpt, env=cfg, stake=args.stake, panel=args.panel, games=args.games, first=args.first,
                K=args.K, lanes=L, threads=args.threads, torch_threads=args.torch_threads, amp=args.amp,
                hand_tmax=args.hand_tmax, seed=args.seed, states_by_kind_ante=nk, collect=col_stats,
                sanity_run=san_st, rollouts_run=ro_st, wall_s=wall,
                sanity=dict(a_c_greedy=sg, a_c_states=san_cov, b_restore_rows=rb), report=rep)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))

    log(f"=== stake {args.stake}: {args.games} games, {len(states)} states, K={args.K}, wall {wall / 60:.1f} min ===")
    log(f"sanity (a) greedy same-world identical (won, ante, steps, cleared): {sg['same_identical']}/{sg['states']} "
        f"states" + (f"  NOT identical: {sg['same_not_identical_sids']}" if sg["same_not_identical_sids"] else ""))
    log(f"sanity (b) rows after restore equal the snapshot row: {rb['restores'] - rb['mismatched']}/{rb['restores']} "
        f"restores (exact {rb['same']}, fair {rb['fair']})" + (f"  differing fields: {rb['fields']}" if rb["fields"] else ""))
    log(f"sanity (c) greedy fair worlds differ (any of won/ante/steps/cleared): {sg['fair_differ_any']}/{sg['states']}"
        f" states; in won or final ante: {sg['fair_differ_won_or_ante']}/{sg['states']}")
    log(f"continuations {rep['n_continuations']}, truncated {rep['truncated']}, complete states "
        f"{rep['n_states_complete']}/{rep['n_states']}")
    for line in table(rep):
        log(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
