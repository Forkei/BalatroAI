"""CPU-only evaluation of the expert strategy program (ESP) on a seed panel.

Plays each seed once with the ESP alone through ``BalatroVecEnv.expert_actions``
(computed in parallel in Rust, always legal under the env masks) and writes one
row per seed in evalkit's CSV format, so the rows pair seed-by-seed with the
net's rows in ``benchmarks/baselines/``. No torch import (``evalkit`` imports
torch at module level, so its tiny row helpers are mirrored here).

Conditions equal the net's evaluation: obs_version 4, unlock_mode random, Red
deck, ``stake``; the ESP orders its jokers through the engine macro
(``auto_order``, on by default: the env's own option, measured -0.004 for the
net) and ``preview`` is off because the ESP never reads the observation (the
game dynamics are identical; it only skips the 218-row preview of the obs).

  python expert_eval.py --panel SOLVE --n 1000 --stake 1 --out rows.csv \
      --digests digests.txt --compare ../../benchmarks/baselines/run6c_white_s1_random_greedy_envv4_SOLVE0000-0999.csv
  python expert_eval.py --panel ESP --n 20 --check-rust rust_rows.csv   # same game on both paths

Hybrid use (net plays, expert answers some decision kinds): call
``vec.expert_actions(kinds=["shop"])``; lanes it does not answer have
``answered == 0`` and ``a_type == -1`` and keep the net's action.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import balatro_env as be

PANELS = {
    "SOLVE": lambda i: f"SOLVE{i:04d}",   # this project's continuity panel (report only)
    "ESP": lambda i: f"ESP{i:05d}",       # TUNE
    "ESH": lambda i: f"ESH{i:05d}",       # HOLD (acceptance only)
    "DEV": lambda i: f"DEV{i:05d}",
    "TST": lambda i: f"TST{i:05d}",
    "FIN": lambda i: f"FIN{i:05d}",
}
A_MOVE_J = 7
SPEC = be.env_spec()
_OI = SPEC["PACKED"]["obs_i"]
_GID_OFF = _OI["global_ids"]["offset"]
BLIND_KEYS = list(be.blind_keys())
RULES = be.expert_rule_names()


def panel_seeds(panel: str, n: int, first: int = 0) -> list[str]:
    return [PANELS[panel](i) for i in range(first, first + n)]


def run_panel(seeds, *, stake=1, unlock="random", params=None, kinds=None, threads=6,
              chunk=256, step_cap=4000, auto_order=True, preview=False, env_extra=None):
    """Play ``seeds`` with the ESP alone. Returns (rows, digests, stats)."""
    cfg = {"obs_version": 4, "unlock_mode": unlock, "stake": stake, "auto_order": auto_order,
           "preview": preview}
    if env_extra:
        cfg.update(env_extra)
    rows, digests = [], {}
    rule_total = np.zeros(len(RULES), dtype=np.int64)
    illegal = 0
    t0 = time.time()
    n_steps = 0
    for c0 in range(0, len(seeds), chunk):
        cs = list(seeds[c0:c0 + chunk])
        n = len(cs)
        vec = be.BalatroVecEnv(n, cfg, threads=threads)
        bufs = vec.buffers()
        vec.reset_arrays(cs)
        active = np.ones(n, dtype=np.uint8)
        blinds = np.zeros(n, dtype=np.int64)
        steps = np.zeros(n, dtype=np.int64)
        moves = np.zeros(n, dtype=np.int64)
        last_blind = np.zeros(n, dtype=np.int64)
        while active.any():
            cur = bufs["obs_i"][:, _GID_OFF + 1]
            last_blind = np.where(cur > 0, cur, last_blind)
            act = vec.expert_actions(params, kinds, active)
            illegal += int(act["illegal"].sum())
            a_type = act["a_type"]
            vec.step_arrays(a_type, act["a_sub"], act["a_ptr"], act["a_tgt"], act["a_ntgt"])
            n_steps += int(active.sum())
            steps += active
            moves += (active > 0) & (a_type == A_MOVE_J)
            blinds += (active > 0) & (bufs["blind_cleared"] > 0)
            done = (bufs["terminated"] > 0) | (bufs["truncated"] > 0)
            capped = (active > 0) & ~done & (steps >= step_cap)
            for i in np.nonzero((active > 0) & (done | capped))[0]:
                trunc = bool(bufs["truncated"][i]) or bool(capped[i])
                lb = int(last_blind[i])
                rows.append(dict(
                    seed=cs[i], won=int(bool(bufs["final_won"][i]) and not capped[i]),
                    final_ante=int(bufs["final_ante"][i]), blinds=int(blinds[i]),
                    steps=int(steps[i]), moves=int(moves[i]), truncated=int(trunc),
                    last_blind=BLIND_KEYS[lb - 1] if 0 < lb <= len(BLIND_KEYS) else ""))
                active[i] = 0
        vec.expert_actions(params, 0, active)   # flush: archives the last games
        for r in vec.expert_take_records():
            if r["seed"] in set(cs):
                digests[r["seed"]] = r
            for k, v in r["rules"].items():
                rule_total[RULES.index(k)] += v
    dt = time.time() - t0
    rows.sort(key=lambda r: r["seed"])
    stats = dict(wall_s=dt, env_steps=n_steps, games_per_s=len(rows) / max(dt, 1e-9),
                 games_per_s_per_core=len(rows) / max(dt * threads, 1e-9), illegal=illegal,
                 rules={RULES[i]: int(c) for i, c in enumerate(rule_total) if c})
    return rows, digests, stats


# ---- evalkit-format helpers (mirrors of evalkit.write_rows/read_rows/paired/summarize)
def write_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_rows(path):
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ("won", "final_ante", "blinds", "steps", "moves", "truncated"):
                if k in r and r[k] != "":
                    r[k] = int(r[k])
            out.append(r)
    return out


def summarize(rows):
    won = np.array([r["won"] for r in rows], dtype=np.float64)
    ante = np.array([r["final_ante"] for r in rows], dtype=np.float64)
    n = len(rows)
    p = float(won.mean()) if n else 0.0
    return dict(n=n, win=p, win_ci95=1.96 * (p * (1 - p) / max(n, 1)) ** 0.5,
                mean_ante=float(ante.mean()) if n else 0.0,
                truncated=int(sum(r["truncated"] for r in rows)),
                death_ante=np.bincount(ante[won == 0].astype(int), minlength=10).tolist() if n else [])


def paired(rows_a, rows_b):
    a = {r["seed"]: r for r in rows_a}
    b = {r["seed"]: r for r in rows_b}
    keys = sorted(set(a) & set(b))
    dw = np.array([b[k]["won"] - a[k]["won"] for k in keys], dtype=np.float64)
    da = np.array([b[k]["final_ante"] - a[k]["final_ante"] for k in keys], dtype=np.float64)
    n = len(keys)
    se = lambda x: float(x.std(ddof=1) / n ** 0.5) if n > 1 else float("nan")  # noqa: E731
    return dict(n=n, d_win=float(dw.mean()), d_win_ci95=1.96 * se(dw), d_ante=float(da.mean()),
                d_ante_ci95=1.96 * se(da), a_loss_b_win=int((dw > 0).sum()), a_win_b_loss=int((dw < 0).sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="SOLVE", choices=list(PANELS))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--params", default="", help="Name = value file (see be.expert_param_specs())")
    ap.add_argument("--kinds", default="", help="comma list: blind,hand,shop,pack,cashout,consumable,order (default all)")
    ap.add_argument("--auto-order", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--digests", default="")
    ap.add_argument("--compare", default="", help="rows csv to compare against (paired)")
    ap.add_argument("--check-rust", default="", help="rows csv of examples/esp_panel on the same seeds: must be identical")
    args = ap.parse_args()

    kinds = [k for k in args.kinds.split(",") if k] or None
    params = args.params or None
    seeds = panel_seeds(args.panel, args.n, args.first)
    rows, digests, st = run_panel(seeds, stake=args.stake, params=params, kinds=kinds,
                                  threads=args.threads, chunk=args.chunk, auto_order=bool(args.auto_order))
    s = summarize(rows)
    print(f"ESP {args.panel}[{args.first}:{args.first + args.n}] stake={args.stake}")
    print(f"  win {s['win']:.4f} +/- {s['win_ci95']:.4f}  ante {s['mean_ante']:.3f}  truncated {s['truncated']}")
    print(f"  death-ante (losses): {s['death_ante']}")
    print(f"  {st['games_per_s']:.2f} games/s ({args.threads} threads) = {st['games_per_s_per_core']:.2f} games/s/core, "
          f"{st['env_steps']:,} steps, illegal expert actions: {st['illegal']}")
    if args.out:
        write_rows(rows, args.out)
    if args.digests:
        with open(args.digests, "w") as f:
            for r in rows:
                if not r["won"] and r["seed"] in digests:
                    f.write(f"{r['seed']} {digests[r['seed']]['digest']}\n")
    if args.compare:
        c = paired(read_rows(args.compare), rows)
        print(f"  paired vs {Path(args.compare).name} (n={c['n']}): d_win {c['d_win']:+.4f} +/- {c['d_win_ci95']:.4f}  "
              f"d_ante {c['d_ante']:+.3f} +/- {c['d_ante_ci95']:.3f}  flips +{c['a_loss_b_win']}/-{c['a_win_b_loss']}")
    if args.check_rust:
        other = {r["seed"]: r for r in read_rows(args.check_rust)}
        bad = [r["seed"] for r in rows if r["seed"] in other and any(
            r[k] != other[r["seed"]][k] for k in ("won", "final_ante", "blinds", "steps", "moves", "truncated"))]
        print(f"  python vs rust path: {len(rows) - len(bad)}/{len(rows)} identical games" + (f"  DIFFERENT: {bad[:5]}" if bad else ""))
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
