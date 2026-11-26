"""Mask audit: forbid one kind of action in a context and pair the result with the net's own play.

The companion of skip_study.py (the development log 29.8) for moves the net DOES make: each rule masks
action types where its condition holds (the net picks among what is left), the panel is played
with and without the rule on the same seeds, and the paired difference in win rate says whether
the net's own use of that action in that context helps or hurts under its own continuation.
A rule reads only the observation. Uses evalkit's per-step mask hook; evalkit is unchanged.

Rules (name:args):
  nosell:N        no joker sale while ante <= N
  noreroll:N      no shop reroll while ante <= N
  nopack:N        no pack opening while ante <= N
  bank:X:LO:HI    at antes LO..HI no buy / buy-and-use / reroll / pack while dollars <= X
  nouse:N         no consumable use while ante <= N
  nosellc:N       no consumable sale while ante <= N
  forcebuy:KIND:N force rule, once per game: at the first shop decision (ante <= N) where an item of
                  KIND (joker / voucher) can be bought, the net must buy it (lowest such slot); the
                  result is also split by the item bought

Usage:
  python mask_audit.py --ckpt NET.pt --stake 8 --n 4000 --rules nosell:3,noreroll:1,bank:5:1:3 --out DIR
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as E  # noqa: E402

G = E._OF["global"]["offset"]
T = E._TYPE_OFF
G_ANTE, G_DOLLARS, G_STATE_SHOP = 17, 21, 3
SHOP_F, SHOP_ID, SHOP_M, SHOP_BU = E._OF["shop"], E._OI["shop_id"], E._MB["shop_mask"], E._MB["shop_buy_and_use_mask"]
KIND_COL = {"joker": 1, "consumable": 2, "voucher": 4}      # S_KIND one-hot starts at column 1
CATALOG = list(E.be.catalog_keys())
A = {n: i for i, n in enumerate(E.ACTION_NAMES)}


def parse_rule(text):
    name, *args = text.split(":")
    args = [float(x) for x in args]
    if name == "nosell":
        return lambda ante, dol: ante <= args[0], [A["sell_joker"]]
    if name == "noreroll":
        return lambda ante, dol: ante <= args[0], [A["reroll"]]
    if name == "nopack":
        return lambda ante, dol: ante <= args[0], [A["open_pack"]]
    if name == "nouse":
        return lambda ante, dol: ante <= args[0], [A["use_consumable"]]
    if name == "nosellc":
        return lambda ante, dol: ante <= args[0], [A["sell_consumable"]]
    if name == "bank":
        x, lo, hi = args
        return (lambda ante, dol: (ante >= lo) & (ante <= hi) & (dol <= x),
                [A["buy"], A["buy_and_use"], A["reroll"], A["open_pack"]])
    raise ValueError(f"unknown rule {text!r}")


class Rule:
    def __init__(self, text):
        self.text = text
        self.force = text.startswith("forcebuy")
        if self.force:
            _, kind, amax = text.split(":")
            self.kind_col, self.amax = KIND_COL[kind], float(amax)
            self.item = {}     # lane -> catalog id of the item it was made to buy
        else:
            self.cond, self.types = parse_rule(text)
        self.closed = None
        self.bound = None      # per lane: steps where the rule removed a legal action type

    def force_buy(self, arrays, g, ante):
        of, oi, mb = arrays["obs_f"], arrays["obs_i"], arrays["mask_b"]
        n = len(ante)
        shop = of[:, SHOP_F["offset"]:SHOP_F["offset"] + SHOP_F["len"]].reshape(n, 9, 14)
        ids = oi[:, SHOP_ID["offset"]:SHOP_ID["offset"] + 9]
        sm = mb[:, SHOP_M["offset"]:SHOP_M["offset"] + 9]
        ok = (shop[:, :, 0] > 0.5) & (shop[:, :, self.kind_col] > 0.5) & (sm > 0)
        can = (g[:, G_STATE_SHOP] > 0.5) & (ante <= self.amax) & ok.any(1) & (mb[:, T + A["buy"]] > 0) & ~self.closed & (self.bound == 0)
        for i in np.nonzero(can)[0]:
            slot = int(np.argmax(ok[i]))
            mb[i, T:T + len(A)] = 0
            mb[i, T + A["buy"]] = 1
            sm[i, :] = 0
            sm[i, slot] = 1
            self.item[int(i)] = int(ids[i, slot])
            self.bound[i] = 1

    def __call__(self, arrays, _a, _b):
        of, mb = arrays["obs_f"], arrays["mask_b"]
        ended = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        if self.closed is None:
            self.closed, self.bound = ended.copy(), np.zeros(len(ended), dtype=np.int64)
        else:
            self.closed |= ended
        g = of[:, G:G + 359]
        ante = np.rint(g[:, G_ANTE] * 8.0)
        if self.force:
            self.force_buy(arrays, g, ante)
            return
        v = g[:, G_DOLLARS].astype(np.float64)
        dol = np.sign(v) * (np.exp2(np.abs(v)) - 1.0)
        want = self.cond(ante, dol)
        hit = np.zeros(len(ended), dtype=bool)
        for t in self.types:
            col = mb[:, T + t]
            hit |= want & (col > 0)
            col[want] = 0
        self.bound += hit & ~self.closed


def play(pol, seeds, args, rule, device):
    if rule is None:
        return E.run_panel(pol, seeds, device=device, stake=args.stake, unlock="random", greedy=True, guard_moves=-1,
                           amp_dtype=torch.bfloat16 if args.amp == "bf16" else None, threads=args.threads,
                           chunk=len(seeds), env_extra=E.eval_env_extra("", pol))[0]
    E.refuse_stickered_offers = rule
    return E.run_panel(pol, seeds, device=device, stake=args.stake, unlock="random", greedy=True, guard_moves=-1,
                       amp_dtype=torch.bfloat16 if args.amp == "bf16" else None, threads=args.threads,
                       chunk=len(seeds), refuse_stickers=("mask-audit",), env_extra=E.eval_env_extra("", pol))[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--rules", required=True, help="comma list of rules, each played as its own paired run")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--amp", default="bf16", choices=["off", "bf16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="", help="rows csv of the net's own play on the same seeds")
    ap.add_argument("--min-n", type=int, default=40, help="forcebuy: smallest item count to print")
    ap.add_argument("--chunk", type=int, default=6000, help="games played at once")
    args = ap.parse_args()
    device = torch.device(args.device)
    pol = E.load_policy(args.ckpt, device, 5)
    seeds = E.panel_seeds("SOLVE", args.n, args.first)
    os.makedirs(args.out, exist_ok=True)
    won = lambda r: 1.0 if str(r["won"]).lower() in ("1", "true", "1.0") else 0.0
    CH = args.chunk

    def play_all(text):
        rows, bound, item = [], [], {}
        for c0 in range(0, len(seeds), CH):
            part = seeds[c0:c0 + CH]
            rule = Rule(text) if text else None
            r = play(pol, part, args, rule, device)
            by = {x["seed"]: x for x in r}
            rows += [by[sd] for sd in part]
            if rule is not None:
                bound += list(rule.bound)
                if rule.force:
                    item.update({c0 + k: v for k, v in rule.item.items()})
        return rows, bound, item

    def ci(v):
        if len(v) < 2:
            return float("nan"), float("nan")
        m = sum(v) / len(v)
        return m, 1.96 * math.sqrt(sum((y - m) ** 2 for y in v) / (len(v) - 1) / len(v))

    if args.base:
        base = E.read_rows(args.base)
    else:
        base, _, _ = play_all("")
        E.write_rows(base, os.path.join(args.out, f"base_s{args.stake}_n{args.n}_f{args.first}.csv"))
    b = {r["seed"]: (won(r), float(r["final_ante"])) for r in base}
    print(f"{Path(args.ckpt).name} stake {args.stake} n {len(seeds)}: own play wins {sum(b[sd][0] for sd in seeds) / len(seeds):.4f}")
    print("  rule              games bound   win with rule   d_win +/- (all games)   d_win +/- (bound games)   d_ante")
    for text in args.rules.split(","):
        rows, bound, item = play_all(text)
        E.write_rows(rows, os.path.join(args.out, f"rule_{text.replace(':', '-')}_s{args.stake}_f{args.first}.csv"))
        d = [won(r) - b[sd][0] for r, sd in zip(rows, seeds)]
        da = [float(r["final_ante"]) - b[sd][1] for r, sd in zip(rows, seeds)]
        db = [x for x, k in zip(d, bound) if k > 0]
        if item:
            per = {}
            for i, k in item.items():
                per.setdefault(k, []).append((d[i], b[seeds[i]][0], won(rows[i])))
            print(f"  {text}: by item bought (n >= {args.min_n}):  item  n  own play -> forced  d_win +/-")
            for k, v in sorted(per.items(), key=lambda kv: -sum(x[0] for x in kv[1]) / len(kv[1])):
                if len(v) >= args.min_n:
                    mm, hh = ci([x[0] for x in v])
                    print(f"    {CATALOG[k] if k < len(CATALOG) else k:<24} {len(v):>5}  {sum(x[1] for x in v) / len(v):.3f} -> {sum(x[2] for x in v) / len(v):.3f}  {mm:+.3f} +/- {hh:.3f}")
        m, h = ci(d)
        mb_, hb = ci(db)
        print(f"  {text:<16}  {len(db) / len(seeds):.3f}         {sum(won(r) for r in rows) / len(rows):.4f}          "
              f"{m:+.4f} +/- {h:.4f}         {mb_:+.4f} +/- {hb:.4f}        {sum(da) / len(da):+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
