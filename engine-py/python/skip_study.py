"""Skip study: does skipping a blind for its tag pay, with the net playing everything else?

The nets skip about 0 blinds per 1,000 runs (handicap audit 2026-11-21, item "skip"), so the value of
the 24 skip tags was never learned. This script plays a panel twice on the same seeds: as the net
plays it, and with a forced rule "at Blind Select of the listed antes, on the listed blinds, skip when
the tag on offer is in the list" (the Select action is masked there, the net decides everything else).
It prints the paired difference in win rate overall and per tag on offer at the first forced point.

The rule reads only what the observation shows (state, blind on deck, ante, the tag one-hots) and
uses evalkit's per-step mask hook (the slot of --refuse-stickers), so evalkit itself is unchanged.

Usage:
  python skip_study.py --ckpt NET.pt --stake 8 --n 4000 --antes 1 --blinds small --tags all --out DIR
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as E  # noqa: E402

TAGS = ["uncommon", "rare", "negative", "foil", "holo", "polychrome", "investment", "voucher", "boss",
        "standard", "charm", "meteor", "buffoon", "handy", "garbage", "ethereal", "coupon", "double",
        "juggle", "d_six", "top_up", "skip", "orbital", "economy"]
G = E._OF["global"]["offset"]
T = E._TYPE_OFF
G_STATE, G_ON_DECK, G_ANTE, G_TAG_SMALL, G_TAG_BIG = 0, 6, 17, 185, 209
A_SELECT, A_SKIP = 0, 1


class Rule:
    """Mask hook: forces the skip where the rule applies; records per lane what was on offer."""

    def __init__(self, antes, small, big, tags, force):
        self.antes, self.small, self.big, self.force = np.asarray(sorted(antes)), small, big, force
        self.tags = np.asarray(sorted(TAGS.index(t) for t in tags))
        self.offer = {}    # lane -> (ante, blind, tag) at the first point where the rule's place matched
        self.forced = {}   # lane -> number of forced skips
        self.closed = None  # lanes whose panel game has ended (the env restarts a finished lane on a new game)

    def __call__(self, arrays, _stickers, _min_jokers):
        of, mb = arrays["obs_f"], arrays["mask_b"]
        ended = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        self.closed = ended.copy() if self.closed is None else (self.closed | ended)
        g = of[:, G:G + 359]
        at_select = g[:, G_STATE] > 0.5
        small, big = g[:, G_ON_DECK] > 0.5, g[:, G_ON_DECK + 1] > 0.5
        ante = np.rint(g[:, G_ANTE] * 8.0).astype(np.int64)
        ts, tb = g[:, G_TAG_SMALL:G_TAG_SMALL + 24], g[:, G_TAG_BIG:G_TAG_BIG + 24]
        tag = np.where(small, ts.argmax(1), tb.argmax(1))
        has = np.where(small, ts.max(1), tb.max(1)) > 0.5
        place = (at_select & has & (mb[:, T + A_SKIP] > 0) & (mb[:, T + A_SELECT] > 0)
                 & np.isin(ante, self.antes) & ((small & self.small) | (big & self.big)) & ~self.closed)
        for i in np.nonzero(place)[0]:
            self.offer.setdefault(int(i), (int(ante[i]), "small" if small[i] else "big", TAGS[int(tag[i])]))
        want = place & np.isin(tag, self.tags)
        if self.force:
            mb[want, T + A_SELECT] = 0
            for i in np.nonzero(want)[0]:
                self.forced[int(i)] = self.forced.get(int(i), 0) + 1


def play(pol, seeds, args, rule, device):
    E.refuse_stickered_offers = rule          # evalkit calls this before every policy step
    rows, _ = E.run_panel(pol, seeds, device=device, stake=args.stake, unlock="random", deck=args.deck or None,
                          greedy=True, guard_moves=-1, amp_dtype=torch.bfloat16 if args.amp == "bf16" else None,
                          threads=args.threads, chunk=len(seeds), refuse_stickers=("skip-study",),
                          env_extra=E.eval_env_extra("", pol))
    return rows


def ci(d):
    n = len(d)
    if n < 2:
        return float("nan"), float("nan")
    m = sum(d) / n
    return m, 1.96 * math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--deck", default="")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--antes", default="1", help="comma list of antes where the rule applies")
    ap.add_argument("--blinds", default="small", choices=["small", "big", "both"])
    ap.add_argument("--tags", default="all", help="comma list of tag names, or all")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--amp", default="bf16", choices=["off", "bf16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="folder for the rows")
    ap.add_argument("--base", default="", help="rows csv of an earlier baseline run on the same seeds (skips replaying it)")
    args = ap.parse_args()
    device = torch.device(args.device)
    pol = E.load_policy(args.ckpt, device, 5)
    seeds = E.panel_seeds("SOLVE", args.n, args.first)
    antes = [int(x) for x in args.antes.split(",")]
    tags = TAGS if args.tags == "all" else [t for t in args.tags.split(",") if t]
    small, big = args.blinds in ("small", "both"), args.blinds in ("big", "both")
    os.makedirs(args.out, exist_ok=True)
    tagname = f"s{args.stake}_a{args.antes.replace(',', '-')}_{args.blinds}_{'all' if args.tags == 'all' else '-'.join(tags)}"

    watch = Rule(antes, small, big, tags, force=False)
    if args.base:
        base = E.read_rows(args.base)
    else:
        base = play(pol, seeds, args, watch, device)
        E.write_rows(base, os.path.join(args.out, f"base_s{args.stake}_n{args.n}.csv"))
    rule = Rule(antes, small, big, tags, force=True)
    forced = play(pol, seeds, args, rule, device)
    E.write_rows(forced, os.path.join(args.out, f"forced_{tagname}.csv"))

    won = lambda r: 1.0 if str(r["won"]).lower() in ("1", "true", "1.0") else 0.0
    by_seed = {r["seed"]: r for r in forced}
    forced = [by_seed[sd] for sd in seeds]      # lane order: lane i played seeds[i]
    b = {r["seed"]: won(r) for r in base}
    ba = {r["seed"]: float(r["final_ante"]) for r in base}
    with open(os.path.join(args.out, f"offers_{tagname}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "ante", "blind", "tag", "forced", "won_forced", "won_base"])
        for i, r in enumerate(forced):
            o = rule.offer.get(i, ("", "", ""))
            w.writerow([r["seed"], *o, rule.forced.get(i, 0), won(r), b.get(r["seed"], "")])
    print(f"{Path(args.ckpt).name} stake {args.stake} n {len(seeds)}: rule = skip at antes {antes}, blinds {args.blinds}, tags {args.tags}")
    print(f"  base win {sum(b.values()) / len(b):.4f}   with the rule {sum(won(r) for r in forced) / len(forced):.4f}   "
          f"games with a forced skip {sum(1 for i in range(len(forced)) if rule.forced.get(i)) / len(forced):.3f}")
    d_all, d_forced = [], []
    per = {}
    for i, r in enumerate(forced):
        d = won(r) - b[r["seed"]]
        d_all.append(d)
        if rule.forced.get(i):
            d_forced.append(d)
            t = rule.offer[i][2]
            per.setdefault(t, []).append((d, b[r["seed"]], won(r), float(r["final_ante"]) - ba[r["seed"]]))
    m, h = ci(d_all)
    print(f"  paired, all games: d_win {m:+.4f} +/- {h:.4f}")
    m, h = ci(d_forced)
    print(f"  paired, games with a forced skip (n {len(d_forced)}): d_win {m:+.4f} +/- {h:.4f}")
    print("  by the tag taken at the first forced skip:  tag  n  base win -> forced win  d_win +/-  d_ante")
    for t, v in sorted(per.items(), key=lambda kv: -sum(x[0] for x in kv[1]) / len(kv[1])):
        m, h = ci([x[0] for x in v])
        print(f"    {t:<11} {len(v):>4}  {sum(x[1] for x in v) / len(v):.3f} -> {sum(x[2] for x in v) / len(v):.3f}  "
              f"{m:+.3f} +/- {h:.3f}  {sum(x[3] for x in v) / len(v):+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
