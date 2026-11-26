"""Step 2 of docs/SHOP_STRATEGY_PROBE.md: what the net's shopping looks like, wins
against losses, and how often a STRONG joker (xMult / retrigger / copier, the
game-text classes of engine-py/python/shop_strategies.py) was on offer and
affordable but not bought.

Inputs (written by `evalkit.py --shop-strategy none --census C.csv --out R.csv`):
  C.csv        one row per shop-state decision (offers, money, slots, the action)
  C_ante.csv   one row per ante start (first BlindSelect of each ante)
  R.csv        the evalkit rows (won, final_ante) of the same games

  python tools/shop_probe/opportunity.py C.csv R.csv [--out summary.csv]

Definitions (all per game unless said):
  offer       a joker in a shop card row, identified by (visit, row, key); it is
              'seen' from the first decision it is shown at until it leaves
  affordable  the buy mask allowed it at some decision while shown (money and a
              free slot), or the slots were full and money + the sell value of the
              weakest sellable non-STRONG joker covered its cost ('with a sale')
  bought      the net bought that row while that key was shown
  visit       one stay in the shop (from cash-out to leaving)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine-py" / "python"))
from shop_strategies import COPIER, FLAT, RETRIGGER, STRONG, XMULT  # noqa: E402

A_SELL_J, A_BUY, A_BUY_USE, A_REROLL, A_OPEN, A_END = 4, 8, 9, 10, 11, 15


def jclass(k: str) -> str:
    if k in COPIER:
        return "copier"
    if k in XMULT:
        return "xmult"
    if k in RETRIGGER:
        return "retrigger"
    if k in FLAT:
        return "flat"
    return "other"


def parse_offers(s):
    out = []
    if isinstance(s, str) and s:
        for tok in s.split("|"):
            r, k, c, st, b = tok.split(":")
            out.append((int(r), k, int(c), st, int(b)))
    return out


def ci(p, n):
    return 1.96 * (p * (1 - p) / max(n, 1)) ** 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("census")
    ap.add_argument("rows")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    C = pd.read_csv(a.census, keep_default_na=False)
    A = pd.read_csv(Path(a.census).with_name(Path(a.census).stem + "_ante.csv"), keep_default_na=False)
    R = pd.read_csv(a.rows, keep_default_na=False)
    won = dict(zip(R.seed, R.won))
    fa = dict(zip(R.seed, R.final_ante))
    n_g, n_w = len(R), int(R.won.sum())
    print(f"games {n_g}, wins {n_w} ({n_w / n_g:.4f}), shop decisions {len(C):,}, mean final ante {R.final_ante.mean():.2f}")
    C["won"] = C.seed.map(won)
    A["won"] = A.seed.map(won)
    C["held_strong"] = C.jokers.map(lambda s: sum(k in STRONG for k in s.split("|") if k))
    C["held_flat"] = C.jokers.map(lambda s: sum(k in FLAT for k in s.split("|") if k))

    # ---- 1. money / jokers / STRONG held at the start of each ante --------------
    print("\n1. state at the start of each ante (first blind select), wins | losses")
    print(f"{'ante':>4} {'n W':>5} {'n L':>5} {'$ med W':>8} {'$ med L':>8} {'$ mean W':>9} {'$ mean L':>9}"
          f" {'jok W':>6} {'jok L':>6} {'STRONG>=1 W':>12} {'STRONG>=1 L':>12}")
    summ = []
    for ante in range(1, 9):
        w = A[(A.ante == ante) & (A.won == 1)]
        lo = A[(A.ante == ante) & (A.won == 0)]
        if not len(lo):
            continue
        row = dict(ante=ante, n_w=len(w), n_l=len(lo),
                   d_med_w=w.dollars.median() if len(w) else np.nan, d_med_l=lo.dollars.median(),
                   d_mean_w=w.dollars.mean() if len(w) else np.nan, d_mean_l=lo.dollars.mean(),
                   jok_w=w.n_jokers.mean() if len(w) else np.nan, jok_l=lo.n_jokers.mean(),
                   strong_w=(w.n_strong > 0).mean() if len(w) else np.nan, strong_l=(lo.n_strong > 0).mean())
        summ.append(row)
        print(f"{ante:>4} {row['n_w']:>5} {row['n_l']:>5} {row['d_med_w']:>8.1f} {row['d_med_l']:>8.1f} "
              f"{row['d_mean_w']:>9.1f} {row['d_mean_l']:>9.1f} {row['jok_w']:>6.2f} {row['jok_l']:>6.2f} "
              f"{row['strong_w']:>12.3f} {row['strong_l']:>12.3f}")
    a4 = A[A.ante == 4]
    for k in (0, 1, 2):
        sel = a4[a4.n_strong == k] if k < 2 else a4[a4.n_strong >= 2]
        if len(sel):
            print(f"   at ante 4 holding {k}{'+' if k == 2 else ''} STRONG: n {len(sel)}, P(win) {sel.won.mean():.3f}"
                  f" +/- {ci(sel.won.mean(), len(sel)):.3f}")

    # ---- 2. what the net bought, by ante bucket and class -----------------------
    buys = C[C.a_type.isin([A_BUY, A_BUY_USE]) & C.item.str.startswith("j_")].copy()
    buys["cls"] = buys.item.map(jclass)
    buys["bucket"] = pd.cut(buys.ante, [0, 2, 4, 6, 99], labels=["1-2", "3-4", "5-6", "7+"])
    print("\n2. jokers bought in shops (shop rows only; pack picks not counted), share by class, wins | losses")
    tab = buys.groupby(["won", "bucket"], observed=True).cls.value_counts(normalize=True).unstack(fill_value=0)
    print(tab.round(3).to_string())
    per_game = buys.groupby("seed").size()
    print(f"   jokers bought per game: wins {per_game[per_game.index.map(won) == 1].mean():.2f}, "
          f"losses {per_game[per_game.index.map(won) == 0].mean():.2f}")
    print("   most bought jokers (all games):", ", ".join(f"{k} {v}" for k, v in buys.item.value_counts().head(15).items()))
    vb = C[C.a_type.isin([A_BUY]) & C.item.str.startswith("v_")]
    print("   vouchers bought per 1000 games:", ", ".join(f"{k} {1000 * v / n_g:.0f}" for k, v in vb.item.value_counts().head(8).items()))

    # ---- 3. STRONG offers: seen, affordable, bought ----------------------------
    recs = {}
    for r in C.itertuples(index=False):
        for row_i, key, cost, st, buyable in parse_offers(r.offers):
            oid = (r.seed, r.visit, row_i, key)
            o = recs.get(oid)
            if o is None:
                full = r.n_jokers >= r.slots
                o = recs[oid] = dict(seed=r.seed, visit=r.visit, ante=r.ante, key=key, cost=cost, stickers=st,
                                     cls=jclass(key), aff=0, aff_sell=0, bought=0, full_at_first=int(full),
                                     flat_full=int(full and r.held_strong == 0),
                                     held_strong=r.held_strong, dollars_first=r.dollars)
            if buyable:
                o["aff"] = 1
            if (r.n_jokers >= r.slots and r.weakest_sell >= 0
                    and r.dollars + r.weakest_sell - cost >= r.bankrupt_at):
                o["aff_sell"] = 1
            if r.a_type in (A_BUY, A_BUY_USE) and r.a_ptr == row_i and r.item == key:
                o["bought"] = 1
    O = pd.DataFrame(recs.values())
    O["won"] = O.seed.map(won)
    S = O[O.cls.isin(["xmult", "retrigger", "copier"])]
    print(f"\n3. joker offers seen {len(O):,}; STRONG {len(S):,} ({len(S) / len(O):.3f});"
          f" per game {len(S) / n_g:.2f} STRONG offers")
    for name, sub in (("all", S), ("wins", S[S.won == 1]), ("losses", S[S.won == 0])):
        if not len(sub):
            continue
        aff = sub[(sub.aff == 1)]
        affs = sub[(sub.aff == 0) & (sub.aff_sell == 1)]
        print(f"   {name:6}: offers {len(sub):6d}  affordable with a free slot {len(aff) / len(sub):.3f}"
              f" (bought {aff.bought.mean():.3f})  affordable only with a sale {len(affs) / len(sub):.3f}"
              f" (bought {affs.bought.mean() if len(affs) else 0:.3f})  not affordable "
              f"{((sub.aff == 0) & (sub.aff_sell == 0)).mean():.3f}")
    print("   by class (all games): " + "; ".join(
        f"{c}: n {len(g)}, affordable {((g.aff == 1) | (g.aff_sell == 1)).mean():.2f}, bought {g.bought.mean():.2f}"
        for c, g in O.groupby("cls")))
    # per game: did the game ever see an affordable STRONG offer it did not take, before holding one?
    S2 = S.copy()
    S2["missed"] = ((S2.aff == 1) | (S2.aff_sell == 1)) & (S2.bought == 0)
    S2["missed_none_held"] = S2.missed & (S2.held_strong == 0)
    g = S2.groupby("seed").agg(missed=("missed", "sum"), missed0=("missed_none_held", "sum"))
    g = g.reindex(R.seed, fill_value=0)
    g["won"] = g.index.map(won)
    print(f"   games with >= 1 affordable STRONG offer not bought: {(g.missed > 0).mean():.3f};"
          f" while holding no STRONG joker: {(g.missed0 > 0).mean():.3f}"
          f" (wins {(g[g.won == 1].missed0 > 0).mean():.3f}, losses {(g[g.won == 0].missed0 > 0).mean():.3f})")
    for ante in range(1, 7):
        sa = S2[(S2.ante == ante)]
        if len(sa):
            print(f"   ante {ante}: STRONG offers/game-alive {len(sa) / max((A.ante == ante).sum(), 1):.2f},"
                  f" affordable {((sa.aff == 1) | (sa.aff_sell == 1)).mean():.2f},"
                  f" bought {sa.bought.mean():.2f}, missed while none held {sa.missed_none_held.sum()}")
    print("   STRONG offers missed while none held, by key (top 15): " + ", ".join(
        f"{k} {v}" for k, v in S2[S2.missed_none_held].key.value_counts().head(15).items()))
    print("   ... stickers of those missed offers: " + ", ".join(
        f"{k or 'none'} {v}" for k, v in S2[S2.missed_none_held].stickers.value_counts().items()))
    ff = S[S.full_at_first == 1]
    print(f"   STRONG offers shown with the joker slots full: {len(ff) / len(S):.3f}; of those, slots full with no"
          f" STRONG held: {ff.flat_full.mean():.3f}")

    # ---- 4. rerolls the net could have afforded --------------------------------
    last = C.sort_values(["seed", "visit"]).groupby(["seed", "visit"]).tail(1)
    left = last[last.a_type == A_END]
    hunt = left[(left.held_strong == 0) & (left.reroll_legal == 1)]
    rich = hunt[hunt.dollars - hunt.reroll_cost >= hunt.cap]
    print(f"\n4. shop visits {len(last):,}; left with no STRONG held {len(hunt):,}; of those with money - reroll cost"
          f" >= interest cap (a reroll would not cost interest): {len(rich):,} ({len(rich) / max(len(hunt), 1):.3f});"
          f" per game {len(rich) / n_g:.2f}; spare dollars above cap+reroll there: mean "
          f"{(rich.dollars - rich.reroll_cost - rich.cap).mean():.1f}")
    rr = C[C.a_type == A_REROLL]
    print(f"   rerolls per game: wins {rr[rr.won == 1].groupby('seed').size().reindex(R.seed[R.won == 1], fill_value=0).mean():.2f},"
          f" losses {rr[rr.won == 0].groupby('seed').size().reindex(R.seed[R.won == 0], fill_value=0).mean():.2f}")

    # ---- 5. which STRONG jokers the net buys when it can (the CORE set of the probe) --
    fs = S[S.aff == 1].groupby("key").bought.agg(["size", "mean"]).sort_values("mean", ascending=False)
    core = sorted(fs[(fs["mean"] >= 0.5) & (fs["size"] >= 20)].index)
    print("\n5. STRONG offers affordable with a free slot: share the net bought, by key (n >= 20)")
    print("   " + ", ".join(f"{k} {m:.2f} (n {int(n)})" for k, (n, m) in fs[fs["size"] >= 20].iterrows()))
    print(f"   CORE = bought in >= 50% of such offers: {core}")

    # ---- 6. jokers held at the start of ante 4 and how far those runs get ---------
    A4 = A[A.ante == 4].copy()
    A4["a7"] = A4.seed.map(fa) >= 7
    base = A4.a7.mean()
    lift = []
    for k in sorted({x for s in A4.jokers for x in s.split("|") if x}):
        h = A4[A4.jokers.str.split("|").map(lambda lst, k=k: k in lst)]
        if len(h) >= 25:
            lift.append((k, len(h), h.a7.mean(), h.won.mean(), jclass(k)))
    L = pd.DataFrame(lift, columns=["key", "n", "p_a7", "p_win", "cls"]).sort_values("p_a7")
    print(f"\n6. joker held at the start of ante 4 (n >= 25 runs): P(final ante >= 7), base {base:.3f} over {len(A4)} runs")
    print(L.round(3).to_string(index=False))
    low = sorted(L[L.p_a7 < 0.5 * base].key)
    print(f"   held at ante 4 and P(ante >= 7) below half the base: {low}")

    if a.out:
        pd.DataFrame(summ).to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
