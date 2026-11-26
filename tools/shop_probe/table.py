"""Paired table of shop-strategy arms against a baseline (docs/SHOP_STRATEGY_PROBE.md).

  python tools/shop_probe/table.py BASE.csv ARM1.csv [ARM2.csv ...] [--identical]

Rows are evalkit rows (with the shop-strategy columns when present). Every arm is
paired per seed with BASE on the seeds both hold. --identical also checks that the
core fields (won, final_ante, blinds, steps, truncated, last_blind) are equal
seed for seed (the control).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine-py" / "python"))

CORE = ("won", "final_ante", "blinds", "steps", "truncated", "last_blind")


def read(path):
    import csv
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in list(r):
                if k in ("seed", "last_blind", "top_hand"):
                    continue
                try:
                    r[k] = int(r[k])
                except (TypeError, ValueError):
                    pass
            out.append(r)
    return {r["seed"]: r for r in out}


def paired(a, b, keys, field):
    d = np.array([b[k][field] - a[k][field] for k in keys], dtype=np.float64)
    n = len(d)
    return d.mean(), 1.96 * d.std(ddof=1) / n ** 0.5


def describe(rows, keys):
    rs = [rows[k] for k in keys]
    win = np.mean([r["won"] for r in rs])
    ante = np.mean([r["final_ante"] for r in rs])
    extra = ""
    if "strong_a4" in rs[0]:
        a4 = [r["strong_a4"] for r in rs if r["strong_a4"] >= 0]
        pair = np.mean([r["top_hand"] == "Pair" for r in rs])
        fires = {k[2:]: np.mean([r[k] for r in rs]) for k in rs[0] if k.startswith("f_")}
        extra = (f" | STRONG at a4 {np.mean([x > 0 for x in a4]):.3f} (n {len(a4)}) | top hand Pair {pair:.3f} | fires/game "
                 + " ".join(f"{k} {v:.2f}" for k, v in fires.items() if v > 0))
    return win, ante, extra


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ident = "--identical" in sys.argv
    base = read(args[0])
    for p in args[1:]:
        arm = read(p)
        keys = sorted(set(base) & set(arm))
        w0, a0, _ = describe(base, keys)
        w1, a1, extra = describe(arm, keys)
        dw, dwc = paired(base, arm, keys, "won")
        da, dac = paired(base, arm, keys, "final_ante")
        flips = (sum(arm[k]["won"] > base[k]["won"] for k in keys), sum(arm[k]["won"] < base[k]["won"] for k in keys))
        print(f"{Path(p).name}: n {len(keys)}  win {w1:.4f} (base {w0:.4f})  d_win {dw:+.4f} +/- {dwc:.4f}"
              f"  ante {a1:.3f} (base {a0:.3f})  d_ante {da:+.3f} +/- {dac:.3f}  flips +{flips[0]}/-{flips[1]}{extra}")
        if ident:
            bad = [k for k in keys if any(str(base[k][f]) != str(arm[k][f]) for f in CORE)]
            print(f"   core fields identical on {len(keys) - len(bad)}/{len(keys)} seeds" + (f"; first different {bad[:5]}" if bad else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
