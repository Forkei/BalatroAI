"""Aggregate all gate shard CSVs into the fair-vs-raw verdict.
Row format: seed,raw_won,raw_ante,mcts_won,mcts_ante
"""
import sys, glob, os

out = sys.argv[1] if len(sys.argv) > 1 else "/workspace/gate_out"
rows = []
for fn in glob.glob(os.path.join(out, "gate_*.csv")):
    with open(fn) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split(",")
            if len(p) != 5:
                continue
            rows.append((p[0], int(p[1]), float(p[2]), int(p[3]), float(p[4])))

n = len(rows)
if n == 0:
    print("NO ROWS")
    sys.exit(1)
raw_w = sum(r[1] for r in rows)
mc_w = sum(r[3] for r in rows)
raw_a = sum(r[2] for r in rows) / n
mc_a = sum(r[4] for r in rows) / n
conv = sum(1 for r in rows if not r[1] and r[3])   # raw lost -> mcts won
regr = sum(1 for r in rows if r[1] and not r[3])   # raw won  -> mcts lost
print(f"=== CLEAN GATE  n={n} seeds  (fair Gumbel-MCTS vs raw greedy policy) ===")
print(f"  RAW  win = {raw_w/n:.4f} ({raw_w}/{n})   mean_ante = {raw_a:.2f}")
print(f"  MCTS win = {mc_w/n:.4f} ({mc_w}/{n})   mean_ante = {mc_a:.2f}")
print(f"  delta win = {(mc_w-raw_w)/n:+.4f}   delta mean_ante = {mc_a-raw_a:+.2f}")
print(f"  raw-lost->mcts-won: {conv}   raw-won->mcts-lost: {regr}")
if mc_w > raw_w:
    v = "PASS - fair search lifts win-rate (green-light self-play run)"
elif mc_w == raw_w and mc_a > raw_a + 0.05:
    v = "MARGINAL - win tied, ante lifts; inspect before scaling"
else:
    v = "FAIL - no win-rate lift; do NOT scale"
print(f"  VERDICT: {v}")
