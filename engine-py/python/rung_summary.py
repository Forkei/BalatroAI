"""Tabulate per-rung learning curves from the reverse-curriculum runs."""
import csv, sys
from pathlib import Path

BASE = Path("/workspace/balatro/training")
RUNS = [("rc_r0", "R0-only"), ("rc_r1", "R1-only"),
        ("rc_r2", "R2-only"), ("rc_adv", "advancing")]


def load(run):
    p = BASE / run / "rung_eval.csv"
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


for run, label in RUNS:
    rows = load(run)
    if not rows:
        print(f"\n### {label} ({run}): (no data yet)")
        continue
    print(f"\n### {label} ({run})")
    print(f"{'step':>10} | ph | {'R0clr':>6} {'R1clr':>6} {'R2clr':>6} | "
          f"{'R0win':>6} {'R1win':>6} {'R2win':>6} | {'R0peak':>9} "
          f"{'R1peak':>9} {'R2peak':>9}")
    for r in rows:
        print(f"{int(r['timesteps']):>10} | {r['phase']:>2} | "
              f"{float(r['r0_clear']):>6.2f} {float(r['r1_clear']):>6.2f} "
              f"{float(r['r2_clear']):>6.2f} | "
              f"{float(r['r0_win']):>6.2f} {float(r['r1_win']):>6.2f} "
              f"{float(r['r2_win']):>6.2f} | "
              f"{float(r['r0_peak']):>9.2e} {float(r['r1_peak']):>9.2e} "
              f"{float(r['r2_peak']):>9.2e}")

# advancement events
adv = BASE / "rc_adv"
log = Path("/workspace/rc_adv.log")
if log.exists():
    print("\n### advancing-run phase transitions")
    for line in log.read_text().splitlines():
        if "ADVANCE" in line or "eval @" in line:
            print("  " + line.strip())
