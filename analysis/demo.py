"""End-to-end demo: play the trained net, record, replay-verify, chart.

Pipeline
--------
1. Load ``training/run1/checkpoints/best.pt`` via replay.load_policy.
2. Greedily play N SOLVE seeds; record every game (log_all jsonl.gz) and keep
   best-10 / worst-10 by (final_ante, final_score) in a Recorder.
3. Replay every best/worst record and assert exact reproduction (same engine).
4. Emit the full chart set + summary.json into analysis/out/.

Caveat: best.pt is run-1 weights (~early checkpoint, fresh-profile pool) on the
current cert-fixed engine -- a feature demo, not the definitive agent (that
comes after the scoring fix + run 2). See analysis/README.md.

Usage:
  engine-py/.venv/Scripts/python.exe analysis/demo.py [--n 500] [--batch 64]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent

import charts  # noqa: E402
from recorder import Recorder, default_key, save_jsonl_gz  # noqa: E402
from replay import load_policy, replay, rollout_and_record  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="number of games")
    ap.add_argument("--seed-prefix", type=str, default="SOLVE")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--best-n", type=int, default=10)
    ap.add_argument("--worst-n", type=int, default=10)
    ap.add_argument("--ckpt", type=str,
                    default=str(_ROOT / "training/run1/checkpoints/best.pt"))
    ap.add_argument("--out", type=str, default=str(_HERE / "out"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [f"{args.seed_prefix}{i:04d}" for i in range(args.n)]

    print(f"[1/4] loading policy {args.ckpt}", flush=True)
    policy = load_policy(args.ckpt, device="cpu")

    print(f"[2/4] playing {args.n} games (greedy, batch={args.batch})",
          flush=True)
    t0 = time.time()
    records = rollout_and_record(policy, seeds, greedy=True,
                                 batch_size=args.batch)
    dt = time.time() - t0
    print(f"      {len(records)} games in {dt:.0f}s "
          f"({len(records) / dt:.1f} games/s)", flush=True)

    # reservoirs + log-all
    log_all = out_dir / "all_games.jsonl.gz"
    with Recorder(best_n=args.best_n, worst_n=args.worst_n,
                  key=default_key, log_all_path=log_all) as rec:
        rec.extend(records)
        best = rec.best()
        worst = rec.worst()

    size_gz = log_all.stat().st_size
    avg_json = sum(len(r.to_json()) for r in records) / max(len(records), 1)
    print(f"      log_all: {size_gz / 1024:.1f} KB gz "
          f"({size_gz / max(len(records), 1):.0f} B/game amortized); "
          f"mean compact-JSON record {avg_json:.0f} B", flush=True)

    print(f"[3/4] replay-verifying best-{len(best)} + worst-{len(worst)}",
          flush=True)
    tset = {}
    n_ok = 0
    for tag, group in (("best", best), ("worst", worst)):
        for i, r in enumerate(group, 1):
            traj = replay(r, strict=True)
            key = f"{tag}{i:02d}_{r.seed}"
            tset[key] = traj
            n_ok += int(traj.outcome_matches)
    print(f"      {n_ok}/{len(tset)} replays reproduced the stored outcome "
          "exactly", flush=True)

    print("[4/4] generating charts + summary.json", flush=True)
    # single-game PNGs for the headline games only (avoid 20 files)
    headline = {}
    if best:
        headline[f"best01_{best[0].seed}"] = tset[f"best01_{best[0].seed}"]
    if len(best) > 1:
        headline[f"best02_{best[1].seed}"] = tset[f"best02_{best[1].seed}"]
    if worst:
        headline[f"worst01_{worst[0].seed}"] = tset[f"worst01_{worst[0].seed}"]

    # summary embeds ALL best/worst trajectory arrays for the dashboard
    made = charts.generate_all(
        records, best, worst, trajectories=headline, out_dir=out_dir,
        eval_log_csv=_ROOT / "training/run1/eval_log.csv",
        extra={"checkpoint": args.ckpt, "n_requested": args.n,
               "games_per_sec": round(len(records) / dt, 2),
               "mean_record_bytes": round(avg_json, 1),
               "log_all_gz_bytes": size_gz})
    # augment summary with the full best/worst trajectory arrays
    _augment_summary(out_dir / "summary.json", tset)

    print("\nDONE. Outputs in", out_dir)
    for name, p in sorted(made.items()):
        print(f"  {name:20s} {p}")

    _print_highlights(best, worst)
    return 0


def _augment_summary(summary_path: Path, tset: dict) -> None:
    """Merge every best/worst trajectory's arrays into summary.trajectories."""
    import json
    from charts import _traj_arrays
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    traj = data.get("trajectories", {})
    for key, t in tset.items():
        traj[key] = _traj_arrays(t)
    data["trajectories"] = traj
    summary_path.write_text(json.dumps(data, separators=(",", ":")),
                            encoding="utf-8")


def _print_highlights(best, worst) -> None:
    def line(r):
        top = max(r.hand_type_counts, key=r.hand_type_counts.get) \
            if r.hand_type_counts else "-"
        jk = ", ".join(r.joker_keys_final[:4]) or "(none)"
        return (f"seed {r.seed}  ante {r.final_ante} r{r.final_round}  "
                f"score {r.final_score:.0f}  ${r.final_dollars}  "
                f"blinds {r.blinds_beaten}  {'WON' if r.won else r.death_cause}"
                f"  jokers[{r.n_jokers}]: {jk}  topHand {top}")

    print("\n--- BEST GAMES ---")
    for r in best:
        print(" ", line(r))
    print("--- WORST GAMES ---")
    for r in worst:
        print(" ", line(r))


if __name__ == "__main__":
    raise SystemExit(main())
