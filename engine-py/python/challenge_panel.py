"""Cold test of a checkpoint on the game's 20 challenges (the development log 29.26, package 4).

For one checkpoint: every challenge (or the ones named) over the same N panel seeds, greedy play, then
the same net on a plain White-stake Red-deck panel by the same code (the reference line). The loop is
`evalkit.run_panel` (so the guard is this project's: an action type the env's own mask forbids is replaced by
the env's fallback action and counted), with the env key `challenge`. Per challenge it writes the rows
(`rows_<id>.csv`, one per seed), a stats file, a few action traces, and at the end `panel.csv` plus a
printed table: win rate (the ante-8 boss fell = the challenge completed) with a Wilson 95% interval,
mean final ante, mean blinds cleared, mean steps and joker moves per game, guard and fallback counts.

Resumable: a challenge whose rows file exists is skipped (`--rerun ID,..` plays it again).

    CUDA_VISIBLE_DEVICES=-1 python challenge_panel.py --ckpt S6_250M.pt --n 200 --out-dir cold_S6 \\
        --threads 4 --device cpu
    python challenge_panel.py ... --challenges c_omelette_1,c_rich_1 --n 50     # a subset
    python challenge_panel.py ... --summarize-only                              # rebuild panel.csv

A challenge episode is what the game's challenge menu starts (stake 1, the Challenge Deck, the
challenge's own kit and rules); the net sees it only through the observation fields that already
exist (the development log 29.26 lists the rules it cannot see).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balatro_env as be  # noqa: E402
import evalkit  # noqa: E402

SPEC = be.env_spec()
CHALLENGE_IDS: list[str] = list(SPEC["CHALLENGE_IDS"])
CHALLENGE_NAMES: list[str] = list(SPEC["CHALLENGE_NAMES"])
REFERENCE = "plain"
ACTION_NAMES = list(SPEC["ACTION_TYPES"])
A_PLAY, A_DISCARD, A_SELL_J, A_SELL_C, A_USE, A_BUY, A_BUY_USE, A_OPEN, A_PICK = 2, 3, 4, 5, 6, 8, 9, 11, 12
_OI = evalkit._OI
_CAT = {be.catalog_id(k): k for k in be.catalog_keys()}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a proportion (stays inside [0, 1] and is not degenerate at 0 or n)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _slice(arrays: dict, name: str, i: int) -> np.ndarray:
    f = _OI[name]
    return arrays["obs_i"][i, f["offset"]:f["offset"] + f["len"]]


class Tracer:
    """Records the decisions of the lanes that play one of `want` (seed strings): one line per action,
    with the state the net saw (ante, round, game state, money, hands / discards, blind), what it did
    (catalog names for buys and sales) and whether the env had to replace the action by its fallback."""

    def __init__(self, want):
        self.want = set(want)
        self.lines: dict[str, list[str]] = {s: [] for s in self.want}
        self._pending: dict[int, tuple[str, int]] = {}

    def pre(self, vec, arrays, a_type, ip, active, seeds, steps):
        self._pending.clear()
        for i, s in enumerate(seeds):
            if s not in self.want or not active[i]:
                continue
            info = vec.lane_info(i)
            t = int(a_type[i])
            name = ACTION_NAMES[t] if t >= 0 else "FALLBACK(guard)"
            sub, ptr = int(ip[i, evalkit.IP_SUB]), int(ip[i, evalkit.IP_PTR])
            detail = ""
            if t in (A_PLAY, A_DISCARD):
                detail = f" {len(be.subsets_table()[sub])} cards"
            elif t in (A_BUY, A_BUY_USE):
                row = int(_slice(arrays, "shop_id", i)[ptr]) if ptr >= 0 else 0
                detail = f" row {ptr} = {_CAT.get(row, row)}"
            elif t == A_SELL_J:
                detail = f" slot {ptr} = {_CAT.get(int(_slice(arrays, 'jokers_id', i)[ptr]), '?')}"
            elif t in (A_SELL_C, A_USE):
                detail = f" slot {ptr} = {_CAT.get(int(_slice(arrays, 'consumables_id', i)[ptr]), '?')}"
            elif t in (A_OPEN, A_PICK):
                detail = f" {ptr}"
            self.lines[s].append(
                f"a{info['ante']} r{info['round']} {info['state'][:8]:8s} ${info['dollars']:<5g} "
                f"h{info['hands_left']}/d{info['discards_left']} {str(info['blind'] or '-'):<14s} -> {name}{detail}")
            self._pending[i] = (s, len(self.lines[s]) - 1)

    def post(self, arrays, active):
        for i, (s, k) in self._pending.items():
            if arrays["fallback"][i]:
                self.lines[s][k] += "   [ENV FALLBACK]"
            if arrays["terminated"][i] or arrays["truncated"][i]:
                self.lines[s].append(
                    f"== ended: final ante {int(arrays['final_ante'][i])}, "
                    f"{'GOAL REACHED' if arrays['final_goal_reached'][i] else 'lost'}"
                    f"{', truncated' if arrays['truncated'][i] else ''}")


def play(pol, seeds, args, device, env_extra: dict | None, tracer: Tracer | None):
    return evalkit.run_panel(
        pol, seeds, device=device, stake=1, unlock=args.unlock, greedy=True, guard_moves=args.guard_moves,
        amp_dtype=torch.bfloat16 if args.amp == "bf16" else None, threads=args.threads, chunk=args.chunk,
        env_extra=env_extra, trace=tracer)


def row_summary(label: str, name: str, rows: list[dict], stats: dict | None) -> dict:
    n = len(rows)
    wins = int(sum(r["won"] for r in rows))
    lo, hi = wilson(wins, n)
    stats = stats or {}
    return dict(
        challenge=label, name=name, n=n, wins=wins, win=round(wins / max(n, 1), 4),
        ci_lo=round(lo, 4), ci_hi=round(hi, 4),
        mean_ante=round(float(np.mean([r["final_ante"] for r in rows])), 3) if n else 0.0,
        mean_blinds=round(float(np.mean([r["blinds"] for r in rows])), 2) if n else 0.0,
        mean_steps=round(float(np.mean([r["steps"] for r in rows])), 1) if n else 0.0,
        mean_moves=round(float(np.mean([r["moves"] for r in rows])), 2) if n else 0.0,
        truncated=int(sum(r["truncated"] for r in rows)),
        guard=int(stats.get("guard_fallbacks", 0)), fallbacks=int(stats.get("env_fallbacks", 0)),
        wall_s=round(float(stats.get("wall_s", 0.0)), 1), sps=round(float(stats.get("sps", 0.0))),
    )


COLUMNS = ["challenge", "name", "n", "wins", "win", "ci_lo", "ci_hi", "mean_ante", "mean_blinds", "mean_steps",
           "mean_moves", "truncated", "guard", "fallbacks", "wall_s", "sps"]


def table(rows: list[dict]) -> str:
    head = (f"{'challenge':<20s} {'n':>4s} {'win':>7s} {'95% interval':>15s} {'ante':>6s} {'blinds':>6s} "
            f"{'steps':>6s} {'moves':>6s} {'guard':>6s} {'fallb':>6s} {'trunc':>5s}")
    out = [head, "-" * len(head)]
    for r in rows:
        out.append(f"{r['challenge']:<20s} {r['n']:>4d} {r['win']:>7.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                   f"{r['mean_ante']:>6.2f} {r['mean_blinds']:>6.2f} {r['mean_steps']:>6.0f} {r['mean_moves']:>6.2f} "
                   f"{r['guard']:>6d} {r['fallbacks']:>6d} {r['truncated']:>5d}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=200, help="seeds per challenge (the panel's first n)")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--panel", default="SOLVE", choices=list(evalkit.PANELS))
    ap.add_argument("--challenges", default="all",
                    help="comma list of ids / indices, or 'all'; 'plain' alone plays only the reference line")
    ap.add_argument("--no-reference", action="store_true", help="skip the plain White-stake Red-deck line")
    ap.add_argument("--rerun", default="", help="comma list of ids (or 'plain') to play again")
    ap.add_argument("--unlock", default="random", help="this project's evalkit default")
    ap.add_argument("--guard-moves", type=int, default=2, help="-1 = no guard (evalkit's guard)")
    ap.add_argument("--threads", type=int, default=4, help="env threads")
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--amp", default="bf16", choices=["off", "bf16"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--env-json", default="", help="extra env config, as evalkit's --env-json")
    ap.add_argument("--trace", type=int, default=4, help="record the action traces of the first K seeds")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    wanted: list[str] = []
    if args.challenges != "all":
        for tok in (t.strip() for t in args.challenges.split(",") if t.strip()):
            if tok == REFERENCE:
                continue
            wanted.append(CHALLENGE_IDS[int(tok)] if tok.isdigit() else tok)
            if wanted[-1] not in CHALLENGE_IDS:
                raise SystemExit(f"unknown challenge {tok!r}")
    else:
        wanted = list(CHALLENGE_IDS)
    labels = wanted + ([] if args.no_reference else [REFERENCE])
    rerun = {t.strip() for t in args.rerun.split(",") if t.strip()}
    seeds = evalkit.panel_seeds(args.panel, args.n, args.first)

    pol = None
    summary: list[dict] = []
    for label in labels:
        rows_path = out / f"rows_{label}.csv"
        stats_path = out / f"stats_{label}.json"
        name = "plain White stake, Red deck (reference)" if label == REFERENCE else CHALLENGE_NAMES[CHALLENGE_IDS.index(label)]
        if rows_path.exists() and stats_path.exists() and label not in rerun:
            rows = evalkit.read_rows(rows_path)
            for r in rows:                     # read_rows casts the ints it knows; `moves` is one more
                r["moves"] = int(r["moves"])
            stats = json.loads(stats_path.read_text())
            summary.append(row_summary(label, name, rows, stats))
            continue
        if args.summarize_only:
            continue
        if pol is None:
            device = torch.device(args.device)
            torch.set_num_threads(args.torch_threads)
            pol = load_policy_for(args, device)
            base_extra = evalkit.eval_env_extra(args.env_json, pol)
        extra = dict(base_extra or {})
        if label != REFERENCE:
            extra["challenge"] = label
        tracer = Tracer(seeds[:args.trace]) if args.trace else None
        t0 = time.time()
        rows, stats = play(pol, seeds, args, device, extra or None, tracer)
        for r in rows:
            r["challenge"] = label
        evalkit.write_rows(rows, rows_path)
        stats_path.write_text(json.dumps(stats, indent=1))
        if tracer:
            with open(out / "traces" / f"{label}.txt", "w") as f:
                for s in seeds[:args.trace]:
                    f.write(f"### {label} seed {s}\n" + "\n".join(tracer.lines[s]) + "\n\n")
        r = row_summary(label, name, rows, stats)
        summary.append(r)
        print(f"{label}: win {r['wins']}/{r['n']} = {r['win']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] ante {r['mean_ante']:.2f} "
              f"guard {r['guard']} fallbacks {r['fallbacks']}  ({time.time() - t0:.0f}s, {stats['sps']:.0f} steps/s)", flush=True)

    summary.sort(key=lambda r: (r["challenge"] == REFERENCE, CHALLENGE_IDS.index(r["challenge"]) if r["challenge"] in CHALLENGE_IDS else 99))
    if summary:
        with open(out / "panel.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows([{k: r[k] for k in COLUMNS} for r in summary])
        print()
        print(f"{Path(args.ckpt).name}  panel {args.panel}[{args.first}:{args.first + args.n}]  greedy, stake 1, unlock={args.unlock}, "
              f"guard={args.guard_moves}, amp={args.amp}, device={args.device}")
        print(table(summary))
    return 0


def load_policy_for(args, device):
    return evalkit.load_policy(args.ckpt, device)


if __name__ == "__main__":
    raise SystemExit(main())
