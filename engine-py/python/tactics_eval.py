"""Tactical-headroom measurement (docs/TACTICS.md).

The net plays greedily (v3 net on obs v4 + auto_order, exactly the config of the
`..._envv4_autoorder_SOLVE0000-0999.csv` baseline); the env's in-round tactician
replaces the net's play / discard action (`tactician*` keys, see engine-py/README.md).

Two sub-commands:

  run     play one named configuration over a seed range, appending per-seed rows to
          benchmarks/tactics/<name>_s<stake>.csv. Resumable and budgeted: it stops
          starting new chunks once `--max-seconds` is used up (keeps each GPU job short on
          the shared box); call it again to continue. Run `python resguard.py` first.
  report  paired table (win, mean ante, d_win +/- 95% CI, win flips) of every named
          configuration against the net alone, plus the death table by blind.

Configurations (name -> env keys):
  net                      no tactician
  plays_maxplay / plays_lookahead / plays_rollout[_k8|_k32]    scope "plays"
  hand_maxplay  / hand_lookahead  / hand_rollout[_k8|_k32]     scope "hand"
  <config>_a<N>            tactician only up to ante N, e.g. hand_rollout_k32_a3
  shadow                   net acts, the solver (rollout, k16, scope hand) only watches:
                           agreement statistics

    python tactics_eval.py run --ckpt X.pt --name plays_rollout --stake 1 --n 1000
    python tactics_eval.py report --stake 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent.parent / "benchmarks" / "tactics"
BASE_ENV = {"obs_version": 4, "auto_order": True}

KINDS = {"heuristic": "heuristic", "maxplay": "maxplay", "lookahead": "lookahead", "rollout": "rollout"}


def config_env(name: str) -> dict:
    """Env keys for a configuration name (module docs)."""
    if name == "net":
        return dict(BASE_ENV)
    if name == "shadow":
        return {**BASE_ENV, "tactician": "rollout", "tactician_k": 16,
                "tactician_scope": "hand", "tactician_shadow": True}
    name, _, ma = name.partition("_a")          # optional suffix _a<N>: tactician only up to ante N
    scope, _, rest = name.partition("_")
    kind, _, k = rest.partition("_k")
    if scope not in ("plays", "hand") or kind not in KINDS:
        raise SystemExit(f"unknown configuration {name!r}")
    env = {**BASE_ENV, "tactician": KINDS[kind], "tactician_scope": scope}
    if k:
        env["tactician_k"] = int(k)
    if ma:
        env["tactician_max_ante"] = int(ma)
    return env


def rows_path(name: str, stake: int) -> Path:
    return OUT_DIR / f"{name}_s{stake}.csv"


def cmd_run(args) -> int:
    import torch
    from evalkit import load_policy, panel_seeds, run_panel, write_rows, read_rows
    from resguard import Guard, lower_priority

    g = Guard(min_ram_gb=2.5, min_commit_gb=9.0)
    g.block_until_ok()
    lower_priority()
    torch.cuda.set_per_process_memory_fraction(0.25)
    device = torch.device("cuda")
    pol = load_policy(args.ckpt, device)
    env = config_env(args.name)
    path = rows_path(args.name, args.stake)
    done = {r["seed"] for r in read_rows(path)} if path.exists() else set()
    seeds = [s for s in panel_seeds(args.panel, args.n, args.first) if s not in done]
    if not seeds:
        print(f"{args.name} stake {args.stake}: complete ({len(done)} rows)")
        return 0
    t_start = time.time()
    last_chunk_s = 0.0
    stats_path = path.with_suffix(".stats.json")
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {"wall_s": 0.0, "env_steps": 0}
    ts_total = np.array(stats.get("tactics_stats", []), dtype=np.int64)
    n_new = 0
    for c0 in range(0, len(seeds), args.chunk):
        elapsed = time.time() - t_start
        if c0 and elapsed + last_chunk_s * 1.15 > args.max_seconds:
            break
        cs = seeds[c0:c0 + args.chunk]
        so: dict = {}
        t0 = time.time()
        rows, st = run_panel(pol, cs, device=device, stake=args.stake, unlock="random",
                             greedy=True, threads=args.threads, chunk=len(cs),
                             env_extra=env, stats_out=so)
        last_chunk_s = time.time() - t0
        old = read_rows(path) if path.exists() else []
        write_rows(old + rows, path)
        stats["wall_s"] += last_chunk_s
        stats["env_steps"] += st["env_steps"]
        if "tactics_stats" in so:
            ts_total = so["tactics_stats"] if ts_total.size == 0 else ts_total + so["tactics_stats"]
            stats["tactics_stats"] = ts_total.tolist()
        stats["env"] = env
        stats_path.write_text(json.dumps(stats))
        n_new += len(rows)
        w = sum(r["won"] for r in rows)
        print(f"{args.name} s{args.stake} chunk {c0}-{c0 + len(cs)}: win {w / len(rows):.3f} "
              f"in {last_chunk_s:.0f}s ({st['env_steps'] / last_chunk_s:,.0f} env-steps/s)", flush=True)
    total = len(read_rows(path))
    print(f"{args.name} s{args.stake}: +{n_new} rows, {total} total, {time.time() - t_start:.0f}s")
    return 0


def _load(name: str, stake: int):
    from evalkit import read_rows
    p = rows_path(name, stake)
    return read_rows(p) if p.exists() else None


def cmd_report(args) -> int:
    from evalkit import paired, summarize
    base = _load("net", args.stake)
    if base is None:
        raise SystemExit("no net rows")
    names = args.names or sorted(p.name.rsplit(f"_s{args.stake}.csv", 1)[0]
                                 for p in OUT_DIR.glob(f"*_s{args.stake}.csv"))
    names = [n for n in names if n not in ("net", "shadow")]
    s0 = summarize(base)
    print(f"stake {args.stake}: net alone n={s0['n']} win {s0['win']:.3f} +/- {s0['win_ci95']:.3f} "
          f"ante {s0['mean_ante']:.2f} steps/game {s0['mean_steps']:.0f}")
    print(f"{'config':<22}{'n':>5}{'win':>8}{'ante':>7}{'d_win':>9}{'+/-95%':>8}{'d_ante':>8}{'flips +/-':>11}{'steps':>7}")
    for n in names:
        rows = _load(n, args.stake)
        if not rows:
            continue
        keys = {r["seed"] for r in rows}
        b = [r for r in base if r["seed"] in keys]
        s = summarize(rows)
        c = paired(b, rows)
        print(f"{n:<22}{s['n']:>5}{s['win']:>8.3f}{s['mean_ante']:>7.2f}{c['d_win']:>+9.3f}{c['d_win_ci95']:>8.3f}"
              f"{c['d_ante']:>+8.2f}{'+%d/-%d' % (c['a_loss_b_win'], c['a_win_b_loss']):>11}{s['mean_steps']:>7.0f}")
    if args.deaths:
        print_deaths(base, _load(args.deaths, args.stake), args.deaths)
    return 0


def print_deaths(base, other, other_name: str) -> None:
    if other is None:
        return
    keys = {r["seed"] for r in other}
    base = [r for r in base if r["seed"] in keys]
    from collections import Counter
    cb = Counter(r["last_blind"] for r in base if not r["won"])
    co = Counter(r["last_blind"] for r in other if not r["won"])
    print(f"\ndeaths by blind, n={len(base)}: net {sum(cb.values())} losses vs {other_name} {sum(co.values())}")
    print(f"{'blind':<20}{'net':>6}{other_name:>16}{'delta':>7}")
    for k in sorted(set(cb) | set(co), key=lambda k: -(cb[k] + co[k])):
        print(f"{k:<20}{cb[k]:>6}{co[k]:>16}{co[k] - cb[k]:>+7}")
    ante = lambda rows: Counter(r["final_ante"] for r in rows if not r["won"])  # noqa: E731
    ab, ao = ante(base), ante(other)
    print("losses by ante  net:", [ab[i] for i in range(1, 10)], f" {other_name}:", [ao[i] for i in range(1, 10)])


TS_H, TS_D, TS_F = 6, 6, 16
(F_N, F_POL_PLAY, F_TAC_PLAY, F_TYPE, F_SUBSET, F_INCAND, F_NONE, F_SHORT, F_SIMS, F_NS, F_CANDS,
 F_OVER, F_SAMESC, F_NETBEST, F_NETLESS, F_SOLLESS) = range(16)


def cmd_shadow(args) -> int:
    """Agreement between the net's play / discard decisions and the solver's (shadow run)."""
    path = rows_path("shadow", args.stake).with_suffix(".stats.json")
    st = json.loads(path.read_text())
    a = np.array(st["tactics_stats"], dtype=np.int64).reshape(TS_H, TS_D, TS_F)

    def line(label, v):
        n = max(int(v[F_N]), 1)
        pp, tp, ta = int(v[F_POL_PLAY]), int(v[F_TAC_PLAY]), int(v[F_TYPE])
        both_play = (pp + tp - (n - ta)) // 2
        a_ = pp - both_play          # net plays, solver discards
        b_ = tp - both_play          # net discards, solver plays
        both_disc = ta - both_play
        print(f"{label:<12}{n:>8}{pp / n:>8.3f}{tp / n:>8.3f}{ta / n:>8.3f}{v[F_SUBSET] / n:>8.3f}"
              f"{v[F_INCAND] / n:>8.3f}{v[F_SHORT] / n:>8.3f}"
              f"{(v[F_SUBSET] - 0) / max(both_play + both_disc, 1):>9.3f}"
              f"{a_ / n:>8.3f}{b_ / n:>8.3f}{v[F_NS] / n / 1e3:>9.0f}{v[F_CANDS] / n:>7.1f}"
              f"{v[F_SAMESC] / max(both_play, 1):>8.3f}{v[F_NETBEST] / max(pp, 1):>8.3f}{v[F_SOLLESS] / max(tp, 1):>8.3f}")
    hdr = (f"{'':<12}{'n':>8}{'net play':>8}{'sol play':>8}{'type ag':>8}{'full ag':>8}{'in cand':>8}{'shortct':>8}"
           f"{'sub|type':>9}{'n:P/s:D':>8}{'n:D/s:P':>8}{'us/dec':>9}{'cands':>7}{'samesc':>8}{'netbest':>8}{'solless':>8}")
    print(f"stake {args.stake}: shadow run, {int(a[..., F_N].sum())} play/discard decisions "
          f"({st['env_steps']:,} env steps, {st['wall_s']:.0f}s wall incl. the solver)")
    print(hdr)
    line("all", a.sum((0, 1)))
    print("-- by hands left (before the action)")
    for h in range(TS_H):
        if a[h][:, F_N].sum():
            line(f"hands={h}{'+' if h == 5 else ''}", a[h].sum(0))
    print("-- by discards left")
    for d in range(TS_D):
        if a[:, d, F_N].sum():
            line(f"discards={d}{'+' if d == 5 else ''}", a[:, d].sum(0))
    print("-- hands x discards (n / full agreement)")
    for h in range(TS_H):
        print("  hands=%d: " % h + "  ".join(
            f"d{d}:{int(a[h, d, F_N]):>6}/{a[h, d, F_SUBSET] / max(a[h, d, F_N], 1):.2f}" for d in range(TS_D)))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--stake", type=int, default=1)
    r.add_argument("--panel", default="SOLVE")
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--n", type=int, default=1000)
    r.add_argument("--chunk", type=int, default=256)
    r.add_argument("--threads", type=int, default=6)
    r.add_argument("--max-seconds", type=float, default=170.0)
    p = sub.add_parser("report")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--names", nargs="*")
    p.add_argument("--deaths", default="")
    q = sub.add_parser("shadow")
    q.add_argument("--stake", type=int, default=1)
    for sp in (r, p, q):
        sp.add_argument("--dir", default="", help="results directory (default benchmarks/tactics)")
    args = ap.parse_args()
    if args.dir:
        global OUT_DIR
        OUT_DIR = Path(args.dir)
    return {"run": cmd_run, "report": cmd_report, "shadow": cmd_shadow}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
