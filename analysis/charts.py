"""Charting + dashboard-summary generation for BalatroAI game records.

From a set of ``GameRecord`` / ``Trajectory`` objects, emits matplotlib PNGs
into ``analysis/out/`` plus a machine-readable ``summary.json`` that a
dashboard can consume directly.

Charts
------
(a) single-game score-vs-action and dollars-vs-action curves, annotated with
    blind clears / boss rounds / joker buys                (per game PNG)
(b) ante-reached distribution over the sample
(c) death-cause histogram (which boss/blind ends runs)
(d) joker-frequency bar chart, split win vs loss
(e) mean-ante over training steps, from training/run1/eval_log.csv

Dataviz practice: Okabe-Ito colorblind-safe palette, titled axes with units,
direct labels over legends where it reads cleaner, no chartjunk.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

from recorder import GameRecord  # noqa: E402
from replay import CATALOG_NAMES, Trajectory, catalog_key  # noqa: E402

# Okabe-Ito colorblind-safe qualitative palette.
OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "yellow": "#F0E442", "black": "#000000", "grey": "#999999",
}
WIN_C, LOSS_C = OI["green"], OI["vermillion"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
    "figure.autolayout": True,
})

_OUT = Path(__file__).resolve().parent / "out"


def _joker_name(key: str) -> str:
    """Catalog key -> display name (e.g. 'j_joker' -> 'Joker')."""
    try:
        cid = be_catalog_id(key)
        return CATALOG_NAMES[cid]
    except Exception:
        return key


def be_catalog_id(key: str) -> int:
    import balatro_env as be
    return be.catalog_id(key)


# --------------------------------------------------------------------------
# (a) single-game curves
# --------------------------------------------------------------------------

def chart_single_game(traj: Trajectory, out_path: Path | str) -> Path:
    r = traj.record
    idx = [f.idx for f in traj.frames]
    score = traj.score_series
    dollars = traj.dollars_series

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)

    ax1.plot(idx, score, color=OI["blue"], lw=1.6, label="round chips")
    ax1.set_ylabel("round score (chips)")
    ax1.set_title(
        f"Game {r.seed}  |  ante {r.final_ante}  |  "
        f"{'WON' if r.won else 'died: ' + r.death_cause}  |  "
        f"{r.blinds_beaten} blinds, {r.n_jokers} jokers")

    # boss-round shading
    boss_lbl = False
    for f in traj.frames:
        if f.is_boss:
            ax1.axvspan(f.idx - 0.5, f.idx + 0.5, color=OI["vermillion"],
                        alpha=0.06, lw=0,
                        label=None if boss_lbl else "boss round")
            boss_lbl = True
    # blind clears
    for j, i in enumerate(traj.blind_clear_indices()):
        ax1.axvline(i, color=OI["green"], ls="--", lw=1.0, alpha=0.7,
                    label="blind cleared" if j == 0 else None)
    # joker buys
    jb = traj.joker_buy_indices()
    if jb:
        ax1.scatter(jb, [score[idx.index(i)] for i in jb], marker="^",
                    s=55, color=OI["orange"], zorder=5, label="joker acquired")
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)

    ax2.plot(idx, dollars, color=OI["purple"], lw=1.6)
    ax2.fill_between(idx, dollars, color=OI["purple"], alpha=0.12)
    ax2.set_ylabel("dollars ($)")
    ax2.set_xlabel("action index")

    out_path = Path(out_path)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# (b) ante-reached distribution
# --------------------------------------------------------------------------

def chart_ante_distribution(records: list[GameRecord], out_path: Path | str) -> Path:
    antes = [r.final_ante for r in records]
    lo, hi = min(antes), max(antes)
    bins = list(range(lo, hi + 2))
    win_antes = [r.final_ante for r in records if r.won]
    loss_antes = [r.final_ante for r in records if not r.won]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist([loss_antes, win_antes], bins=bins, stacked=True,
            color=[LOSS_C, WIN_C], label=["loss", "win"],
            edgecolor="white", align="left", rwidth=0.9)
    ax.set_xticks(range(lo, hi + 1))
    ax.set_xlabel("final ante reached")
    ax.set_ylabel("games")
    mean_ante = sum(antes) / len(antes)
    ax.axvline(mean_ante, color=OI["black"], ls=":", lw=1.4)
    ax.text(mean_ante, ax.get_ylim()[1] * 0.95, f" mean {mean_ante:.2f}",
            va="top", fontsize=9)
    ax.set_title(f"Ante reached  (n={len(records)}, "
                 f"win rate {len(win_antes) / len(records):.1%})")
    ax.legend(fontsize=9)
    out_path = Path(out_path)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# (c) death-cause histogram
# --------------------------------------------------------------------------

def chart_death_causes(records: list[GameRecord], out_path: Path | str,
                       top: int = 15) -> Path:
    causes = Counter(r.death_cause for r in records if not r.won)
    n_win = sum(1 for r in records if r.won)
    items = causes.most_common(top)
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = [OI["grey"] if lab in ("Small Blind", "Big Blind")
              else OI["vermillion"] for lab in labels]

    fig, ax = plt.subplots(figsize=(8, max(4.5, 0.42 * len(labels) + 1.5)))
    y = range(len(labels))
    ax.barh(list(y), vals, color=colors, edgecolor="white")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("games ended here")
    ax.set_title(f"What ends runs  (losses={len(records) - n_win}, "
                 f"wins={n_win})\nred = boss blind, grey = small/big blind")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v}", va="center", fontsize=9)
    out_path = Path(out_path)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# (d) joker frequency, win vs loss
# --------------------------------------------------------------------------

def chart_joker_frequency(records: list[GameRecord], out_path: Path | str,
                          top: int = 15) -> Path:
    win_recs = [r for r in records if r.won]
    loss_recs = [r for r in records if not r.won]
    win_c: Counter = Counter()
    loss_c: Counter = Counter()
    for r in win_recs:
        win_c.update(set(r.joker_keys_final))
    for r in loss_recs:
        loss_c.update(set(r.joker_keys_final))

    overall = Counter()
    for r in records:
        overall.update(set(r.joker_keys_final))
    keys = [k for k, _ in overall.most_common(top)]
    if not keys:
        keys = []
    names = [_joker_name(k) for k in keys]

    # normalize to per-game rate so win/loss are comparable despite class imbalance
    nw = max(len(win_recs), 1)
    nl = max(len(loss_recs), 1)
    win_rate = [win_c[k] / nw for k in keys]
    loss_rate = [loss_c[k] / nl for k in keys]

    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.5 * len(keys) + 1.5)))
    y = range(len(keys))
    h = 0.4
    ax.barh([i + h / 2 for i in y], win_rate, height=h, color=WIN_C,
            label=f"wins (n={len(win_recs)})", edgecolor="white")
    ax.barh([i - h / 2 for i in y], loss_rate, height=h, color=LOSS_C,
            label=f"losses (n={len(loss_recs)})", edgecolor="white")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("fraction of games holding the joker at game end")
    ax.set_title("Joker frequency: wins vs losses")
    ax.legend(fontsize=9)
    out_path = Path(out_path)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# (e) mean ante over training steps
# --------------------------------------------------------------------------

def chart_training_curve(eval_log_csv: Path | str, out_path: Path | str) -> Path | None:
    p = Path(eval_log_csv)
    if not p.exists():
        return None
    steps, ante, winr = [], [], []
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["timesteps"]))
            ante.append(float(row["mean_ante"]))
            winr.append(float(row["win_rate"]))
    if not steps:
        return None
    xm = [s / 1e6 for s in steps]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(xm, ante, color=OI["blue"], lw=1.8, marker="o", ms=3.5,
            label="mean ante (eval)")
    ax.axhline(3.293, color=OI["grey"], ls="--", lw=1.2)
    ax.text(xm[-1], 3.293, " Phase-0 gate 3.293", va="bottom", ha="right",
            fontsize=8.5, color=OI["grey"])
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel("mean ante (200 SOLVE seeds, greedy)")
    ax.set_title("Learning curve: eval mean ante vs training steps")

    ax2 = ax.twinx()
    ax2.plot(xm, [w * 100 for w in winr], color=OI["orange"], lw=1.4,
             marker="s", ms=3, alpha=0.85, label="win rate")
    ax2.set_ylabel("win rate (%)", color=OI["orange"])
    ax2.tick_params(axis="y", colors=OI["orange"])
    ax2.grid(False)

    lines = ax.get_lines()[:1] + ax2.get_lines()[:1]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left",
              fontsize=9)
    out_path = Path(out_path)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# summary.json
# --------------------------------------------------------------------------

def _record_meta(r: GameRecord) -> dict[str, Any]:
    return {
        "seed": r.seed, "won": r.won, "final_ante": r.final_ante,
        "final_round": r.final_round, "final_score": r.final_score,
        "final_dollars": r.final_dollars, "blinds_beaten": r.blinds_beaten,
        "death_cause": r.death_cause, "n_jokers": r.n_jokers,
        "joker_keys_final": r.joker_keys_final,
        "joker_names_final": [_joker_name(k) for k in r.joker_keys_final],
        "hand_type_counts": r.hand_type_counts, "n_actions": r.n_actions,
    }


def _traj_arrays(traj: Trajectory) -> dict[str, Any]:
    return {
        "seed": traj.record.seed,
        "action_index": [f.idx for f in traj.frames],
        "score": traj.score_series,
        "dollars": traj.dollars_series,
        "blind_clears": traj.blind_clear_indices(),
        "boss_frames": traj.boss_frame_indices(),
        "joker_buys": traj.joker_buy_indices(),
        "outcome_matches": traj.outcome_matches,
    }


def build_summary(
    records: list[GameRecord],
    best: list[GameRecord],
    worst: list[GameRecord],
    trajectories: dict[str, Trajectory],
    out_path: Path | str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Aggregate stats + best/worst metadata + per-game score/dollars arrays."""
    n = len(records)
    antes = [r.final_ante for r in records]
    wins = [r for r in records if r.won]
    death = Counter(r.death_cause for r in records if not r.won)
    ante_hist = Counter(antes)

    joker_win: Counter = Counter()
    joker_loss: Counter = Counter()
    for r in records:
        (joker_win if r.won else joker_loss).update(set(r.joker_keys_final))

    summary = {
        "schema": "balatro-analysis-summary/1",
        "engine_commit": records[0].engine_commit if records else "unknown",
        "n_games": n,
        "aggregate": {
            "win_rate": len(wins) / n if n else 0.0,
            "mean_ante": sum(antes) / n if n else 0.0,
            "median_ante": sorted(antes)[n // 2] if n else 0,
            "max_ante": max(antes) if n else 0,
            "mean_blinds_beaten": (sum(r.blinds_beaten for r in records) / n
                                   if n else 0.0),
            "mean_final_dollars": (sum(r.final_dollars for r in records) / n
                                   if n else 0.0),
            "mean_actions_per_game": (sum(r.n_actions for r in records) / n
                                      if n else 0.0),
        },
        "ante_histogram": {str(k): ante_hist[k]
                           for k in sorted(ante_hist)},
        "death_causes": dict(death.most_common()),
        "joker_frequency": {
            "wins": {k: joker_win[k] for k in joker_win},
            "losses": {k: joker_loss[k] for k in joker_loss},
            "n_wins": len(wins), "n_losses": n - len(wins),
        },
        "best": [_record_meta(r) for r in best],
        "worst": [_record_meta(r) for r in worst],
        "trajectories": {seed: _traj_arrays(t)
                         for seed, t in trajectories.items()},
    }
    if extra:
        summary.update(extra)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, separators=(",", ":")),
                        encoding="utf-8")
    return out_path


# --------------------------------------------------------------------------
# one-call driver
# --------------------------------------------------------------------------

def generate_all(
    records: list[GameRecord],
    best: list[GameRecord],
    worst: list[GameRecord],
    trajectories: dict[str, Trajectory],
    out_dir: Path | str = _OUT,
    eval_log_csv: Path | str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Emit the full chart set + summary.json. Returns {name: path}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made: dict[str, Path] = {}

    made["ante_distribution"] = chart_ante_distribution(
        records, out_dir / "ante_distribution.png")
    made["death_causes"] = chart_death_causes(
        records, out_dir / "death_causes.png")
    made["joker_frequency"] = chart_joker_frequency(
        records, out_dir / "joker_frequency.png")
    if eval_log_csv:
        tc = chart_training_curve(eval_log_csv, out_dir / "training_curve.png")
        if tc:
            made["training_curve"] = tc

    # single-game charts for the highlighted trajectories
    for tag, traj in trajectories.items():
        safe = tag.replace("/", "_")
        made[f"game_{safe}"] = chart_single_game(
            traj, out_dir / f"game_{safe}.png")

    made["summary"] = build_summary(
        records, best, worst, trajectories, out_dir / "summary.json",
        extra=extra)
    return made
