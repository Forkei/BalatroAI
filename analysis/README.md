# analysis/ — game recording, replay, and charting

Reusable infrastructure for recording BalatroAI games, replaying them exactly,
and turning batches of games into charts + a dashboard-ready `summary.json`.

## Why this is cheap

A Balatro game is **fully deterministic** from `(seed, config, action-sequence)`.
Given those three, the engine reconstructs every intermediate state exactly. So:

- **Recording is tiny** — seed + config + the list of action dicts + an outcome
  summary. ~1.5–4 KB compact JSON per game; ~260 B/game amortized in `jsonl.gz`.
- **Replay is exact** — re-drive `BalatroEnv` with the same seed + actions.

…but **only on the engine version that produced the record**. Every record
stamps `engine_commit` (repo `HEAD`, suffixed `-dirty` if `engine/` or
`engine-py/` have uncommitted changes). `replay()` warns loudly on a mismatch
and downgrades its outcome assertion to a warning, because a different engine
may diverge.

## Modules

| file | what |
|---|---|
| `recorder.py` | `GameRecord` schema + compact JSON / `jsonl.gz` IO; `Recorder` with best-N/worst-N heaps and optional `log_all`. |
| `replay.py`   | `replay(record) -> Trajectory` (exact re-drive + per-action state capture + outcome assert); `rollout_and_record(policy, seeds)` (play the net, record on the current engine); `load_policy(ckpt)`. |
| `charts.py`   | matplotlib PNGs (Okabe-Ito palette) + `summary.json`. |
| `demo.py`     | end-to-end demo over the trained `best.pt`. |

## Schema — `GameRecord` (schema_version 1)

Replay inputs (everything the engine needs):

- `seed: str` — the **resolved** engine seed (`info["seed"]` at reset), exact
  even when launched from an int.
- `config: {deck, stake, unlock}` — metadata. The engine currently only models
  Red deck / White stake / fresh-profile pools; these are pinned, not tunable.
- `actions: list[dict]` — the exact action dicts passed to `env.step`, in order.

Outcome summary (derived; lets you filter/rank without replaying):

`won`, `final_ante`, `final_round`, `final_score` (chips in the final blind
attempt), `final_dollars`, `blinds_beaten`, `death_cause` (boss/blind display
name, or `"win"`), `n_jokers`, `joker_keys_final`, `hand_type_counts`.

Provenance: `schema_version`, `engine_commit`, `n_actions`.

## Usage

Build the wheel once (Windows, per `engine-py/README.md`), then use the venv's
Python for everything:

```powershell
engine-py\.venv\Scripts\python.exe analysis\demo.py --n 500 --batch 64
```

Programmatic:

```python
from recorder import Recorder, default_key, save_jsonl_gz
from replay import load_policy, rollout_and_record, replay
import charts

pol = load_policy("training/run1/checkpoints/best.pt", device="cpu")
records = rollout_and_record(pol, [f"SOLVE{i:04d}" for i in range(500)],
                             greedy=True, batch_size=64)

with Recorder(best_n=10, worst_n=10, key=default_key,
              log_all_path="analysis/out/all_games.jsonl.gz") as rec:
    rec.extend(records)
    best, worst = rec.best(), rec.worst()

traj = replay(best[0])                      # exact re-drive, per-action frames
charts.generate_all(records, best, worst,
                    trajectories={best[0].seed: traj},
                    out_dir="analysis/out",
                    eval_log_csv="training/run1/eval_log.csv")
```

`default_key = lambda r: (r.final_ante, r.final_score)` — deeper runs rank
higher; pass any `key` to `Recorder` to rank differently (e.g. add
`final_round` as a tiebreaker, or `final_dollars` for economy studies).

## Outputs (`analysis/out/`)

- `all_games.jsonl.gz` — every recorded game (if `log_all` set).
- `ante_distribution.png`, `death_causes.png`, `joker_frequency.png`,
  `training_curve.png`, `game_<seed>.png` (per highlighted game).
- `summary.json` — aggregate stats + best-N/worst-N metadata + per-game
  `score`/`dollars` trajectory arrays. Feeds an interactive dashboard.

## Hooking the Recorder into training (`train_v2.py`)

Recording eval games is **free** — the eval loop already plays them greedily.

1. In `run_eval`, build a `GameRecord` at each episode's `done`. The vec loop
   already tracks `blinds` per env and the final `info`; accumulate the
   per-env action dicts (the `dicts` list it already builds) and hand-type
   counts from `info["last_play"]`, then call `_GameBuilder.finish` (or
   assemble a `GameRecord` directly). Because eval is greedy on the fixed
   `SOLVE0000..0199` seeds, these records are stable, comparable checkpoints.

2. Keep a persistent `Recorder(best_n=..., worst_n=...,
   log_all_path=run_dir/"eval_games.jsonl.gz")` across evals (or one per eval
   if you want per-checkpoint reservoirs). `rec.add(record)` is O(log N) and
   negligible next to inference.

3. Point `charts.chart_training_curve` at `run_dir/"eval_log.csv"` (already
   written by `train_v2`) and `generate_all` at the reservoir for a live
   dashboard while training.

`rollout_and_record` in `replay.py` is a drop-in for step 1 outside the eval
loop (fresh seeds), and its records are guaranteed replay-consistent because
they are produced on the current engine.

## Size / throughput notes

- Per-game record: ~1.5–4 KB compact JSON (dominated by the action list at
  ~5–12 B/action; the outcome summary is a fixed ~300 B). `jsonl.gz` amortizes
  to ~260 B/game. 500 games ≈ 0.13 MB gz.
- Rollout throughput: CPU inference of the 4.5M-param net, batched over a pool
  of `--batch` independent envs, plays a few games/sec on a laptop CPU (short
  early-checkpoint games); a GPU or larger batch scales it up. Replay is much
  faster (no net) — engine-bound at tens of thousands of steps/sec.

## Engine-version pinning (read this)

A record only replays **exactly** on the engine commit that made it. Records
made by `rollout_and_record` on the current engine always replay here. Records
from another engine version will warn on `replay()` and may diverge — treat
`engine_commit` as part of the record's identity. The demo's `best.pt` records
are pinned to the current (cert-fixed) engine; the definitive agent comes after
the scoring fix + run 2, at which point re-record rather than replaying old
files across the version boundary.
