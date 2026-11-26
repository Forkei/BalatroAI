# Phase-0 heuristic baseline (pre-RL calibration bot)

*2026-07-17. Bot: `engine/examples/phase0.rs`. Engine: `engine/` (Rust, full content —
jokers/consumables/vouchers/bosses/tags/packs). Red deck, White stake, fresh-profile pools.
Built and run with `cargo build --release`.*

This is the number that gates M2 (docs/ARCHITECTURE.md, "Course corrections" #1): the RL
agent must beat this baseline **on identical seeds**. It replaces the non-comparable
cross-simulator anchors (balatro-rl's 2.35% PPO win rate; jackdaw greedy's mean ante 2.675,
0/200 wins — our engine baseline plays the full game, including shop/economy, so it should
and does beat the jackdaw calibration).

## Headline numbers (n = 2000 seeds, `SOLVE0000`..`SOLVE1999`)

| Metric | Full bot | Blind-play only (no shop), n=200 |
|---|---|---|
| **Win rate (cleared ante 8)** | **20/2000 = 1.00%** | 0/200 = 0.00% |
| Mean ante reached (win = 9) | **3.293** | 1.635 |
| Median ante | 3 | 2 |
| Mean blinds beaten / run | 8.25 | 2.94 |
| Mean final dollars | 17.43 | 22.89 |
| Throughput (full runs/sec, single core) | 25.8 | 55.4 |
| Engine panics / anomalies | 0 / 0 | 0 / 0 |

Ante distribution, full bot (death ante; "won" = cleared ante 8):

| Ante | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | won |
|---|---|---|---|---|---|---|---|---|---|
| Runs | 186 | 415 | 647 | 396 | 221 | 58 | 43 | 14 | 20 |

Ante distribution, blind-play only (n=200): ante 1: 73, ante 2: 127. Without the shop the
bot never passes ante 2 — the economy/synergy layer is worth ~1.7 antes of mean progress
and all 20 wins. (Also directly comparable to the old jokerless `solver_bot`.)

### Per-ante loss attribution (full bot, 1980 losses)

Deaths by ante and blind (Small / Big / Boss):

| Ante | Small | Big | Boss |
|---|---|---|---|
| 1 | 7 | 53 | 126 |
| 2 | 65 | 116 | 234 |
| 3 | 100 | 192 | 355 |
| 4 | 67 | 130 | 199 |
| 5 | 42 | 85 | 94 |
| 6 | 7 | 15 | 36 |
| 7 | 3 | 13 | 27 |
| 8 | 3 | 3 | 8 |

Boss blinds cause 54% of deaths; the ante-3 boss is the single biggest killer (355 = 18%
of all runs). Top killer bosses across the run set: The Wall (91), The Needle (85),
The Water (83), The Mouth (76), The Flint (70), The Manacle (67), The Pillar (63),
The Window (56) — i.e. mostly chip-requirement multipliers and resource-denial bosses,
which is exactly where a myopic per-hand policy is weakest.

## Methodology

Seeds: `SOLVE0000`..`SOLVE1999` (`format!("SOLVE{i:04}")`), FNV-1a-64 hash of the
newline-joined list: **`26ae8b60a25fd915`** (shop-disabled subset `SOLVE0000`..`SOLVE0199`:
`1547bf1cc15a64d9`). Runs play to win (ante 8 boss cleared → run ends; no endless) or
game over. Fully deterministic: same seed → same trajectory.

**Blind play** — score-aware best-subset:
1. Enumerate all 1..5-card subsets, rank per subset-size by `solver::estimate_play`
   (static, joker-blind), keep the top 10 per size (≤50 candidates; every size stays
   represented for bosses like The Psychic).
2. Score each candidate **exactly** by cloning the whole `Game` and calling `play()` on
   the clone — joker effects, boss debuffs and card RNG included. The clone shares the
   RNG state, so the chosen play reproduces the same score on the real game.
3. If best score < (blind remaining) / hands_left and discards remain: discard the up-to-5
   lowest-rank cards not in the best subset (stones never discarded first). Else play.
4. Blind skip: never (v1).

**Shop policy** — static joker tier list derived from effect class
(xmult/copy = 5 > scaling mult & retriggers = 4 > flat mult = 3 > chips/misc = 2 >
situational = 1 > self-sabotaging = 0 (never); economy jokers promoted to tier 4 while
ante ≤ 3). Rules, in priority order each shop visit:
- Use inventory consumables: planets / Hermit / Temperance / Black Hole / Judgement
  immediately; sell anything the bot can't use from the shop state (targeted tarots).
- Buy the voucher when dollars > 20 (skipping Hieroglyph/Petroglyph — the permanent
  hand/discard loss is bad for a fixed heuristic).
- Buy the best-tier affordable joker into a free slot: tier ≥ 4 (or < 3 jokers owned)
  ignores the interest reserve, otherwise require ≥ $25 left after the buy. When full,
  sell a strictly tier-dominated joker for a tier-better affordable one (tier ≥ 3).
  Jokers the engine stubs as placeholders (`Joker::by_key` = None) are never bought.
- Buy-and-use shop planets ($15 reserve, waived at ante ≤ 2) and Hermit (when ≥ $10).
- Buy + open packs: Celestial ($15 reserve, waived ante ≤ 2 — pick the planet of the
  most-played hand, Black Hole first), Arcana ($20 reserve — picks by a fixed tarot
  priority: Judgement > Hermit > Emperor/High Priestess > Temperance > enhancement tarots
  targeting the highest-rank cards), Buffoon only with a free joker slot ($25 reserve or
  < 2 jokers). Standard/Spectral packs never bought.
- Reroll once per shop when dollars ≥ 15, a joker slot is free, and the shop is weak
  (no implemented tier-≥3 joker on offer).

**Sanity soak**: every run wrapped in `catch_unwind` with a per-run action trace;
a panic reports seed + trace. Result: **0 panics, 0 anomalies in 2200 runs**
(~18,000 blinds, plus ~50 exact clone-simulated plays per decision).

## Interpretation / calibration anchors

- Random-legal floor (jackdaw): mean ante 1.0. Jackdaw greedy (no shop, no joker scoring):
  2.675, 0% wins. **This baseline: mean ante 3.293, 1.00% wins** — the gap vs jackdaw
  greedy comes from exact joker-aware play scoring plus the economy layer (the shop-off
  ablation, 1.635, is *below* jackdaw greedy because our engine has real bosses at every
  ante 1-2 boss fight, which jackdaw's greedy never reached with full boss effects).
- **RL gate (M2)**: beat win rate 1.00% and mean ante 3.293 on the same 2000-seed list
  (hash `26ae8b60a25fd915`). Known external art for context only: 2.35% PPO
  (cross-sim, not comparable), ~60% frontier-LLM (BalatroBench), ~70% human-ish target.
- Throughput note: 25.8 full runs/sec single-core *including* ~50 Game clones + exact
  play evaluations per decision — the observation that "the engine is fast enough to
  brute-force exact scoring" holds. Blind-play-only runs at 55 runs/sec.
- The loss table says the next win-rate unlocks are (1) boss-aware planning (The Wall /
  Needle / Water / Mouth account for 17% of deaths), (2) hand-level scaling past ante 4
  (playing power, not economy, is the binding constraint late).

## Repro

```
cd engine
cargo run --release --example phase0            # 2000 full + 200 shop-disabled
cargo run --release --example phase0 -- 100 20  # smaller smoke batch
```
