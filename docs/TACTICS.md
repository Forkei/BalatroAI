# In-round tactics: how much win rate is left in "which cards to play / discard"?

Task T of the local R&D week (2026-11-20). Code: `engine/src/tactics.rs` (solver),
`engine-py/src/core.rs` + `lib.rs` (env wiring, config keys, statistics),
`engine-py/python/tactics_eval.py` (measurement), tests `engine-py/tests/tactics.rs`.
Per-seed rows of every number below: `benchmarks/tactics/*.csv` (+ `*.stats.json`).

## 0. Answer in five lines

* A fair search-based tactician (K determinized worlds + base-policy rollouts, one
  decision costs 10-60 ms) lifts run6c from **0.771 to 0.815 (K=16, +4.4 +/- 2.6)** and
  0.803 (K=32, +3.2 +/- 2.7) on SOLVE0000-0999 White, paired, when it takes over the
  net's play AND discard decisions. At K=8 it does nothing (0.771). So in-round tactics
  are worth roughly **+3 to +4 points** for this net with this solver; I cannot show more.
* **The gain is in discarding, not in picking the play.** Replacing only the subset of the
  net's plays (MaxPlay / Lookahead / Rollout) does not help (0.769 / 0.740 / 0.767 vs 0.771);
  replacing play-or-discard moves the win rate.
* **The gain is early.** P(die at ante 1) falls 3.7% -> 0.8%, ante 2 2.0% -> 0.1-0.3%,
  ante 5 2.9% -> 1.6%; the hazard in antes 6-8 is unchanged or slightly higher (the saved
  early runs are weak and die later). Late deaths (Violet Vessel, Wall, Eye, Needle at
  ante 7-8) are not tactical for this solver.
* The solver is **not** stronger than the net late in the game (its base policy alone, with
  no search, is 11 points below the net), so this is a lower bound on the tactical headroom
  there, not a measurement of it.
* Recommendation: **(a) tactician at decision time in eval/deployment** (K=16, free
  +3-4 points, ~10-30 ms per hand decision), optionally **(c) distil it** for the
  early antes later; do **not** put it in the training env (**(b)**: 20-30x slower than the
  trainer, and the part of the game it would automate is the early game that RL already mostly solves).
  Section 8.

## 1. What was built

All of it is OFF by default; golden digests (v3 and v4) are unchanged.

### 1.1 `balatro_engine::tactics` (engine crate)

```rust
let mut t = Tactician::new(TacticsConfig { kind: TacticianKind::Rollout, k_worlds: 16, ..Default::default() });
let d: Option<Decision> = t.decide(&game, solver_seed, Scope::Hand);   // &Game: never mutated
// Decision { choice: Choice::Play(positions) | Choice::Discard(positions), n_candidates, n_sims, shortcut, value }
let cands: Vec<Choice> = t.candidate_set(&game, solver_seed, Scope::Hand);
let world: Game = sample_world(&game, seed);                           // the fair determinization
```

* `TacticianKind`: `MaxPlay` (best previewed play, never discards), `Lookahead1` (apply the
  candidate once in each world, take the best previewed score of the redrawn hand, project it
  over the remaining hands, rank by the objective; no rollouts), `Rollout` (the full thing),
  plus `Heuristic` (the rollout base policy alone: a diagnostic, not one of the requested variants).
* `Scope::Plays` (candidates are plays only) / `Scope::Hand` (plays and discards).
* `TacticsConfig`: `k_worlds` (16), `max_play_cands` (10), `max_discard_cands` (6, after the
  stage-A ranking), `objective: Objective {w_progress 0.05, w_hands 0.004, w_discards 0.0005,
  w_excess 0.002, w_money 0.0005}` (P(clear) = 1.0 dominates; the rest are tie-breakers in
  probability units), `halving` (sequential halving over the candidates: stages at K/4, K/2, K
  worlds keeping 1/2 then 1/4), `shortcut_clear` (play the best play at once when its luck-free
  preview clears the blind in every sampled world: 31-39% of decisions), `reorder_copiers`,
  `margin` (noise guard, 0 = off, tried 0.03: no effect), `pace_mult`, `base_samples`,
  `stage_a_samples`.
* Module docs of `tactics.rs` hold the fairness argument, the candidate generator, the base
  policy and the objective in full.

**Fairness (the solver never reads hidden information).** The only way it looks at the real
`Game` is `sample_world`: the unseen pool (draw pile + face-down hand cards, exactly the
multiset the observation pools) is put in a CANONICAL order (sorted by `sort_id`: the SET of
ids in the pool is public, its stored order is not), shuffled with the solver's private
SplitMix64, and the clone's RNG is reseeded from the solver seed. Every root preview
(candidate generation, MaxPlay, the shortcut) is computed on sampled worlds, averaged over
min(K, 6) of them when a face-down card is in hand, never on the real hand. Found on the way:
`Game::determinize` itself shuffles the pool in its STORED order, so the same seed gives
different worlds for different true orders; fine for MCTS statistics, wrong for a decision
that must be invariant, hence the canonical sort here (determinize.rs untouched).

**Candidates.** Plays: grouped by the cards that score (a Pair with different kickers is one
play); per group a "full" variant (the most low-value non-scoring cards, up to 5: same score,
junk cycled for free) and a "bare" variant; top 3 groups, then the best group of each hand
type, then the rest, up to 10. Discards (scope Hand, discards left, a non-empty draw pile):
a family of up to ~60 sets (complement of the scoring cards of the top 3 plays, lowest-k for
k=1..5, keep each suit with >= 3 cards, the 3 best straight windows, all sets / each rank group
on its own / the best set, top-j cards, best play + j kickers), ranked by the mean best
previewed score after ONE redraw over 6 common random permutations of the unseen pool, best 6
go to the rollouts. Forced (Cerulean Bell) cards are always included.

**Base policy** (inside rollouts): play the best previewed play if it clears the blind, if no
discard is left, or if it is on pace (`best >= (required - chips) / hands_left`); else
discard the keep-set (best play's scoring cards / biggest suit group / best straight window /
all pairs) with the best mean previewed score after one random redraw, throwing at most 5
other cards. Ties between equal-scoring plays prefer the one that dumps the most junk
(section 5.1). Rollouts stop at RoundEval / GameOver: no shop is ever simulated.

### 1.2 Env wiring (`engine-py`)

New config keys (README table): `tactician` (`"none"` | `"maxplay"` | `"lookahead"` |
`"rollout"` | diagnostic `"heuristic"`), `tactician_k`, `tactician_scope` (`"plays"` | `"hand"`),
`tactician_shadow`, `tactician_max_ante`. The override happens inside `EnvCore::step_masked`
(so the dict API and `step_arrays` both get it): the policy's action is validated first, then, if it
is a play/discard (scope `plays`: only a play), replaced by the solver's choice, which is
re-validated against the same masks (a rejected replacement keeps the policy's action; the
counter `tac_rejects` stayed 0 everywhere). Other action types are never touched. Solver
seed = hash(episode seed, per-env call counter): reproducible, independent of thread scheduling.
`tactician_shadow` computes the decision (scope hand) for every policy play/discard but applies the
policy's action, and fills `tactics_stats()`: per (hands left, discards left) counters for
agreement, candidate-set membership, time, shortcut rate, preview-based play quality.
Shadow runs are bit-identical to the plain net (paired delta 0.000, 0 flips).

### 1.3 Tests (all pass; `cargo test --release` in `engine/` and `engine-py/`, golden digests green)

`engine-py/tests/tactics.rs`:

| test | what | size |
|---|---|---|
| `solver_never_mutates_the_game_or_its_rng` | `format!("{game:?}")` + RNG digest equal before/after, all 3 kinds x both scopes | 2,400 states, 2,000+ decisions |
| `hidden_information_cannot_change_the_decision` | state A and B = A after `Game::determinize(other seed)` (public info identical: asserted; true draw order differs in 100% of pairs): identical decision, identical `n_sims`, bit-identical value, identical candidate set, all kinds x scopes | 1,400 pairs, 343 with a face-down card in hand, 8,400 decisions. Teeth: on 202 pairs a leaky MaxPlay that previews the REAL hand would have chosen differently |
| `every_decision_is_legal_under_the_env_masks` | `EnvCore::validate` of the decision; Plays scope returns only plays | 20,500 states, all 15 decks, stakes 1/3/5/8, all 28 bosses forced, incl. 266 forced-card (Cerulean Bell), 503 Psychic, 873 face-down states; 32,968 plays + 8,032 discards, 0 `None` |
| `deterministic_in_state_seed_and_config` | same state + seed -> same decision across instances and repeats (a different solver seed changes the decision in 222 of 400 states: mostly filler among tied plays and near-equal discards) | 400 states |
| `maxplay_equals_the_argmax_of_the_preview` | chosen play's luck-free preview score == max over `preview_subsets()` | 800+ states |
| `env_wiring_scopes_shadow_and_reproducibility` | default config has no tactician; shadow does not change the game; override reproducible; `plays` leaves discards alone, `hand` turns a discard into the play; non-hand actions untouched; `tactician_max_ante` cap | |
| `bench_cost_per_decision` (ignored) | single-thread us per decision | section 7 |

## 2. Measurement protocol

`engine-py/python/tactics_eval.py` (`run`, `report`, `shadow`), `evalkit.run_panel` with
`env_extra`, chunk 256, 6 env threads, GPU only for the net's forward (VRAM fraction 0.25;
`resguard.Guard` gate commit >= 9 GB / RAM >= 2.5 GB before every launch, paused by itself several times). The solver is CPU-bound, so one 256-game chunk of the K=32 runs took 5-7 min of wall (the GPU
forward is a few percent of it); K=8/16 chunks 1-2.5 min.
Net: run6c (`run6c_white_best_g359.pt`), greedy, Red deck, `unlock_mode random`,
SOLVE0000-0999, White stake, `obs_version 4` + `auto_order`. Paired comparisons on identical seeds,
95% CI = 1.96 x standard error of the per-seed difference.

**Baseline reproduction.** Net alone in my build: **0.771** (mean ante 8.19) vs the baseline file
`run6c_white_s1_random_greedy_envv4_autoorder_SOLVE0000-0999.csv` 0.765: paired +0.006 +/- 0.007
(12 seeds flip, 9 loss->win, 3 win->loss: the later `auto_order` search-on-change commit),
inside the required 0.765 +/- 0.03.

## 3. Results, White stake, SOLVE0000-0999 (n = 1000)

| configuration | win | mean ante | paired d_win (95% CI) | flips +/- | steps/game |
|---|---|---|---|---|---|
| **net alone** | **0.771** | 8.19 | - | - | 218 |
| scope plays, MaxPlay | 0.769 | 8.30 | -0.002 +/- 0.024 | +74/-76 | 221 |
| scope plays, Lookahead1 (K=16) | 0.740 | 8.01 | -0.031 +/- 0.027 | +78/-109 | 214 |
| scope plays, Rollout K=16 | 0.767 | 8.20 | -0.004 +/- 0.025 | +82/-86 | 218 |
| scope hand, MaxPlay (never discards) | 0.458 | 5.88 | -0.313 +/- 0.034 | +43/-356 | 144 |
| scope hand, Lookahead1 (K=16) | 0.642 | 7.71 | -0.129 +/- 0.031 | +67/-196 | 211 |
| scope hand, Rollout K=8 | 0.771 | 8.36 | +0.000 +/- 0.028 | +103/-103 | 226 |
| **scope hand, Rollout K=16** | **0.815** | 8.53 | **+0.044 +/- 0.026** | +112/-68 | 229 |
| scope hand, Rollout K=32 | 0.803 | 8.55 | +0.032 +/- 0.027 | +110/-78 | 230 |
| scope hand, Rollout K=32, only antes <= 3 | 0.793 | 8.47 | +0.022 +/- 0.025 | +95/-73 | 225 |
| diagnostic: base policy alone (Heuristic), scope hand | 0.660 | 8.05 | -0.111 +/- 0.030 | +64/-175 | 211 |
| ablation: MaxPlay, ties -> FEWEST cards, scope plays | 0.689 | 7.84 | -0.082 +/- 0.026 | +52/-134 | 209 |

Notes.
* Rollout K=16 and 32 are the same solver with different budgets; their difference (0.815 vs
  0.803) is noise (the CI of one paired delta is +/-2.6). On the independent DEV panel (n=500, the
  panel the solver was tuned on, so optimistic): K=8 +2.2, K=16 +4.2, K=48 +5.4 (+/-3.6 each),
  so there may be a little more at larger K; I did not have the CPU budget for K=64+ at n=1000
  (K=32 already takes ~6 min per 256 games on this shared box). K=8 probably sits below the noise
  floor of the halving schedule (its first stage evaluates every candidate in K/4 = 2 worlds).
* Scope plays moves nothing: the net's choice of subset is already as good as the exact preview
  argmax (and the solver's rollouts on top of it add nothing measurable).
* Never discarding is catastrophic (-31 points): discards are where tactics happen.
* The base policy alone is 11 points below the net; search on top of it is worth +15.5
  (0.660 -> 0.815). The solver is limited by its base policy, not by the net's strength.

### 3.1 Stake 3 and 5 (n = 500 each, SOLVE0000-0499)

Net alone vs the best variant measured (scope hand, Rollout K=32; same seeds, paired):

| stake | net win | net ante | Rollout K=32 win | ante | paired d_win (95% CI) | d_ante | flips +/- |
|---|---|---|---|---|---|---|---|
| 3 Green | 0.246 | 5.99 | **0.316** | 6.78 | **+0.070 +/- 0.040** | +0.79 +/- 0.21 | +71/-36 |
| 5 Blue | 0.064 | 4.36 | **0.096** | 5.11 | **+0.032 +/- 0.026** | +0.75 +/- 0.20 | +30/-14 |

(These net numbers are for the v4 env with `auto_order`, not the older v3-env stake table of
the development log 1.2.) The gain is larger where the margins are thinner: the early hazard
collapses again (stake 3: ante 1 6.2% -> 1.2%, ante 2 7.2% -> 1.6%; stake 5: ante 1 15.0% -> 3.2%,
ante 2 10.1% -> 6.2%, ante 4 30.7% -> 25.6%) while the ante >= 5 hazards do not improve (stake 5 ante 5:
48.5% -> 47.3%; stake 3 ante 6-7 slightly worse, saved runs are weak). Losses to the Small / Big Blind
at stake 5: 226 -> 165 (of 500 games), the Wall / Fish / Flint / Needle rise (+11 / +9 / +10 / +7:
more games survive to meet them). The solver was tuned on White stake only.

### 3.2 Which deaths does the tactician remove? (n = 1000)

Conditional hazard P(die at ante a | reached ante a):

| P(die at ante a / reached a) | a1 | a2 | a3 | a4 | a5 | a6 | a7 | a8 |
|---|---|---|---|---|---|---|---|---|
| net | 3.7% | 2.0% | 0.6% | 0.7% | 2.9% | 1.9% | 3.8% | 9.6% |
| Rollout K=16 | 0.8% | 0.3% | 0.7% | 1.1% | 1.6% | 2.6% | 4.0% | 8.7% |
| Rollout K=32 | 0.8% | 0.1% | 0.2% | 0.5% | 1.7% | 3.2% | 5.2% | 9.5% |
| Rollout K=32, antes <= 3 only | 0.8% | 0.1% | 0.2% | 1.2% | 3.2% | 2.9% | 5.8% | 8.4% |

Games reaching ante 1..8: net 1000 / 963 / 944 / 938 / 931 / 904 / 887 / 853; K=16 1000 / 992 / 989 / 982 / 971 / 955 / 930 / 893.

Deaths by the blind being played, net vs Rollout K=16 (top rows; full tables via
`tactics_eval.py report --deaths hand_rollout_k16`):

| killed by | net | K=16 | | killed by | net | K=16 |
|---|---|---|---|---|---|---|
| Violet Vessel (ante 8) | 53 | 55 | | Small Blind | 15 | **4** |
| Big Blind | 23 | **18** | | The Hook | 8 | **0** |
| Crimson Heart | 21 | **15** | | The Club | 7 | **2** |
| The Needle | 16 | **12** | | The Water | 7 | 10 |
| The Eye | 14 | **8** | | The Wall | 13 | 11 |
| losses in total | 229 | 185 | | losses at ante 1 / 2 | 37 / 19 | 8 / 3 |

* Removed: ante-1/2 deaths (Small / Big Blind: the "narrow shortfall with a dealt-out
  hand" deaths of the development log 1.3), The Hook, The Club, The Eye; the Needle 16 -> 12, Crimson Heart 21 -> 15.
* Not removed: Violet Vessel (53 -> 55) and the other ante-7/8 deaths. These blinds
  (300k+ chips at White ante 8) need joker scaling, not a better discard; deaths at ante 7-8
  are 115 of the 185 remaining losses.
* Slightly worse with the tactician: face-down bosses (The Mark 0 -> 2, The Wheel 0 -> 2, The
  House 2 -> 4, The Fish 5 -> 7 at K=16): the determinized rollouts see sampled identities
  (the module docs list this as the known optimism), the net learned to play those blinds.
* The saved early runs are mostly weak runs: with the tactician only in antes <= 3 the
  deaths at ante 1-3 fall 62 -> 11 but ante 4-7 deaths rise 85 -> 123 and the win rate gains only 2.2.
  Of the 51 early deaths per 1000 that the ante<=3 variant removes, about 43% (+2.2 wins) end up as wins.

## 4. Where the net and the solver differ (shadow run, 500 games, 47,246 net decisions)

`tactics_eval.py shadow --stake 1`; solver = Rollout K=16, scope hand, shadow mode (the net acts).

| (net's decisions, solver = K=16 scope hand) | n | net plays | solver plays | play-vs-discard agree | identical cards | net action in candidate set | clear-now shortcut | both play: same cards score | net's play = preview argmax | solver's play = preview argmax |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 47,246 | 70.4% | 67.8% | 76.5% | 18.6% | 60.3% | 39.0% | 64.0% | 67.6% | 89.7% |
| hands left 1 | 1,443 | 69.1% | 83.0% | 78.1% | 28.5% | 69.1% | 59.9% | 67.8% | 69.8% | 96.8% |
| hands left 2 | 4,080 | 82.2% | 84.6% | 83.0% | 21.9% | 59.8% | 58.8% | 65.6% | 68.0% | 93.3% |
| hands left 3 | 11,982 | 77.5% | 74.2% | 77.4% | 17.3% | 58.6% | 48.7% | 64.6% | 66.5% | 92.4% |
| hands left 4 | 23,921 | 58.9% | 55.3% | 71.3% | 18.8% | 63.4% | 33.2% | 65.9% | 69.9% | 90.0% |
| discards left 0 | 7,230 | 100% | 100% | 100% | 28.0% | 59.8% | 40.9% | 61.0% | 67.1% | 83.4% |
| discards left 1 | 2,966 | 46.9% | 56.9% | 66.8% | 29.8% | 78.2% | 48.0% | 74.0% | 78.6% | 94.9% |
| discards left 2 | 4,729 | 46.8% | 55.5% | 66.1% | 24.6% | 73.8% | 42.7% | 73.4% | 79.6% | 92.9% |
| discards left 3 | 7,345 | 46.8% | 53.2% | 67.3% | 18.6% | 66.2% | 37.5% | 71.2% | 76.1% | 93.7% |
| discards left 4 | 24,720 | 76.0% | 66.4% | 75.6% | 13.4% | 54.0% | 37.3% | 62.6% | 64.0% | 90.4% |

(hands left 5+ and discards left 5+ rows omitted; the whole grid with n per cell:
`tactics_eval.py shadow --stake 1`. "Identical cards" = same play-or-discard AND same positions.)
When they disagree on the TYPE: net plays / solver discards 13.0%, net discards / solver plays 10.4%.

Reading: the net and the solver disagree about play vs discard in about one decision in four
(13% net plays / solver discards, 10% net discards / solver plays) and pick identical
cards in 19%; most of the card-level difference is filler (when both play, the same cards
score in 64%). The net's play is the argmax of the luck-free preview in only 68% of its plays, the
solver's in 90%, and yet scope-plays MaxPlay = net: the net's sub-argmax plays are not
losing plays on average. The disagreements concentrate where discards remain (>= 1 discard:
only 13-30% identical, play-vs-discard agreement 66-76%): they are discard decisions.
The net's action is inside the solver's candidate set 60% of the time (so the set is
not what limits the solver; the value estimate is).

## 5. Findings on the way (and what I got wrong first)

### 5.1 The tie-break of "best play" is worth 8 points

First MaxPlay broke exact ties on the FEWEST cards (a Pair scores the same with or without
three dead kickers; the first subset in the table is the smallest). Result 0.689 vs 0.771.
Playing the dead cards as well cycles them for free; with "most junk dumped" as the tie-break
MaxPlay is level with the net (0.769). Because most plays tie this way, "play the best previewed
hand" has no meaning without a tie rule. the development log 5.2's +3.8 points for forcing the best
previewed hand while keeping the net's own choice among ties was NOT reproduced by an
engine-side argmax with my tie rule (-0.2 +/- 2.4): the net's choice among tied plays (which
junk to dump) is at least as good as the crude "lowest keep value" rule.

### 5.2 Earlier solver builds

K=16 with the first candidate generator (top plays by score, which mostly differ only in
filler; discard sets in a fixed priority order) gave +2.1 +/- 2.7 (n=1000, rows in
`benchmarks/tactics/old_v1/`). Grouping the plays by scoring cards: +2.8 (DEV 500). Then the
fix of the base policy's keep-set (it kept the junk of the dump variant instead of the scoring
cards), the stage-A discard ranking and the sampled-redraw base policy: +3.8..+4.2 (DEV 500);
margin guarding the best play: no effect.
Base-policy `pace` factor 0.5 / 1 / 1.5 / 3 -> 0.608 / 0.634 / 0.552 / 0.356 (DEV 500,
Heuristic alone): 1.0 stays.

## 6. Fidelity / correctness notes

* No engine behaviour was changed; the preview, `Game::play` and `Game::discard` are
  untouched. Golden digests (v3 + v4) and the full engine and engine-py test suites are green.
* A bug found by the 20k-state legality test: a rollout can discard the whole hand with an
  empty draw pile; the base policy and the root no longer discard with an empty pile and a
  rollout ends on an empty hand (the real env's stall guard truncates there).
* Boards with Blueprint / Brainstorm: rollouts re-seat the copiers per hand like
  `auto_order` does, but the REAL board is not re-seated for the play the solver chose (it keeps
  the order `auto_order` picked for the best hand). Not measured; about 2% of natural states.
* Hands larger than 12 cards: slots >= 12 are never selected by the solver (preview tables
  cover 12 slots; 0.4-0.5% of decisions have > 8 cards).
* The solver never uses consumables, jokers' sell, or the shop: the net still decides those.

## 7. CPU cost

Single thread, one decision, 1,500 harvested hand states (random-ish boards, busy machine;
`cargo test --release --test tactics -- --ignored bench --nocapture`):

| solver | us / decision | sims | note |
|---|---|---|---|
| MaxPlay | 61 | 0 | one 218-subset preview (plus 20 us world sampling) |
| Lookahead1 K=8 / K=32 (scope hand) | 5,400 / 13,600 | 47 / 189 | includes stage A |
| Rollout K=8, scope plays | 8,700 | 32 | |
| Rollout K=8 / 16 / 32 / 64, scope hand | 16,400 / 26,200 / 51,000 / 96,000 | 47 / 94 / 189 / 378 | ~270 us per simulated rollout |

On the net's own games (6 threads in parallel, machine shared with the training run, so
~1.5-2.5x slower): Rollout K=16 scope hand 27.9 ms per decision, K=32 65 ms; scope plays K=16
14.4 ms; MaxPlay 87-95 us. 31-39% of decisions are decided by the clear-now shortcut at ~0.1 ms. Hand
decisions are 0.37-0.39 of all env steps in the net's games with scope hand (0.28 with scope plays).

**What it would do to training throughput if the tactician replaced the net's hand decisions in the
training env.** Today: env stepping ~500-800k steps/s on 8 threads, i.e. 8 / 650k = 12 us CPU per
step; the trainer as a whole does 17-26k steps/s, a budget of 8 threads / 20k = 400 us of env CPU per step.
Adding f x C per step with f = 0.38 hand decisions per step:

| tactician in the env | C (us, bench) | added per step | env steps/s on 8 threads | vs trainer 17-26k/s |
|---|---|---|---|---|
| none | - | 0 | 650,000 | env is 3% of the wall |
| MaxPlay | 61 | 23 us | 228,000 | fits (6% of budget), but gains nothing |
| Rollout K=8 | 16,400 | 6.2 ms | 1,290 | 13-20x too slow |
| Rollout K=16 | 26,200 | 10 ms | 800 | 20-30x too slow |
| Rollout K=32 | 51,000 | 19 ms | 410 | 40-60x too slow |

To stay at 20k steps/s the solver must cost <= (400 - 12) / 0.38 ~ 1.0 ms per decision, 26x cheaper than
K=16 on the same 8 threads. If the env AUTO-plays the hand decisions (no policy step for them), the net sees
only the 62% strategic steps and the cost per policy step is 0.61 x C (16 ms at K=16): ~500 policy steps/s on
8 threads. Distilling instead: labelling N states costs N x C / threads: 5M labels at K=16 =
5M x 26 ms / 6 threads = 6 h wall on a quiet box.

## 8. Recommendation

**(a) Use the tactician at decision time in eval/deployment, K=16, scope hand.**
It is +3 to +4 points of White win rate today for 10-30 ms per hand decision, no training, no
change to the net, fully fair (tests above). It could also be limited to antes <= 4, where all of
its gain lives and where the compute is cheapest (K=32 up to ante 3: +2.2, i.e. most of the +3.2).
Before using it for a headline number, re-measure on a fresh panel (FIN) at n >= 2000: the CI at n=1000
is +/-2.6 and K=8/16/32 gave +0.0/+4.4/+3.2.

**(c) Distilling it is the follow-up worth costing, not (b).** The solver's value is the early game
(deaths in ante 1-2: 5.6% of games -> 1.1% at K=16); a net trained with the solver's play/discard as an auxiliary target
on its own state distribution (DAgger-style, 5-10M labels, ~6-12 h of CPU) could capture part of it
without a 20x slower rollout. Whether the net can represent the discard policy (it must evaluate keep-sets
by expected previewed score) is exactly what the obs-v4 `sub_play` block was built for.

**Not (b), tactician inside the training env.** 20-60x slower than the trainer, and the part of the
game where the net beats the solver (antes 5-8, joker-scaling decisions) is the part RL still has to
learn with tactics in the loop; the early-game tactics it would remove from RL are exactly what the
net already mostly gets right (3.7% ante-1 hazard).

**Not (d), drop it:** it is a measurable, free gain, and it is the first clean estimate of what
in-round play is worth: **about 3-4 points of the 23% loss rate; as far as this solver can tell
the remaining ~19% of games lost are limited by strategy (economy, joker scaling, late-ante scoring
power), not by tactics.** The
architecture change "search for tactics, RL for strategy" would buy at most the 3-4 points and
the headroom statement is a lower bound (see 9).

## 9. Open issues / what this does not show

* The tactical headroom is bounded BELOW by this solver. The base policy alone is 11 points
  under the net and search recovers +15.5; late-game decisions (ante 6-8 hazard unchanged) may hold
  more with a stronger evaluator (joker-aware draw values, deeper search, a learned value). K=48 on DEV
  hints at +5.4; K=64 at n=1000 was not run.
* All stake-1 numbers have CI +/-2.5-2.8 at n=1000; stakes 3 and 5 at n=500 +/-4 (win rate 0.3 / 0.06).
* Tuning (candidate generator, base policy) used the DEV panel, but SOLVE0000-0999 was also used for the
  early configurations (maxplay, first rollout builds), so the headline K=16 is not a pre-registered test.
* Face-down boss handling is optimistic (worlds expose their sampled identities to the rollout policy).
* The solver does not re-seat copier jokers for the play it executes (6, bullet 3).
