# MCTS self-play stack (superhuman phase)

Gumbel-AlphaZero-style Monte-Carlo Tree Search over the real Balatro engine,
with **information-set determinization** for correct hidden-information play,
plus a self-play → train loop that distils the search back into the existing
entity-token transformer. Built and validated locally on CPU (no GPU spend);
designed to scale to a single-GPU box.

Code: `mcts/` (Python orchestration) + `engine/src/determinize.rs` (the Rust
engine op) + `balatro_env` PyO3 bindings (`determinize`, `hidden_info`).

---

## 1. Why search, and why determinization is the #1 requirement

PPO plateaus around a few-percent win rate (`docs/research/03-rl-design.md`);
every post-mortem says the missing ingredient is **search over the fast
simulator**. Balatro fits AlphaZero-with-chance perfectly: an action produces a
deterministic *afterstate* (scoring), then a *chance* draw refills the hand.

But a cloned `Game` contains the **true shuffled deck order** and the **true
identity of every face-down card**. A search that reads those cheats twice
over:

1. It plays better than any real agent could, because it can see the next card
   and the hidden ones — useless as a benchmark of *fair* play.
2. **It poisons training.** The self-play policy target is the search's action
   distribution. If that distribution was computed with secret knowledge, the
   net is trained to imitate moves that only make sense *if you can see the
   hidden cards*. The deployed agent cannot, so the target is actively wrong —
   the net learns to, e.g., "hold for the flush because the search knew the
   next card completes it." This is the single most important correctness
   property in the whole stack.

The fix is **information-set determinization**: before every simulation, resample
the game into a concrete world consistent with *only the agent's observations*.

---

## 2. Determinization design (`Game::determinize`)

`engine/src/determinize.rs`, exposed as `BalatroEnv.determinize(seed)`.

**Known & preserved** (what the agent observes): the multiset of unseen cards,
the number and positions of face-down slots, every face-up card, discards,
jokers, money, blind, all public state.

**Unknown & resampled**: (a) the *order* of the draw pile; (b) the *identity*
assigned to each face-down slot; (c) the future RNG (so later shuffles, shop /
booster generation and probabilistic effects sample a fresh world instead of
replaying the clone's one true future).

The pool that (a) and (b) draw from is exactly the multiset the observation
already exposes. The env's obs folds every face-down hand card back into
`deck_remaining` (`engine-py/src/core.rs::fold_card_distribution`) — "N cards
are face-down, each drawn from this pooled distribution", matching human
uncertainty. `determinize` pools the same cards (draw pile ∪ face-down hand
cards), shuffles, deals the first `k` to the face-down slots (identity fresh,
position kept) and the rest to the draw pile. Face-up cards and non-card state
are untouched. The op is deterministic in `seed` (dependency-free SplitMix64)
so it is reproducible and testable.

> **The Mark caveat.** A card flipped by The Mark is *known* to be a face card,
> but the env's fold (and hence `determinize`) pools it indiscriminately —
> conservatively hiding slightly *more* than a human could deduce. This is
> deliberate and, crucially, **consistent between the obs and the search**, so
> it never desyncs the training target from what the deployed agent sees.

### Why the anti-cheat test is decisive

`engine/tests/determinize_parity.rs` (4 tests, run in `cargo test`):

* `face_down_identity_matches_info_set_distribution` — over 26 000
  determinizations of a state with one face-down card in a 13-card info set,
  the sampled identity is uniform over all 13 (χ² under the df-12, p=0.001
  critical value of ~32.9; the test's ceiling is 40).
* `sampled_identity_is_independent_of_the_true_hidden_card` — **the decisive
  one.** Two states with the *same* info set but a *different* true face-down
  card produce statistically identical output distributions (total-variation
  distance < 0.02), and the true card appears in its own slot at chance rate
  (~1/13), not above. If the search could recover the truth, these would
  diverge. It cannot.
* `determinize_conserves_the_card_multiset_and_face_up_cards` — conservation +
  face-up cards byte-identical.
* `reshuffles_the_draw_pile_even_with_no_face_down_cards` — draw order is
  resampled (≥ 21 of 32 distinct orders) so realized RNG can't be exploited.

`mcts/validate_anticheat.py` re-checks the property through the PyO3 boundary
the search uses: determinize leaves `deck_remaining`, the face-up hand and all
masks/legal actions invariant, while discard+refill over 400 determinizations
yields a spread of futures (measured 44 distinct hands, 5.38 bits entropy, true
outcome only 3%).

---

## 3. The Rust / Python boundary

The net runs in Python/torch, and both observation building and factored
legal-move enumeration already live behind PyO3, so the cleanest robust split
is a **Python-driven search that calls Rust primitives**:

| Concern | Where | Why |
|---|---|---|
| Game state, `clone`/`restore`, `step`, legal actions, masks, obs | **Rust** (`balatro_env`) | correctness + speed; already exists |
| `determinize(seed)` — the hidden-info resampling | **Rust** (`engine`) | correctness- and perf-critical; the one new engine op |
| Tree, Gumbel selection, Sequential Halving, backup | **Python** (`mcts/search.py`) | small, needs the net's priors |
| Batched leaf evaluation (priors + value) | **Python/torch** (`policy.py`, reused) | the net is here |
| Self-play loop, replay buffer, train step | **Python** (`mcts/selfplay.py`) | standard |

The leaf-evaluation interface is batched (`Evaluator.expand`): the tree hands a
state's obs to the net and gets back candidate actions + priors + value. On CPU
we call it one leaf at a time; on the GPU run the batch is filled **across the
many parallel self-play games** (each game contributes one pending leaf), which
is the effective and standard batching for AlphaZero self-play. Moving the tree
walk itself into Rust only pays off once the net is evaluated in-process (e.g.
`tch`/libtorch); until then the leaf forward dominates and Python tree code is
free. This is a deliberate, documented boundary choice.

---

## 4. The search (`mcts/search.py`)

Determinized / information-set MCTS with Gumbel-AlphaZero action selection
(Danihelka et al., ICLR 2022):

* **Per simulation**: restore the root state, `determinize(fresh_seed)` (fair
  mode), then descend, stepping the real engine. Draws resolve from the
  sampled world's deck, so a decision node's statistics average over draw
  outcomes — the afterstate→chance structure without explicit chance nodes.
* **Candidates & priors**: sampled from the reused policy (`policy.act`),
  de-duplicated; each candidate's composite log-prob is its Gumbel logit. The
  Gumbel recipe only needs a sampled subset of the large factored action space.
* **Root**: Gumbel noise + **Sequential Halving** over the sampled actions;
  final action = `argmax_a [g(a) + logit(a) + σ(completedQ(a))]`.
* **Interior**: deterministic `argmax_a [π'(a) − N(a)/(1+ΣN)]` with
  `π' = softmax(logit + σ(completedQ))`.
* **Value backup**: discounted return (reward-to-go); leaves use the value head,
  matching the PPO value semantics (γ = 0.999) the warm-start was trained with.
* **Policy target**: the improved policy `π' = softmax(logit + σ(completedQ))`
  over the candidate actions — the sound Gumbel target (raw visit counts are a
  poor target under Sequential Halving's uneven allocation; they are also logged).

Single-action decisions (blind select, cash out, forced plays) skip search.

---

## 5. Self-play → train loop (`mcts/selfplay.py`)

One iteration:

1. Play `games_per_iter` full games; at every multi-action decision the **fair**
   MCTS picks the move on the true env and records `(obs, masks, candidate
   action-structs, improved-policy target)`. Obs are the agent's real
   observation (no determinization) so features match deployment exactly.
2. After each game, fill each decision's value target with the γ-discounted
   return-to-go actually received (Monte-Carlo).
3. Train the **same** net: policy = cross-entropy to the MCTS improved policy
   over the candidate actions; value = MSE to the return-to-go. A ragged
   collate flattens each decision's candidates into one `policy.evaluate` batch.

Iterate self-play → train → repeat. The buffer is a simple ring; the loop is
CPU-runnable at small scale and GPU-ready at large scale.

### Warm-start

The net is the existing 4.55M-param entity-token transformer
(`engine-py/python/policy.py`), reused verbatim (same factored heads + value
head). It is warm-started from the PPO checkpoint
(`training/run2/checkpoints/best.pt`; snapshotted to `mcts_warmstart/` so the
concurrent training run is never touched). This gives the search a non-random
prior from move one. (`run1/best.pt` predates the global=331 obs change and does
not load into the current architecture; `run2/best.pt` is the compatible one.)

---

## 6. God-mode vs fair-mode (the ceiling benchmark)

`mcts/god_mode.py`, `MCTS(perfect_info=True)`.

The **same** search with determinization **disabled** searches the *true seeded
state* — true future draws, true face-down identities — and may use a deeper
budget because there is no hidden-information/chance branching to average over.
It **cheats by design**: it measures the theoretical ceiling (how good play can
be with perfect information), i.e. how far the fair agent has to climb.

It is walled off in code (`perfect_info` flag, loud comments in `search.py` and
`god_mode.py`) and **its output must never be recorded as a training target** —
`god_mode.py` discards every `Decision` the search returns. Feeding god-mode
decisions to training is exactly the poisoning failure mode of §1; fair-mode
determinization is what prevents it.

Local run (`mcts/god_mode.py --seeds 3 --n-sim 16`, warm-start net): mean ante
**4.33 (max 6)**, 0% win, max score **23 406 chips**, 92 s/game on CPU. The
ceiling is low here only because the warm-start net is an early PPO checkpoint
and the budget is tiny — at this net strength perfect information barely
separates from fair play (both ~ante 4–6), which is itself the honest reading:
the current bottleneck is *play quality*, not hidden information. With a
stronger net and a deep god-mode budget this ceiling rises and becomes the
target the fair agent chases.

---

## 7. Local validation results (CPU, no GPU)

Run all from the repo root with the engine-py venv
(`engine-py/.venv/Scripts/python.exe`). Engine build:
`cd engine-py && .venv/Scripts/python -m maturin develop --release` (on Windows,
if the installed `.pyd` is stale, copy `target/release/balatro_env.dll` over
`.venv/Lib/site-packages/balatro_env/balatro_env.pyd`).

| Check | Script | Result |
|---|---|---|
| (a) anti-cheat / determinization | `mcts/validate_anticheat.py` + `cargo test --test determinize_parity` | **PASS** — face-down identity independent of truth (TV < 0.02); obs/masks invariant; draw order 5.38 bits entropy |
| (b) search ≥ policy | `mcts/validate_search.py` | **within-noise tie at this warm-start** — paired (common-random-number) rollouts, 14 positions: mean Q(MCTS) +0.773 vs Q(raw) +0.775 (Δ −0.002); on the 6 positions where search chose a different move, 3 better / 3 worse; identical-action positions score identically (CRN sanity). Never *reliably* worse. |
| (c) self-play end-to-end | `mcts/smoke_selfplay.py` | **PASS** — 369 decisions/2 iters, buffer fills, net updates (v_loss 0.17→0.09), 0 illegal actions, all fair-mode |
| (d) throughput | `mcts/throughput.py` | ~13 leaf-evals/s CPU (4 threads), ~2 s/decision @ 32 sims |

On (b): the search optimizes the net's own value/prior and is scored by
greedy rollouts of the *same* net, so its measurable edge is bounded by net
quality. The warm-start is an early (12.5M-step) PPO checkpoint reaching only
~ante 4–6, so at 32 sims the paired test lands on a statistical tie rather than
a clear win — expected, and honest. A stronger net, more sims, and batched leaf
eval (the GPU regime) are what open the gap; the mechanism (fair search that
never scores reliably worse, plus the guaranteed policy-improvement of the
Gumbel target) is in place. The self-play loop is what closes it by lifting the
net over iterations.

### Throughput & GPU projection

CPU (single-stream, 4 threads): **13.4 leaf-evals/s**, 0.51 decisions/s at
32 sims. This is bounded by the un-batched leaf forward, not tree code.

Projection to one RTX 4090 (batched leaf eval across parallel games,
conservative 8 000 leaf-evals/s; ~120 searched decisions/game):

| sims/decision | leaf-evals/game | games/hour | games/day |
|---|---|---|---|
| 32 | ~3 840 | ~7 500 | ~180 000 |
| 64 | ~7 680 | ~3 750 | ~90 000 |

A meaningful self-play run is a few million games. Batched-leaf collection across parallel games is the key
optimization to realize this; the CPU build proves correctness, not speed.

---

## 8. Launching a large self-play run

Not run at scale. With the engine built (`maturin develop --release`) on a single-GPU machine:

```bash
python mcts/train_selfplay.py     --ckpt ../training/run2/checkpoints/best.pt     --device cuda     --n-sim 32 --n-samples 24     --games-per-iter 512     --train-steps 256 --batch 256     --buffer 200000     --iters 2000     --run-dir ../training/mcts_run1     --eval-every 20 --unlock-mode fresh
```

`mcts/train_selfplay.py` is the real loop (warm-start → self-play → buffer →
policy+value distillation → checkpoint → periodic fair greedy eval on the SOLVE
seeds). It runs as-is on CPU (`smoke_selfplay.py` is a trimmed sibling) and on
GPU via `--device cuda`. The single optimization to wire in for a large run is
**batching leaf evaluation across many in-flight games** (see §3) — the search,
determinization, buffer and train step are unchanged; only the leaf forward
becomes a big batch. At 32 sims and ~7 500 games/hr, ~1M self-play games take
about 6 days of one 4090; expect several self-play↔train iterations. Checkpoint
aggressively; eval fair-mode against the PPO baseline and the god-mode ceiling.

---

## 8.1 A bounded pilot first

Before committing to a long run, a **bounded pilot** should show that search
actually beats the raw policy. Two evidence gates, cheap → expensive; stop if a gate fails.

**Gate 1 — near-free, local/CPU, on the final PPO checkpoint.** Does search
pick better-or-equal actions than the raw policy?
```bash
python mcts/validate_search.py --ckpt ../training/run2/checkpoints/best.pt     --positions 200 --n-sim 32
# PASS: mean Q(MCTS) >= mean Q(raw) with a clear margin. FAIL -> do not continue.
```

**Gate 2 — bounded GPU pilot (target < a few hundred k games),** warm-started from
the PPO checkpoint:
```bash
python mcts/train_selfplay.py     --ckpt ../training/run2/checkpoints/best.pt --device cuda     --n-sim 32 --n-samples 24 --games-per-iter 512     --train-steps 256 --batch 256 --buffer 200000     --iters 60 --run-dir ../training/mcts_pilot     --eval-every 10 --unlock-mode fresh
# Head-to-head win-rate on the SAME 500 seeds (fair MCTS vs raw policy):
python mcts/headtohead.py --ckpt ../training/mcts_pilot/checkpoints/latest.pt     --seeds 500 --n-sim 32 --device cuda
python mcts/god_mode.py   --ckpt ../training/mcts_pilot/checkpoints/latest.pt     --seeds 500                                                    # ceiling
```
`mcts/headtohead.py` plays the raw greedy policy and fair Gumbel-MCTS over the
same seed strings and prints `delta win` + `delta mean_ante` with a PASS/FAIL
verdict. Also run it on the PPO checkpoint *before* the pilot to see the
lift from search alone (no distillation) as the zero-cost baseline.
**Success criterion:** MCTS-agent win-rate clearly > raw-policy win-rate on the
same seeds (and ideally climbing across the 60 iters), with god-mode above both
as the sanity ceiling.
