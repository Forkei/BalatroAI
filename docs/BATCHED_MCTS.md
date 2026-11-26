# Batched-leaf MCTS — design spec (the one build between us and the goal)

**Why:** single-stream fair-MCTS is ~1-2s/decision at n_sim 32 on CPU (minutes at
n_sim 128+). That makes self-play data generation and deep-search both impractical
(this session mapped every path — they all hit this wall). The `Evaluator` already
batches its `n_samples` determinizations into one `policy.act` (search.py:73-75);
the remaining parallelism is **across games**. This spec is the async cross-game
batched-leaf search that unlocks it (~10-50× throughput → self-play/eval become
feasible, GPU actually saturated).

**Core idea:** run `G` independent MCTS searches concurrently as *coroutines*.
Each yields at the point it needs a leaf net-eval; a driver collects the `G`
pending requests, does ONE batched `policy.act` over `G × n_samples` rows on the
GPU, and resumes each coroutine with its slice. This is the standard AlphaZero
"inference-server / batched-leaf" pattern.

## 1. Split the Evaluator (search.py, low-risk, do first + unit-test)
`Evaluator.expand(env)` currently does: build obs/mask → `policy.act` (the forward)
→ dedup candidates. Split into two pure pieces around the forward:
- `build_input(env) -> (obs, mask)` — the env-side part (obs()/masks()).
- `finish(obs, mask, out_arrays) -> (actions, structs, logits, value)` — the
  post-forward dedup/struct-building (lines 76-123), taking the net output arrays
  instead of calling the net itself.
Verify: `finish(*build_input(env), single_act(env))` == current `expand(env)` on a
few states (identical actions/structs/logits/value). Keep `expand` as
`finish(build_input, act(build_input))` for the single-stream path (unchanged).

## 2. Coroutine search (add alongside `run`, don't delete it)
Mirror `_descend`/`_simulate`/`run` as generators that `yield` a leaf request and
receive the net output. Python `yield from` + `return value` makes the recursion
work:
```
def _descend_gen(self, node, env):
    if not node.expanded:
        obs, mask = self.evaluator.build_input(env)
        out = yield (obs, mask)                      # driver batches + resumes
        node.expand(*self.evaluator.finish(obs, mask, out))
        return node.value
    a = self._interior_select(node)
    try: _, r, term, trunc, _, _ = env.step(node.actions[a])
    except be.IllegalActionError: return node.value
    if term or trunc: g = r
    else:
        child = node.children[a] or _Node(); node.children[a] = child
        g = r + self.gamma * (yield from self._descend_gen(child, env))
    node.N[a] += 1.0; node.W[a] += g
    return g
# _simulate_gen: restore_state + determinize + step root action, then yield from _descend_gen
# run_gen(root_state): yields leaf requests through the Gumbel phases; returns (chosen_action, decision, value)
```
CRITICAL: each concurrent search needs **its OWN env** (self.env is mutated by
restore_state/step). The driver owns a pool of `G` envs, one per in-flight game.
Determinization RNG per game must be independent (seed per game).

## 3. The driver (new: batched_selfplay.py)
```
run G games concurrently:
  gens = [ (game_i, mcts_i.run_gen(state_i)) for the current decision of each game ]
  loop:
    reqs = []                     # (game_idx, obs, mask)
    for each live gen: advance to its next yield -> collect its (obs,mask), OR if it
        StopIteration'd -> it returned (action, decision, value): step that game's
        env, record the decision, start its NEXT decision's run_gen (or finish game).
    if no reqs: break
    batch = stack all reqs' obs/mask  (each is n_samples rows -> total sum rows)
    out = policy.act(batch, greedy=False)   # ONE big GPU forward
    resume each gen with its slice of out
```
Games finish at different times; keep the pool full by starting new seeds. Collect
`Decision`s into the buffer exactly as sp_train does. This replaces sp_gen's
single-stream generation with a single-process batched generator that saturates
the GPU. Target G ~= 64-256 (tune to GPU memory).

## 4. Wire into training + hygiene (the funded run)
- Feed the batched generator's decisions into the SAME train_step (proven sound).
- FORGETTING FIX (this session's diagnosis): big buffer (100K-1M) across many net
  versions + KL-penalty to a frozen run3_best + MODERATE updates (few steps/round,
  low LR). Add `kl_coef` + a frozen reference policy to train_step.
- Use `target_temp` already added to search.py (soft Gumbel default is fine at
  scale; hard-target optional).
- Eval on 200 SOLVE seeds (EVAL_SEEDS already bumped in sp_train.py).

## 5. Acceptance / expected outcome
- Correctness: batched run_gen must produce the SAME decision as single-stream
  `run` for G=1 (regression test).
- Throughput: target ~1000s+ games/hour on one GPU (vs ~40 sharded).
- Then: warm-start run3_best, run to buffer-fill, watch 200-seed eval climb toward
  the fair-MCTS level (0.648) and beyond via iteration.

**RESULT (2026-07-22/23) — this whole target was mis-grounded; see below.** The
funded run was executed and self-play distillation DIVERGED (eval sagged, pi/v
losses ROSE). Then matched-seed measurement corrected the baseline: on identical
24 GOD seeds at n_sim 64, **god (perfect info) = 1.00 win** (NOT 0.897 — that
number was never measured), fair greedy = 0.708, fair+search = 0.667 (search did
NOT beat greedy). "95% of god" is therefore 0.95, and the ~0.30 greedy→god gap is
the VALUE OF HIDDEN INFORMATION, not a policy-skill gap training can close. Goal
unreachable as defined. Best fair agent stays ~0.67-0.71 (GOD seeds) / ~0.60 (SOLVE).

## Effort
This is a focused multi-hour build (coroutine refactor is subtle — `yield from` +
`return` + per-game env pool) + a funded multi-day training run. It is THE single
remaining prerequisite; everything upstream (obs-v2, search-helps, distillation
mechanism, ceiling) is proven. Build it with fresh context; unit-test §1 and the
G=1 regression before scaling.
