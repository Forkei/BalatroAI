# mcts/ — Gumbel-AlphaZero self-play stack

Experimental. Design and rationale: `docs/MCTS.md`; this is the code map. Result so far: on the strong PPO net, search over the real engine with fair
(determinized) information gave only a small lift over the raw policy, which is why the training work went into
PPO on the fast engine instead (see the top-level README).

The search engine, determinization and self-play loop for BalatroAI's
superhuman phase. Python orchestrates the tree + neural-net leaf eval; the
correctness-critical hidden-information op (`determinize`) lives in Rust
(`engine/src/determinize.rs`, exposed as `balatro_env.BalatroEnv.determinize`).

Run everything with the engine-py venv from this directory:
`../engine-py/.venv/Scripts/python.exe <script>.py`.

| File | What |
|---|---|
| `common.py` | Rust/Python boundary helpers: obs/mask torch conversion, policy load/warm-start, action de-dup. |
| `search.py` | `MCTS` — fair Gumbel-AlphaZero determinized ISMCTS (`perfect_info=False`) + walled-off god-mode (`perfect_info=True`); afterstate→chance via per-sim determinization; `Evaluator` = batched leaf eval over the reused 4.55M-param policy. |
| `selfplay.py` | `play_game`, `ReplayBuffer`, `train_step` (AlphaZero policy-CE + value-MSE distillation). |
| `train_selfplay.py` | Real self-play↔train driver (warm-start, checkpoint, fair greedy eval). CPU-runnable; GPU via `--device cuda`. |
| `smoke_selfplay.py` | Validation (c): end-to-end tiny loop runs, buffer fills, net updates, no illegal actions. |
| `validate_anticheat.py` | Validation (a): determinize is invisible to the agent + draw order not exploitable; shells out to the decisive Rust test. |
| `validate_search.py` | Validation (b): search ≥ policy via paired (common-random-number) determinized rollouts. |
| `god_mode.py` | Perfect-information ceiling benchmark (cheats by design; never trains). |
| `throughput.py` | Validation (d): CPU sims/sec + single-GPU projection. |

The warm-start checkpoint is a copy of a PPO checkpoint, kept under `../mcts_warmstart/warmstart.pt`
(not published) so that a running PPO job is never touched.

