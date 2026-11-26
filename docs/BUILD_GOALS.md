# Build goals (2026-11-24, CPU only)

A per-episode objective "win by playing hand type z", told to the net and enforced by the action
mask, never by the reward. The aim (AlphaStar's build-order conditioning) is that the net
experiences whole runs of builds other than its levelled Pair, and can later choose its objective
by its own value estimate. Nothing in `engine/` changed. With the keys absent, observations, masks,
rewards, the trainer and evalkit are as before (section 6).

## 1. What it does

### 1.1 Env keys (`engine-py/src/build.rs`, vector env and single env)

| key | value | meaning |
|---|---|---|
| `build_goal` | a goal name | every episode has this goal (`"none"` = the feature on, no goal) |
| `build_goal_mix` | `{name: weight}` | the goal is drawn per episode |
| `build_goal_switch` | p in [0, 1] | at the first Blind Select of every ante >= 2, with probability p the goal is redrawn from the mix (the redraw may give the same goal) |

Goal names: `none` and the 12 hand types `flush_five`, `flush_house`, `five_of_a_kind`,
`straight_flush`, `four_of_a_kind`, `full_house`, `flush`, `straight`, `three_of_a_kind`,
`two_pair`, `pair`, `high_card` (case-insensitive, spaces accepted). Goal code k = position in
`env_spec()["BUILD_GOALS"]` (0 = none, k = `HAND_TYPES[k - 1]`).

Refused (ValueError): an unknown name, `build_goal` together with `build_goal_mix`, a switch
without a mix or outside [0, 1], negative / all-zero / non-finite weights, a mix that is not a
dict, and a goal together with the in-round `tactician` (it would replace the goal's plays).

**Draws.** The start goal is `mix_choice(seed, SALT_BUILD, weights)`, the construction of the
stake / deck / goal-ante mixes with its own salt: a pure function of the episode seed. So it is
reproducible for any thread count, it draws nothing from the seed plan, rung or wall-start
streams, and a replayed seed gets the same goal. The switch coin and the redraw are pure
functions of (seed, ante) with two more salts. Measured over 60,000 seeds: the goal draw against
the stake draw, contingency chi-square 21.0 (35 df, 1% critical value 57.3); the goal shares
against the weights (0.5 / 5 x 0.1), chi-square 4.5 (5 df, critical 15.1); the switch rate is p per
ante and independent across antes (`goal_draw_is_independent_of_the_stake_draw_and_follows_the_weights`).

### 1.2 The mask

In the hand-selection state, while a goal z != none is active and not suspended, over the window
subsets the play mask already allows (cards, forced Cerulean Bell card, size bounds):

- a subset is **of type z** when none of its cards is face down, the game would score it as z
  (`hand_fast::fast_eval` with the run's Four Fingers / Shortcut / Smeared Joker context, the
  evaluator `Game::play` and the exact preview use) and the boss does not reject it
  (`BossState::would_debuff_hand`; in practice The Psychic's five cards);
- some subset of type z: **only those plays** are legal;
- none, and a discard is legal: **no play** is legal (`A_PLAY` is masked; discards, consumables,
  sells, reach, everything else as today);
- none, and no discard: **every play** is legal, as without a goal.

The face-down rule keeps the mask leak-free: a play containing a hidden card (The House, The
Wheel, The Mark, The Fish) never counts as of type z, so the mask says nothing about the hidden
identity. It is a pure function of what the player sees.

The mask travels as a new packed mask field `play_sub_mask` (u8 per window subset, 637, all ones
without a goal); every policy (with or without the build branch) ANDs it into its play subsets
(`_subset_masks`, `_subset_masks_static`). The env validates plays against it (`validate_with`),
and `legal_actions` (fallback rule, random agents) lists exactly the allowed plays.

**No deadlock.** In the no-play case a discard is legal by construction; the "only" case leaves
at least one play; the last case is today's mask. So some action is always legal whenever one was
legal without a goal (tested: section 4).

### 1.3 Boss exceptions

Checked against `blind.lua` `Blind:debuff_hand` and the engine (`would_debuff_hand`,
`preview.rs` score core): the bosses that restrict hand types are The Psychic (fewer than 5 cards
score 0), The Eye (no hand type twice in the round) and The Mouth (only the round's first type).

- **The Eye, The Mouth: the goal is suspended** (all plays legal) while either is the active,
  non-disabled boss. Under The Eye every play of z after the first is rejected, so the round would
  be unwinnable by construction; The Mouth is consistent with z only if the first play is z, and a
  forced off-type play (no discard left) would lock the round to another type. A disabled one
  (Chicot, Luchador) does not suspend.
- **The Psychic**: not suspended; its rejected plays (fewer than 5 cards) do not count as of type
  z, so the mask asks for five-card plays of type z, and falls back to discarding / free play when
  there is none. Every goal type has five-card plays, so the round is not unwinnable.
- Others checked: The Needle (one hand), The Water (no discards: the free case applies at once),
  The Hook, The Arm (levels the goal's hand down), The Ox (zeroes money for the most played
  type, which the goal's type will become), Verdant Leaf / The Plant / suit bosses (debuffed cards
  still form hands in the game, so types are unchanged), Cerulean Bell (the forced card must be in
  the goal play). Costly with a goal, none unwinnable by construction.
- **Not a boss, found by the measurement**: `high_card` is unwinnable by construction at ante 1
  (with no joker a High Card scores at most about 16 chips per hand, 64 over four hands, against
  300 for the first Small Blind), and `pair` nearly so (section 5). The rule is as specified; those
  goals get no weight in the arm.

### 1.4 Per-episode bookkeeping and outputs

`EnvCore::bs` (`BuildState`: current goal, start goal, ante handled, decision point, goal
changes, plays, plays of the goal's type, plays per type) travels with clones, snapshots, wall
starts and `clone_state`. New per-env outputs (all 0 without the keys): `final_build` (start
goal), `final_build_end`, `final_build_switches`, `final_plays`, `final_build_plays` (plays whose
scored type was the goal active at that play), `final_build_plain` (a plain game, section 3) and
`build_point` (the lane stands at the first
Blind Select of an ante, no action taken there yet; true at ante 1 after a reset). Vector env
methods: `build_goals()` (goal per lane), `finished_type_plays()` ([N, 12] plays per type of the
last finished episode of each lane), `set_build_goals(lanes, goals)` (change the goal of lanes and
rewrite their obs / mask rows; counted as a goal change). The dict API's info carries the same.

## 2. How the net is told

**Route chosen: a new packed observation field `g_build` (12 floats, one-hot of the goal, zero
for none) appended at the end of `obs_f`, read by a zero-initialised linear map WITHOUT bias that
is added to the global token** (`policy.build_glob`, built when `build_goals=True`). Neither of the
two routes of the brief as written:

- not inside the global vector: widening `global` (359) shifts every later field and changes the
  matmul width of `global_mlp`, which can change the result in the last bits (a different
  reduction length); an added zero term after the layer is exact;
- not a per-lane integer output: it would need its own storage in the rollout, its own static
  input in `PackedActor`'s graphs, in `StaticBatch` / `GraphActor` and in `graph_update`'s static
  buffers. As an obs field it rides in `obs_f`, which all of those copy as a whole: no GPU code
  path changed (section 7).

No obs version: everything else of the observation is unchanged, the field is zero without a goal.
Exactness: the goal none is the zero vector, so the branch adds exactly 0 for it whatever its
weights; with the initial zero weights it adds 0 for every goal. `train_v3.py` builds the branch
when the env config has a build key or the start checkpoint has `build_*` weights; `evalkit
.load_policy` when the checkpoint has them (or `build_goals=True`). `load_r4_checkpoint` and the
trainer's warm start accept the missing `build_glob.weight` ("1 new tensors left at their initial
values" from v6a).

Tested (`test_build_goals.py`): a net with the zero branch loaded from weights without it gives
identical greedy actions, log-probabilities, entropies and values (`torch.equal`) on rollout rows
under a mix of all goals, i.e. for none and for every goal under the same masks; with random
nonzero branch weights the none rows stay identical; v6a 200M loaded both ways gives identical
outputs on 96 rows (fp32, and bf16 autocast on CPU, checked once outside the suite).

## 3. Trainer and evalkit

**`train_v3.py`.** Every full game (not a wall-start restart) is tagged by its START goal.
Only PLAIN games enter the `upd` line's means, `progress.csv` (`ep_*`, `episodes`), the seed pool
and the `[stakes]` / `[goals]` / `[kits]` lines. A plain game is decided at reset from the seed
alone (env output `final_build_plain`, `build::plain_schedule`): its start goal is none AND none of
its scheduled redraws at antes 2..=G (G = the goal ante, 8) gives a goal. So the plain games are an
outcome-independent sample of the none-start games up to the win, and the means keep their meaning
(a replayed pool seed is again plain: the schedule is a function of the seed).

Changed by the independent check (section 10): the builder's rule was "start none and the goal
never changed". With `build_goal_switch` that is survivorship-biased: a none-start game stays plain
only while it has not yet reached the ante of its first switch, so lost (short) games stay plain
more often than won (long) ones. Reweighting v6a's zero-shot none games by the chance of staying
plain under zB (switch 0.15, half none: 0.925 per ante reached) moves the Gold win rate from 0.140
to 0.097 and the White one from 0.943 to 0.920; in endless training the bias would be larger.
With the seed rule a plain game can still switch AFTER its goal ante (endless depth only); that
shortens its post-win depth a little, the win rate is untouched. Under zB about 0.5 x 0.925^7 =
0.29 of the fresh games are plain (plus the replayed pool seeds, all plain).

Every 25 updates, `[builds]` lines:

```
[builds] last 82 full-game ends: none 0.415 four_of_a_kind 0.134 ... | goal changed in 0.244
[builds] none: share 0.415 win 0.118 (n 34) | s1-4 0.167 (n 12) | s5-8 0.091 (n 22) | ante 4.24 | top type pair 0.572
[builds] two_pair: share 0.122 win 0.200 (n 10) | s1-4 1.000 (n 1) | s5-8 0.111 (n 9) | ante 3.20 | goal plays 0.396
[builds] goal changed during the run, by end goal: none win 0.600 (n 5) | ... | two_pair win 0.333 (n 6)
```

per start goal: its share of the latest full-game ENDS (short episodes end more often, so a goal
that dies early is over-represented against its start weight), win rate overall and at stakes
1-4 / 5-8, mean final ante, and the share of plays of the goal's type (with switching: of the goal
active at the play); for none the most played type of plain games. The periodic DEV evaluation
strips the three keys (`TRAIN_ONLY_ENV_KEYS`): it runs without a goal.

**`evalkit.py`.** `--build-goal NAME` plays the panel under that goal; `--build-goal auto`: at the
first Blind Select of every ante (ante 1 included) the value head is evaluated on that state under
each of `--build-candidates` (default none, pair, two_pair, three_of_a_kind, straight, flush,
full_house, four_of_a_kind, high_card: the lane's row with its `g_build` columns set to each in
turn, the lane's masks) and the run continues under the best one (`set_build_goals`). Ties: the
first candidate within 1e-4 of the best (identical rows at different batch positions differ in
the last bits of a CPU matmul); a net without the build branch always keeps the first candidate.
Rows gain `build` (start goal; `none` in auto mode, the choices are in `build_seq`), `build_end`,
`build_seq` ("ante:goal" per decision), `plays`, `build_plays`, `top_type`, `top_share`; the
summary prints per goal the share of plays of the goal's type, the auto choices and plays by
type. Without the flag (and no build key in `--env-json`) rows and output are as before:
`SOLVE[0:24]` at Gold with v6a, old tree against new, CSVs byte-identical. `run_arm.sh` evals
are unchanged and run without a goal (a build checkpoint loads with its branch).

## 4. Tests

Rust, `engine-py/tests/build_goals.rs`:

| test | what it shows |
|---|---|
| `mask_matches_brute_force_over_goals_bosses_and_jokers` | 8,400 hand-selection states (14 boss settings incl. Psychic, House, Wheel, Mark, Fish, Plant, Cerulean Bell, Water, Needle, Hook, Verdant Leaf, Arm, Ox; x 12 goals; half of them with the hand rewritten into few ranks / suits, Wild and Stone cards, face-down cards and random Four Fingers / Shortcut / Smeared / Splash / Pareidolia): for every window subset the mask equals "legal without a goal AND the exact preview scores it as z, not rejected, none face down"; 559,459 of those plays also played on a clone with `Game::play`, same type and rejection; mode, `A_PLAY`, all other mask fields, the validator and `legal_actions` agree. All three cases occur for every goal type that has them (e.g. pair: only 619, no-play 69, free 12) |
| `the_eye_and_the_mouth_suspend_the_goal_unless_disabled` | 516 Eye and 582 Mouth states: masks identical to no goal; the same 1,098 states with the boss disabled: the goal applies (brute-force check) |
| `no_deadlock_under_every_goal_long_random_runs` | 14 runs (none, each of the 12 types, the switching mix) x 16 lanes x 2,500 steps, step cap off: never a truncation (the stall guard), never a rejected action, the type mask never empty, `A_PLAY` legal iff the policy's subset predicate AND `play_sub_mask` leaves a subset, otherwise discard legal |
| `reproducible_for_any_thread_count` | switching mix, 1 against 5 threads, 1,500 steps x 24 lanes: identical rows and all outputs (295 ends, 403 goal changes) |
| `goal_draw_is_independent_of_the_stake_draw_and_follows_the_weights` | 60,000 seeds: contingency chi-square under the 1% critical value, weights matched, switch coin p per ante and independent across antes, never at ante 1 |
| `the_keys_leave_the_start_of_every_episode_untouched` | 400 seeds with stake / deck / goal-ante mixes and random unlocks: with and without the keys the same stake, goal ante, unlocks, observation (all but `g_build`) and masks (all but the goal's own changes) through the first steps |
| `goal_switches_only_at_the_first_blind_select_of_an_ante` | switch 1.0: the goal changes only at a first arrival at Blind Select of an ante >= 2, equals the redraw there; `build_point` set exactly there (1,433 arrivals, 1,313 changes) |
| `keys_absent_rows_are_unchanged_and_goal_none_is_no_goal` | no key: `play_sub_mask` all ones, `g_build` and the outputs zero; `build_goal: none`: rows and standard outputs identical to no key for 2,000 steps x 16 lanes |
| `bench_mask_cost` (ignored) | section 8 |

Rust, `engine-py/tests/build_goals_check.rs` (added by the independent check, section 10; its own
oracle, the env itself):

| test | what it shows |
|---|---|
| `mask_equals_the_type_the_env_scores_for_every_play_and_never_deadlocks` | walks under every goal with random legal actions (endless, every stake), no boss forced and each of the 28 bosses forced: 2,784 hand-selection states (half rewritten: runs / repeated ranks, Wild incl. debuffed Wild, Stone, debuffed and face-down cards, 0-4 random catalog jokers plus Four Fingers / Shortcut / Smeared, random joker debuffs). Every legal window play of the same state WITHOUT a goal is stepped on a clone of the env (598,718 plays) and its `last_play` (scored type, boss rejection) decides "of type z"; the goal env's `legal_actions`, type mask and validator equal the three cases exactly, The Eye / The Mouth leave the plays unrestricted. 69,600 walk steps under the goals: always a legal action, never a rejection |
| `plain_games_are_decided_at_reset_from_the_seed` | `BuildState::plain` = `plain_schedule(seed, goal ante)` at reset, constant through the episode, a plain game never has a goal up to its goal ante (300 episodes, goal-ante mix 6 / 8, switch 0.3); without switching plain = start none; goal none fixed: all plain; a fixed goal or no key: none |

Python, `engine-py/python/tests/test_build_goals.py` (9 tests; the 9th, added by the check:
`final_build_plain` rules the trainer's means, and in an env run a plain end never had a goal up to
ante 8): keys, spec and refusals; the env
under a goal (one-hot, `play_sub_mask` against the type mask, per-type counters, `set_build_goals`
rewrites exactly the named rows, the single env's info); a switching mix under the random policy
(now goal-aware in `randpol.py`); warm-start exactness (above) and v6a both ways; the trainer's
bookkeeping (`EpisodeStats` with goal episodes, `build_lines`, `plain_episode`,
`eval_env_extra`); a tiny CPU trainer run with a switching mix (exit 0, `[builds]` lines, the final
eval, the branch in the checkpoint, a warm start from it without the keys); evalkit fixed goal,
auto (first choice equal to an independent value-head argmax), refusals, default rows without
build columns.

## 5. Zero-shot table (v6a 200M, CPU)

`build_goals_measure.py`: greedy, panel SOLVE0000-0299 (n = 300, the same seeds for every goal,
paired against none), revision 5 with `auto_order` as v6a was trained, random unlocks, no move
guard, fp32. The net has no build branch: it plays without knowing the goal, under the mask.
"Goal plays" = share of all plays whose type was the goal. Wall time 1,604 s for the 13 runs
(3 env + 3 torch threads), 623,034 env steps.

| stake | goal | win | +/- | mean ante | d win vs none (paired) | goal plays | most played |
|---|---|---|---|---|---|---|---|
| White | none | 0.943 | 0.026 | 8.75 | | | pair 0.749 |
| White | high_card | 0.000 | 0.000 | 1.00 | -0.943 | 1.000 | high card |
| White | pair | 0.007 | 0.009 | 1.05 | -0.937 | 0.992 | pair |
| White | two_pair | 0.553 | 0.056 | 6.40 | -0.390 | 0.741 | two pair |
| White | three_of_a_kind | 0.667 | 0.053 | 7.47 | -0.277 | 0.420 | three of a kind 0.420, pair 0.408 |
| White | straight | 0.743 | 0.049 | 7.78 | -0.200 | 0.198 | pair 0.592 |
| White | flush | 0.703 | 0.052 | 7.69 | -0.240 | 0.175 | pair 0.593 |
| White | full_house | 0.703 | 0.052 | 7.83 | -0.240 | 0.299 | pair 0.521 |
| White | four_of_a_kind | 0.777 | 0.047 | 7.96 | -0.167 | 0.049 | pair 0.679 |
| Gold | none | 0.140 | 0.039 | 4.48 | | | pair 0.628 |
| Gold | flush | 0.043 | 0.023 | 3.62 | -0.097 | 0.125 | pair 0.485 |
| Gold | high_card | 0.000 | 0.000 | 1.00 | -0.140 | 1.000 | high card |
| Gold | two_pair | 0.043 | 0.023 | 2.82 | -0.097 | 0.678 | two pair |

Reading:
- `high_card` and `pair` die at ante 1 (both always have a play of their type, so the net must play
  it every hand; a pair of low cards does not reach 300 chips in four hands). The mask makes them
  near-unwinnable from the start: weight 0.
- For the rare types (straight, flush, full house, four of a kind) the mask mostly means "spend the
  discards hunting the type first": the goal plays are 5-30% of plays and the rest are the free
  fallback after the discards are gone (mostly Pair). Winning under them zero-shot is 70-78% at
  White, against 94% without a goal: the cost of the burned discards, with a net that does not
  know why it cannot play.
- `two_pair` and `three_of_a_kind` are enforced most often (74% and 42% of plays) and cost most.
- At Gold every goal tested costs about 10 points (14% -> 4%).

Reproduced by the independent check on other seeds (SOLVE1000-1199, n = 200, White, same
settings, 2 env + 2 torch threads, 109-134 s per goal): none 0.950 +/- 0.030 (ante 8.79), two_pair
0.545 +/- 0.069 (ante 6.40, goal plays 0.735), flush 0.660 +/- 0.066 (ante 7.46, goal plays 0.162);
paired against none -0.405 and -0.290. All within the intervals of the table.

## 6. Default behaviour unchanged

- `cargo test --release -j 4 --no-fail-fast` in `engine-py` (CPU, `CARGO_TARGET_DIR` on C:): 201
  passed, 0 failed, 4 ignored (the three benches and the long thread audit); the four golden
  digests pass on unchanged files (after the deck-mod tie change below too). Python (new wheel in
  `engine-py/.venv-run6`): `pytest python/tests` 139 passed, 45 skipped (the 131 / 45 of before plus
  the 8 new).
- The trainer with no build key: the pre-change tree (`d84893b`, its own wheel) and the new one,
  deterministic CPU run (fixed `os.urandom`, 2,048 steps, 16 updates, stake mix, endless,
  win-then-depth, seed pool refreshed every 2 updates, EMA, two DEV evals): `upd` / `[eval]` lines,
  `progress.csv`, `eval.csv`, final weights, EMA and seed pool (125 seeds) identical.
- evalkit without the flag: CSV byte-identical (above).
- Packed rows: every existing field unchanged; `obs_f` grows by 12 (zero), `mask_b` by 637 (ones).
  Callers that read fields by name are unaffected; `refkit.old_mask_b_to_new` fills the new mask
  with ones.
- **One observation change found on the way** (revision 5 only): the deck-mod rows were sorted by
  rank / suit / enhancement / seal / edition, so two modified cards that differed only in the
  revision-5 board columns (Hiker chips, debuff, played mark) were listed in draw order. The
  wall-start test `resampled_restores_keep_the_view_and_redraw_the_future` caught it once its
  random trajectory changed (its action choice hashes the whole row, which grew): a fair world
  showed such a pair in the other order. The board columns now break the tie. The net sum-pools
  these rows, so the order never reached it except through float summation order; the v5 golden
  digest is unchanged.

## 7. What only a GPU run will exercise

Nothing in the GPU-only code was edited; these existing lines now carry the new data:
- `train_v3.py` `PackedActor._capture` / `act` (lines 227-259): the captured acting graphs include
  the new ops `policy.py:792` (`t_glob + build_glob(g_build)`) and `policy.py:1370-1372`
  (`play & play_sub_mask` in `_subset_masks_static`), and read the wider `obs_f` / `mask_b` device
  buffers (static shapes from the spec).
- `graph_update.py` `UpdateNet.forward` (line 108) under `_capture_manual` / `_capture_callable`
  (`--graph-update`): same two ops in the update graphs; `build_glob.weight` gets a persistent grad
  buffer like every parameter (`_ensure_grad_buffers` iterates the parameters).
- `train_v3.py:756` fused Adam over the new parameter; pinned host buffers
  (`packed.alloc_buffers`) of the wider rows; the device rollout storage (685 more bytes per row,
  45 MB more at 512 x 128).
- bf16 autocast on CUDA (checked on CPU only, identical).
- `evalkit.choose_build_goals` on a GPU (bf16 by default: the 1e-4 tie tolerance is for fp32; a net
  without the branch skips the evaluation).

## 8. CPU smoke and cost

**Smoke** (in a scratch directory, not published): from v6a 200M,
the zB recipe below, 16 envs x 32 steps, 26 updates, 13,312 steps, 92 s, `--no-graph --amp off`.
Exit 0; "warm-started weights ... (1 new tensors left at their initial values)"; the `[builds]`
lines of section 3 at update 25; losses finite; the final DEV eval (stake 8, 8 seeds, EMA and raw)
ran without a goal.

**Cost.** `masks()` in hand selection: 18.2 us with a goal against 0.1 us without
(`bench_mask_cost`, 2,000 states, goal pair). Vector env, 256 lanes, 4 threads, random policy:
3.7-3.8 ms per vector step without the keys, 4.2 ms with a switching mix (engine step 3.0-3.2 ->
10.8 us per env step). Nothing per step on the net side but a 12 x d matmul and a (B, 637) AND.

## 9. GPU arm `zB` (150M steps from v6a 200M)

`training/cloud/arms/zB.conf`, in the format of `wS.conf`, run by `run_arm.sh` unchanged:

```
NAME=zB
TOTAL=150000000
INIT=/workspace/balatro/ckpt/v6a_model_200M.pt
LR=1e-4
LRF=0.2
ENVJSON='{... the screen recipe (win 1.0, depth 0.25, the stake mix) ..., "reward_blind_base": 0.01, "reward_boss_extra": 0.005,
  "build_goal_mix": {"none": 0.5, "two_pair": 0.13, "three_of_a_kind": 0.09, "flush": 0.08, "full_house": 0.08,
  "straight": 0.065, "four_of_a_kind": 0.055}, "build_goal_switch": 0.15}'
FLAGS="--endless"
```

The mix: half none; the other half over the goals in proportion to min(zero-shot win, none win -
zero-shot win) at White (room both to fail and to improve): two_pair 0.39, three_of_a_kind 0.28,
flush 0.24, full_house 0.24, straight 0.20, four_of_a_kind 0.17, rescaled to 0.5 and rounded.
high_card and pair get 0 (dead at ante 1). The small blind pay of arm sT gives goal games that never
win a signal. The seed pool stays on (`--curr-prob 0.3`, the screen recipe): it holds only plain
seeds, whose replays are plain again, so about 0.3 + 0.7 x 0.5 = 0.65 of the episodes START without
a goal (0.35 with one), and 0.3 + 0.7 x 0.29 = 0.50 are plain games (section 3). What to read: the `[builds]` lines (per-goal win and goal-play share rising), the
plain-game panel against `sM` (the cost of half the episodes being goal games), and
`evalkit --build-goal auto` / fixed goals on the 50M snapshots.

## 10. Independent check (2026-11-24, CPU)

A second pass read the diff and tried to break the feature. One defect found and fixed; the rest
held.

- **Fixed: survivorship bias of the plain-game statistics** (section 3). "Start none and the goal
  never changed" kept a none-start game out of the means as soon as it reached the ante of its
  first switch, i.e. more often when it went deep: the `upd` means, `progress.csv`, the `[stakes]`
  lines and the seed pool would have read lower than the same play without goals (v6a, Gold, zB
  settings: 0.140 -> 0.097), corrupting every comparison with earlier arms. Now a plain game is
  decided at reset from the seed (`BuildState::plain`, `build::plain_schedule`, new output
  `final_build_plain`, `train_v3.plain_episode` reads it). Tests: section 4. Keys absent: the
  output is 0 and nothing reads it.
- **Mask**: checked against the env itself (every legal window play stepped on a clone, 598,718
  plays, all 28 bosses, random catalog jokers and joker debuffs, debuffed Wild cards): no
  difference; no deadlock in 69,600 random steps under the goals. Crimson Heart re-picks its
  debuffed joker when the next hand is DRAWN (`blind.lua` `drawn_to_hand`), not when a hand is
  played, so the type the mask sees is the type that scores (Four Fingers / Shortcut / Smeared
  debuffed by it do not count, `has_joker` skips debuffed jokers).
- **Keys absent**: the deterministic CPU trainer run of section 6 repeated with the new wheel
  against the pre-change tree's run: log lines, `progress.csv`, `eval.csv`, final weights, EMA and
  seed pool identical. Full `cargo test --release` in `engine-py` after the fix: 203 passed (the
  201 of section 6 plus the 2 of `build_goals_check.rs`), 0 failed, 4 ignored, the four golden
  digests on unchanged files; `pytest python/tests`: 140 passed, 45 skipped.
- **Smoke** repeated with the fix (section 8 settings, from v6a 200M, 13,312 steps, 0.03 h): exit 0,
  "(1 new tensors left at their initial values)", `[builds]` lines at update 25 (50 ends: none
  0.64 of them, goal changed in 0.30), 21 plain games in the update-25 means, the final DEV
  evaluation at stake 8 without a goal.
- **Warm start**: `test_v6a_loads_into_the_build_net_with_identical_outputs` and the zero-weight
  test re-run with the new wheel: pass (`torch.equal`).
- **evalkit auto**: v6a with a build branch of small random weights (so values differ by goal),
  12 SOLVE seeds at White, candidates none / pair / flush / two_pair / straight: at all 85 decisions
  (every ante reached) the choice equals an argmax of the value recomputed one row at a time on
  the lane's row with only `g_build` changed (8 decisions with a tie inside 1e-4); right after
  `set_build_goals` the env's goal and the lane's `g_build` row are the choice, and the goal stays
  the choice until the lane's next decision or the end of its game; `build_seq` holds one decision
  per ante and `build_end` its last one.
- **Zero-shot table**: reproduced on other seeds (section 5).
- **GPU-only code** (section 7), read line by line: the two new ops live in `BalatroPolicy._tokens`
  and the two `_subset_masks*`, shared by every path; both read fields of the packed `obs_f` /
  `mask_b` buffers through `packed.obs_dict` / `mask_dict` (spec offsets, `bool` views of the
  uint8 mask), with no host sync, no data-dependent Python branch and no new static buffer; the
  shapes are (B, 12) -> (B, 1, d) and (B, 637) & (B, 637). Under bf16 autocast a zero weight gives
  exactly 0 and the sum keeps `t_glob`'s dtype (the `r5_glob` pattern). Nothing found.
- **Arm**: `zB.conf` has the `wS.conf` fields; `run_arm.sh` passes `$ENVJSON` quoted, its `ev` /
  `depth` evals pass no build key (plain), `load_policy` builds the branch from the checkpoint's
  `build_glob.weight`. The seed pool stays on (screen recipe), see section 9 for the resulting
  shares.

**On the first box, check first**: (1) the launch log says "build goals: env {...}" and "(1 new
tensors left at their initial values)", and no "[graph-update] DISABLED" / capture error; (2) the
`--eval-at-start` lines equal those of arms mT / pA (same v6a weights, zero branch, no goal: the
same function, so the same panel results); a difference means the branch or the mask leaks into
plain play; (3) the first `[builds]` lines (update 25): every goal of the mix present, goal-play
shares near the zero-shot table (two_pair about 0.74, flush about 0.17); (4) steps per second
against mT (CPU env cost of section 8).

## 11. Files

- `engine-py/src/build.rs` (new), `core.rs`, `lib.rs`, `packed.rs`, `vecenv.rs`, `whatif.rs`,
  `spec.rs`; `engine-py/tests/build_goals.rs` and `build_goals_check.rs` (new), `huge_numbers.rs`
  (the new field).
- `engine-py/python/policy.py`, `train_v3.py`, `evalkit.py`, `build_goals_measure.py` (new);
  `tests/test_build_goals.py` (new), `tests/randpol.py`, `tests/ref/refkit.py`, `tests/test_obs_v4.py`.
- `training/cloud/arms/zB.conf`.
- Raw outputs: a scratch directory (not published): `zero_shot/` JSON and
  per-run rows, `zero_shot.log`, `smoke/`, `det_old` / `det_new2`, `cargo_suite.log`,
  `pytest_suite.log`); the independent check's in `checker/` (`zs/` reproduction rows, `det_chk/`,
  `cargo_suite.log*`, `pytest_suite.log`, `wheel/`).
