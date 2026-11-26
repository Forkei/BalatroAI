# Shop-headroom oracle (decision H2)

Code: `engine-py/src/whatif.rs` (what-if lanes of the vec env), `engine-py/python/shop_oracle.py`
(driver + analysis). Tests: `engine-py/tests/whatif.rs`, `engine-py/python/tests/test_whatif.py`,
`engine-py/python/tests/test_shop_oracle.py`. Plan context (not published): H2 (statistics) and
H5 (the planner this gates).

## 1. What is measured

At real shop decisions from the net's own games: how much does the outcome of the run change between the
available FIRST actions when each is played forward over many fair futures, with the same net doing
everything afterwards?

* **Roots.** The checkpoint plays greedily on a new seed panel `ORC00000..` (disjoint from DEV / TST / FIN /
  SOLVE / ESP / ESH). A root is the first decision of a shop (the state right after `cash_out`) at ante >= 2.
  Every shop of a game is eligible (post-boss shops too, see section 2); one root per game is drawn with a
  fixed seed among the game's eligible shops, so roots spread over antes and are not correlated within a
  game. Stored per root: seed, ante, which blind was just beaten, money, jokers, free joker slots, the
  net's greedy action and its probability, the legal shop actions, the shop contents, the action history
  that rebuilds the root exactly (checked by an obs hash when the rollouts rebuild it).
* **Candidates** (the first action only; the net then keeps playing, including further shopping in the same
  shop): the net's greedy action, leave (`end_shop`), reroll if legal, buy for each legal shop row (joker /
  consumable / playing card / voucher, the kind is recorded), open each legal pack. Duplicates of the net's
  action are merged into it. Cap `--max-cand` (default 8) keeps the net's action, leave and reroll, then the
  rows in slot order; dropped candidates are recorded.
* **Worlds.** `--worlds M` per candidate (default 64). The world seed is a function of (root index, world
  index) and is SHARED by all candidates of a root (common random numbers).
* **Rollouts.** Restore the root into the world, play the candidate, then the greedy net to the end of the
  run (win at ante 8, loss, or `--step-cap` 4000 steps, counted as not won and reported). Outcomes: won,
  final ante, blinds cleared after the root, steps.
* **Analysis** (section 5): power first; the split-sample replicated gain; how often lookahead would change
  the decision; variance components; breakdowns; the top roots.

## 2. The fairness contract

A world is the root with everything the player cannot see re-sampled as a function of (public information,
world seed) ONLY (`whatif::world`, module docs have the full argument):

1. draw-pile ORDER and face-down IDENTITIES: `tactics::sample_world` (unseen pool in canonical order, sorted
   by creation index then identity; private SplitMix64 shuffle);
2. every future random draw (shops, rerolls, packs, tags, bosses, card / joker effects, later deck shuffles):
   the game RNG is re-seeded from the world seed (new seed string, every named stream reset, LuaJIT state
   re-seeded);
3. the Idol / Mail-In Rebate / Ancient Joker / Castle targets are rolled at every round end whether or not
   the joker is owned; the player sees one only while such a joker is owned or offered (the obs-v4 rule).
   Every target nobody can see is re-rolled with the world RNG through the game's own `reset_round_streams`;
4. after a boss falls, `cash_out` draws the next ante's boss and skip tags before the shop opens and
   observation v4 hides them for the whole post-boss Shop / PackOpen window. In that window they are
   re-drawn (the hidden boss's `bosses_used` count undone first). Post-boss shops are therefore valid roots
   (about a third of all shops) instead of being excluded. At env revision 5 the observation SHOWS the next boss,
   both tags and the Orbital hands, so there they are public and a world keeps them (the Orbital hands are
   pinned in the world, `Game::pin_orbital_choices`; `tests/whatif.rs::fair_worlds_keep_the_public_next_ante_at_revision_5`);
5. the ante's shop voucher is drawn before it is shown (run start; the boss's round end). In the RoundEval
   right after a boss and before the run's first shop it is re-drawn.

Everything else is public history and is copied. The env's episode seed string (only the in-round
tactician reads it) becomes a function of the world seed.

Residual assumptions, stated plainly:
* a card's `sort_id` (creation index) travels with its identity. That pairing is public for every deck but
  Erratic, whose random initial build a human cannot see; it decides which card a random pick hits in a
  world, never what the true future holds;
* "public" means what the obs-v4 observation shows (Markov). Before the run's first shop a tag pack opened at
  the blind-select screen shows the voucher in v4; afterwards the voucher counts as unseen again. This only
  concerns ante-1 states, never a root;
* under obs v3 the leaked columns (next boss in packs, voucher outside shops) can differ between a root and
  its worlds; the oracle uses obs v4.

### Tests (all green; `cargo test --release` in `engine/` and `engine-py/`, golden digests unchanged)

| test | what | size |
|---|---|---|
| `fair_worlds_ignore_hidden_state_and_keep_the_observation` | root `s`; variants A = world(s, a), B = world(s, b) and C = `s` with EVERY hidden field perturbed directly (independent draw-order permutation, face-down cards swapped with the pile, RNG re-seeded and advanced, invisible round targets randomised, post-boss boss/tags and an unseen voucher replaced): (d) obs + masks of A, B, C equal those of `s`; (c) world(A,S) = world(B,S) = world(C,S) = world(s,S) as full state (Game debug string + order-free RNG digest + env fields), and identical obs / masks / rewards / flags under the same actions for 60 steps | 1,317 states (124 BlindSelect, 355 SelectingHand, 191 RoundEval, 531 Shop, 116 PackOpen), 393 post-boss shops, 94 post-boss packs, 113 RoundEvals after a boss, 273 unseen-voucher states, 106 with face-down cards, 495 at stake 8, all 15 decks; 1,080 compared for the full 60 steps (72,575 lock-step steps) |
| teeth | the same variants WITHOUT re-sampling diverge within 60 steps; disabling rule 3, 4 or 5 makes the test fail (checked by mutation) | 400 / 400 pairs diverge |
| `vec_restore_of_variants_gives_identical_worlds` | the same through `Store::restore` into vec-env lanes and `step_arrays` rows | 333 roots (57 post-boss, 136 at stake 8), 193 compared for >= 60 steps |
| `worlds_are_deterministic_and_seeds_matter` | (b) same root + seed = same state and rows for 80 steps; another seed changes the draw order (180/180) and the trajectory (180/180) | 180 roots |
| `restore_is_exact_and_replays_bit_for_bit` | (a) snapshot, play k <= 40 steps, restore: the row equals the snapshot's and the same actions reproduce the continuation's rows bit for bit | 214 snapshots, all five state kinds |
| `held_lanes_never_reset_and_other_lanes_are_unchanged` | (e) 8 lanes, 3 held, against a vec env without holds, curriculum seeds on: other lanes' rows and finished lists byte-identical every step, held lanes never reset, report the end once then freeze with reward 0, `n_done` counts | 2 configs |
| `python/tests/test_whatif.py` | the bindings + bound buffers: exact restore, deterministic and fair worlds, hold vs no hold, errors | |
| `python/tests/test_shop_oracle.py` | CPU smoke with a tiny random-weight v4 policy: 6 roots x 4 candidates x 8 worlds, interrupted rollouts that resume, an uninterrupted run with another lane packing giving identical outcomes, a refused setting change, the analysis | ~12 s |

## 3. Commands (run from `engine-py/`, Git Bash; CPU-only parts noted)

Build the extension after merging (README, "Training and evaluation on a local machine"):

```bash
cd engine-py
unset CONDA_PREFIX
VIRTUAL_ENV="$PWD/.venv-gpu" maturin develop --release --uv
.venv-gpu/Scripts/python.exe -m pytest -q python/tests/test_whatif.py python/tests/test_shop_oracle.py
```

Freeze the checkpoint inside the run dir (the rollouts record its sha1 and refuse to resume on another
file; `best.pt` of a live run changes):

```bash
CKPT_SRC=../training/local/v4a/checkpoints/best.pt
PILOT=../training/local/shop_oracle/pilot_v4a
mkdir -p "$PILOT" && cp "$CKPT_SRC" "$PILOT/net.pt"
```

**Pilot** (100 roots x <= 8 candidates x 64 worlds, White):

```bash
.venv-gpu/Scripts/python.exe python/shop_oracle.py --run-dir "$PILOT" --ckpt "$PILOT/net.pt" \
    --device cuda --vram-fraction 0.3 --threads 6 --stake 1 \
    --roots 100 --max-cand 8 --worlds 64 --lanes 1024 --chunk 512 2>&1 | tee -a "$PILOT/run.log"
```

**Full** (500 roots x <= 8 x 128):

```bash
FULL=../training/local/shop_oracle/full_v4a
mkdir -p "$FULL" && cp "$CKPT_SRC" "$FULL/net.pt"
.venv-gpu/Scripts/python.exe python/shop_oracle.py --run-dir "$FULL" --ckpt "$FULL/net.pt" \
    --device cuda --vram-fraction 0.3 --threads 6 --stake 1 \
    --roots 500 --max-cand 8 --worlds 128 --lanes 1024 --chunk 512 2>&1 | tee -a "$FULL/run.log"
```

The same command resumes an interrupted run (collect is skipped once `roots.jsonl` exists, finished jobs
are read back from `shards/`). The full run can also reuse the pilot's roots for its first 100 by starting
from a copy of the pilot dir, but a fresh dir keeps the two independent. `--max-jobs N` stops an invocation
after N jobs (chunked runs). Analysis only (CPU, no torch, seconds):

```bash
python python/shop_oracle.py --run-dir "$PILOT" --analyse          # writes analysis.txt / analysis.json
python python/shop_oracle.py --run-dir "$PILOT" --analyse --primary blinds
```

Other stakes: a new run dir with `--stake 8` (the run's settings are fixed by its first invocation; passing
a different `--stake`, `--env-json`, `--max-cand`, `--min-ante` or `--guard-moves` later is refused).
Defaults: `--env-json '{"obs_version": 4, "auto_order": true}'`, `--unlock random`, guard off on obs v4,
bf16 autocast and CUDA-graph replay on cuda (`--amp off`, `--no-cuda-graph` to turn them off).

## 4. Expected cost

Measured here on CPU only (the GPU was busy with training and off limits): with a d256 / 4-layer obs-v4
policy (random weights, the production architecture) on 4 torch threads + 2 env threads of the shared
machine, the rollout loop runs **~800-900 env-steps/s** (and the tiny smoke net ~1,500/s). Random
weights die early (33 steps per job), so this is a per-step rate, not a per-job one.

The per-job length of the real net is the unknown: at White the net plays ~218 steps per game; a root sits
in ante 2-8, so expect roughly 100-150 steps per job. GPU estimate: the training actor reaches ~82k
env-steps/s with CUDA graphs at N=512 (the development log 2.1); this loop adds per-step host work
(finished-lane bookkeeping, restores), so assume 30-60k/s.

| run | jobs | env-steps (at ~130/job) | GPU at 30-60k steps/s | CPU at ~850 steps/s |
|---|---|---|---|---|
| pilot 100 x 8 x 64 | <= 51,200 | ~6.7M | 2-4 min (+ ~1 min collect) | ~2.2 h |
| full 500 x 8 x 128 | <= 512,000 | ~67M | 20-40 min (+ ~3 min collect) | ~22 h |

The run logs steps/s, jobs/s, steps/job and an ETA every 30 s and writes `throughput.json` at the end;
the first minute of the pilot replaces these estimates. Disk: ~60 bytes per job in `shards/` (~30 MB for
the full run). Memory: one snapshot per root (tens of MB).

## 5. Reading the analysis

Order of `analysis.txt` (all intervals are 95% bootstrap over roots):

* **(i) POWER, first.** Per metric: the paired SD per world of (candidate - net's action), the CRN
  correlation between a candidate's and the net's outcome in the same world (the higher, the cheaper the
  comparison; the unpaired SD shows what CRN saves), and the minimum detectable effect (5% two-sided, 80%
  power): for one decision against the net with all M worlds, for one decision chosen on M/2 worlds (what a
  planner of this size can see), and for the pooled replicated gain over all roots. If the pooled MDE is
  larger than the effect you care about, the run cannot answer the question and needs more roots.
* **(ii) REPLICATED GAIN.** Per root: pick the best candidate on half A of the worlds (ties go to the net's
  action), measure its paired difference to the net's action on half B, do the reverse, average. Mean over
  roots, in P(win), blinds cleared and final ante (selection on the same metric; the cross table selects on
  one metric and measures in all three). It is unbiased for the gain of "choose this first action by M/2
  fair futures" and ~0 under the null by construction.
* **(iii)** how often the selected action differs from the net's, and the replicated gain on those decisions
  only (the per-override value a planner would bank).
* **(iv) variance components.** Per root, randomized-block ANOVA over candidates x worlds: the observed
  spread of candidate means minus the noise variance of a mean = the TRUE between-candidate variance; also
  the true RMS difference of a candidate from the net's action. This says whether there is any spread to
  find at all, independently of whether M/2 worlds can find it.
* **(v)** the replicated gain (in `--primary`, default win) by the kind of the selected action (buy joker /
  consumable / voucher / reroll / pack / leave / the net's own), by ante, by money bracket, by free joker
  slot, by the blind just beaten, by the net's own action.
* **(vi)** the 15 roots with the largest replicated gain with their context and every candidate's means
  (N = the net's action, A / B = selected on each half), for a human to read.

Decision use (H2 / H5): a replicated gain in P(win) whose interval excludes 0 means there is headroom for
shop lookahead with this net at this stake, and H5 goes ahead (start where (v) puts the gain). A gain at
~0 with a pooled MDE below the smallest gain worth building for (H5's bar: +0.02 per decision is large;
0.01 is the H2 threshold) closes shop planning at this stake. (iv) above 0 with (ii) at 0 means the spread
exists but M/2 worlds cannot find it: a planner would need more worlds per decision, not a different idea.

What a positive (ii) does NOT show: it bounds the value of ONE lookahead decision with the same net
continuing (including all later shops); it is not the gain of planning at every shop (gains do not add,
and later states would change).
