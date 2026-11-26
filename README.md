# BalatroAI

A reinforcement-learning agent for Balatro, and the exact simulator it was trained in.

This is a fan project. It is not affiliated with, endorsed by or connected to LocalThunk or Playstack. Balatro is their
game. **You need your own copy of Balatro (v1.0.1o) to use the parts of this repository that check the simulator against
the real game, and this repository contains no game code, art, sound, fonts, save files or executables.** See
"Fidelity" and "Legal" below.

## What is here

* **`engine/`: a Rust simulator of Balatro 1.0.1o** (crate `balatro-engine`). Blinds, shop, packs, tags, vouchers,
  all 150 jokers, consumables, bosses, the 15 decks, stakes 1 to 8, the 20 challenges, endless play. It reproduces the
  game's random number generation bit for bit (`pseudohash` / `pseudoseed` and LuaJIT's Tausworthe `math.random`), so
  the same seed gives the same game as the real one: same shops, same draws, same scores. Hundreds of thousands of
  game actions per second per core, no GPU, no game window.
* **`engine-py/`: the RL environment and the training code.** PyO3 bindings (`balatro_env`) over the engine, a vectorised
  environment that steps thousands of games in parallel on a Rust thread pool, the transformer policy, the PPO trainer
  and the evaluation tools.
* **`expert/`: a rule-based player** (crate `balatro-expert`). Written Balatro knowledge plus the engine used as a
  calculator, no training. It wins about 31% of White-stake runs (Red deck, random unlock profile) and serves as a
  baseline, a probe of what the net lacks, and a rollout policy.
* **`replay_mod/`: a replay viewer mod for the real game** (Steamodded). It records your runs as you play and plays
  recorded runs, yours or the AI's, back inside the game, with a timeline, key moments and speed control. Needs Balatro
  1.0.1o with Steamodded and lovely; it contains no game files. See `replay_mod/README.md`.
* **`tools/`: oracle generators.** Lua scripts that run the real game's own code headless under LuaJIT (a stubbed
  `love` environment, no window) and write the ground-truth fixtures the Rust tests compare against. They load the
  game from a directory you provide.
* **`harness/`: bridge to the running real game** (through the balatrobot mod) for lockstep checks, for watching the net
  play in the real game, and for an older prototype of the replay viewer.
* **`mcts/`: an experimental AlphaZero-style search stack** over the engine. Search on top of the trained net gave
  only a small lift, so the work went into plain PPO.
* **`docs/`**: design notes, the environment spec, the observation design, the simulator design and source analysis,
  prior-art surveys. Some comments in the code refer to lab notes that are not published (for example "the development
  log" or `docs/SAME_LUCK.md`); they record where a decision came from and nothing depends on them.

## Results

All numbers are for one trained net (about 7.2 million parameters), played greedily (the most likely action, no
sampling), Red deck, a random unlock profile (the net is trained on random sets of unlocked jokers, as a real player's
profile would be), on the project's fixed seed lists (`SOLVE0000`, `SOLVE0001`, ...) in the exact simulator. A win is
beating the ante 8 boss. Win rate by stake:

| stake | win rate | seeds |
|---|---|---|
| White (1) | 95.4% | 1,000 |
| Black (4) | 72.1% | 1,000 |
| Gold (8) | 22.8% | 30,000 (22.1% on the standard panel of 4,000) |

The stakes in between: Red 92.5%, Green 79.3%, Blue 66.0%, Purple 46.0%, Orange 35.2% (4,000 seeds each). On other
decks at White the same net wins between 81% (Black deck) and 98% (Blue deck) (300 seeds each). An earlier net of the same
family, run on the 20 challenges without ever having seen one in training, won 46% on average (from 95% on one to 0% on
the jokerless one).

How to read them: these are simulator results. The simulator is checked against the real game (next section), and the
net was checked in the real game on a number of runs, but the win rates above are not a statistically sized sample of
real-game play. The 95% sampling intervals are about +/- 1.4 points for White and +/- 2.8 for Black (1,000 seeds each),
+/- 1.3 for Gold on 4,000 seeds and +/- 0.5 on 30,000. The seeds are not a held-out set in the usual sense (the
net trains on random seeds, not on these), but they have been used to compare many training variants, so differences of
a point or two between variants are noise.

What it does not do well: at Gold it plays Pair builds in nearly every run (76% of its plays are Pairs) and rarely
builds around a flush or other hands, it is weak at the last discard of a blind (a paired measurement puts it about 5
points of clearing probability behind the best discard on those spots), and a good human is thought to win Gold more
often than 23% (there is no reliable published number; this is an opinion, not a measurement). Training longer at
the same recipe has flattened.

## How the agent works

* **Observation.** A set of entity tokens plus a global vector. Tokens for the hand (up to 16 cards), jokers,
  consumables, the shop (jokers, cards, voucher, packs), the open pack, and the full deck remaining; every item is an
  integer catalog id looked up in an embedding, with its mutable state (counters, editions, stickers) as float
  features. The global vector (a few hundred scalars) holds ante, money, hands and discards left, the blind and boss
  rule, hand levels, vouchers and tags. The observation shows only what a player can see: the engine's tests check that
  it does not change with the draw order, with the identity of face-down cards, or with the RNG's future. On top of
  that the agent gets the **exact score preview** of every card subset it could play (computed by the engine with the
  real scoring code, leak-free), the way a human reads off a calculator.
* **Actions.** Factored: an action type (select or skip blind, play, discard, buy, sell, use consumable, pack pick, reroll,
  reroll boss, move a joker, ...), then arguments. Play and discard pick one of the **637 card subsets of a 10-card
  window** over the hand (a 5-card play from 10 slots, plus smaller plays and discards); when the hand is larger than
  10 cards (Painted Deck, Troubadour, ...) a `reach` action brings cards into the window. Entities (jokers, shop slots,
  consumable targets) are chosen with pointer heads over the tokens. Legality is a mask exported by the engine, so the
  net never sees an illegal move. Card order and joker order are handled by exact solvers in the engine
  (best arrangement of played and held cards, best joker slot order) rather than learned.
* **Reward.** Outcome only, no hand-written shaping towards builds. The first runs paid for each cleared blind, the
  win and a loss as a fraction of the last blind. The later runs ("win, then depth") pay nothing for blinds, a fixed
  amount for the win (+1), and the same amount again for each new deepest ante after the win in endless play
  (+1 per ante; earlier stages paid a quarter of that). The net in the release was trained with +1 and +1.
* **Network.** A transformer encoder over the tokens (d_model 256, 4 layers, about 7.2 M parameters), pointer and subset
  heads, a value head. Only the tokens that are present are run (token counts are bucketed), so the common state costs a
  16 to 32 token pass.
* **Training.** PPO on the vectorised Rust environment (hundreds of games in parallel, auto-reset), one epoch per rollout, whole-rollout
  advantage normalisation, hard-seed replay, weight averaging (EMA, and an average of several continuations of the same
  net), a CUDA-graph update. About 20k environment steps per second end to end on one consumer GPU. Stakes and
  unlock profiles are sampled per episode (decks and challenges can be). Trainers: `engine-py/python/train_v3.py` (current), earlier ones are kept.

## Fidelity: how the simulator is checked

Fidelity comes first: a simulator that is almost the game trains an agent for a different game. Every feature has a
parity test against ground truth before it counts as done.

1. **Oracle fixtures.** `tools/headless_oracle/` boots the real game's Lua under standalone LuaJIT with stubs for
   rendering and input, so the real scoring, shop generation, boss rules and joker code run unmodified. Scripts in
   `tools/*/` drive it through scenarios and write TSV fixtures into `engine/tests/fixtures/`; the Rust tests replay the
   same actions in the engine and compare the full state (a hash after every action in the big sweeps).
   Examples: every joker against 11 programs, every boss blind plain and disabled and about 40 hand-written
   interactions (1,746 scenarios); the 20 challenges over full runs; endless play and huge numbers up to ante 39
   (where the game itself turns NaN); hand size at or below zero; the exact RNG chain; skip tags, packs, shops.
2. **Property tests against the engine itself.** The score preview is proven equal to actually playing the hand
   (`engine/tests/preview_parity.rs`), the allocation-free evaluator equal to the reference one, the card- and
   joker-order solvers equal to brute force.
3. **Lockstep against the shipped game.** `harness/` drives the real game (with the balatrobot mod) and the engine with
   the same actions and diffs the state after every action (10 full runs, 727 actions, no mismatch in the first
   campaign; later lockstep checks of long Gold runs found and settled the remaining differences). The shipped game with
   Steamodded is not byte-identical to vanilla (for example it loses The Flint's halving); the oracle reproduces
   vanilla, and `harness/mod_patches/flint_shim.lua` patches that one difference in the real game.

**The oracle tools need your own copy of the game.** The repository ships none of it. Extract the Lua source of Balatro
1.0.1o from the game's executable (the Steam `Balatro.exe` is a zip archive of the LOVE project; open it with any
archive tool and extract the `.lua` files) into a directory, and point the tools at it:

```
export BALATRO_SRC=/path/to/extracted/balatro_src/      # the folder that holds game.lua, card.lua, functions/ ...
cd tools/headless_oracle
luajit ../rng_parity/gen_vectors.lua > /tmp/rng_vectors.tsv       # regenerates a fixture
```

(`vendor/balatro_src/` at the repository root is the default when `BALATRO_SRC` is unset; it is git-ignored.) Needs
LuaJIT 2.1 on x86-64. Each generator says in its header which fixture it writes. The Rust tests do not need the game:
the fixtures are committed, and the few tests that read the game source skip with a message when it is absent.
`tools/check_no_game_code.py` checks the repository for copied game code before a commit.

## Build and run

Needs a recent Rust toolchain (edition 2024, tested with 1.91) and, for the Python side, Python 3.9+ with numpy; PyTorch
(CUDA for training) for the policy.

```
# the simulator and its tests (no game needed)
cd engine
cargo build --release
cargo test --release

# the expert program
cd ../expert && cargo test --release

# Python bindings
cd ../engine-py
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install maturin numpy gymnasium torch
maturin develop --release                           # builds and installs `balatro_env`
python python/smoke.py                              # random legal play, invariants, throughput

# train (CUDA recommended) and evaluate
python python/train_v3.py --supervise --run-dir runs/b0 --obs-version 5 --total-steps 300000000
python python/evalkit.py --ckpt runs/b0/checkpoints/best.pt --panel SOLVE --n 1000 --stake 1 --obs-version 5
```

`engine-py/README.md` documents the environment API, the config keys, the observation fields and the training and
evaluation tools in full. The engine's own spec is in `docs/ENV_SPEC.md`; `docs/V4_DESIGN.md` explains the observation
and policy design.

## Layout

```
engine/       Rust game core, parity tests (tests/), fixtures (tests/fixtures/), examples (bots, studies)
engine-py/    PyO3 env (src/), Rust tests (tests/), Python: policy, trainers, evalkit, panels (python/)
expert/       rule-based player
replay_mod/   Steamodded replay viewer mod
tools/        oracle generators (LuaJIT), content extraction, check_no_game_code.py
harness/      real-game bridge, lockstep, replay prototype
mcts/         experimental search
analysis/     recording and charting helpers
docs/         design notes, spec, source analysis, research surveys, descriptor tables
```

Documents and scripts also mention result folders (`benchmarks/`, `training/`), run directories and checkpoints; these are
not published (see "Known limits").

## Known limits

* Version 1.0.1o of the base game only, vanilla rules. No other versions and no mods (other than the viewer mod above).
* The agent is a greedy net with no search at play time. Pair builds dominate; Gold is 23%.
* The engine models the game's information, not its animations or UI timing; the real-game bridge adds the timing
  quirks of the shipped build.
* The training code was developed on Windows and Linux boxes with one GPU; scripts have Windows-oriented defaults in
  places, and several experiment scripts assume checkpoints and run folders that are not in this repository.
* Trained weights are not part of the repository.
* Parts of `harness/` need balatrobot endpoints that are not in upstream 1.5.2 (see `harness/README.md`).
* Some documents are research-notebook style and reflect the state at the time they were written.

## Legal

* This project is MIT licensed (`LICENSE`). It contains no code or assets of Balatro. The generated data tables
  (`engine/src/content.rs`, `engine/src/challenge_data.rs`, `tools/extract_content/*.json`, `docs/descriptors/`) hold
  names and numbers of game items (costs, rarities, odds, hand values) as a simulator needs them; they are facts about
  the game, not its code or art.
* Balatro is a game by LocalThunk, published by Playstack. This project is unofficial. You need to own the game to run
  the oracle and real-game tools, and you must not redistribute its files.
* The real-game bridge uses [balatrobot](https://github.com/coder/balatrobot) (MIT, Copyright (c) 2025 Coder),
  [Steamodded](https://github.com/Steamodded/smods) and [lovely-injector](https://github.com/ethangreen-dev/lovely-injector),
  which you install separately; none of them is included here.
