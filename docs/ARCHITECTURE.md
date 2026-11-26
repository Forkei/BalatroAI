# BalatroAI — Architecture & Roadmap

Written 2026-07-16, at the start of the project, after research (see `docs/research/01-03`) and
source analysis (`docs/SOURCE_ANALYSIS.md`). It is the original plan: the engine, the oracle
validation and the real-game bridge were built as described; the training side moved on (observation
v4/v5, the 10-card hand window, PPO at scale instead of search first), see the top-level README.

## The gap we fill
Prior art proves each piece separately but nobody has combined them:
- RNG + item generation is bit-exactly portable (Immolate family; verified locally in
  `tools/rng_parity/` — 25/25 exact matches vs LuaJIT).
- Full-gameplay Python reimplementations exist (jackdaw-balatro MIT, balatro-rl) but top
  out ~1.5k steps/sec — 100-1000x too slow for the training regime we want.
- PPO alone plateaus at ~2.35% win rate (balatro-rl); everyone's post-mortem says the
  answer is search (MCTS/AlphaZero-style) over a *fast* simulator. A fast, compiled,
  seed-compatible, full-gameplay engine does not exist. That is our core artifact.

## Components
1. **`engine/` — Rust game core** (the centerpiece)
   - 1:1 reimplementation of Balatro v1.0.1o from `vendor/balatro_src/`
     (never copy code from NC/unlicensed projects: Immolate is CC BY-NC-SA,
     balatro-rs has no license; jackdaw-balatro is MIT and usable).
   - Bit-exact RNG chain (pseudohash → per-key pseudoseed streams → LuaJIT TW223),
     strict IEEE-754 (no fast-math/FMA contraction), `%.13f` round-trip included,
     NaN-degeneration quirk included.
   - Scope order: base game loop → scoring pipeline → all 150 jokers/consumables/
     vouchers/bosses/tags → decks/stakes. Erratic deck + challenges later.
   - Exposes: full state, legal-move enumeration, cheap clone, seeded chance-node
     sampling. PyO3 bindings → Gymnasium-style vectorized env.
   - Target: ≥10k steps/sec/core (µs-scale steps).

2. **Validation (three rungs, all required before "done")**
   - **LuaJIT micro-oracle** (`tools/rng_parity/` pattern): run the *actual extracted
     game functions* under standalone LuaJIT to generate ground-truth vectors for RNG,
     item queues, and pure scoring math. Cheap, local, millions of cases.
   - **Scenario tests** (~500): scoring order, retriggers, Blueprint/Brainstorm copying,
     Lucky-card RNG consumption, boss debuffs. Audit + port jackdaw-balatro's ~250
     MIT-licensed scenarios as a starting corpus.
   - **Full-run replay parity vs the real game** via coder/balatrobot: same seed, same
     action sequence → identical state at every step. The only guard against RNG
     call-order desync.

3. **`ai/` — training** (on rented GPUs)
   - Obs: entity-token transformer (hand/joker/consumable/shop tokens + deck-remaining
     counts + global scalars). Action space: decision-type head + masked 218-subset
     head for play/discard + pointer heads for targets (see research/03 §7).
   - Phase A: PPO + invalid-action masking (PufferLib) — env validation + baseline;
     beat balatro-rl's 2.35%.
   - Phase B: Gumbel-AlphaZero MCTS on the real engine with chance nodes /
     determinization. This is the main bet.
   - Reward: objective progress only (blind cleared f(ante), log chip-fraction on
     failure). No synergy shaping. Random seeds for training, fixed seed sets for eval.
   - Curriculum: reverse-ante (start at late antes with sampled loadouts), then stakes.

4. **`harness/` — real-game bridge**
   - coder/balatrobot (JSON-RPC, active, v1.5.2) for replay-parity testing, evaluation,
     and demos in the shipped game. Also BalatroBench methodology for comparison
     (frontier LLMs clear ante 8 in ~60% of runs — a concrete bar).

## Milestones
- **M0**: Engine core — blinds, hand eval, scoring, base deck, shop skeleton, no jokers.
  Replay-parity harness working end-to-end on joker-less runs.
- **M1**: Full White-stake/Red-deck fidelity — all jokers, consumables, vouchers,
  bosses, tags, packs. 500+ scenario tests + N full-run replays green.
- **M2**: Training — PPO baseline > 2.35% win rate; then MCTS phase targeting
  human-comparable (~70%) win rate at White stake.
- **M3**: Real-game demo via balatrobot; eval report.
- **Stretch**: meta-progression/unlocks across runs, higher stakes, all decks, Erratic,
  challenges, endless.

## Course corrections (fact-check review, 2026-07-16)
Adopted from the adversarial review (agents' full reports in docs/reviews/):
1. **Phase 0 baseline promoted**: solver/expectimax + heuristics (BalatRobot-style)
   is now the first training-side artifact, not "Fallback A". It gates M2: the RL
   agent must beat the Phase-0 baseline on identical seeds (the external "2.35%"
   number is not comparable across sims). Its rollouts seed the reverse curriculum.
2. **Interleave training with engine dev**: first end-to-end run (engine → PyO3 →
   PufferLib on one cheap rented GPU box) at "M0+ε" (~20 simple jokers), not after M1.
3. **Stakes pulled forward**; headline metric = win-rate-vs-stake curve (White
   alone has an uncharacterized human ceiling).
4. **Unlock/discovery state is an env parameter** (affects get_current_pool!).
   Default: fresh profile (105 base jokers). The oracle's empty meta.jkr matches.
   Meta-progression later = pool-config randomization, not a rewrite.
5. **Action-space notes**: sell-joker during blind is mandatory (Verdant Leaf);
   joker reorder cannot be fully deferred (x-mult ordering, Blueprint); boss blinds
   need dynamic legality masks; hand size >8 (Troubadour etc.) needs a designed
   subset head, not a fallback; face-down cards need hidden-entity obs + search
   determinization that re-hides identities.
6. **Oracle is the primary replay-parity instrument** (verbatim vanilla code);
   balatrobot demotes to final demos (its stack includes Steamodded, whose calc
   rework could diverge from vanilla). Pin lovely/SMODS/balatrobot versions.
7. **Ops**: keep a copy of game 1.0.1o (Steam auto-update risk; 1.1 was still
   unreleased as of 2026-07). Fixtures pinned LF via .gitattributes; LuaJIT 2.1
   x86-64 only (ARM = LJ_DUALNUM); add a Linux fixture-regen CI check. Rented
   GPUs: on-demand for the learner, aggressive checkpointing. PufferLib on
   Windows = WSL2; engine dev stays native.

## Measured engine throughput (2026-07-16, single core, release)
341,583 actions/sec (2.9 µs/action), 37,277 jokerless rounds/sec — ~200,000x the
pure-Python sims and ~4,000,000x driving the live game. The speed premise holds.

## Known risks
- Scoring/effect-order semantics: the hard 20% (stateful/positional jokers). Mitigation:
  scenario corpus + replay parity + reading Steamodded's hooks for community knowledge.
- Game v1.1 will eventually break mod stack + change rules; game binary frozen 17
  months, so pin everything to 1.0.1o (we have the source snapshot).
