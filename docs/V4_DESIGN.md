# BalatroAI v4 design (Nov 2026)

Outcome of the design panel run on 2026-11-20: four independent designs
(information, action space & tactics, learning system, experiment protocol),
an adversarial critique of each, and a synthesis. Sections 2–7 are the panel's
plan of record, kept close to verbatim so the reasoning and the rejected ideas are
not lost. **Section 1 is what this project actually adopted and how it deviates** — read
that first; it is updated as experiments land. Measurements are in
the development log.

## 1. Adopted plan and deviations (maintained)

Order of work:

1. **Foundation** (in flight): packed zero-Python-overhead vec-env API behind a
   golden-trajectory digest; sync-free static-shape policy forward with CUDA-graph
   inference; exact RNG-leak-free `preview_play` / `preview_subsets` in the engine.
2. **Fidelity fixes found by the panel** (engine, before any new training):
   joker/consumable creation-order `sort_id` for every `pseudorandom_element` pick
   (Crimson Heart, Madness, Invisible, Ankh, Hex/Wheel/Ectoplasm, Perkeo) — the sim
   uses slot order, the game uses creation order; remaining future-information
   leaks (next boss visible in PackOpen, skip tags one phase early, shop voucher
   id before the shop); the 16 unmodeled skip tags (**done 2026-11-20: all 24
   tags are implemented and oracle-proven, no mask needed**; see
   the development log "Skip tags, boss rerolls, Observatory").
3. **Obs v4a "free" bundle** (D4) and **exact score preview into the 218-subset
   head** (D6), on a fresh net, with a no-preview control on the same stack.
   *Env side landed (v4.0, `engine-py` `obs_version: 4`; layout in `engine-py/README.md`,
   measurements in the development log section 4): preview block, stickers, hidden joker
   state, G_X extras, leak closure, unmodeled-skip mask, move budget. Policy side: `BalatroPolicy(obs_v4=True)`; hand_pv / discard
   features are derived on the GPU; DESC tables are not built.*
4. **Joker ordering** (D3): see deviation below. Engine side built and measured
   (`engine/src/joker_order.rs`, the development log section 6): exact-preview
   macro + per-hand re-order on copier boards reaches 0.0039 bits mean loss vs the
   brute-force ceiling (0.7% of states >5% worse; leak-free: face-down cards are
   never read, round-state-gated jokers are covered by the macro); the `sort_id` fidelity fix it
   depended on is merged; env wiring and the end-to-end test are next. Cost: ~90-170 us CPU per env step
   amortized (macro at joker-set changes dominates).
5. Fast trainer + eval harness (D1, D5, D8, D11), then the experiment ladder (§6).

Deviations from the panel's text, with the evidence:

- **Joker ordering is NOT value-neutral.** Masking `move_joker` entirely at
  inference drops run6c from 0.773 to 0.617 White (n=1000, paired seeds). The
  panel assumed ordering was nearly free for the current net; it is worth ~16
  points. So the macro (D3) is adopted only if, with moves masked and the macro
  applied, run6c scores ≥ its guarded baseline on the same 1000 seeds; otherwise
  moves stay learnable under a per-phase budget that is visible in the obs. The
  macro objective will use the exact preview rather than static class rules.
- **Hand size > 8** (D13): measured 0.4–0.5% of play/discard decisions for run6c at
  White. Deferred; Painted deck stays a documented limitation.
- **Statistics** (D1): adopted in lean form — guarded evals, truncations reported
  separately, ≥1000 paired seeds for any claim, per-seed rows kept in
  `benchmarks/baselines/`, k=2 training replicates only where an effect is near
  the noise floor. Disjoint DEV/TST/FIN panels are adopted; the Holm/McNemar
  ceremony is not, unless a decision is close.
- **Owner questions** (§7 of the panel) are run on the panel's recommendations
  until overruled: calculator-grade preview allowed (luck resolved as no-trigger,
  face-down cards hidden) with a no-preview control kept; auxiliary
  representation-only losses as an ablation arm only; joker-order automation only
  if it passes the test above.

## 2. Decisions (panel synthesis)

### D1 — Re-baseline and eval protocol: guard, truncation accounting, frozen disjoint panels, ledger, A/A before any A/B
**confidence**: high | **cost**: ~1 engineer-day for panels, ledger and guard. Evals are CPU minutes (RAYON_NUM_THREADS<=8, BelowNormal). A/A is 4x(0.5-1.4 h) GPU. | **depends on**: nothing

**WHY**: Everything downstream is read through this. The guard artifact invalidated the baselines, and the old curves cannot be used as tripwires on a different optimiser regime. Eval cost is no longer the constraint (2000 games ~40-75 s). Training-seed noise and selection bias are.

**CHEAPEST TEST**: Re-run run6c guarded on TST-2000 for stakes 1-8 and report truncations. Expect White ~0.77, a loop-guard reproduction within 0.03 of the log, and truncations ~0.

**SPEC**:
EVAL RULES (all evals, training-time and offline):
- Generic repeat-state loop guard. Mask move_joker after 2 consecutive joker moves until another action type is taken. Also detect any (state-hash, action) 3-cycle across all heads, i.e. buy/sell/reroll round trips. A truncation at 10,000 steps is reported as 'trunc' and never counted as a loss silently.
- Panels (hash-frozen files, resolved game seeds asserted disjoint, including legacy SOLVE and the lost-seed replay pool):
  - DEV 500: in-training eval every 5M steps, checkpoint selection and kill tripwires.
  - TST 2000: probe endpoints and tier gates. Numbers of the chosen candidate on TST are optimistic and labelled so.
  - FIN 5000: milestone headlines only, never used for selection.
  - SOLVE0000-0999 guarded greedy is kept as the continuity reference (White 0.773).
  - Greedy is the headline, sampled T=1 is secondary. unlock_mode=random is the headline; fresh unlock is a labelled secondary panel.
- Stake panel: stakes 2-8, n=1000 each (Black and Green n=2000). Deck panel: 15 decks, n=300 each, tier L2+ only.
- Metrics:
  - Early (10-60M): mean ante, blinds cleared, hazards h_k = P(clear ante-k boss | reached), AUC of ante over [10M,T], time-to-mean-ante-5.0/6.0.
  - Mid (100-300M): win rate at 0.3-0.7, h5-h8.
  - Low-win regimes (stake>=4): death-deficit CDF delta = log2(target/max(round_chips,1)) per death, boss-fight margin, boss clear table, and endless-style mean ante instead of win rate. A chip-target dial is NOT built (core.rs:556-567 is the rung helper, the net was never trained at m!=1, and it needs a new f64 Game field).
- Statistics:
  - Endpoints are windowed (mean of the last 4 DEV evals).
  - Paired by seed. Win: mid-p McNemar plus a paired cluster bootstrap. Ante and blinds: paired bootstrap.
  - Training-seed variance enters the SE: MDE(n=2000, p=0.3, paired rho 0.3, s_t=0.02) = 0.086 / 0.065 / 0.057 for k=1/2/3 replicates (recomputed, 15-20% worse than the protocol draft). Resolution at probe scale is ~0.06 win or ~0.3 ante or ~1.3x sample efficiency. Smaller effects are unresolvable and are not chased.
  - 'Supported' needs the pooled paired 95% CI to exclude 0, both X replicates to beat both control replicates, and the effect to exceed the MDE. 'Established' needs k=3 or a replication at the 150M tier. No O'Brien-Fleming claims. One pre-registered endpoint at 40M plus a futility kill. At most 6 primary comparisons per round, with Holm.
- A/A: 4 replicates of the new-stack baseline (fresh, 40M), to measure s_t and the real paired rho. It rejects gross noise only. It never licenses k=1.
- Ledger: append-only CSV (date, ckpt sha, git sha plus dirty flag, config hash, panel hash, unlock mode, stake, deck, greedy/sampled, n, win, ante, blinds, trunc count, hazards, deficit median, wall seconds). Each run's prediction and MDE are written before it runs.
- Absolute tripwires from runs 1-3 (2 epochs, N=1024) are void for the 1-epoch pipeline. Until the new-stack A/A exists, kills are NaN, entropy collapse, or relative to a concurrent baseline only.

### D2 — Zero-training diagnostic battery on run6c (CPU only), including the sticker ceiling test
**confidence**: high | **cost**: ~1-2 CPU-hours, ~1 day engineer time to script. No GPU except Z-F. | **depends on**: 1

**WHY**: These are the cheapest tests of the central hypotheses (information, ordering, tactics) and they size every later budget (Lc, K, preview CPU, macro). The sticker ceiling test is far more decisive than a training run.

**CHEAPEST TEST**: Z-C (i) at Black n=2000 (about 10 CPU-minutes).

**SPEC**:
All runs use the guarded greedy policy on TST-2000 unless stated, and are scripted as one harness whose outputs go to the ledger.

Z-A Telemetry:
- action-type histogram by state; legal-action-count histogram (verifies how often a state has exactly one legal action; anytime sell/move actions make this rare, core.rs:877-900);
- steps per ante; joker-set changes per game; hand_n histogram at SelectingHand; Painted-deck deaths with hand size and slot-8/9 token state;
- present-token-count histogram by state, including PackOpen/Shop tails (for compaction Lc);
- unmodeled-skip-tag skip rate; reroll and sell counts.
Z-B Death audit:
- per death: blind kind, boss, ante, deficit delta, jokers with sticker flags, money, hands/discards spent, planet levels, xmult-joker count;
- per-boss clear table with CIs (about 500 encounters per boss in 2000 games);
- money-at-death and interest forgone, wins vs losses, by ante.
Z-C Sticker ceiling (replaces the weak 'eternals in a full board' pre-check):
- At Black, n>=2000: (i) enable_eternals_in_shop=false; (ii) mask buy for eternal jokers.
- At Orange: perishables off.
- At Gold: rentals off, reporting deficit and ante rather than win.
- Note rentals are already partly visible: item_gen.rs:909-915 forces cost=1 for rentals. Eternal and perishable are not visible.
- Decision rule: (i) minus baseline <0.05 at Black means stickers cannot explain the Green->Black drop, so demote the sticker work to cheap hygiene. (i) large and (ii) recovers little means slot clogging, so a slot-value feature or mask, not just a flag.
Z-D Ordering: (a) net with move_joker masked at inference; (b) E-ORD1: ~20k harvested SelectingHand states with 3-6 jokers, exhaustive best permutation vs the macro order (rank 3 spec); also report the per-hand re-sort ceiling.
Z-E Hand-size: fraction of SelectingHand decisions with hand_n>8, and mean preview gap slots 0-7 vs all (once preview exists).
Z-F Microbenchmarks, when the GPU is free (3 min): fwd+bwd samples/s at micro-batch 1024/2048/4096 for d256/L4 dense, A0c compact, d192/L4, d160/L3; act latency N=256/512, with and without a CUDA graph; peak VRAM; shared and idle. Plus c_p: exact joker-aware scoring cost per subset with 0/3/5 jokers, with and without dedupe.

Branch rules:
- If hand_n>8 is <2% outside Painted, drop the hand>8 work except Painted.
- If the macro (rank 3) matches normal play within 2 points, adopt it.
- Per-block features are only built if their rationale survives these numbers.

### D3 — Dead-step removal: engine joker-order macro, move_joker mask, Joker creation sort_id, and a narrow forced-step frame-skip
**confidence**: medium-high (macro optimality conditional on E-ORD1) | **cost**: Engine S-M: sort_id 0.5 d, macro 1-2 d, mask and frame-skip 1 d. The tests are CPU minutes. | **depends on**: 2 (Z-D)

**WHY**: 15% of sampled actions and 92% of unguarded greedy actions are moves that are value-neutral for score (wins contain ~5 moves), while ordering is worth up to 100x in score when it matters (1.3e5 vs 1.75e7 in the gold-arc test). It is a deterministic optimisation, not a strategic choice. The macro removes the waste, the loop artifact, the credit noise and the step penalty need. The sort_id fix prevents the macro from silently breaking lockstep fidelity.

**CHEAPEST TEST**: Z-D: E-ORD1 mean score loss vs the per-blind exhaustive order <0.5% with <1% of states >5% worse; and an inference-time move_joker mask arm within 2 points of normal play (n=2000, paired, guarded). E-ORD2 is NOT a pass criterion unguarded - the unguarded control loops.

**SPEC**:
FIDELITY PREREQUISITE (engine, ~0.5 day) [DONE 2026-11-20, see the development log "Creation-order (`sort_id`) fidelity"]: give each Joker a creation counter used as sort_id. Today engine jokers carry no sort_id, and Crimson Heart, Madness, Ankh and Hex pick by slot index (game.rs:941, 1042, 1376). The real game's pseudorandom_element sorts by sort_id independent of rearrangement, so ANY reorder (policy, guard or macro) changes the sim's pick vs the real game. Add a parity test with a reorder between creation and trigger.

MACRO canonical_joker_order, run after any joker-set or edition change (buy, sell, pack pick, Riff-Raff, Madness, Ankh, DNA, etc.) and at SettingBlind unless an Amber Acorn shuffle is active:
1. O(n) rule from static class, not from probe plays:
   - unconditional additive (chips/mult) jokers first;
   - then xmult jokers sorted by key a*x/(x-1) descending (Holo/foil-edition effects included);
   - conditional jokers are classed by their effect type from the taxonomy flags (rank 7), not from a 3-hand probe, so Flush-only xmult jokers are not mis-sorted as additive;
   - Blueprint is placed immediately left of the best copy target; Brainstorm leftmost; both are explicit adjacency rules.
2. Hill-climb (adjacent swap and insert) only when the rule leaves a copy joker ambiguous. The objective is the sum over the 12 hand types weighted by a public prior (the deck-composition-implied frequency), NOT 3 random hands.
3. Cost target <=1 ms per set change (~10 changes per game is ~10 ms/game, ~45 us/step). The macro's cost must be measured, not assumed (the draft's 3 ms x 10 = 136 us/step eats half the CPU budget).

MASK: A_MOVE_JOKER illegal everywhere except
(a) Ceremonial Dagger owned, and then only in Shop/BlindSelect with a per-phase budget of 2 moves. The counter moves_used_this_phase/2 is an observation scalar, so the mask is a function of the observation;
(b) while Amber Acorn flipped the jokers (the order is hidden and not decidable) - a single shuffle, so unmask only until the first non-move action.

SELL/USE order is unaffected.

FRAME-SKIP (narrow): the wrapper auto-applies
- RoundEval cash_out when no consumable is usable;
- boss select_blind;
and credits rewards to the previous decision (gamma per decision). Sells stay legal, so the draft's generic 'exactly one legal action' rule is NOT used (it almost never fires, since sell/move are anytime actions). Expected removal ~4 steps/ante. Measure before claiming a %.

CONSUMABLE TARGETS: canonical ascending picks (except Death, an ordered pair), with a feasibility mask: slot j is selectable only if >= lo-count-1 selectable slots remain above j. Add a test that every reachable state has a nonempty mask at every step. This also removes the existing 'safety' fallback that can emit an illegal STOP below lo.

REMOVED (not built): learned 'arrange' action; consecutive-move cap mask by history; move-gain observation features (dead columns once the macro exists).

Left in the action space: sell, use, buy, etc. A real-game bridge replays macro orders as real move_joker sequences.

### D4 — Free-information bundle (obs-v4a): stickers, stake block, hidden joker state, blind schedule and economy, leak closure, skip-tag mask, determinize-invariance test
**confidence**: medium (leak and test: high; win-rate effect: low-medium) | **cost**: ~2-3 engineer-days (obs plumbing, leak fixes, tests). The warm-start arms are ~1.7 h each at 8k/s, 4 arms ~7 h on the current pipeline. | **depends on**: 2 (Z-C), 3 (mask in control)

**WHY**: All fair (the real game shows them), cheap (<10 us per step and ~1 KB of obs), and they target the one stake cliff that survives the guard. The invariance test keeps every later preview honest. The expected effect is modest and unproven; therefore the Z-C ceiling test gates the sticker part.

**CHEAPEST TEST**: Z-C ceiling (rank 2) first; then the warm-start A/B. Falsifier: Black win does not rise by >=0.03 absolute (paired n>=1000, both replicates) vs the control. Also log decision-level metrics: fraction of purchased jokers that are eternal/perishable/rental, and whether they block a slot at a later sale.

**SPEC**:
Detailed fields are in obs_v4_spec section A. Summary:
- Sticker flags on shop and pack jokers, plus a stake block (8 one-hot, scaling table 3, 5 flags).
- Hidden joker state: Loyalty countdown (exact Lua formula), Invisible rounds, copy target id, To-Do hand, Idol/Mail/Ancient/Castle targets.
- G_ECO block: blind schedule and chips still needed, pace scalars, projected payout and interest distances, rent, round counters, last-3 play scores.
- Leak fixes: Game-level boss_revealed flag; tags hidden until BlindSelect; voucher id emitted only in shop contexts.
- A_SKIP_BLIND masked when the offered tag is one of the 16 unmodeled skip tags (**superseded 2026-11-20**: all 24 tags are implemented; the env mask follows `balatro_engine::game::tag_is_modeled`, which is true for every tag, so nothing is masked).
- Determinize-invariance regression test: obs(state) == obs(determinize(state, seed)) byte-for-byte on 1e4 random states. The test is extended with: (i) debug setters that perturb the next-ante boss, tags, voucher and unopened pack contents; (ii) the face-down slot-order case (determinize then re-sort); (iii) Amber Acorn.
- Face-down hand order: check the real game's sort for face-down cards (blind.lua/cardarea.lua). The sim sorts by true nominal after every draw (game.rs:1336), so slot order carries rank-order information about face-down cards, and determinize re-hides identity without re-sorting (determinize.rs:106-119). Either replicate the real behaviour deliberately and document it, or fix.
- Amber Acorn: the sim shows true joker identity and order after the shuffle. If the real game flips jokers face down, add J_FACE_DOWN to the obs and zero the identity, and gate ALL joker-aware previews, contributions and the macro behind it.
- Crimson Heart: preview uses the CURRENT joker debuff flags. blind.lua:588 (Blind:drawn_to_hand, verified) runs after the next draw, so the debuff is visible at selection. The 'worst case over single disables' rule from the action-tactics draft is rejected.

WARM-START A/B (the only warm-start experiment in the plan): column-splice shim from run6c to the new global columns (zero-init). Arms:
- control: run6c continued with the same move mask, same stakes mix and the same splice with zero features;
- X: the bundle.
50M steps, stakes {3,4,5} mix 0.4/0.4/0.2, k=2 each.
Read win and deficit at Black/Blue on paired TST n>=1000 per stake with the guard.

### D5 — Fast static-shape pipeline and net: compaction with a legal-token guarantee, CUDA-graph act, 1 epoch, adaptive VRAM/CPU, packed storage, d192/L4 default
**confidence**: medium-high on speed-up; low on net-size choice | **cost**: 3-5 engineer-days for compaction, graph and storage (engineers already on graph and packed API); the arch arm is 3 x ~2 h. | **depends on**: 2 (Z-A, Z-F); the engineers' packed env

**WHY**: This is the maintainers' 'runs really well and really fast'. The update is the wall, and ~55% of encoder FLOPs are padding. The compaction guard fixes the one silent-corruption risk of the draft (dropping legal pack tokens).

**CHEAPEST TEST**: Z-F microbenchmark plus the compact-vs-dense equivalence test (no training). Then the equal-wall-clock arm (A0c vs d192 vs d160) with the A/A.

**SPEC**:
PIPELINE:
- Zero-Python-overhead packed vec env (engineers).
- Static-shape policy forward with CUDA-graph act. Sampling by in-graph Gumbel-max: argmax(logits+g), g=-log(-log U). logp from the same fp32 log_softmax. act under autocast(cache_enabled=False). Dense heads (subset, pointer, target loop unrolled to 3, move head) selected by gather/where, no .item() and no nonzero.
- 1 PPO epoch (a 2nd epoch costs +68% per sample and has not paid in this repo).
- Rollout N=512 as two double-buffered 256-env groups, T=128 (65,536 samples per update).
- Effective minibatch 8192 via micro-batch 2048 x4 accumulation (matches run5's 8192 optimiser regime; 8 optimizer steps per update). Drop to micro 512-1024 on low VRAM.
- Compact rollout storage: fp16 floats, int8/uint8 ids, deck_mods as 5 u8 per modified card, preview as ~11-16 B per subset. Do not store dense f32 (2 GB).
- Live adaptation each update: torch.cuda.mem_get_info(); if free <1.5 GB halve micro-batch (floor 512); catch OutOfMemoryError, empty cache, halve, retry; restore after 20 clean updates. Cap with set_per_process_memory_fraction(5.5/16.3) as a soft bound, but size the graph's N from free VRAM before capture. psutil load shrinks the rayon pool between 4 and 10 threads (needs a dedicated rayon ThreadPool and set_threads(k)). expandable_segments is unsupported on Windows.

TOKEN COMPACTION (function-preserving when done right):
- Priority = legal-action-bearing present tokens first: global, jokers, consumables, pack (pointer targets), shop, hand slots 0-7, hand 8-15 (hand tokens pinned when hand_n>8).
- Lc chosen from the Z-A present-token histogram so that overflow of legal-bearing tokens is ZERO. Default Lc=32; Lc=24 only if the histogram shows zero overflow including PackOpen/Shop. If one graph cannot do it, capture two graphs (24 and 32) and choose per batch.
- Assert in tests that overflow = 0 for every row with a legal pointer target. The equivalence test (compact vs dense, 1e-3 on 10k real states) must cover pack, shop and hand>8 states.

NET (screen, then default):
- Custom pre-norm layer: fused QKV, F.scaled_dot_product_attention with an additive mask; encoder bf16; trunk, heads, pointer dot products, log_softmax and value in fp32.
- Positional: area-type embedding (6 types) for every token; absolute slot embedding for jokers and hand slots 0-7 only; hand 8-15 share a tail embedding; learned joker-joker relative attention bias (H x 19).
- deck_mods: 40x5 u8 -> sum of five 64-d embeddings -> masked mean x sqrt(min(n,16)) -> Linear -> global token (fixes the unnormalised sum at policy.py:316). Keep deck_remaining(52)/deck_aux(19). No deck tokens.
- Pool: learned-query attention pool over present tokens, concatenated with the global token output. Trunk Linear(2d,512)-GELU-residual Linear(512,512).
- Default B = d192/L4/H6/ff768 (~4M params, ~0.34x of dense d256 FLOPs). Screen C = d160/L3/ff640 (2.4M) and A0c = d256/L4 compact (6.7M) against it at EQUAL WALL-CLOCK.
- Selection rule: the smallest net that reaches win 0.4 within 10% of the best arm's time, judged at the 150M tier with k=2, with the early mean-ante curves only as a kill. The evidence for 'small is fine' is weak: d256 led by +0.04 to +0.08 win at 150-350M (confounded with obs-v2), the 17.6M test was a floor effect at Gold, and the 'd192=d256' evidence is at 550-600M with run2 inflated by the L1 leak.
- A size schedule (small for screens, large for the final run) is allowed.

BUDGET MODEL (hypotheses until Z-F runs; derate 0.6-0.8): dense d256 ~7.3k e2e; A0c ~12.6k; d192 ~18k; d160/L3 ~25k. The CPU cap on 8 threads is 20 + 0.6x218xc_p us per step: 53k/28k/12k/6k steps/s for c_p=1/2/5/10 us. Past ~25k the preview CPU, not the net, is the cap.

### D6 — Exact score preview into the 218-subset play/discard head (stage A), with strict engine contract, placebo, no-prior and reliance tests
**confidence**: medium (that it helps learning speed); low-medium (that it moves the asymptote) | **cost**: Engine: in progress (preview) plus dedupe/cache, ~3-5 days. Policy: 2-3 days. Policy FLOPs +1%. Extra activations ~0.2-0.4 GB at micro-batch 2048. | **depends on**: 2 (c_p), 4 (invariance test), 5 (pipeline)

**WHY**: No obs change in the repo has ever had its marginal value measured; the preview is the largest inferred gap (the subset head is a DeepSets sum of card embeddings with no hand type or score input, policy.py:543-559). Mechanism: it turns joker-conditioned scoring into a lookup, removes the burn-in on the most repeated decision, and exposes clear-now and margin signals; boss deaths with a narrow shortfall (83% median) are exactly where these matter. The placebo and no-prior arms separate information from capacity and initialisation.

**CHEAPEST TEST**: D1 (rank 7) tells whether in-round information has headroom before the training probes; the 40M probes follow (4 arms x k=2 = 8 runs, ~4-11 GPU-h).

**SPEC**:
ENGINE CONTRACT preview_subsets (builds on what engineers are writing):
- Input: Game in SelectingHand. Per candidate play subset s of 218 (same lexicographic order as policy.py _SUB_NP) return: hand type; scoring mask; final chips and mult; score_lo; dollars delta (incl. The Ox money-zero, The Tooth -$1/card, joker $); flags; n_scoring.
- Luck: v4.0 is LO ONLY (every probabilistic effect resolved as 'no trigger', Misprint as its minimum), exactly what the engineers are building. Plus a flag luck_present and a global luck_spread scalar computed with ONE extra eval of the best subset in ev mode. NO 3-mode per-subset columns in v4.0 (parity risk to the bit-exact scorer, triple cost with luck, and multilinearity fails for Lucky Cat). Per-subset ev is a v4.1 candidate, gated on the reliance test showing luck builds underperform.
- Equality: must equal evaluate_play_boss on a clone for luck-free states (1e5 random states). Boss state is cloned (Eye and Mouth mutate it). It must NOT consume or mutate any RNG (hash of Game and all streams before/after on 1e5 states). Implemented as a separate no-RNG evaluator, never sharing RNG calls with the real path.
- Face-down hand cards: any subset containing one gets valid=0, all score columns zero and the unknown flag. Hard rule, covered by the invariance test.
- Crimson Heart: current debuff flags. Eye/Mouth/Psychic rejected plays: score 0 with the rejected flag.
- Amber Acorn: if jokers are flipped, previews are disabled with a flag (rank 4).
- Performance: zero-allocation kernel; hand type from rank/suit bit tables; dedupe by scoring signature (scoring-card mask, hand type, n_played if a count-keyed joker is owned, held-card hash only if held-card jokers/enhancements are present; ~60-100 classes typical); cache keyed by a hash of (hand, joker state, levels, boss state, hands/discards left, chips, deck counts), invalidated after any play, discard, joker or level change; early-out when luck-free. TARGET: <=1 us per subset effective (<=220 us per hand-state). Budgets are per-state table entries, to be MEASURED (Z-F), not claimed.
- Two-level fallback (the baseline if c_p>2 us after dedupe): level 0 for all 218 (type, base chips/mult, scoring set, ~100 ns each, bit tricks); exact joker-aware score for the top 24 by level 0 plus the best per hand type plus the previous best plus every size 1..5 best; the others flagged 'not evaluated' carrying the level-0 value only. kept_best then uses level 0 for unevaluated subsets and is flagged.
- Cut order if CPU-bound: shop marginals, then discard outs beyond kept_best, last the play preview.

FEATURES AND WIRING: see obs_v4_spec section B and action_space_spec. Summary:
- F_PP=29 per play subset; F_PD=23 per discard subset; hand_pv[16,7]; G_PV block of 62 incl. type_ref_ev[12].
- logit_s = play_out(h_s) + u_p . f_s. h_s = GELU(W_c sum e_c + W_ctx trunk + Phi_p(f_s)), Phi_p = Linear(29,64)-GELU-Linear(64,64) with a zero-init last layer.
- Prior (initialisation only, not reward): u_p[delta_best] initialised to +32 on l=log2(1+s)/16, i.e. 2 logits per score halving. The draft's +16 gave only 1 logit per halving. Discard: u_d[kept_delta] = +16. Fresh net only.
- The type head and value head see G_PV via the global MLP. The global token gets hand_pv through the hand tokens (zero-init Linear(7,d)).

CONTROL ARMS (fresh, 40M, k=2, same compact net):
- B0 (no preview);
- P-noprior (preview, skip weights 0);
- P-prior (preview + prior);
- P-placebo (preview permuted ACROSS states, which preserves marginals; prior weights 0);
- P-UI (UI-native: hand type, base chips/mult only, no joker-aware score) - only if the maintainers wants the fairness line drawn by evidence.
Credit information only if P-noprior beats P-placebo by the MDE on both replicates; the prior's early lead is a separate, labelled effect (it washes out as run3's did, so read the 150M tier for the asymptote).
- Reliance test (free): evaluate each trained net with the preview zeroed or permuted. If win does not fall >=0.03, the net ignores it.
- Diagnostic: log the rank of the chosen play within the preview ordering (agreement with 'play best preview'). Also log discard rate, hands left unused and dollars-from-hands to detect myopia (farming builds: Green Joker, Hiker, Spare Trousers, Square, Runner).

Falsifier: P-noprior is within 0.25 ante / 1.3x of the placebo at 40M AND at the 150M tier on both replicates, or the zero-feature test shows <0.02 win loss. Cost falsifier: exact preview >150 us per hand-state caps throughput below the net-limited rate, in which case the two-level scheme ships.

### D7 — One tactical-headroom ladder (D1 = action Rungs 1-3), using a fair solver with paired override and a labelled perfect-information ceiling
**confidence**: medium | **cost**: 3-5 engineer-days for the snapshot binding plus pi_sim; 2-3 CPU-hours per full corpus. No GPU beyond net inference (CPU inference at ~0.3 GFLOP/step if the GPU is busy). | **depends on**: 2, 4 (clean roots), preview (6)

**WHY**: The designs disagree sharply on whether in-round tactics have headroom (+0.02-0.06 vs 0). Run3-era whole-game search gave +0.115 on n=139 (the only powered result), while the fair-search tie with greedy is n=24 and contaminated by the loop artifact. This ladder settles it with ~50-100x the statistical power of whole-game win rate and decides whether a K-candidate head or a solver is ever built.

**CHEAPEST TEST**: Rung 1 first: ~100 non-truncated fatal blinds, 64 rollouts each under the net, S and the beam.

**SPEC**:
One experiment, one snapshot corpus.

CORPUS:
- Round-start snapshots from guarded greedy games of run6c.
- Fatal-blind snapshots only from NON-truncated losses.
- Stratified: all ante-1 and Small/Big-blind death rounds (44+42 of 227 overlapping), all Needle/Crimson/Eye/Water deaths, a sample of boss rounds ante>=4, and Violet Vessel rounds as a build-limited control.
- ~6000 snapshots x K=8 determinized worlds (common random numbers across players), seeds from a solver-private SplitMix stream.
- Rollouts stop at RoundEval, so shops, bosses and tags are never generated.

PLAYERS (play/discard only; all else is the net):
1. net (control);
2. pi_max and pi_pace: sanity floors only (the Phase-0 bot wins 1%, so beating the net is not expected and a null does not falsify H1);
3. S: fair determinized rollout-improvement solver. Candidates <=12 (net's top by its own subset-head logits plus best per hand type plus D1/D2/D3 discards). Sequential halving K=16 then 32-64 worlds on the top 3-4. The base policy for rollouts is the net itself (greedy). The override rule: play the net's action unless paired mean J(c)-J(net) exceeds 1.5-2 paired SE, with worlds A for selection and worlds B for evaluation. J = cleared ? V(RoundEval obs) : 0. S only arbitrates decisions where the net chose play or discard; it never overrides consumable use or sells;
4. Beam ceiling: width-64, pruned to the top 16 candidates by preview, depth to hands+discards, on the TRUE cloned state with known draw order. Labelled 'hidden-info plus tactics', never deployed, never distilled from.

OUTPUTS: P(clear) per (blind kind, ante bucket, boss), cluster-bootstrap CIs; share of the net's death rounds each player clears; implied win delta = product of per-blind hazards (acknowledging correlation).

DECISION RULES (one threshold set):
- Beam rescues <10% of fatal blinds -> in-round tactics are a dead end; skip the solver, K-candidate head and any solver distillation.
- S - net >=3 pp P(clear) on late boss rounds, or S rescues >=20% of fatal blinds, or implied win gain >=+3 points -> ship preview as the main information work and deploy S at decision time in eval and the real-game bridge (lockstep engine can run determinize).
- S - net in 2-3 pp: use previews for speed only; do not build the solver.
- Distillation of S into the play/discard heads only if S headroom >=3 points AND the net's in-round play is the bottleneck (KL-anchored CE, weight 0.2, ~100k labelled states, ~3 GPU-h); falsifier: held-out agreement rises but blind P(clear) does not, or PPO erodes it within 20M.

COST: at 5-10 us per exact scoring with dedupe, pi_sim costs ~0.3-0.5 s per round; 6000x8 is ~2-3 CPU-hours on 8 threads, not the 30 min in the draft. The beam is the larger cost and is pruned. Needs: preview_subsets, vec snapshot/load_snapshot with determinize, a stop-at-RoundEval flag. These are not on the engineers' current list (3-5 engineer-days).

Rung 3 (paired full game with S in place of in-round play) is run only after the go rule, at n=1000 White; the win-rate SE at n=300 (0.032) is too wide for a +0.05 effect.

Shop counterfactual D3 (split-sample: choose on worlds 1-16, evaluate on 17-32, 1000 roots at ante>=3, money>=15) is a separate cheap experiment, but only from roots that do not carry the leaked next boss/tags (avoid post-boss shop roots until rank 4 lands).

### D8 — Credit horizon, PPO hygiene and entropy logging (warm-start proficient net only)
**confidence**: medium on hygiene; low-medium on lambda | **cost**: ~1-1.5 engineer-days; the lambda arms ~6 x 0.7-1.7 h. | **depends on**: 5 (pipeline), 3 (macro)

**WHY**: Cheap, log-heavy items that locate failures (which head collapsed, whether ratio noise is real). The lambda test is the cleanest test of the credit-horizon hypothesis ('credit reaches 1-2 antes'), which is currently inferred and never varied.

**CHEAPEST TEST**: First-micro-batch ratio and per-group entropy in the very first update of any run (free). Then the warm-start lambda arms.

**SPEC**:
HYGIENE (in the v4 pipeline from the start, each cheap):
- fp32 trunk, head logits, pointer dots, log_softmax and value (~1% FLOPs). bf16 encoder.
- Whole-rollout advantage normalisation over valid rows. Forced rows are mostly gone after rank 3, so exclusion is moot.
- Per-head ratio clipping at 0.2: surrogate = sum over heads active in the chosen action of max(-A r_h, -A clip(r_h, 0.8, 1.2)). A KL guard at 0.03 stops the remaining minibatches.
- First-micro-batch ratio diagnostic: mean/std should be ~1+/-1e-3 under clean numerics. The logit error of a bf16 forward at batch 512 vs micro-batch 2048 autograd may inflate clipfrac (0.10-0.18 in run1). If the ratio std is >2e-3, use fp16 encoder + GradScaler, or recompute old logp in the update graph (+33% update time).
- Log from update 1: per-group entropy (G_strat = type head in shop/blind-select/pack/consumable states + buy/sell/open/pick/use pointers; G_tac = hand-state type head + subset heads + target pointers), per-head clipfrac and KL, explained variance of V by phase, P(win) reliability bins, rank of chosen play in the preview order, action histogram by state, present-token histogram, time split act/env/preview/update/eval, free VRAM, micro-batch and rayon threads over time.
- Entropy coefficient: constant 0.01 on the summed entropy in the anchor run. The floor controller (G_strat 0.02->0.005 with a 1.0-nat floor) is an ablation only; define a single law (floor controller XOR schedule) and H_strat as the mean masked type-head entropy in non-hand states.
- lr: 3e-4 Adam (0.9/0.999, eps 1e-5), 2M warmup, linear decay to 0.1x at 1.5B, clip 0.5, no weight decay.
- Orthogonal init as today (type head gain 0.01, value 1.0).

CREDIT HORIZON TEST (only on a proficient warm-started net; a cold 40M probe is invalid for this, and CP-rung starts need a proficient prior):
- From run6c continuation (mask on): gamma 0.999, lambda in {0.95 control, 0.97, 0.99} x T in {128, 256 with N=256}, k=2, 50M steps, stakes {2,3} mix. Metric: boss-blind hazards h_k and ante; plus explained variance of V by phase and the rank correlation of GAE vs MC advantages for shop actions.
- Decision threshold: effect >= MDE (~0.3 ante). Otherwise the horizon is not the binding constraint.
- Shortened horizon: with the macro, steps per ante fall from ~27 to ~22; GAE half-life at 0.95 is ~13 steps (~0.5 ante), so a higher lambda is plausible but untested.

AUX HEADS: see rank 9.

### D9 — Outcome-label auxiliary heads - ablation only, behind an maintainer ruling
**confidence**: low-medium | **cost**: ~1.5 engineer-days; ~0.5% FLOPs. | **depends on**: maintainer ruling 1; 5

**WHY**: Plausible dense signal where the win is sparse early and deaths are narrow shortfalls, but it touches the maintainers' outcome-only line. 'Stop-gradient free' is meaningless: a head on a shared trunk is exactly what shapes the encoder.

**CHEAPEST TEST**: Single 40M pair (k=2) after the maintainers rules.

**SPEC**:
Tier 0 only (labels are realised outcomes, used only as supervised targets, never as inputs, reward untouched): H_clr = P(current blind cleared), BCE; H_mar = clamp(log2(round_chips/blind_chips), -4, 4), Huber; H_out = 10-way final result (dies at ante 1..8, win; truncate labels at the first win in non-endless mode). Horizon-count head only if the first three show non-negative gradient cosine, and then horizon-indexed (6 outputs, target = realised count when the window closes in the rollout, else head_{h'}(s_{t+k})).
Labels: one backward GPU scan per rollout, carrying a detached bootstrap from the head at the window end and replacing it by the realised outcome at episode or blind end (an unbiased bootstrap; not a martingale claim when the policy shifts within one update - note the 1-epoch regime keeps that small).
Weights 0.05 each, ramped over 5M steps. Log per-loss encoder gradient norm and cosine to the policy gradient every 50 updates; halve the weight if the cosine is persistently < -0.1.
Tier 1 (preview-label regression) is redundant when preview is an input. Tier 2 (god-mode, search or Go-Explore targets, heuristic joker values) is forbidden.
Test: fresh 40M, k=2, vs B0 AND vs B0+preview. Falsifier: no gain in mean ante or V explained variance at 40M/100M, or gradient cosine stays negative.
NOT assumed in any other arm. Nothing else in this plan depends on it.

### D10 — Static semantic descriptors via an engine probe fingerprint plus a minimal flag layer, in three separate tables
**confidence**: low-medium | **cost**: ~3-4 engineer-days (probe harness ~1.5 d, flag review ~1 d, wiring 0.5 d). | **depends on**: 5; informed by 6

**WHY**: 150 jokers learned from id embeddings alone are sample-hungry; shared structural bits (xmult-ness, hand-type keyed, copy) pool gradient, and give the net the additive/multiplicative distinction at the 12/14-boss-death builds. The evidence is indirect (obs audit; additive boards in gold-arc), so it is conditional.

**CHEAPEST TEST**: Held-out-joker probe pair, ~1-2 GPU-hours.

**SPEC**:
TABLES (the single-table design is rejected):
- DESC_cat[277, D_c] indexed by the catalog id on joker, consumable, shop, pack and voucher-in-pack tokens (jokers, tarot/planet/spectral, vouchers, boosters, enhancements; catalog.rs).
- DESC_boss[N_blinds+1, D_b] and DESC_tag[24, D_t] feeding the global MLP through one-hot matmuls. Blinds and tags are not catalog ids and carry no token.
- A voucher table indexed by VOUCHERS (the current voucher_emb index, 1-based).

Per-token wiring: zero-init Linear(D_c, d) added to the id embedding. D_c=96 with NO column sharing.

GENERATION (the probe is the primary source; hand review only for what probes cannot see):
1. Engine probe fingerprint: for each joker, run the verbatim calculate path over ~100 RNG-free synthetic contexts (each of 12 hand types with typical jokers/levels; individual rank x suit x enhancement scored cards; held cards; retrigger; end of round; sell; discard; blind start; skip; consumable use; card added/destroyed). Record the log-scaled (delta chips, delta mult, xmult-1, delta dollars) responses as a RAW 48-d vector (no PCA across 150 points), plus 'did it return an effect' trigger bits.
2. Flag layer (~40 bits, hand-reviewed from card.lua with line cites, ~150 x 5 min): rule changers (Four Fingers, Shortcut, Smeared, Pareidolia, Splash, Oops), capacity (hand size, joker/consumable slot, discard, hands), consumable makers, boss disablers (Chicot), copiers, scale direction, eternal/perishable/blueprint compat, rarity, cost l2, planet target hand and tarot enhancement/suit (absent from F_CE today), boss descriptors (28 rows: debuff suit/face, type lock, needle/water/manacle/ox/tooth/arm/flint/bell/face-down/hook/serpent/pillar/psychic/verdant/crimson/amber/chip multiplier/showdown), tag descriptors (8 modeled; the 16 no-ops are masked).
3. Behavioural validation: for each flag with a probe analogue, agreement with the probe must be 100% except <=5 documented exceptions; conditional triggers (specific edition, money threshold, boss state, owned-joker combination) are listed as 'not probe-reachable' and reviewed by hand only. Any mismatch is a label fix or an engine bug (a free fidelity audit).
Text embeddings: rejected for v4.0 (numbers do not embed; '+4 Mult' vs 'X4 Mult').

TEST: (a) fresh arm, 40M, k=2, vs B0; (b) held-out-joker probe: train with a random 15% of jokers never unlocked (unlock_mode=random route; the engine banned_keys is not exposed through PyO3), then eval with them available - descriptors should degrade less than id-only; (c) a reliance test with descriptors zeroed.
Decision threshold: >=1.3x time-to-ante-6 or a clear held-out-joker gap shrink. Otherwise it is not worth the 4 days.

### D11 — Curriculum and distribution: keep the run5 recipe (fixed definitions), defer PLR-lite refinements, snapshot resets and stake mixing behind evidence
**confidence**: medium | **cost**: ~0.5 day for the pool changes. | **depends on**: 5, 3

**WHY**: The only run that ever beat 0.8 used this recipe, and run6c reproduces it after the artifact is removed. The fixes remove bugs in the draft pool. Mixture and resets are the moves that already failed or are unproven.

**CHEAPEST TEST**: Fresh stage-A run (rank 12) is the test; the pool arm A10 (none / FIFO / PLR-lite) at 150-300M only if the pool proves limiting.

**SPEC**:
STAGE A BASELINE: stake 1, Red deck, unlock_mode random, step_penalty 0 once rank 3 lands (outcome-only), win_bonus 2.0, blind_base 0.15, boss_extra 0.10, loss_frac 0.1. Endless OFF in the baseline: with the guard, run6c (no endless) is 0.773-0.806, equal to run5's endless 0.806 under the same protocol, so the 'endless is needed' attribution is unsupported and endless wastes steps after wins. Test endless as one controlled arm only.
SEED POOL (run5 recipe, bugs fixed): admit a finished episode iff not won AND final_ante < 8 and not truncated (the draft's (8-final_ante)/8 score goes negative in endless). 30% of auto-resets sample the pool starting at 20M steps with >=2000 entries; capacity 8192. Evict at EMA(0.5) score < 0.1 (three consecutive wins; the draft's 'two wins in a row' arithmetic was wrong). Sample P proportional to score+0.1 with 20% uniform coverage. DEV/TST/FIN panels are excluded by construction. Track pool win rate vs fresh-seed win rate (memorisation indicator).
DO NOT build yet: state-resets from lost games (needs snapshot API with RNG re-seed, 2-3 days; build only if the PLR-lite arm plateaus on stakes 3-5); stationary stake/deck mixture (stakemix1-3 and run4 failed to warm-start; start the mixture from step 0 in a SECOND fresh run only after the stage-A net reaches White>=0.8 and a fresh-vs-warm A/B at Blue/Black with v4 information shows a gain); behaviour-clone warm start (a single 30-50M test only if fresh runs are too slow); Painted deck excluded from any mixture until hand>8 is fixed.
Recipe attribution (curriculum x epochs x lr x endless): run as a cheap warm-start A/B from run6c (endless on/off, step_penalty on/off, 100M, k=2), not the 2x2 at 150M that tests the wrong factors.

### D12 — Main fresh run on the v4 stack at the winning combination, with gates and a calibration pair
**confidence**: medium | **cost**: ~14 h at 20k/s, ~28 h at 10k/s for 1B steps; ~2 days including evals. | **depends on**: 1-6, 8, 11

**WHY**: Converts the cheap results into one expensive run at ~12-28 h of GPU depending on sps. Justified only by prior passing tests.

**CHEAPEST TEST**: The 40M and 150M tiers before it.

**SPEC**:
Run only after ranks 2-6 results: fresh net (rank 5 default), v4 obs = free bundle (4) + preview (6) + (descriptors if rank 10 passes), macro on (3), 1 epoch, run5-class optimiser (rank 8), PLR-lite pool (11).
GATES (relative to the concurrent B0 on the same stack; absolute numbers only after the new-stack A/A): 15M steps no more than 1 SE-of-difference below B0; 100M mean ante >= 5.5 (a prior from the old 2-epoch runs; treat as a soft check); 300M win >= 0.35 (1 SE below run5's 0.41).
Stop rule: three consecutive 100M windows within +/-0.02 win AND a CI-based slope over >=100M below 0.01 per 100M, or 1.5B steps. Never stop on a single 256-seed eval. Run5 sat at 0.60-0.685 for 585-625M and then reached 0.81 at 847M, so a short plateau is not a plateau.
EVALS: DEV-500 every 5M; TST-2000 + stake panel every 100M; FIN-5000 at milestones. Keep the top-3 model-only checkpoints by the mean of 3 consecutive DEV evals, with optimizer-state latest.pt overwritten every 10M (E: has ~18 GB free).
PROXY CALIBRATION PAIR (once): baseline B0 and best variant X to 300M (k=1, ~2x(4-6 h) at 15-20k/s). A pass is weak evidence; a fail is uninformative (winner's curse on X). If it fails, probes are demoted to kill-only and promotion goes through the 150M tier.
EVIDENCE GRADES: G1 = 40M probe (may kill or prioritise, not claim); G2 = 150M replicate k=2; G3 = full run or 300M calibration pair. Recipe and credit changes are probe-invalid.

### D13 — Hand size > 8: measure, then decide between a window map and a K-candidate head
**confidence**: low (unmeasured) | **cost**: M, fresh net required for K-candidate; 0 if deferred. | **depends on**: 2

**WHY**: The unreachable tail is lowest-ranked cards (discard fodder), so it matters only where hands are large; run6c Painted is 0.000 but frequency is unmeasured.

**CHEAPEST TEST**: Z-E histogram (minutes).

**SPEC**:
Measurement (rank 2 Z-E). Frequency <2% outside Painted -> defer; Painted-only is a documented limitation.
If >=5% of decisions: choose the engine K-candidate head (action_space_spec option K) over the window-map hack, because the window needs the preview over all subsets of up to 16 cards (1585 at n=12, 6884 at n=16) and re-maps slot identity. If it is 2-5%: A' (static table W=10, 637 subsets) as the cheap interim.
Independently check whether hand tokens 8-9 are out-of-distribution inputs for a White-trained net (a possible alternative cause of Painted 0.000 beyond reachability). Pin hand tokens in compaction when hand_n>8.
Coverage gate for any candidate generator: oracle-best action in the set >=99% over 100k states stratified by joker archetype (xmult, held-card, size-conditional, copy, Blueprint+Mime+Baron), not averaged over rare archetypes; per-scoring cost measured before choosing K.

### D14 — Shop-side value features: type_ref_ev in the global block now; reference-hand marginal sampler deferred and conditional
**confidence**: low-medium | **cost**: type_ref_ev: ~12 evals per state (~60 us); deltas ~0.5 ms per shop change. | **depends on**: 6

**WHY**: Shop valuation is the most plausible source of build-quality deaths, but the draft's marginal sampler is expensive, noisy and biased in the wrong direction.

**CHEAPEST TEST**: Reliance test on type_ref_ev; D3 shop counterfactual headroom; count of zero-joker boss arrivals (Z-B).

**SPEC**:
NOW (cheap, exact): type_ref_ev[12] (the EV score of a canonical hand of each type under the current jokers and levels, valid in every state including Shop) and its deltas for planet (level+1 on the target hand) and for each AFFORDABLE shop/pack joker: re-evaluate the 12 canonical hands with the joker added at the better end (24 evals; computed only on shop-content/joker/dollar-bracket change; <=6 jokers). Add economy features (payout delta, interest effect, interest_loss, post_buy_dollars) as in G_ECO so non-scoring jokers (Golden, Cloud 9, Egg, To the Moon, slot/hand-size jokers) are not read as zero. Build only after the reliance test shows the net uses type_ref_ev.
DEFERRED/CONDITIONAL: the sampled-reference-hand marginal preview (S=4 hands from a public-state-hash SplitMix sampler) is demoted to a post-hoc experiment, because (i) it measures immediate best-subset score and pushes toward additive boards, the documented failure mode, (ii) S=4 is noisy for the 15 hand-type-keyed jokers, (iii) it costs ~2-4 ms per shop-state change, ~2-7 ms per step amortised in the draft's own variant list, and (iv) it duplicates type_ref_ev. Revisit only if shop-decision quality is shown to lack headroom in D3.
Early-game shop failures (zero jokers at ante 1 boss in SOLVE0172: $5 of $10 on a reroll) are structural. Measure how many of the 42 ante-1 deaths are zero-joker boss arrivals before adding any dedicated feature; the first-shop rule 'do not leave with zero jokers' may be learnable from the existing mask plus economy block.

## 3. Observation v4 specification

OBS V4 SPECIFICATION. All new features are pure functions of public information, never touch any RNG, and are ZERO-valued rather than stale when invalid. Fresh-net regime (decision above). For the warm-start A/B, new columns are appended at the END of the global-MLP input with a zero-initialised splice (one splice shim, analogous to the 344->359 shim; the first-layer weight shape changes, the draft's 'no splice needed' was wrong).

PHASE A (obs-v4a: no engine CPU cost; ship first)
A1 Shop tokens (F_SHOP 14 -> 19) and pack tokens: eternal, perishable, rental (3 flags); rental cost already visible via cost=1; interest_loss = (floor(min(d,cap)/5) - floor(min(d-cost,cap)/5))/5; post_buy_dollars l2; slot_free (a joker slot is open); replace_needed.
A2 Stake block in G_ECO (16): stake one-hot 8; scaling-table one-hot 3; flags eternal_on, perishable_on, rental_on, small_blind_pays, discard_minus_1. Cumulative semantics: Black eternal, Blue -1 discard, Purple scaling 3, Orange perishable, Gold rental.
A3 Hidden joker state, joker_dyn[10,3] fp16: loyalty_rem (port card.lua:3633-3645 VERBATIM and parity-test; the draft's formula is wrong; 0 = active, period every+1; normalise by every), invis_rounds/2, copy_valid. Plus int8 joker_tgt[10,3] = (rank 0..13, suit 0..4, hand 0..12) for To-Do hand per joker, and joker_copy_id u16 (catalog id of the copy target for Blueprint/Brainstorm; passes through the shared id embedding). Game-level targets in the global token: Idol rank+suit, Mail rank, Ancient suit, Castle suit (5 small embeddings). Audit wave6b/wave7 jokers' .extra for any other unexposed state. joker_dyn contribution/move-gain columns are NOT built (the macro makes move gains dead).
A4 G_ECO (about 44 floats, hand-state independent):
- chips log2(.)/16 for Small/Big/Boss of the current ante; boss multiplier plus a boss-known flag (unknown after boss defeat); next ante small base (public in Run Info); chips still needed this ante; blinds left;
- hands_left/4, discards_left/4, hands_played_this_round/4, discards_used_this_round/4, rerolls_this_shop/5, moves_used_this_phase/2;
- projected_round_payout l2 (same code path as evaluate_round without mutation), dollars-to-next-interest-bracket/5, dollars-to-cap/25, rent_due/10 (3 x n_rental), net upkeep, liquid assets l2 (dollars + sell values), reroll_interest_loss;
- last-3 play scores l2/32.
A5 full_deck[52] u8: current owned-card composition (deck+hand+discard), so seen cards = full_deck - deck_remaining - hand. Ship only if the real game's deck viewer shows the full deck with drawn cards dimmed (verify; else drop). Cheap, 52 B.
A6 Leak closure: Game-level boss_revealed (cleared at the boss-defeat cash_out, set on entering BlindSelect; applies to GID_BOSS, boss flag columns and the Eye/Mouth lock mask, replacing the State::Shop gate at core.rs:1669 so PackOpen cannot show the next boss); tag_small/tag_big hidden until BlindSelect (game.rs:2199 redraws at cash_out); g.voucher in global_ids[2] only in shop contexts; A_SKIP_BLIND masked for the 16 unmodeled tags.
A7 Amber Acorn: if the real game flips jokers face down, add J_FACE_DOWN, zero identity, and gate all joker-aware previews.
A8 Compression (lossless, reconstruct v3-like tensors on GPU for the loaders): deck_mods 40x26 f32 (4160 B) -> 40x5 u8 (200 B); hand 16x26 -> 16x6 u8 + perma u16; pack/shop/joker one-hots -> u8/u16 ids and flags; deck counts u8. Raise MAX_DECK_MODS to 52 only on the fresh-net path (the warm-start path keeps 40 for bit-identity). Store raw scores as log2 fp16 (fp16 max is 65,504).
A9 Prune for the FRESH net only: J_RARITY raw, J_POS (pos_emb duplicates), G_WIN_ANTE/8, G_ROUND, raw hands_left/discards_left (keep the /4 versions); fixed scale constants and clamp inputs to [-8, 8], no running stats.

PHASE B (preview block; engine contract in decision 6; written only in SelectingHand, ZEROED on state change, pv_valid flag)
B1 sub_play[218, F_PP=29] (raw engine columns: type u8, flags u8, log2 score f16 lo, chips f16, mult f16, dollars i8, n_scoring/n_played u8; expanded on GPU):
- hand-type one-hot 12;
- flags 7: valid, rejected, boss_trigger (Ox/Arm/Flint), destroys_any, creates_any, levels_hand, face_down_unknown;
- l(score_lo) = log2(1+s)/16;
- delta_best = clamp(l(s) - l(best), -1, 0);
- log2(chips)/12, log2(mult)/12;
- dollars sign*log2(1+|d|)/4;
- n_scoring/5, n_played/5;
- clear_lo (round_chips + score >= blind);
- margin_rem = clamp(log2(1+s) - log2(1+remaining), -8, 8)/8, with remaining = max(1, blind - chips);
- margin_pace = same vs remaining/hands_left.
Face-down subsets: all zero, unknown=1.
B2 sub_disc[218, F_PD=23]:
- kept_best_l = l(best play among subsets disjoint from the discard D), via the 256-mask SOS max-transform best[m] = max(score[m], max_i best[m - bit i]) (exact if all scores are exact; level-0 value for unevaluated subsets with a flag under the two-level scheme);
- kept_delta = kept_best_l - l(best); kept_best type one-hot 12; kept_clear 1; k/5 1;
- closed-form outs (public draw pool U = deck_remaining folded with face-down cards): P_flush (hypergeometric tail summed over suits; Wild cards count for all suits; Smeared merges suits in pairs; Four Fingers need 4), P_straight_best_window (inclusion-exclusion over missing ranks; Shortcut/Four Fingers via rule flags), P_pair+, P_trips+ (generating-function DP, cached by (kept rank multiset, kept suit counts, k), ~100 keys per hand) - 4 values;
- discard dollars (Delayed Grat, Faceless, Hit the Road, Mail, Burnt: EV) 1;
- frac of D with card_loss==0 1 (GPU-derived from hand_pv).
Dropped from the draft: straight union upper bound, t=4 outs, 3-mode luck columns, per-subset ev. DEFERRED v4.1: expected score after discard = P(type) . type_ref_ev with a 12-way type distribution including full house and two pair, from the closed forms plus M=8 MC draws seeded by hash(episode counter, step) (never from the true draw order); gate it on the reliance test and the SOLVE0025-style 'burn discards fishing for a full house' decision metric. Budget <=50 us per hand-state (measure; if over, drop P_straight first).
B3 hand_pv[16,7] fp16: in_best; scoring_in_best; card_loss = clamp(2*(l(best)-l(best_excl[c])), 0, 1) (card_loss==0 means free to discard); frac_clearing; rank_mult = same-rank count/4; suit_mult = same-suit count (Wild counts)/8; straight_fill = best 5-window containing the rank, (distinct ranks present)/5. Face-down cards: all zero. Defined over ALL hand slots (not only 0-7).
B4 G_PV (62 floats, pv_valid):
- pv_valid 1; best_lo l() 1; best_type one-hot 12; best_by_type 12 + formable bits folded into valid; type_ref_ev[12] (valid in EVERY state; canonical 5-card hand of each type built from the deck's modal rank and most common suit, ties to the higher rank; 12 evals, ~20-60 us);
- remaining_needed l() 1, pace = l(remaining/hands_left) 1, margin_best_vs_remaining 1, margin_best_vs_pace 1, n_clear/218 1, hands_needed = ceil(remaining/best)/hands_left clamp [0,3] 1;
- proj_repeat = clamp(log2((best*hands_left+1)/(remaining+1)), -8, 8)/8 1; proj_distinct = same with the sum of the top hands_left DISTINCT-type bests (correct pace for The Eye; The Mouth uses the locked type's best x hands_left) 1;
- luck_present 1, luck_spread 1; n_dead_cards/8 1; best_discard_delta = max over D of kept_delta 1 (feeds the type head's play-vs-discard decision);
- boss_penalty_by_type[12] (Ox: the most-played type; Arm: types with level>1; Tooth: all) 12.
G_PV enters the global MLP at the END of its input.
B5 Storage per hand-state (all fields allocated): ibuf ~0.7 KB; fp16 floats ~1.6 KB; sub blocks 218x(~11+~13) B ~5.2 KB; total ~7.5 KB vs 9.73 KB for dense v3. N=512, T=128 rollout storage 65k x ~7.5 KB = ~0.5 GB. Preview raw-column decode and a 218x(29+23) f16 expansion are ~0.2-0.4 GB of extra backward activations at micro-batch 2048.

PHASE C (conditional): DESC tables (rank 10): DESC_cat[277,96], DESC_boss, DESC_tag, voucher table. Extra joker affordable-candidate deltas (rank 14).

FAIRNESS RULES (apply to every block): no field reads the RNG; face-down card and Amber Acorn handling as above; Crimson Heart uses current debuff flags; preview and the macro are disabled under flipped jokers; the invariance test covers every field.

## 4. Action space v4

ACTION SPACE V4. 17 action types as today (type 16 REARRANGE stays reserved and always masked). Factored heads with masks; selection is by categorical sampling in-graph.

CHANGES
1. A_MOVE_JOKER: masked except (a) Ceremonial Dagger owned, only in Shop/BlindSelect, with a budget of 2 per phase (moves_used_this_phase/2 is an obs scalar), and (b) the first action after an Amber Acorn shuffle. An engine macro canonical_joker_order runs on any joker-set or edition change (decision 3). A generic repeat-state detector (state hash, action) replaces the 2-consecutive-move guard in evals and training truncation accounting.
2. Frame-skip: RoundEval cash_out when no consumable is usable; boss select_blind. Sells remain legal and are therefore NOT auto-skipped by a generic 'exactly one legal action' rule. Rewards accumulate to the previous decision (gamma per decision).
3. A_SKIP_BLIND masked unless the offered tag is one of the 8 modeled tags (**superseded 2026-11-20**: the 16 are implemented, see the development log; the mask follows `tag_is_modeled` = all 24).
4. Consumable target head: canonical ascending picks (except Death), feasibility mask (slot j selectable only if enough selectable slots remain above to reach lo); STOP only when count >= lo; once count == hi only STOP is legal (deterministic, contributes 0 to logp). The existing 'safety' fallback that can emit an illegal STOP below lo is removed. Unit test: every reachable state has a nonempty mask at every step. logp is over the SET.
5. Planets: buy_and_use only as a later, measured option (Observatory is now modeled: scoring.rs / preview.rs, oracle-proven in engine/tests/tag_parity.rs; a held Planet of the played hand's type gives x1.5 mult after all jokers, so planets are no longer pure use-immediately items once Observatory is owned).

PLAY/DISCARD HEAD
Stage A (build first): keep the static 218-subset head over hand slots 0-7 and add the preview features (decision 6): h_s = GELU(W_c sum_{c in s} e_c + W_ctx trunk + Phi(f_s)), logit_s = out(h_s) + u . f_s, with zero-init Phi last layer and the skip weights described. Masks as today (legal cards, forced cards, select_bounds incl. Psychic and Cerulean Bell). The type head gets G_PV (incl. best_discard_delta) so play-vs-discard is not decided blind. The joint tactical softmax variant (PLAY/DISCARD type logit = logsumexp of subset logits + learned bias, one softmax over 436 tactical options plus other types) is a fresh-net ablation, not default.
Stage B (CONDITIONAL on Z-E hand_n>8 >=5% or D1 positive): engine-generated candidates over ALL 16 slots. Candidate sets are deterministic functions of the state, stored in the rollout buffer with the obs, so PPO replays use the identical sets.
- K_P=32, K_D=24 candidates (u16 slot masks plus features).
- Generator: for n<=10 dedupe the full table by scoring-signature classes (30-60 classes); above 10 use structured cores (rank groups, top-5 of each suit, straight windows), each expanded with 0 kickers, lowest-rank kicker fill and highest-rank kicker fill. Always include: best of each hand type, the smallest certain-clear play, best play per size 1..5, best play keeping each high-rank group in hand, Cerulean-forced cards, Psychic lower bound.
- Discard candidates: D1 complement of best play (<=5 lowest), D2 per-target best-partial-match (Pair, TwoPair, Trips, Straight, Flush, FullHouse, Quads), D3 per-k lowest marginal-value cards.
- Head: e_k = MLP_c(feat_k) + DeepSets over member hand tokens + sub_ctx(trunk) with one cross-attention layer (4 heads, d=64) to [hand 16 + joker 10] tokens; last Linear orthogonal gain 0.01; logit_k masked.
- Free-form fallback types 17 PLAY_FREE and 18 DISC_FREE: 6 fixed ascending-pick iterations with the feasibility mask from item 4 (mask slot j only if at least lo-count-1 selectable slots remain), no .item(). Initialise their type logits at about -6 (not an extra entropy coefficient; the draft's 2x entropy coefficient is dropped).
- Coverage gate: stratified by joker archetype, >=99% (decision 13).
- Feature counts: F_P=29 (as B1), F_D=23 (as B2), unknown flag included; the draft's inconsistent 22/20 counts are void. Per-card +3 columns would change F_CARD and force the fresh net.
Joint tactical logp = log pi_type + log pi_cand(k|t) (or sum over free picks); PPO uses the path log-probability.

SOLVER (conditional, decision 7): decision-time only in eval and the real-game bridge; training stays flat. Real-game port presses 'Sort by Rank' (the sim sorts rank-descending after every draw, game.rs:1336); the lockstep engine mirror (watch_play) computes previews and the macro.

## 5. Training recipe v4

STAGE A (White/Red, fresh) - [P]=proven in repo, [G]=guess to be validated by the listed arm.
ENV
- stake 1, deck Red, unlock_mode random [P]; endless OFF (run6c without endless = run5 after the guard; test as one arm) [G]; max_steps 10000 with truncation counted and reported [P].
- reward: blind_base 0.15, boss_extra 0.10, win_bonus 2.0, loss_frac 0.1, step_penalty 0 once the macro exists (else keep 0.0015 and flag it as shaping) [P].
- macro, move mask, frame-skip, skip-tag mask, leak fixes ON [G].
- obs v4 = v3 + decision 4 bundle + decision 6 preview; descriptors only if decision 10 passes.
PARALLELISM
- N=512 envs as 2x256 double-buffered, T=128, 65,536 samples per update; RAYON_NUM_THREADS 8 (adaptive 4-10), torch intra-op threads <=2, set before importing balatro_env; process at BelowNormal priority; only one trainer at a time.
NETWORK (decision 5)
- default d192/L4/H6/ff768, trunk 512 (+ residual 512), compact tokens Lc=32 (or 24 if overflow is provably 0), area embeddings, absolute slot embeddings for jokers and hand 0-7, joker relative bias, int8 deck_mods encoder; bf16 encoder, fp32 trunk/heads/log_softmax/value; screen d160/L3 and d256/L4-compact at equal wall-clock.
OPTIMISATION
- 1 epoch, effective minibatch 8192 (micro 2048 x4; adaptive 512-2048), 8 optimizer steps per update [P/G].
- Adam lr 3e-4 (0.9/0.999, eps 1e-5), 2M warmup, linear decay to 3e-5 at 1.5B planned steps, grad clip 0.5, no weight decay [P].
- gamma 0.999, GAE lambda 0.95 (control; 0.97/0.99 only after the warm-start credit test) [P/G].
- advantage normalisation over the whole rollout [G]; per-head clip 0.2; KL guard 0.03; vf_coef 0.5, scalar MSE, no value clipping [P/G].
- entropy: constant 0.01 on the summed entropy (anchor); per-group logging from update 1; floor controller only as an ablation [P/G].
- aux heads: OFF unless the maintainers allows (decision 9) [G].
- new-parameter lr multiplier 3x for the first 5M steps in the warm-start A/B only.
CURRICULUM (decision 11)
- 30% lost-seed replay from 20M steps with >=2000 entries, pool 8192, EMA(0.5) eviction at <0.1, 20% uniform coverage; panels excluded.
EVAL AND CHECKPOINTS
- DEV-500 every 5M (guarded greedy, truncations reported); TST-2000 and the stake panel every 100M; FIN-5000 at milestones; checkpoint selection by the mean of 3 consecutive DEV evals; keep the top-3 model-only files plus latest.pt with Adam state every 10M. Delete probe snapshots after eval.
DIAGNOSTICS from update 1 (see decision 8).
GATES: relative to the concurrent B0 on the same stack; absolute gates only after the new-stack A/A (soft prior from run5: ante 5.5@100M, win 0.35-0.41@300M).
RESOURCE GUARDS: pause if free VRAM <2.5 GB or free RAM <4 GB; live adaptation per decision 5; keep <=8 rayon threads (6 while the maintainers is active); never trust background monitors for eval lines - read the result files.
WARM-START A/B (the only one): run6c + zero-init splice, stakes {3,4,5} 0.4/0.4/0.2, 50M, lr = run6c's own schedule continued (a constant 1.5e-4 resume would confound with an lr bump), k=2 per arm, same mask in control.

## 6. Experiment ladder

ORDER = cheapest decisive first. 'Gate' = what the next rung needs. Times assume the shared machine; sps = env-steps/s (8.1k measured today, 20-40k hoped for). Do not run probes on the old pipeline and comparisons on the new one.

RUNG 0 - CPU only, ~1 day wall (hours of compute at <=8 threads, BelowNormal; no GPU contention)
- 0.1 Panels, guard, ledger, truncation reporting (~1 eng-day). Re-baseline run6c on TST-2000 stakes 1-8. Expect White ~0.77 and 0 truncations.
- 0.2 Telemetry Z-A, death audit Z-B, hand>8 Z-E (~1-2 CPU-h).
- 0.3 Sticker ceiling Z-C: Black n=2000 with eternals off; with eternal-buy masked; Orange perishables off; Gold rentals off with deficit. Gate for the sticker features' priority.
- 0.4 Ordering Z-D: E-ORD1 on ~20k states; inference mask arm n=2000 paired. Kill: macro per-blind loss >1% or >1% of states >5% worse -> hand-conditional re-sort needed, or the mask arm >2 points below normal -> mine the moves.
- 0.5 GPU microbenchmark Z-F (3 min when idle) and c_p measurement. Gate: choose net, Lc, preview mode (exact vs two-level).
Branch table after Rung 0:
- Z-C (i) <0.05 at Black -> demote stickers to hygiene (they stay in the bundle only as fair/cheap), put weight on the economy block.
- hand_n>8 <2% -> drop hand>8 work (except Painted).
- c_p effective >2 us -> two-level preview.

RUNG 1 - engineering that blocks training (engineers + me reviewing; 3-6 days): fidelity sort_id + macro/mask (decision 3), leak/skip fixes and invariance test (4), packed env + graph forward + compaction with the equivalence test (5), preview contract and its tests (6): no-RNG hash, equality with evaluate_play_boss on 1e5 states, determinism across 32 determinized worlds, face-down rule.

RUNG 2 - warm-start A/B for the free bundle, current pipeline OK (8.1k sps -> 50M = 1.7 h per arm; 4 arms ~7 h GPU; can start as soon as obs-v4a exists, before the preview). Metric: paired TST n>=1000 per stake (Black, Blue, Green) with deficit. Kill: both X replicates not above both controls. Success: Black win +>=0.03 (k=2). Falsified: no change in eternal-buy rate or deficit.

RUNG 3 - new-stack A/A and arch screen (needs packed pipeline): 4 fresh 40M B0 replicates (0.5-1.4 h each at 20-8k sps). Then equal-wall-clock arms d192 vs d160/L3 vs d256-compact at 30 min and 2 h marks (3 x 2 h). Decision: time-to-win-0.4 / time-to-ante-6 within 10% of best -> the smallest; defer the asymptote to the 150M tier.

RUNG 4 - tactical ladder D1 (needs preview + snapshot API; ~2-3 CPU-h per full corpus): Rung-1 first (100 non-truncated fatal blinds). Go/no-go per decision 7. This chooses between: (a) preview as the main information work + solver deployment; (b) preview as speed only; (c) no solver, K-candidate head dropped.

RUNG 5 - information probes, fresh, 40M, k=2 (each arm 0.5-1.4 h): B0 / P-noprior / P-prior / P-placebo (/ P-UI if the maintainers wants evidence on the fairness line); plus reliance tests post-hoc; plus bundle-on-fresh (White) to check no regression from the leak fixes. 8-10 runs, ~5-14 GPU-h. Parallel-free (VRAM). Round 2 only after reading round 1: descriptors (+ held-out-joker probe), aux heads (if allowed), no-move vs macro on fresh, type_ref_ev reliance. Cut round 2 first if the GPU share <40%.
Kill: NaN; entropy <0.3 for 5M; relative-to-concurrent baseline below by >2 SE at 20M; GPU share <25% for 2 h -> postpone the probe.

RUNG 6 - credit horizon on a proficient warm-start (from run6c continuation, mask on): lambda {0.95,0.97,0.99} x T {128,256}, k=2, 50M each, plus the D4 diagnostic (explained variance by phase, GAE vs MC advantage rank correlation). 6 arms x 0.7-1.7 h.

RUNG 7 - 150M tier (G2): B0 and the top-2 variants from Rungs 5-6, k=2 if possible (~2 h each at 20k sps, ~5 h at 8k). Promotion needs the pooled paired CI to exclude 0 and the effect > MDE.

RUNG 8 - main fresh run on the winning combination (decision 12), 1B steps (~14 h at 20k sps, ~28 h at 10k), TST every 100M, calibration pair B0 vs X at 300M. Stage-B mixture only after White >=0.8 and a fresh-vs-warm A/B at Blue/Black.

SAMPLE SIZES: TST n=2000 (window-mean of last 4 DEV evals for training endpoints); k=2 per arm for decisions, k=3 or a G2 replicate for 'established'; MDE 0.065 win (k=2) / ~0.3 ante / 1.3x efficiency. Anything below that is unresolvable at probe scale.

ONE-PAGE TIME BUDGET (guess; scale by measured sps and GPU share): Rung 0 day 1; Rung 1 days 2-6; Rung 2 days 3-4; Rung 3 day 5; Rung 4 days 6-8; Rung 5 days 6-9; Rung 6 days 8-9; Rung 7 days 9-10; Rung 8 days 10-12.

## 7. Rejected ideas (and why)

- Shop/pack marginal-value preview with sampled reference hands (information #6): it measures immediate best-subset score, which is the additive-board bias the gold-arc evidence warns about. It reads ~0 for economy, hand-size and scaling jokers, is noisy at S=4 for the 15 hand-type-keyed jokers, duplicates type_ref_ev, and its own variant list costs ~2-7 ms per step amortised. It is demoted to a post-hoc experiment (decision 14).
- Per-subset three-mode luck (lo/ev/hi) in the bit-exact scorer: parity risk (RNG order), triple cost when luck is present, multilinearity fails for Lucky Cat, and it hands a bound-only summary where P(clear) is what matters. v4.0 is lo-only plus a flag and one global spread scalar.
- Learned 'arrange' action, consecutive-move caps by history, and move-gain observation features (joker_dyn move_left/right gains): ordering is a deterministic optimisation; a history-dependent mask is not a function of the obs; the gains cover 2 of up to 9 destinations and ignore copy adjacency. Replaced by the macro plus a narrow mask.
- Action-tactics 'worst case over single-joker disables' for Crimson Heart: wrong timing. The debuff is applied in Blind:drawn_to_hand (blind.lua:572-598, verified), after the next draw, so it is visible at selection. The preview uses current debuff flags.
- Generic frame-skip of 'any state with exactly one legal action' (learning-system): sell/move/use are anytime actions, so the rule almost never fires while move_joker is legal; the 11%/26% savings were guesses. Replaced by the narrow cash_out/boss-select skip with measured savings.
- Phase compaction at a fixed Lc=24 that drops the lowest-priority tokens: it silently zeroes legal pack/shop pointer targets and breaks the equivalence test. Replaced by a legal-token-first priority with zero legal overflow and Lc=32 or two graphs.
- Default net d160/L3 chosen by mean ante at 2 h: it selects early speed, not the asymptote; the 'd192=d256' evidence is at 550-600M with run2 leak-inflated, and d256 led by 0.04-0.08 win at 150-350M. Screening is allowed, selection is by time-to-win-0.4 at the 150M tier.
- Stage-B stationary stake/deck mixture warm-started from a converged White net: run4 (0.645 -> 0.53) and stakemix1-3 (0.1729 vs 0.1813) are exactly this. Allowed only as a fresh run or after a fresh-vs-warm A/B.
- Hierarchical plan latent / archetype latent / recurrent state: the board is near-Markov, archetype-conditioned distillation gave 0.0425 vs 0.030, and the missing history is covered by round counters and last-3 scores.
- Single DESC table with shared columns: bosses, tags and vouchers are not catalog ids; 86 joker columns do not fit in 80 and column sharing destroys the shared-bit argument; 100% probe agreement is vacuous for conditional triggers. Replaced by three tables, D_c=96 without sharing, probes as the primary source.
- Frozen text embeddings of descriptions: numbers do not embed ('+4 Mult' vs 'X4 Mult'); 150 points and a PCA make a poor code.
- A chip-target difficulty dial (m50): core.rs:556-567 is the rung helper, the blind constructor is in game.rs, ante_scaling is a u8, the net was never trained at m!=1 (out-of-distribution robustness conflated with power), and endless mean-ante plus the death-deficit CDF already give continuous indices.
- O'Brien-Fleming group-sequential boundaries on successive DEV evals of a changing network: they are not increments of one accumulating sample. Single pre-registered endpoint plus a futility kill.
- Absolute tripwires from runs 1-3: those runs used 2 epochs, N=1024; the 1-epoch pipeline starts slower per step by design and would be killed.
- The H1 hybrid with pi_pace as the verdict: the Phase-0 heuristic wins 1% (ante 3.29), so beating a 0.77 net is not expected and a null proves nothing about previews. pi_sim/S with the net as the base policy is the test.
- Treating TG (K=1, depth-2) as an upper bound: it is a restricted lookahead and a kill rule on it can falsely end the programme. Use the pruned width-64 beam to full depth, labelled hidden-info plus tactics.
- Behaviour-cloning warm start into the new architecture as the recipe: run4's failure is the closest precedent; at most one 30-50M test if fresh runs are too slow.
- PPG, V-trace/replay, MuZero-style learned model, torch.compile on Windows, bigger nets, joker-set novelty/RND rewards (shaping), god-mode/search/Go-Explore distillation targets (teachers see hidden RNG), 2-epoch PPO: either infeasible on ~7 GB free memory, previously failed, or crossing the outcome-only line.
- Raising MAX_DECK_MODS to 52 on the warm-start path (contradicts the bit-identical-expansion rule): done only on the fresh-net path.
- Greedy-vs-sampled head decomposition as a research item (H9): the gap (0.80 vs 0.72) was the loop artifact; sampled 0.748 vs guarded greedy 0.773 leaves nothing to explain beyond the guard.
- A 2x2 {curriculum x epochs} recipe attribution at 150M: tests the wrong factors (run6c shows 1 epoch + curriculum reproduces run5 once the artifact is removed). Replaced by an endless/step-penalty warm-start A/B.

## 8. Unresolved questions and the experiment that settles each

- Preview payload: lo-only (decided for v4.0, matches the engineers) vs per-subset ev. Settled by the reliance test and a luck-build stratified eval (additive/xmult/luck/scaling at ante 4). If the preview arm underperforms on luck builds, add per-subset ev gated by luck_present.
- 218-subset head (Stage A) vs K-candidate engine head (Stage B). Stage A first by decision; Stage B only if hand_n>8 >=5% or D1 shows headroom, because the candidate generator needs exact scoring of ~48 subsets and its coverage on held-card/size-conditional archetypes is unproven. Settled by Z-E and the coverage gate.
- Net size: d192/L4 default vs d160/L3 vs d256-compact. Settled only by time-to-win-0.4 at equal wall-clock at the 150M tier (k=2); the evidence for small nets is weak and confounded.
- Interface regime: fresh v4 net (decided) vs warm-start of run6c. The sticker/bundle A/B is the one place both regimes are tested; if it succeeds, stake-conditional features may be back-ported to a warm start. Cost of being wrong: a 12-28 h fresh run is needed to see the asymptote.
- Joker order macro: static class rule (+hill-climb for copiers) vs hand-conditional re-sort. E-ORD1 reports both the per-blind and per-hand ceilings; if the static macro loses >1%, the per-hand re-sort at play time is the fix and its CPU cost (~1 ms/step) must be budgeted or declined.
- Is eternals-in-shop actually the Green->Black cause? Z-C settles it. If eternals-off recovers <0.05, the cliff is mostly the Black blind-score/economy structure (e.g. the stake's other effects), not hidden stickers, and the bundle's win-rate case weakens.
- Do 40M probes rank information features? Run1-3 coincide to ~0.01 win through 150M despite different arch/obs, so a modest information effect may be invisible at 40M. The A/A and the 150M tier decide; the calibration pair tests transfer once.
- Aux heads and discard outs (closed-form vs MC type distribution): the maintainer ruling and the reliance test decide; closed forms are deterministic and fair, MC covers full house/two pair.
- Whether in-round tactics have headroom: S adds +0.02-0.06 (guess) vs near 0, with run3-era +0.115 (n=139) the only powered datum and the fair-search tie (n=24) contaminated by the loop artifact. D1 decides.
- Whether a crossing of 'fully exact preview for all 218 states' is affordable: <=1 us effective per subset is a requirement, not a measurement. If c_p>2 us, the two-level scheme caps what kept_best and card_loss can mean (unevaluated subsets use level 0).

## 9. Amendment (2026-11): the hand window grew from 8 to 10 slots

Superseding every "218 subsets over hand slots 0-7" statement above (D6, section 3,
B1 / B2 shapes, the Stage A head). Investigation: buying Paint Brush (+1 hand size)
cost v4a 0.215 of win probability and the Painted Deck (hand 10) won 0.243 vs 0.875
on Red, because the play / discard head and the exact preview only addressed
slots 0-7: with 9+ cards the lowest card could never be played or discarded, a
Cerulean Bell forced card outside the window made every play illegal (round loss
0.2% -> 27%), and a face-down card in the dead slots blanked the preview for the
rest of the round.

The contract now (details and tests: engine-py/README.md, "The hand window"):

- One constant, `balatro_engine::preview::SUBSET_SLOTS` (= 10), generates the static
  table, NESTED: the original 218 rows first and in their original order, then the
  163 rows containing slot 8, then the 256 containing slot 9 (637 rows). `sub_play`
  is `[637, 12]`, `a_sub` is `0..636`, the closure over kept slots in
  `policy._pv_derive` runs over 2^10 slot masks, `hand_pv` and the subset head read
  hand tokens 0..9. No new parameters: the head scores a subset from per-card
  embeddings plus preview features, so a checkpoint trained at 8 slots loads and
  computes the same actions and log-probs on every hand of <= 8 cards (the rows it
  never saw are masked out and zero).
- Hand cards past the window (11-16 cards) stay visible but unaddressable: a
  documented limit; a pointer head for giant hands / the endless goal is out of scope.
- Cerulean Bell: a forced card at real index f >= 10 is swapped with window slot 9
  in everything the policy sees and does (tokens, masks, preview rows, `a_sub`,
  hand targets); the env translates back (`core::HandPerm`).
- Face-down cards: a play that contains one has no preview; a play that leaves one
  in hand is previewed unless the hidden card could change the score (a joker that
  reads held cards, or Steel in the deck), decided from public information. The
  strict rule remains available as `precise_facedown: false`.
- Normalisations that must not change for small hands keep their old divisors:
  `g_pv[5]` (rows clearing / 218, capped at 1) and `n_free` (/ 8).

Cost (N=512 x T=128 observations 2.49 GiB instead of 1.27 GiB). The head only
computes the extension rows for the samples with more than 8 cards: for the few
of them in a Red-like mix (a gather of N // 8) acting and update time are
unchanged (within +-3%). Painted Deck / Paint Brush mixes hold 25-35% such rows
and replay dense-head CUDA graphs instead, which costs real time: see the
Painted figures in the development log section 12.8 (env step 2.7x, act +40%,
update +72%, update VRAM +1.1 GB reserved for a rollout that is 100% Painted).
Details: the development log sections 12.7 and 12.8.
