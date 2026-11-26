# Obs v2 — fairness + observability revision (task #20)

Design spec for the next training run's observation schema. Motivated by the
2026-07-19 loss dissection (9 fixable losses) and the fair-vs-raw gate (search
gives only a small lift on the strong net → the high-certainty win is fixing
what the *net itself* can't act on, via a plain-RL retrain — not search).

Line numbers reference current code (pre-change) as pointers; verify before editing.

---

## 0. Key correction from the code audit

The earlier "H3: agent is blind to The Eye/Mouth locked hands" was **imprecise**.
The lock information is *technically present* in the obs but **ineffectively
encoded**, so the policy never learned to use it:

- `played_this_round` per hand type already exists at `global[G_HAND_LEVELS + i*6 + 4]`
  (`engine-py/src/core.rs:1206`), sourced from `HandLevel.played_this_round`
  (`engine/src/scoring.rs:40-43`). But it is a **raw unnormalized count** sitting
  among `l2`-scaled neighbors → the network barely attends to it.
- There is **no explicit "playing this hand type now scores 0 under the active
  boss" feature**. The agent must infer the conjunction (boss==Eye ∧ played>0, or
  boss==Mouth ∧ type≠mouth_only) itself. It didn't.

So obs v2's headline fix is **surfacing the boss-lock rule as a first-class,
well-scaled feature** — not "adding missing information." This is fair: the human
plainly sees which hands The Eye has used / which type The Mouth locked in.

Ground-truth lock state lives in `BossState` (rebuilt each boss round in
`select_blind`, `game.rs:628`):
- The Eye: `eye_hands: [bool; 12]` (`scoring.rs:305`), set at `scoring.rs:663-670`.
- The Mouth: `mouth_only: Option<HandType>` (`scoring.rs:306`), set at `scoring.rs:671-680`.
- The engine already computes "would this play be debuffed" in `would_debuff_hand`
  (`scoring.rs:413-432`) — reuse it to emit the feature.

---

## 1. Features to ADD (the observability fixes — highest leverage)

### F1. Per-hand-type "locked now" mask  ★ fixes 4/9 dissected losses
- **What:** 12 floats, one per `HAND_TYPES` position; `1.0` if playing that hand
  type at this moment would score 0 / be rejected under the active boss, else `0.0`.
- **Source:** for each hand type, call the existing `would_debuff_hand` logic
  (or read `eye_hands[i]` / `mouth_only`) against the live `blind.boss`.
- **Where:** new contiguous block in `global` (append; bump `GLOBAL_LEN`). Call it
  `G_HANDTYPE_LOCKED`.
- **Fairness:** human-visible (The Eye greys out used hands; The Mouth locks after
  hand 1). Not a legality mask — a locked type is still *playable*, just scores 0 —
  so it belongs in obs, NOT in the action mask.

### F2. Fix `played_this_round` scaling
- Change `global[G_HAND_LEVELS+i*6+4]` to `l2(played_this_round)` for consistency
  with its `l2`-scaled siblings (`core.rs:1206`). Small, removes a dead feature.

### F3. "Boss restricts hand types" flag (generalization aid)
- 1 float in `global`: 1.0 when the active/on-deck boss is a hand-type-restricting
  boss (Eye/Mouth class), so the net can generalize the F1 signal rather than
  memorizing two boss ids. Derivable from boss effect class already near
  `G_BOSS_*` (`spec.rs:157-163`).

---

## 2. Fairness LEAK to FIX (removes win-rate inflation)

### L1. Next-ante boss exposed an ante early  ★ confirmed
- **Bug:** `Game.boss` is reassigned to the *next* ante's boss inside `cash_out`
  on the RoundEval→Shop transition (`game.rs:1888-1893`). Obs reads
  `boss_key = live_boss? live_boss.key : g.boss` (`core.rs:1250`) and writes the
  boss id + effect-class flags. So from the moment the player enters the post-boss
  **shop**, obs already reveals the entire next ante's boss — a full phase before
  the real game un-hides it at the next blind-select. Run-2's 71.7% is slightly
  inflated by shops played with boss foreknowledge.
- **Fix:** in `obs()`, gate `g.boss` exposure — only emit the boss id/effect-class
  when the boss is actually the on-deck or live blind (i.e. `State::BlindSelect`
  with the boss selected, or a live boss), NOT during `State::Shop` or the
  Small/Big portion where `g.boss` is next-ante. Emit a neutral/unknown token
  otherwise. (Exposing the *current* ante's boss during its own small/big blind is
  fair — the real game shows it; only the post-defeat next-ante value leaks.)
- Keep `G_BOSS_ACTIVE=0` preview semantics for the current ante's own boss.

---

## 3. Handicap to REDUCE (helps tarot/planet/economy planning)

### H1. Deck per-card modifier linkage  (task #18)
- **Now:** undrawn cards are folded to *unlinked marginals* —
  `deck_remaining[52]` (suit×rank joint) + `deck_aux` enhancement/seal/edition
  *counts* (`fold_card_distribution`, `core.rs:1331-1347`). The net sees "one Ace;
  separately, one Glass card" but not that the Ace *is* the Glass card. A human
  deck-view shows the full joint (composition), just not draw order.
- **Fix:** expose the undrawn-deck **joint composition** (faithful to deck-view):
  emit the remaining deck as up-to-52 card tokens (reuse `F_CARD` layout, face-up,
  order-independent), OR a compact joint encoding keyed by (enhancement,seal,
  edition)→rank/suit counts. Draw *order* stays hidden (determinization owns it).
- **Interaction with #19 (below):** exposing the joint composition makes the
  rank↔modifier binding *legitimately observed*, which **shrinks the #19 leak
  surface to only truly-hidden cards** (face-down *hand* cards from effects).
- Scope call: this is the biggest tensor change. Can ship in obs v2, or defer to
  v2.1 if we want the retrain lean. F1/L1 are the must-haves.

---

## 4. Encoding tweaks (optional, low cost)

- **enh/ed/seal one-hot:** currently packed as raw ordinal scalars at
  `C_ENH=17,C_ED=18,C_SEAL=19` (`core.rs:1317-1319`) — the net reads them as
  magnitudes, not categories. One-hot (9/5/5) would be cleaner. Modest widening
  of `F_CARD`.
- **xMult-vs-additive joker salience:** add 1 flag to `F_JOKER` marking whether a
  joker's mult contribution is multiplicative — directly addresses the "all-
  additive board can't beat a 2× chip boss" loss pattern (Violet Vessel). The net
  *can* learn this from the joker-id embedding, but an explicit bit helps.

---

## 5. Determinize leak #19 — DECOUPLED from the obs-v2 RL retrain

**Important:** determinization is only used inside MCTS **search**. Obs v2 is a
plain-RL (no-search) retrain, so **#19 does NOT need to land with it.** It must
land before we resume/re-gate search. Recorded here so it's not lost.

- **Mechanism** (`determinize.rs:89-131`): `Game::determinize` shuffles whole
  `Card` structs as atomic units (`:110-111`), preserving each card's true
  `rank↔enhancement/seal/edition` binding, while obs exposes only unlinked
  marginals. Averaging determinizations recovers the *true* joint, not the
  max-entropy joint consistent with the marginals → search learns pairings the
  policy shouldn't know. (`id↔suit` IS observed jointly via `deck_remaining`, so
  that binding must stay.)
- **Fix:** split each hidden card into a body `(id, suit, suit_nominal_original,
  sort_id, …)` and three modifier channels (`enhancement`, `edition`, `seal`);
  shuffle the body and each channel with **independent PRNG streams**; reassemble
  by zip. Marginal counts stay identical to obs; the joint becomes uniform subject
  to those marginals. `perma_bonus` (unobserved) rides with the enhancement
  channel; `suit_nominal_original` rides with the body.
- If H1 ships (deck joint observed), this narrows to only face-down hand cards.
- Land the two anti-cheat hardening asserts here too: (a) assert fair search is
  determinized before every step; (b) guard the counts-only `hidden_info()` PyO3
  export.

---

## 6. What obs v2 does NOT fix (set expectations)

The dissection's **Layer-1 strategic failures** — joker churn / sell-the-scaler,
all-additive builds, reroll bleed, discard mistiming, no boss scouting — are
credit-assignment failures, not observability gaps. Obs v2 (F1–H1) targets the
**Layer-2 observability** losses. Layer-1 needs training-side work: longer/better
value learning, possibly longer-horizon credit (memory), the no-shaping reward as
is, and — once the net can see more — a search re-gate. The xMult flag (§4) is the
one obs nudge that touches Layer 1.

---

## 7. Sequencing / acceptance

1. Fix #19 determinize leak can proceed independently (search-only; compatible
   with run-2 ckpt) OR bundle later — not required for the obs-v2 RL retrain.
2. Implement F1, F2, F3, L1 (must-haves) [+ H1, §4 if we want the fuller schema].
3. **Re-run certification** — every obs/engine change must pass the LuaJIT parity
   fixtures before it counts (fidelity rule). Obs schema change → cannot warm-start
   run 2; this is a from-scratch retrain (that was already true).
4. Retrain (~$8, ~1 day) → eval vs run-2's *fair* baseline (note run-2's 71.7% was
   L1-inflated; the honest comparison is obs-v2's number as the new baseline).
5. Later: re-gate search on the obs-v2 net before deciding on the MCTS self-play run.

---

## 8. Implementation status (2026-07-20)

**IMPLEMENTED + certified (F1/F2/F3/L1):**
- F1 `G_HANDTYPE_LOCKED[12]` (spec.rs:177 / core.rs boss block) — per-hand-type
  lock via `BossState::would_debuff_hand(MAX_HAND, h)`.
- F2 `played_this_round` now `l2`-scaled (core.rs, G_HAND_LEVELS base+4).
- F3 `G_BOSS_RESTRICTS_HT` (spec.rs:182) — Eye/Mouth class flag.
- L1 next-ante boss hidden during the post-boss shop: gate
  `boss_next_ante = state==Shop && blind_states all Upcoming` → boss_key=None
  (core.rs boss block). GID_BOSS/effect flags/F1/F3 all suppressed there.
- `GLOBAL_LEN` 331 → **344** (propagates to Python via `be.env_spec()`).
- Acceptance: `cargo check` clean; `cargo test --release` in engine/ = 24 files,
  0 failures (fidelity intact — obs isn't in the LuaJIT parity path); env_spec
  GLOBAL_LEN=344, obs['global'].shape=(344,), new region zero pre-boss.

**REBUILD GOTCHA (cost ~15min):** `maturin develop --release` recompiled the
crate but the pip force-reinstall left the venv's `balatro_env.pyd` STALE (old
mtime) → Python kept reading GLOBAL_LEN=331. Fix: copy the fresh cdylib manually:
`cp target/release/balatro_env.dll .venv/Lib/site-packages/balatro_env/balatro_env.pyd`.
Always verify `be.env_spec()['GLOBAL_LEN']` after a rebuild.

**ALSO DONE (2026-07-20):**
- `force_boss` env-config hook: `EnvConfig.force_boss` (core.rs) + lib.rs
  parse key `"force_boss"` + `Game::new_run_unlocked_forced` (game.rs) wired in
  reset. `BalatroEnv({"force_boss":"bl_eye"})` forces every boss. Handy for
  targeted training/eval on hard bosses too.
- End-to-end obs tests (engine-py/tests/env_tests.rs): `obs_eye_locks_played_hand_type`
  (Eye → played type locks, n_locked==1) and `obs_mouth_locks_other_hand_types`
  (Mouth → other 11 lock). Both reach the boss via skips, read G_LAST_HAND to
  assert on the actual played type. PASS. Full engine-py suite 24/24; engine
  parity 24 files 0 fails; Python force_boss+F1 verified.

**STILL PENDING (next):**
- H1 deck joint composition, enh/ed/seal one-hot, xMult joker flag (§3-4) — deferred.
- #19 determinize fix (§5) — search-only, land before re-gating search.
- Decide H1-in-or-out, then launch the obs-v2 from-scratch RL run (~$8).

---

## 9. UPDATE 2026-07-20: H1 resolves #19 (determinize leak)

Reading determinize.rs after shipping H1: **H1 closes the #19 leak, and the
originally-planned independent-channel resample would now be INCORRECT.**

- determinize's pool = draw pile + face-down hand cards (determinize.rs:97-99).
  H1's `deck_mods` exposes the modified subset of that SAME pool as full joint
  tokens (core.rs:1174-1176), canonically sorted.
- So the rank<->enh/seal/edition binding is now OBSERVED. The current whole-struct
  shuffle *preserves* that binding → the determinized world's `deck_mods` equals
  the true world's (same multiset → same sorted tokens) → observation-consistent,
  no leak. It still resamples the genuinely-hidden bits (draw ORDER, face-down
  SLOT assignment).
- The old §5 fix (resample enh/seal/edition independently) would now SCRAMBLE an
  observed binding → determinized worlds inconsistent with `deck_mods` → a bug.
  **Do NOT apply it.**

Residual edge: `MAX_DECK_MODS=40` truncation — if >40 modified UNDRAWN cards exist
(very rare; mass-enhancement build with most cards undrawn), the overflow bindings
are unobserved and determinization preserving them would leak. MAX_DECK_MODS=40 is
locked for run 3 (already training). A future run could bump it to 52 (pool max)
to eliminate the edge entirely. perma_bonus of undrawn cards is also unobserved
but ~always 0.

PRE-MCTS ACTION (replaces the #19 code fix): add a determinize obs-consistency
test — assert determinized-world `deck_mods` + `deck_remaining` == pre-determinize
values (composition preserved) while draw order changes. Cheap, safe, confirms the
anti-cheat property before the MCTS self-play phase.
