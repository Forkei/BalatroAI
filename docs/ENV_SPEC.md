# RL Environment Spec (engine-py)

Design for the PyO3 bindings + Gym-style env over balatro-engine. Sources:
docs/research/03-rl-design.md §7 (entity-token architecture) and
docs/reviews/03-jackdaw-derisk-2026-07-16.md §3-4 (measured anti-patterns).

## Non-negotiables (learned from jackdaw's mistakes)
1. **Factored actions, masks exported natively.** The env NEVER enumerates
   compound actions into a flat table. It exposes:
   - `action_type_mask: [n_types] bool`
   - `card_mask: [MAX_HAND] bool` (selectable cards for play/discard)
   - per-type entity masks: `joker_mask`, `shop_mask`, `consumable_mask`,
     `pack_mask` — fixed shapes, padded.
   - `select_bounds: (min, max)` for the current selection context (boss
     blinds change these: Psychic = exactly 5, Cerulean Bell forces one).
   The POLICY composes (type, subset/target); the env validates.
   A static flat-Discrete compatibility wrapper may exist for SB3 smoke
   tests only — fixed block layout, never re-enumerated.
2. **Wins terminate.** `terminated=True` on GAME_OVER *and* on first win
   (ante > win_ante boss defeat). Endless mode is a separate env config.
3. **Reproducibility.** All stochasticity flows from the game seed; the env
   itself has zero RNG. `reset(seed=str|int)` maps ints to 8-char seeds
   deterministically.
4. **Identity features are integer catalog IDs** (embedding indices from
   content.rs order), never normalized floats. Scaling counters (each
   joker's mutable state) are explicit float features on the joker token.

## Observation (entity tokens + global vector)
- `hand: [MAX_HAND=16, F_CARD]` — rank one-hot(13), suit one-hot(4),
  enhancement id, edition id, seal id, debuff, face-down flag (hidden
  entities keep position but mask identity features).
- `jokers: [MAX_JOKERS=10, F_JOKER]` — catalog id (int), rarity, sell value,
  edition id, eternal/perishable/rental, disabled, and the joker's mutable
  state scalars (mult/t_mult/x_mult/chips/counter), position index (order
  matters: trigger left-to-right).
- `consumables: [MAX_CONS=4, F_CONS]` — catalog id, negative flag.
- `shop: [MAX_SHOP=8, F_SHOP]` — catalog id, kind (joker/card/voucher/pack),
  cost, edition id (only populated in Shop state).
- `pack_choices: [MAX_PACK=5, F_CARD+catalog]` (only in pack state).
- `deck_remaining: [52] counts` + enhancement/seal/edition count vectors —
  the known draw distribution (jackdaw lacked this; derived outs are then
  learnable).
- `global: [~80]` — state one-hot, ante, round, chips (log2-scaled),
  blind chips requirement (log2), chips/requirement ratio, dollars,
  hands/discards left, hand size, joker slots free, boss catalog id +
  effect-class features, blind states, hand levels [12 x (level, chips,
  mult, played)], vouchers owned bitmask(32), tags active, interest
  bracket, win_ante, stake.
- Log-scale all unbounded scalars: sign(x) * log2(1+|x|).

## Action types (draft; final list tracks game.rs capabilities)
0 select_blind, 1 skip_blind, 2 play(subset), 3 discard(subset),
4 sell_joker(i), 5 sell_consumable(i), 6 use_consumable(i, targets),
7 move_joker(i, j), 8 buy(i), 9 buy_and_use(i), 10 reroll, 11 open_pack(i),
12 pick_pack_card(i), 13 skip_pack, 14 cash_out, 15 end_shop,
16 rearrange_hand(perm-lite: sort toggles only).
Subset encoding for play/discard: policy emits per-card booleans over
card_mask with select_bounds enforcement (218-subset flat head is a POLICY
choice, not an env concern).

## API shape (PyO3)
- `BalatroEnv(config) -> env`; config: stake, deck, seed_mode,
  endless: bool, unlock_profile: fresh|full (pool parameter!).
- `env.reset(seed) -> (obs_dict, mask_dict, info)`
- `env.step(action_dict) -> (obs, reward, terminated, truncated, mask, info)`
- Vectorized twin: `BalatroVecEnv(n, config)` — batched numpy arrays,
  Rust-side parallelism (rayon), zero Python per-step allocation (write
  into caller-provided buffers).
- `env.clone_state() / restore_state()` — MCTS support (cheap Game clone).
- `env.legal_actions()` — enumerated (type, args) list for search/debug.
- info dict: ante, round, won, blind key, score breakdown of last play
  (for shaping experiments outside the env — reward inside stays fixed:
  objective-progress only per research/03 §5).

## Reward (v1)
Per research/03: blind cleared -> f(ante) bonus; on loss ->
log-scaled chips_scored/chips_required fraction; win -> terminal bonus.
No synergy shaping. Constants in config for experimentation.
