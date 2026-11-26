# Balatro v1.0.1o Source Analysis (2026-07-16)

Ground truth: the game's Lua source, extracted from the fused LÖVE executable (the repository ships none of it;
the tools expect it in a directory named by `BALATRO_SRC`).

## RNG (the fidelity keystone)
`functions/misc_functions.lua:279-320`:
- `pseudohash(str)` — pure IEEE-754 double arithmetic over the string bytes. Portable.
- `pseudoseed(key)` — per-context stream: state `G.GAME.pseudorandom[key]` initialized to
  `pseudohash(key .. run_seed)`, advanced by an LCG-ish double map, mixed with
  `hashed_seed`. Each random decision has its own named stream (e.g. `shuffle`, shop
  slots per ante) — this is why one extra RNG call elsewhere does NOT desync others.
- `pseudorandom(seed, min, max)` — `math.randomseed(pseudoseed(key))` then
  `math.random(...)`. **No override of `math.random` anywhere in the source**, so it is
  LuaJIT's built-in Tausworthe (TW223) PRNG — deterministic, documented, and already
  reimplemented bit-exactly by community seed-finders (Immolate et al.).

Consequence: a non-Lua reimplementation with exact seed parity is feasible. Per-key
streams also make parity testing granular.

## Content surface (defined in `game.lua` `init_item_prototypes`, effects mostly in `card.lua`)
| Kind | Count | Notes |
|---|---|---|
| Jokers (`j_`) | 152 keys | effect logic concentrated in `Card:calculate_joker` (card.lua, ~237KB file) |
| Consumables (`c_`) | 54 | tarot/planet/spectral + base |
| Vouchers (`v_`) | 34 | |
| Blinds (`bl_`) | 30 | incl. boss effects (blind.lua) |
| Tags (`tag_`) | 25 | skip rewards (tag.lua) |
| Decks/backs (`b_`) | 17 | back.lua |
| Poker-hand types (`p_`-ish) | 33 entries | hand eval in `functions/state_events.lua` + `misc_functions.lua` |
| Editions (`e_`) / Enhancements (`m_`) | 5 / 8 | |

## Coupling to the engine/UI
- 428 uses of `G.E_MANAGER:add_event(Event(...))` — game logic advances through an
  event queue (`engine/event.lua`, pure Lua) with animation delays. Delays can be
  zeroed / clock fast-forwarded headlessly.
- Core logic files touch only ~40 distinct `love.*` functions (mostly
  `graphics.push/pop/setColor`, `filesystem.*`, `timer.getTime`, `system.getOS`,
  save-manager threads). All trivially stubbable in pure Lua.
- UI object graph (Card/Moveable/Node/Sprite, `G.FUNCS` button callbacks in
  `functions/button_callbacks.lua`) is pure Lua and can run as-is with a stub
  `love.graphics.newImage` returning dummy dimensions. Bot actions can call the same
  `G.FUNCS.*` entry points the buttons call — no keyboard/mouse/vision needed.

## Emerging architecture picture (to be confirmed against research reports)
1. **Headless oracle**: run the *real* game code under standalone LuaJIT with a `love`
   stub, delays zeroed. Perfect fidelity by construction; est. O(100-1000) actions/sec
   per core — fine for validation, maybe for early training.
2. **Fast sim**: reimplement the game (likely Rust + Python bindings, or C) validated
   action-by-action against the oracle across thousands of seeded runs. Needed for the
   millions-of-steps/sec training regime this project wants.
3. **Real-game bridge**: Steamodded/Lovely mod (balatrobot-style) for demos and final
   eval in the shipped game.
