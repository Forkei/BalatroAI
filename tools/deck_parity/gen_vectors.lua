-- Deck (Back) parity traces: drives the REAL game (headless oracle) at several
-- alternate decks and records the deck-sensitive state the Rust engine must
-- reproduce. engine/tests/deck_parity.rs replays the identical tokens through
-- balatro_engine::game::Game (new_run_deck_staked) and matches every line.
--
-- CERTIFICATION: every run is created through D.new_run with opts.deck, which
-- sets G.GAME.viewed_back then calls the REAL G:start_run (driver.lua). That
-- runs the stake ladder (game.lua:2049-2059) AND the Back's apply_to_run
-- (game.lua:2061, back.lua:174-278) — the exact path the game uses when a
-- player picks a deck on the run-select screen.
--
-- Row types:
--   DS  deck stake seed hands discards dollars joker_slots hand_size
--         cons_slots ante_scaling
--       -- start-of-run snapshot (after start_run, before select_blind)
--   DT  deck stake seed action state dollars hands discards ante round
--         blind_chips
--       -- driven dynamics (Green money_per_hand/discard/no_interest,
--          Plasma ante_scaling blind-chip multiplier)
--
-- Run from tools/headless_oracle (harness resolves vendor paths there):
--   cd tools/headless_oracle
--   luajit ../deck_parity/gen_vectors.lua > ../../engine/tests/fixtures/deck_vectors.tsv

local D = dofile("driver.lua")

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local function emit_DS(deck, stake, seed)
  io.write(string.format("DS\t%s\t%d\t%s\t%d\t%d\t%.0f\t%d\t%d\t%d\t%d\n",
    deck, stake, seed,
    G.GAME.round_resets.hands,
    G.GAME.round_resets.discards,
    G.GAME.dollars,
    G.jokers.config.card_limit,
    G.GAME.starting_params.hand_size,
    G.consumeables.config.card_limit,
    G.GAME.starting_params.ante_scaling))
end

local function emit_DT(deck, stake, seed, action)
  local cr = G.GAME.current_round
  io.write(string.format("DT\t%s\t%d\t%s\t%s\t%s\t%.0f\t%d\t%d\t%d\t%d\t%.0f\n",
    deck, stake, seed, action, state_name(),
    G.GAME.dollars,
    cr.hands_left, cr.discards_left,
    G.GAME.round_resets.ante, G.GAME.round or 0,
    G.GAME.blind and G.GAME.blind.chips or 0))
end

-- ---------------------------------------------------------------------------
-- Part 1: DS start-snapshots for every Tier-1 scalar deck.
-- Two stakes (1 White, 5 Blue) to prove the deck ± stake ladders commute
-- (Blue-stake -1 discard stacks with the deck's discard delta).
-- ---------------------------------------------------------------------------
local tier1 = { 'b_red', 'b_blue', 'b_yellow', 'b_black', 'b_painted', 'b_green', 'b_plasma' }
local ds_seeds = { 'TESTSEED', 'BALATRO1' }

for _, seed in ipairs(ds_seeds) do
  for _, deck in ipairs(tier1) do
    for _, stake in ipairs({ 1, 5 }) do
      assert(D.new_run(seed, { deck = deck, stake = stake }))
      emit_DS(deck, stake, seed)
    end
  end
end

-- ---------------------------------------------------------------------------
-- Part 2: driven dynamics. Green certifies the round-eval money model
-- (money_per_hand=2, money_per_discard=1, no_interest); Plasma certifies the
-- ante_scaling blind-chip multiplier. Red is the control. Zero the blind
-- requirement to win instantly (the Rust replay zeroes Game::blind.chips the
-- same way), keeping hands/discards untouched so the money math is exact.
-- ---------------------------------------------------------------------------
local dyn_decks = { 'b_red', 'b_green', 'b_plasma' }
local dyn_seeds = { 'TESTSEED', 'AAAAAAAA' }

for _, seed in ipairs(dyn_seeds) do
  for _, deck in ipairs(dyn_decks) do
    assert(D.new_run(seed, { deck = deck, stake = 1 }))
    emit_DT(deck, 1, seed, 'start')
    for round = 1, 4 do
      if G.STATE ~= G.STATES.BLIND_SELECT then break end
      assert(D.select_blind())
      emit_DT(deck, 1, seed, 'select_blind')
      G.GAME.blind.chips = 0
      assert(D.play({ 1, 2, 3, 4, 5 }))
      if G.STATE ~= G.STATES.ROUND_EVAL then
        emit_DT(deck, 1, seed, 'stop_not_eval')
        break
      end
      emit_DT(deck, 1, seed, 'play')
      assert(D.cash_out())
      emit_DT(deck, 1, seed, 'cash_out')
      -- Fixed money so the next round starts from a known base; both sides
      -- replay set_dollars, so interest (or its Green suppression) is measured
      -- against an identical bankroll.
      G.GAME.dollars = 20
      emit_DT(deck, 1, seed, 'set_dollars:20')
      for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
        if a and a.cards then a:remove() end
      end
      assert(D.end_shop())
      emit_DT(deck, 1, seed, 'end_shop')
    end
  end
end
