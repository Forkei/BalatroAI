-- Game-loop parity traces: drives the REAL game (headless oracle) with a
-- fixed deterministic policy and records state after every action. The Rust
-- test replays the identical policy and must match every line.
--
-- Policy per round: discard hand positions 6,7,8 while no hand has been
-- played yet and discards remain; otherwise play positions 1-5.
-- Traces stop before boss rounds (boss effects not yet in the Rust engine)
-- or at game over.
--
-- Run from tools/headless_oracle (the harness resolves vendor paths
-- relative to that directory):
--   cd ../headless_oracle
--   luajit ../game_loop_parity/gen_vectors.lua > ../../engine/tests/fixtures/game_loop_vectors.tsv

local D = dofile("driver.lua")

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local function hand_keys()
  local t = {}
  for _, c in ipairs(G.hand.cards) do t[#t + 1] = c.config.card_key end
  return table.concat(t, ",")
end

local function emit(seed, action)
  io.write(string.format("T\t%s\t%s\t%s\t%.0f\t%.0f\t%d\t%d\t%d\t%d\t%s\t%.0f\t%s\t%d\n",
    seed, action, state_name(),
    G.GAME.chips, G.GAME.dollars,
    G.GAME.current_round.hands_left, G.GAME.current_round.discards_left,
    G.GAME.round_resets.ante, G.GAME.round or 0,
    G.GAME.blind and G.GAME.blind.name or "-",
    G.GAME.blind and G.GAME.blind.chips or 0,
    hand_keys(), #G.deck.cards))
end

local seeds = { "TESTSEED", "AAAAAAAA", "7NPU2LVS", "ALEEB7HB", "IGOTNOTH",
  "OOOOO155", "BALATRO1", "QWERTYUI" }

for _, seed in ipairs(seeds) do
  D.new_run(seed)
  emit(seed, "start")
  local safety = 0
  while safety < 40 do
    safety = safety + 1
    if G.STATE == G.STATES.BLIND_SELECT then
      -- stop before boss rounds
      local states = G.GAME.round_resets.blind_states
      local on_deck =
        not (states.Small == 'Defeated' or states.Small == 'Skipped' or states.Small == 'Hide') and 'Small' or
        not (states.Big == 'Defeated' or states.Big == 'Skipped' or states.Big == 'Hide') and 'Big' or 'Boss'
      if on_deck == 'Boss' then
        emit(seed, "stop_at_boss")
        break
      end
      D.select_blind()
      emit(seed, "select_blind")
    elseif G.STATE == G.STATES.SELECTING_HAND then
      local played_yet = G.GAME.current_round.hands_left <
        (G.GAME.round_resets.hands + (G.GAME.round_bonus and G.GAME.round_bonus.next_hands or 0))
      if not played_yet and G.GAME.current_round.discards_left > 0 and #G.hand.cards >= 8 then
        D.discard({ 6, 7, 8 })
        emit(seed, "discard_678")
      else
        D.play({ 1, 2, 3, 4, 5 })
        emit(seed, "play_12345")
      end
    elseif G.STATE == G.STATES.ROUND_EVAL then
      D.cash_out()
      emit(seed, "cash_out")
    elseif G.STATE == G.STATES.SHOP then
      D.end_shop()
      emit(seed, "end_shop")
    elseif G.STATE == G.STATES.GAME_OVER then
      emit(seed, "game_over")
      break
    else
      emit(seed, "UNEXPECTED_STATE")
      break
    end
  end
end
