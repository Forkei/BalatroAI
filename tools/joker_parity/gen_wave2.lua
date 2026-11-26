-- Wave-2 joker scoring fixtures (docs/JOKER_WAVES.md): per-card conditional
-- and counter jokers played through the REAL evaluate_play in the headless
-- oracle. Records score delta, dollars delta (Golden Ticket / Rough Gem /
-- Business Card pay money) and post-action joker state; the battery includes
-- a discard action to prove wave-2 jokers ignore the discard contexts.
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave2.lua > ../../engine/tests/fixtures/joker_vectors_wave2.tsv
--
-- Row format (TSV):
--   W2 <combo> <case> <hand|-> <score_delta> <dollars_delta> <joker_state>
--
-- IMPORTANT (vs gen_vectors.lua): hands_left/discards_left are re-pinned
-- before EVERY action, not just per combo. If hands_left ever hits 0 the
-- state machine runs end_round() (game.lua:3196 → state_events.lua:87),
-- whose end_of_round joker context rolls Gros Michel/Cavendish extinction
-- ('gros_michel'/'cavendish' streams) and decays Popcorn — none of which the
-- engine models yet (wave 6); the fixture must never exercise them.

local D = dofile("driver.lua")
assert(D.new_run("TESTSEED"))
assert(D.select_blind())
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

local function snapshot()
  local snap = { pseudorandom = {}, chips = G.GAME.chips, dollars = G.GAME.dollars }
  for k, v in pairs(G.GAME.pseudorandom) do snap.pseudorandom[k] = v end
  return snap
end
local function restore(snap)
  for k in pairs(G.GAME.pseudorandom) do G.GAME.pseudorandom[k] = nil end
  for k, v in pairs(snap.pseudorandom) do G.GAME.pseudorandom[k] = v end
  G.GAME.chips = snap.chips
  G.GAME.dollars = snap.dollars
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
  G.GAME.current_round.hands_played = 0
end

local function compact_registry()
  for name, list in pairs(G.I) do
    if type(list) == 'table' and #list > 0 then
      local kept = {}
      for _, v in ipairs(list) do
        if not (type(v) == 'table' and v.REMOVED) then kept[#kept + 1] = v end
      end
      G.I[name] = kept
    end
  end
end

local function clear_areas()
  -- Crafted cards are destroyed; the run's REAL cards return to the deck
  -- (destroying them drains the deck into a genuine GAME_OVER mid-battery).
  for _, area in ipairs({ G.hand, G.play, G.discard }) do
    for i = #area.cards, 1, -1 do
      local c = area.cards[i]
      area:remove_card(c)
      if c.crafted_for_fixture then
        c:remove()
      else
        G.deck:emplace(c)
      end
    end
  end
  for i = #G.playing_cards, 1, -1 do
    if G.playing_cards[i].REMOVED then table.remove(G.playing_cards, i) end
  end
  compact_registry()
end

local function clear_jokers()
  for i = #G.jokers.cards, 1, -1 do
    local c = G.jokers.cards[i]
    G.jokers:remove_card(c)
    c:remove()
  end
  compact_registry()
end

-- Spec "H_9" (base) or "H_6:m_gold" (enhanced — Golden Ticket fodder).
local function craft_hand(specs)
  clear_areas()
  for _, spec in ipairs(specs) do
    local key, enh = spec:match("^([^:]+):?(.*)$")
    if enh == '' then enh = 'c_base' end
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[key], G.P_CENTERS[enh],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    G.hand:emplace(card)
  end
end

local function pin_round()
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
end

-- Play the first n crafted cards; return chips delta + dollars delta.
local function play_n(n)
  pin_round()
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before_c, before_d = G.GAME.chips, G.GAME.dollars
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, nil, err end
  return G.GAME.chips - before_c, G.GAME.dollars - before_d
end

-- Discard the first n crafted cards; return dollars delta.
local function discard_n(n)
  pin_round()
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before_d = G.GAME.dollars
  G.FUNCS.discard_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return G.GAME.dollars - before_d
end

-- m = ability.mult (Popcorn/Trousers scaling), xm = ability.x_mult,
-- ch = ability.extra.chips when extra is a table (Wee Joker's counter;
-- Walkie Talkie's static 10) else 0.
local function joker_state_str()
  local t = {}
  for _, jk in ipairs(G.jokers.cards) do
    local a = jk.ability
    local ch = (type(a.extra) == 'table' and a.extra.chips) or 0
    t[#t + 1] = string.format("%s[m=%s,xm=%s,ch=%s]",
      jk.config.center_key, tostring(a.mult), tostring(a.x_mult), tostring(ch))
  end
  return table.concat(t, ";")
end

-- Test battery: trigger + non-trigger coverage for every ported joker, plus
-- counter accumulation (Wee, Trousers) and a discard no-op check.
local BATTERY = {
  { name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
  { name = "tens_fours", cards = { "H_T", "S_4", "C_4", "D_T", "H_2" }, play = 4 },
  { name = "fib_pair2", cards = { "H_2", "S_2", "C_3", "D_5", "H_8" }, play = 5 },
  { name = "quad2", cards = { "H_2", "S_2", "C_2", "D_2", "H_3" }, play = 4 },
  { name = "flushH", cards = { "H_2", "H_5", "H_9", "H_J", "H_K" }, play = 5 },
  { name = "spadesF", cards = { "S_2", "S_6", "S_9", "S_J", "S_A" }, play = 5 },
  { name = "clubsF", cards = { "C_3", "C_6", "C_9", "C_Q", "C_K" }, play = 5 },
  { name = "diamondsF", cards = { "D_2", "D_4", "D_7", "D_9", "D_J" }, play = 5 },
  { name = "gold_fh", cards = { "H_6:m_gold", "S_6:m_gold", "C_6", "D_9:m_gold", "H_9" }, play = 5 },
  { name = "two_pair_K", cards = { "H_8", "S_8", "C_2", "D_2", "H_K" }, play = 4 },
  { name = "held_royals", cards = { "H_9", "S_9", "H_K", "S_K", "H_Q" }, play = 2 },
  { name = "lone_heart_K", cards = { "H_K", "H_Q", "H_J", "D_3", "C_2" }, play = 3 },
  { name = "straight", cards = { "H_5", "S_6", "C_7", "D_8", "H_9" }, play = 5 },
  { name = "discard3", cards = { "H_2", "S_5", "C_8", "D_K", "H_A" }, discard = 3 },
  { name = "ace_solo", cards = { "S_A", "H_9", "C_4", "D_3", "H_2" }, play = 1 },
}

local WAVE2 = {
  { "j_walkie_talkie" }, { "j_fibonacci" }, { "j_bloodstone" }, { "j_arrowhead" },
  { "j_onyx_agate" }, { "j_rough_gem" }, { "j_ticket" }, { "j_wee" },
  { "j_photograph" }, { "j_baron" }, { "j_shoot_the_moon" }, { "j_popcorn" },
  { "j_trousers" }, { "j_gros_michel" }, { "j_cavendish" }, { "j_business" },
  -- combos: RNG stream sharing, x_mult stacking, counters, money stacking
  { "j_bloodstone", "j_business" },
  { "j_bloodstone", "j_bloodstone" },
  { "j_photograph", "j_baron" },
  { "j_photograph", "j_photograph" },
  { "j_wee", "j_walkie_talkie" },
  { "j_trousers", "j_popcorn" },
  { "j_gros_michel", "j_cavendish" },
  { "j_ticket", "j_rough_gem", "j_business" },
}

local base = snapshot()
local emitted = 0
for _, combo in ipairs(WAVE2) do
  clear_jokers()
  restore(base)
  for _, key in ipairs(combo) do
    if not G.P_CENTERS[key] then
      io.stderr:write("UNKNOWN JOKER KEY: ", key, "\n")
      os.exit(1)
    end
    add_joker(key)
  end
  D.pump()
  -- battery runs in sequence WITHOUT restoring between actions, so counters
  -- (Wee Joker, Spare Trousers) accumulate.
  for _, case in ipairs(BATTERY) do
    craft_hand(case.cards)
    if case.play then
      local cdelta, ddelta, err = play_n(case.play)
      if not cdelta then
        io.stderr:write("FATAL play [", table.concat(combo, "+"), " ", case.name, "]: ",
          tostring(err), "\n")
        os.exit(1)
      end
      io.write("W2\t", table.concat(combo, "+"), "\t", case.name, "\t",
        G.GAME.last_hand_played, "\t", string.format("%.0f", cdelta), "\t",
        tostring(ddelta), "\t", joker_state_str(), "\n")
    else
      local ddelta, err = discard_n(case.discard)
      if not ddelta then
        io.stderr:write("FATAL discard [", table.concat(combo, "+"), " ", case.name, "]: ",
          tostring(err), "\n")
        os.exit(1)
      end
      io.write("W2\t", table.concat(combo, "+"), "\t", case.name, "\t-\t0\t",
        tostring(ddelta), "\t", joker_state_str(), "\n")
    end
    emitted = emitted + 1
  end
end
io.flush()
io.stderr:write("emitted ", emitted, " wave-2 joker fixtures\n")
