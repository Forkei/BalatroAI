-- Joker scoring fixtures: adds real jokers in the headless oracle, plays a
-- battery of crafted hands through the REAL evaluate_play, records scores
-- and post-play joker state.
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_vectors.lua > ../../engine/tests/fixtures/joker_vectors.tsv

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

local function craft_hand(keys)
  clear_areas()
  for _, k in ipairs(keys) do
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[k], G.P_CENTERS['c_base'],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    G.hand:emplace(card)
  end
end

-- Play the first n cards of the crafted hand; return chips delta.
local function play_n(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before = G.GAME.chips
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return G.GAME.chips - before
end

local function joker_state_str()
  local t = {}
  for _, j in ipairs(G.jokers.cards) do
    local a = j.ability
    t[#t + 1] = string.format("%s[m=%s,tm=%s,tc=%s,xm=%s]",
      j.config.center_key, tostring(a.mult), tostring(a.t_mult),
      tostring(a.t_chips), tostring(a.x_mult))
  end
  return table.concat(t, ";")
end

-- Test battery: hands exercising different poker hands + suits + parities.
local BATTERY = {
  { name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
  { name = "pair5full", cards = { "H_5", "S_5", "C_4", "D_3", "H_2" }, play = 5 },
  { name = "trips", cards = { "H_7", "S_7", "C_7", "D_3", "H_2" }, play = 3 },
  { name = "two_pair", cards = { "H_8", "S_8", "C_2", "D_2", "H_K" }, play = 4 },
  { name = "flushH", cards = { "H_2", "H_5", "H_9", "H_J", "H_K" }, play = 5 },
  { name = "straight", cards = { "H_5", "S_6", "C_7", "D_8", "H_9" }, play = 5 },
  { name = "full_house", cards = { "H_6", "S_6", "C_6", "D_9", "H_9" }, play = 5 },
  { name = "high_ace", cards = { "S_A", "H_9", "C_4", "D_3", "H_2" }, play = 1 },
  { name = "faces", cards = { "H_K", "S_Q", "C_J", "D_3", "H_2" }, play = 3 },
  { name = "odds", cards = { "H_3", "S_5", "C_7", "D_9", "H_A" }, play = 5 },
  { name = "evens", cards = { "H_2", "S_4", "C_6", "D_8", "H_T" }, play = 5 },
  { name = "diamonds", cards = { "D_4", "D_7", "C_9", "S_2", "H_3" }, play = 2 },
}

-- Wave 1 jokers: flat, type-conditional, per-card, simple scaling, xmult.
local WAVE1 = {
  { "j_joker" },
  { "j_jolly" }, { "j_zany" }, { "j_mad" }, { "j_crazy" }, { "j_droll" },
  { "j_sly" }, { "j_wily" }, { "j_clever" }, { "j_devious" }, { "j_crafty" },
  { "j_greedy_joker" }, { "j_lusty_joker" }, { "j_wrathful_joker" }, { "j_gluttenous_joker" },
  { "j_odd_todd" }, { "j_even_steven" }, { "j_scholar" },
  { "j_half" }, { "j_misprint" }, { "j_green_joker" },
  { "j_supernova" }, { "j_ride_the_bus" }, { "j_scary_face" }, { "j_smiley" },
  { "j_abstract" }, { "j_banner" }, { "j_mystic_summit" },
  -- combos: ordering of +mult and xmult
  { "j_joker", "j_green_joker" },
  { "j_joker", "j_half" },
  { "j_scary_face", "j_smiley" },
}

local base = snapshot()
local emitted = 0
for _, combo in ipairs(WAVE1) do
  clear_jokers()
  restore(base)
  for _, key in ipairs(combo) do
    if not G.P_CENTERS[key] then
      io.stderr:write("UNKNOWN JOKER KEY: ", key, "\n")
    else
      add_joker(key)
    end
  end
  D.pump()
  -- play the battery in sequence WITHOUT restoring between plays, so
  -- scaling jokers (green joker, ride the bus, supernova) accumulate.
  for _, case in ipairs(BATTERY) do
    craft_hand(case.cards)
    local delta, err = play_n(case.play)
    if delta then
      io.write("J\t", table.concat(combo, "+"), "\t", case.name, "\t",
        G.GAME.last_hand_played, "\t", string.format("%.0f", delta), "\t",
        joker_state_str(), "\n")
      emitted = emitted + 1
    else
      io.stderr:write("error [", table.concat(combo, "+"), " ", case.name, "]: ",
        tostring(err), "\n")
    end
  end
end
io.flush()
io.stderr:write("emitted ", emitted, " joker fixtures\n")
