-- Wave-8 joker scoring fixtures (final wave): the scoring-time reads of the
-- last ten jokers — Loyalty Card (loyalty_remaining xmult), To Do List ($4
-- on the chosen hand), Hanging Chad (retrigger the first scoring card), Hit
-- the Road (Jack-discard xmult accrual + scoring xmult + round reset),
-- Driver's License (x3 while >=16 enhanced cards) and Chicot (inert during
-- scoring) — all played/discarded through the REAL evaluate_play / discard
-- flow in the headless oracle.
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave8.lua > ../../engine/tests/fixtures/joker_vectors_wave8.tsv
--
-- Row format (TSV), mirrors gen_wave6b.lua with two extra globals:
--   W8 <combo_id> <jokers> <case> <action> <specs> <globals> <used_jokers>
--      <hand|-> <score_delta> <dollars_delta> <joker_state> <cards_after>
--      <consumables_created> <levels_after>
--   jokers  = '+'-joined "key[@pin=v,...]"; pins: mult, x_mult, hpac
--             (hands_played_at_create), todo (to_do_poker_hand name).
--   globals = ...;hplayed_total=<G.GAME.hands_played>;driver=<enhanced tally>.

local D = dofile("driver.lua")
assert(D.new_run("TESTSEED"))
assert(D.select_blind())
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

local function fatal(...)
  io.stderr:write(...); io.stderr:write("\n"); os.exit(1)
end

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
  G.GAME.probabilities.normal = 1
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
local function sweep_playing_cards()
  for i = #G.playing_cards, 1, -1 do
    if G.playing_cards[i].REMOVED then table.remove(G.playing_cards, i) end
  end
end
local function clear_areas()
  for _, area in ipairs({ G.hand, G.play, G.discard }) do
    for i = #area.cards, 1, -1 do
      local c = area.cards[i]
      area:remove_card(c)
      if c.crafted_for_fixture then c:remove() else G.deck:emplace(c) end
    end
  end
  sweep_playing_cards()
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

local function craft_hand(specs)
  clear_areas()
  for _, spec in ipairs(specs) do
    local parts = {}
    for p in spec:gmatch("[^*]+") do parts[#parts + 1] = p end
    local k, center, seal = parts[1], parts[2] or 'c_base', parts[3]
    if not G.P_CARDS[k] or not G.P_CENTERS[center] then fatal("BAD CARD SPEC: ", spec) end
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[k], G.P_CENTERS[center],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    if seal then card:set_seal(seal, true, true) end
    table.insert(G.playing_cards, card)
    G.hand:emplace(card)
  end
end

-- Reset every non-played playing card to base, then enhance `n` deck cards
-- (Driver's License `driver_tally`). Crafted (played) cards stay untouched.
local function set_enhanced_deck(n)
  for _, c in ipairs(G.playing_cards) do
    if not c.crafted_for_fixture then c:set_ability(G.P_CENTERS.c_base) end
  end
  local cnt = 0
  for _, c in ipairs(G.deck.cards) do
    if cnt >= n then break end
    c:set_ability(G.P_CENTERS.m_bonus)
    cnt = cnt + 1
  end
end

local function driver_tally()
  local t = 0
  for _, c in ipairs(G.playing_cards) do
    if not c.REMOVED and c.config.center ~= G.P_CENTERS.c_base then t = t + 1 end
  end
  return t
end

local function capture_globals()
  return string.format(
    "dollars=%.17g;slots=%d;cons=%d;tarot=%d;prob=%.17g;hplayed=%d;dused=%d;hplayed_total=%d;driver=%d",
    G.GAME.dollars + (G.GAME.dollar_buffer or 0),
    G.consumeables.config.card_limit, #G.consumeables.cards,
    (G.GAME.consumeable_usage_total and G.GAME.consumeable_usage_total.tarot) or 0,
    G.GAME.probabilities.normal,
    G.GAME.current_round.hands_played,
    G.GAME.current_round.discards_used,
    G.GAME.hands_played or 0,
    driver_tally())
end

local function used_jokers_str()
  local t = {}
  for k in pairs(G.GAME.used_jokers) do t[#t + 1] = k end
  table.sort(t)
  return #t > 0 and table.concat(t, ",") or "~"
end

local function joker_state_str()
  local t = {}
  for _, jk in ipairs(G.jokers.cards) do
    local a = jk.ability
    t[#t + 1] = string.format("%s[m=%.17g,xm=%.17g,ch=%.17g,ex=%.17g]",
      jk.config.center_key, a.mult, a.x_mult, 0, 0)
  end
  return table.concat(t, ";")
end

local function cards_after_str(floor)
  local all = {}
  for _, c in ipairs(G.playing_cards) do
    if not c.REMOVED and c.sort_id > floor then all[#all + 1] = c end
  end
  table.sort(all, function(a, b) return a.sort_id < b.sort_id end)
  local t = {}
  for _, c in ipairs(all) do
    t[#t + 1] = string.format("%s:%s:%.17g", c.config.card_key,
      c.config.center_key or 'c_base', c.ability.perma_bonus or 0)
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local HAND_ORDER = {
  'Flush Five', 'Flush House', 'Five of a Kind', 'Straight Flush',
  'Four of a Kind', 'Full House', 'Flush', 'Straight', 'Three of a Kind',
  'Two Pair', 'Pair', 'High Card',
}
local function levels_str()
  local t = {}
  for _, name in ipairs(HAND_ORDER) do t[#t + 1] = tostring(G.GAME.hands[name].level) end
  return table.concat(t, ",")
end

local function pin_round(dused)
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
  G.GAME.current_round.hands_played = 0
  G.GAME.current_round.discards_used = dused or 0
end

local function play_n(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local bc, bd = G.GAME.chips, G.GAME.dollars
  G.GAME.blind.chips = 1e300
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, nil, err end
  return G.GAME.chips - bc, G.GAME.dollars - bd
end

local function discard_n(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local bd = G.GAME.dollars
  G.FUNCS.discard_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return G.GAME.dollars - bd
end

-- ---------------------------------------------------------------- batteries

local function b(name, cards, opts)
  local case = { name = name, cards = cards }
  for k, v in pairs(opts or {}) do case[k] = v end
  return case
end

-- Loyalty: vary G.GAME.hands_played (pre-increment) against hpac=0.
local LOYALTY = {
  b("h0", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2, hplayed = 0 }),
  b("h4", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2, hplayed = 4 }),
  b("h5", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2, hplayed = 5 }),
  b("h11", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2, hplayed = 11 }),
  b("h5_flush", { "H_2", "H_5", "H_9", "H_J", "H_K" }, { play = 5, hplayed = 5 }),
}

-- To Do List: to_do pinned to Pair; matching vs non-matching hands.
local TODO = {
  b("pair_match", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("flush_nomatch", { "H_2", "H_5", "H_9", "H_J", "H_K" }, { play = 5 }),
  b("highcard_nomatch", { "H_9", "S_5", "C_4", "D_3", "H_2" }, { play = 1 }),
  b("twopair_nomatch", { "H_9", "S_9", "C_4", "D_4", "H_2" }, { play = 4 }),
}

local CHAD = {
  b("pair9", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("straight", { "H_2", "S_3", "C_4", "D_5", "H_6" }, { play = 5 }),
  b("faceK", { "H_K", "S_Q", "C_J", "D_9", "H_2" }, { play = 3 }),
  b("high_ace", { "S_A", "S_5", "C_4", "D_3", "H_2" }, { play = 1 }),
}

-- Hit the Road: discards of Jacks accrue x_mult; a play reads it; scoring
-- cases pin x_mult too.
local ROAD_DISC = {
  b("disc_jack1", { "H_J", "S_5", "C_6", "D_7", "H_8" }, { discard = 1 }),
  b("disc_jack2", { "H_J", "S_J", "C_6", "D_7", "H_8" }, { discard = 2 }),
  b("disc_nojack", { "H_9", "S_5", "C_6", "D_7", "H_8" }, { discard = 2 }),
  b("disc_jack_mixed", { "H_J", "S_5", "C_J", "D_7", "H_8" }, { discard = 4 }),
  b("play_after", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
}

local DRIVER = {
  b("play_pair", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("play_flush", { "H_2", "H_5", "H_9", "H_J", "H_K" }, { play = 5 }),
}

local CHICOT = {
  b("pair9", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("straight", { "H_2", "S_3", "C_4", "D_5", "H_6" }, { play = 5 }),
}

-- ------------------------------------------------------------------ combos

local COMBOS = {
  { id = "loyalty", jokers = { { key = "j_loyalty_card", pins = { hpac = 0 } } }, battery = LOYALTY },
  { id = "todo_pair", jokers = { { key = "j_todo_list", pins = { todo = "Pair" } } }, battery = TODO },
  { id = "chad", jokers = { { key = "j_hanging_chad" } }, battery = CHAD },
  { id = "chad_dusk", jokers = { { key = "j_hanging_chad" }, { key = "j_dusk" } }, battery = CHAD },
  { id = "road", jokers = { { key = "j_hit_the_road" } }, battery = ROAD_DISC },
  { id = "road_pinned", jokers = { { key = "j_hit_the_road", pins = { x_mult = 2.5 } } }, battery = { CHICOT[1] } },
  { id = "driver_low", jokers = { { key = "j_drivers_license" } }, enhance = 0, battery = DRIVER },
  { id = "driver_high", jokers = { { key = "j_drivers_license" } }, enhance = 16, battery = DRIVER },
  { id = "driver_edge15", jokers = { { key = "j_drivers_license" } }, enhance = 15, battery = { DRIVER[1] } },
  { id = "chicot", jokers = { { key = "j_chicot" } }, battery = CHICOT },
  -- Blueprint copying the scoring reads (Hit the Road xmult, Loyalty).
  { id = "bp_road", jokers = { { key = "j_blueprint" }, { key = "j_hit_the_road", pins = { x_mult = 3 } } }, battery = { CHICOT[1] } },
  { id = "bp_loyalty", jokers = { { key = "j_blueprint" }, { key = "j_loyalty_card", pins = { hpac = 0 } } }, battery = { b("h5", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2, hplayed = 5 }) } },
}

-- -------------------------------------------------------------------- main

local base = snapshot()
local emitted = 0
for _, combo in ipairs(COMBOS) do
  clear_jokers()
  restore(base)
  local joker_tokens = {}
  for _, spec in ipairs(combo.jokers) do
    if not G.P_CENTERS[spec.key] then fatal("UNKNOWN JOKER KEY: ", spec.key) end
    add_joker(spec.key)
    local jk = G.jokers.cards[#G.jokers.cards]
    local pin_tokens = {}
    for pk, pv in pairs(spec.pins or {}) do
      if pk == "mult" then jk.ability.mult = pv
      elseif pk == "x_mult" then jk.ability.x_mult = pv
      elseif pk == "hpac" then jk.ability.hands_played_at_create = pv
      elseif pk == "todo" then jk.ability.to_do_poker_hand = pv
      else fatal("UNKNOWN PIN: ", pk) end
      pin_tokens[#pin_tokens + 1] = pk .. "=" .. tostring(pv)
    end
    table.sort(pin_tokens)
    joker_tokens[#joker_tokens + 1] = spec.key
      .. (#pin_tokens > 0 and ("@" .. table.concat(pin_tokens, ",")) or "")
  end
  local ok, err = D.pump()
  if not ok then fatal("pump after add_joker [", combo.id, "]: ", tostring(err)) end
  local jokers_field = table.concat(joker_tokens, "+")

  if combo.enhance ~= nil then set_enhanced_deck(combo.enhance) end

  for _, case in ipairs(combo.battery) do
    local sort_floor = G.sort_id or 0
    craft_hand(case.cards)
    local pok, perr = D.pump()
    if not pok then fatal("pump after craft [", combo.id, " ", case.name, "]: ", tostring(perr)) end
    pin_round(case.dused)
    if case.hplayed ~= nil then G.GAME.hands_played = case.hplayed end
    local globals = capture_globals()
    local used = used_jokers_str()
    local specs = table.concat(case.cards, ",")
    if case.play then
      local cdelta, ddelta, aerr = play_n(case.play)
      if not cdelta then fatal("FATAL play [", combo.id, " ", case.name, "]: ", tostring(aerr)) end
      io.write("W8\t", combo.id, "\t", jokers_field, "\t", case.name, "\tP", case.play,
        "\t", specs, "\t", globals, "\t", used, "\t", G.GAME.last_hand_played, "\t",
        string.format("%.0f", cdelta), "\t", string.format("%.17g", ddelta), "\t",
        joker_state_str(), "\t", cards_after_str(sort_floor), "\t~\t", levels_str(), "\n")
    else
      local ddelta, aerr = discard_n(case.discard)
      if not ddelta then fatal("FATAL discard [", combo.id, " ", case.name, "]: ", tostring(aerr)) end
      io.write("W8\t", combo.id, "\t", jokers_field, "\t", case.name, "\tD", case.discard,
        "\t", specs, "\t", globals, "\t", used, "\t-\t0\t", string.format("%.17g", ddelta), "\t",
        joker_state_str(), "\t", cards_after_str(sort_floor), "\t~\t", levels_str(), "\n")
    end
    emitted = emitted + 1
  end
end
io.flush()
io.stderr:write("emitted ", emitted, " wave-8 joker fixtures\n")
