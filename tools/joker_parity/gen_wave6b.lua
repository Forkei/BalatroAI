-- Wave-6b joker scoring fixtures (integration pass): the jokers unlocked
-- by mutable scoring cards (Hiker/Vampire/Midas Mask/DNA), lucky_trigger
-- (Lucky Cat), per-round hand counts (Card Sharp/Obelisk), consumable
-- creation from scoring (8 Ball/Seance/Superposition/Vagabond/Sixth
-- Sense), eval flags (Splash/Pareidolia/Smeared/Four Fingers/Shortcut),
-- probabilities (Oops! All 6s), plus the scoring reads of the flow-scaling
-- jokers (Flash/Red Card/Campfire/Constellation/Hologram/Glass/Caino/
-- Madness — ability state pinned per combo), Ice Cream/Runner/Square/
-- Space/Fortune Teller/Trading Card/Burnt Joker — all played through the
-- REAL evaluate_play / discard flow in the headless oracle.
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave6b.lua > ../../engine/tests/fixtures/joker_vectors_wave6b.tsv
--
-- Row format (TSV):
--   W6B <combo_id> <jokers> <case> <action> <specs> <globals> <used_jokers>
--       <hand|-> <score_delta> <dollars_delta> <joker_state> <cards_after>
--       <consumables_created> <levels_after>
--
--   jokers  = '+'-joined "key[!edition][@pin=v,pin=v]" tokens (pins land in
--             ability: m/xm/ch/ex — the Rust test mirrors them).
--   action  = P<n> or D<n> over the crafted cards.
--   globals = k=v snapshot right before the action (dollars, slots, cons,
--             tarot, prob, hplayed, dused).
--   cards_after = crafted cards after the action (all zones), sort_id
--             order: "front:enh:perma[:sealflags]" — Hiker perma growth,
--             Vampire/Midas enhancement rewrites and the DNA copy land
--             here.
--   consumables_created = center keys created into G.consumeables by the
--             action (creation order).
--
-- Protocol notes (mirrors gen_wave6a.lua):
-- * Streams restored per combo; hands_left/discards_left pinned to 4 and
--   current_round.hands_played pinned to 0 before EVERY action (DNA and
--   Sixth Sense read "first hand of round"); discards_used pinned per case
--   (Trading Card / Burnt Joker).
-- * G.consumeables is cleared before every case; `fillers` adds c_pluto
--   cards to close consumable slots (creation gates).
-- * hands[*].played / played_this_round are NEVER reset (shared
--   HandLevels in the Rust replay accumulates identically).

local D = dofile("driver.lua")
assert(D.new_run("TESTSEED"))
assert(D.select_blind())
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

local function fatal(...)
  io.stderr:write(...)
  io.stderr:write("\n")
  os.exit(1)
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
  G.GAME.consumeable_usage_total = { tarot = 0, planet = 0, spectral = 0, tarot_planet = 0, all = 0 }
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

local function clear_consumables()
  for i = #G.consumeables.cards, 1, -1 do
    local c = G.consumeables.cards[i]
    G.consumeables:remove_card(c)
    c:remove()
  end
  compact_registry()
end

-- Spec "H_9", "H_9*m_lucky", "H_9*m_glass*Red" (enh then optional seal).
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

local function pin_round(dused)
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
  G.GAME.current_round.hands_played = 0
  G.GAME.current_round.discards_used = dused or 0
end

local ENH_KEY = {}
local function enh_key(c)
  local k = c.config.center_key or 'c_base'
  return k
end

local function capture_globals(fillers)
  return string.format(
    "dollars=%.17g;slots=%d;cons=%d;tarot=%d;prob=%.17g;hplayed=%d;dused=%d",
    G.GAME.dollars + (G.GAME.dollar_buffer or 0),
    G.consumeables.config.card_limit, #G.consumeables.cards,
    (G.GAME.consumeable_usage_total and G.GAME.consumeable_usage_total.tarot) or 0,
    G.GAME.probabilities.normal,
    G.GAME.current_round.hands_played,
    G.GAME.current_round.discards_used)
end

local function used_jokers_str()
  local t = {}
  for k in pairs(G.GAME.used_jokers) do t[#t + 1] = k end
  table.sort(t)
  return #t > 0 and table.concat(t, ",") or "~"
end

-- The engine only mirrors ability.extra for the wave-6b kinds (plus
-- Seltzer); other waves keep static extras hardcoded — zero the slot for
-- them so the comparison stays meaningful.
local TRACK_EX = {}
for _, k in ipairs({
  'j_selzer', 'j_hiker', 'j_lucky_cat', 'j_obelisk', 'j_vampire',
  'j_vagabond', 'j_8_ball', 'j_space', 'j_fortune_teller', 'j_trading',
  'j_burnt', 'j_flash', 'j_red_card', 'j_campfire', 'j_constellation',
  'j_hologram', 'j_glass', 'j_caino', 'j_madness', 'j_marble',
  'j_hallucination', 'j_burglar', 'j_riff_raff', 'j_turtle_bean',
}) do TRACK_EX[k] = true end

local function joker_state_str()
  local t = {}
  for _, jk in ipairs(G.jokers.cards) do
    local a = jk.ability
    local ch = (type(a.extra) == 'table' and a.extra.chips) or 0
    -- xm slot: Caino keeps its scaling in caino_xmult.
    local xm = (jk.config.center_key == 'j_caino') and (a.caino_xmult or 1) or a.x_mult
    local ex = (type(a.extra) == 'number' and TRACK_EX[jk.config.center_key]) and a.extra or 0
    t[#t + 1] = string.format("%s[m=%.17g,xm=%.17g,ch=%.17g,ex=%.17g]",
      jk.config.center_key, a.mult, xm, ch, ex)
  end
  return table.concat(t, ";")
end

-- Crafted cards after the action, ALL zones, sort_id order.
local function cards_after_str(floor)
  local all = {}
  for _, c in ipairs(G.playing_cards) do
    if not c.REMOVED and c.sort_id > floor then all[#all + 1] = c end
  end
  table.sort(all, function(a, b) return a.sort_id < b.sort_id end)
  local t = {}
  for _, c in ipairs(all) do
    t[#t + 1] = string.format("%s:%s:%.17g", c.config.card_key, enh_key(c),
      c.ability.perma_bonus or 0)
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function consumables_created_str()
  local t = {}
  for _, c in ipairs(G.consumeables.cards) do
    if not c.filler_for_fixture then t[#t + 1] = c.config.center_key end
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

local function play_n(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local bc, bd = G.GAME.chips, G.GAME.dollars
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

local STATIC = {
  b("pair9", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("faces3", { "H_K", "S_Q", "C_J", "D_9", "H_2" }, { play = 3 }),
  b("lucky2", { "H_7*m_lucky", "S_7*m_lucky", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("lucky_red", { "H_5*m_lucky*Red", "S_5", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("enhanced_mix", { "H_9*m_bonus", "S_9*m_steel", "C_9*m_glass", "D_3*m_wild", "H_2" }, { play = 3 }),
  b("straight", { "H_2", "S_3", "C_4", "D_5", "H_6" }, { play = 5 }),
  b("four_cards", { "H_8", "S_8", "C_8", "D_3" }, { play = 4 }),
  b("solo6", { "C_6", "D_9", "H_2" }, { play = 1 }),
  b("solo6_again", { "S_6", "D_9", "H_2" }, { play = 1 }),
  b("aces_straight", { "H_A", "S_K", "C_Q", "D_J", "H_T" }, { play = 5 }),
  b("eights", { "H_8", "S_8", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("disc1", { "H_4", "S_5", "C_6", "D_7", "H_8" }, { discard = 1 }),
  b("disc3", { "H_J", "S_5", "C_6", "D_7", "H_8" }, { discard = 3 }),
  b("pair9_again", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("gap_straight", { "H_2", "S_4", "C_6", "D_8", "H_T" }, { play = 5 }),
  b("off_flush4", { "H_2", "H_5", "H_9", "H_J", "S_K" }, { play = 5 }),
}

local SHORT = {
  b("pair9", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("faces3", { "H_K", "S_Q", "C_J", "D_9", "H_2" }, { play = 3 }),
  b("straight", { "H_2", "S_3", "C_4", "D_5", "H_6" }, { play = 5 }),
  b("solo5", { "H_5", "D_9", "H_2" }, { play = 1 }),
  b("disc2", { "H_J", "S_5", "C_6", "D_7", "H_8" }, { discard = 2 }),
  b("pair9_again", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
}

local GLASSY = {
  b("glass2", { "H_9*m_glass", "S_9*m_glass", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("glass_faces", { "H_K*m_glass", "S_K*m_glass", "C_J*m_glass", "D_3", "H_2" }, { play = 3 }),
  b("pair9", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("glass_more", { "H_5*m_glass", "S_5*m_glass", "C_5*m_glass", "D_3", "H_2" }, { play = 3 }),
  b("solo_glassK", { "H_K*m_glass", "D_9", "H_2" }, { play = 1 }),
  b("pair9_again", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
}

local DISCARDY = {
  b("disc1_first", { "H_9", "S_5", "C_6", "D_7", "H_8" }, { discard = 1 }),
  b("disc1_used", { "H_9", "S_5", "C_6", "D_7", "H_8" }, { discard = 1, dused = 1 }),
  b("disc2_first", { "H_9", "S_9", "C_6", "D_7", "H_8" }, { discard = 2 }),
  b("pair9", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
  b("disc1_glass", { "H_9*m_glass", "S_5", "C_6", "D_7", "H_8" }, { discard = 1 }),
  b("pair9_again", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
}

-- ------------------------------------------------------------------ combos

-- jokers entries: { key = ..., edition = ..., pins = {mult=..., x_mult=...,
-- extra_chips=..., extra=...} }.
local COMBOS = {
  { id = "hiker", jokers = { { key = "j_hiker" } }, battery = "static" },
  { id = "hiker_red", jokers = { { key = "j_hiker" } }, battery = "glassy" },
  { id = "lucky_cat", jokers = { { key = "j_lucky_cat" } }, battery = "static" },
  { id = "lucky_cat_oops", jokers = { { key = "j_oops" }, { key = "j_lucky_cat" } },
    prob = 2, battery = "static" },
  { id = "card_sharp", jokers = { { key = "j_card_sharp" } }, battery = "static" },
  { id = "obelisk", jokers = { { key = "j_obelisk" } }, battery = "static" },
  { id = "vampire", jokers = { { key = "j_vampire" } }, battery = "static" },
  { id = "vampire_glass", jokers = { { key = "j_vampire" } }, battery = "glassy" },
  { id = "midas", jokers = { { key = "j_midas_mask" } }, battery = "static" },
  { id = "midas_vamp", jokers = { { key = "j_midas_mask" }, { key = "j_vampire" } }, battery = "short" },
  { id = "vamp_midas", jokers = { { key = "j_vampire" }, { key = "j_midas_mask" } }, battery = "short" },
  { id = "dna", jokers = { { key = "j_dna" } }, battery = "static" },
  { id = "dna_hologram", jokers = { { key = "j_dna" }, { key = "j_hologram" } }, battery = "short" },
  { id = "seance", jokers = { { key = "j_seance" } }, battery = "seance" },
  { id = "superposition", jokers = { { key = "j_superposition" } }, battery = "static" },
  { id = "vagabond_poor", jokers = { { key = "j_vagabond" } }, dollars = 3, battery = "short" },
  { id = "vagabond_rich", jokers = { { key = "j_vagabond" } }, dollars = 12, battery = "short" },
  { id = "eight_ball", jokers = { { key = "j_8_ball" } }, battery = "static" },
  { id = "eight_ball_full", jokers = { { key = "j_8_ball" } }, fillers = 2, battery = "short" },
  { id = "sixth_sense", jokers = { { key = "j_sixth_sense" } }, battery = "static" },
  { id = "sixth_sense_full", jokers = { { key = "j_sixth_sense" } }, fillers = 2, battery = "short" },
  { id = "ice_cream", jokers = { { key = "j_ice_cream" } }, battery = "static" },
  { id = "ice_cream_low", jokers = { { key = "j_ice_cream", pins = { extra_chips = 10 } } },
    battery = "short" },
  { id = "runner", jokers = { { key = "j_runner" } }, battery = "static" },
  { id = "square", jokers = { { key = "j_square" } }, battery = "static" },
  { id = "space", jokers = { { key = "j_space" } }, battery = "static" },
  { id = "space_oops", jokers = { { key = "j_oops" }, { key = "j_space" } }, prob = 2,
    battery = "static" },
  { id = "fortune0", jokers = { { key = "j_fortune_teller" } }, battery = "short" },
  { id = "fortune7", jokers = { { key = "j_fortune_teller" } }, tarot = 7, battery = "short" },
  { id = "splash", jokers = { { key = "j_splash" } }, battery = "static" },
  { id = "pareidolia", jokers = { { key = "j_pareidolia" }, { key = "j_scary_face" } },
    battery = "static" },
  { id = "pareidolia_sock", jokers = { { key = "j_pareidolia" }, { key = "j_sock_and_buskin" } },
    battery = "short" },
  { id = "smeared", jokers = { { key = "j_smeared" }, { key = "j_lusty_joker" } },
    battery = "static" },
  { id = "four_fingers", jokers = { { key = "j_four_fingers" } }, battery = "static" },
  { id = "shortcut", jokers = { { key = "j_shortcut" } }, battery = "static" },
  { id = "oops_glass", jokers = { { key = "j_oops" } }, prob = 2, battery = "glassy" },
  { id = "trading", jokers = { { key = "j_trading" } }, battery = "discardy" },
  { id = "burnt", jokers = { { key = "j_burnt" } }, battery = "discardy" },
  { id = "glass_joker", jokers = { { key = "j_glass", pins = { x_mult = 2.5 } } },
    battery = "glassy" },
  { id = "caino", jokers = { { key = "j_caino", pins = { caino_xmult = 2 } } },
    battery = "glassy" },
  { id = "flash_pinned", jokers = { { key = "j_flash", pins = { mult = 8 } } }, battery = "short" },
  { id = "red_card_pinned", jokers = { { key = "j_red_card", pins = { mult = 9 } } },
    battery = "short" },
  { id = "campfire_pinned", jokers = { { key = "j_campfire", pins = { x_mult = 3.25 } } },
    battery = "short" },
  { id = "constellation_pinned", jokers = { { key = "j_constellation", pins = { x_mult = 1.5 } } },
    battery = "short" },
  { id = "hologram_pinned", jokers = { { key = "j_hologram", pins = { x_mult = 2.75 } } },
    battery = "short" },
  { id = "madness_pinned", jokers = { { key = "j_madness", pins = { x_mult = 2.0 } } },
    battery = "short" },
  { id = "blueprint_hiker", jokers = { { key = "j_blueprint" }, { key = "j_hiker" } },
    battery = "short" },
  { id = "blueprint_space", jokers = { { key = "j_blueprint" }, { key = "j_space" } },
    battery = "short" },
  { id = "brainstorm_dna", jokers = { { key = "j_dna" }, { key = "j_brainstorm" } },
    battery = "short" },
}

local SEANCE = {
  b("sflush", { "H_5", "H_6", "H_7", "H_8", "H_9" }, { play = 5 }),
  b("flush_only", { "H_2", "H_5", "H_9", "H_J", "H_K" }, { play = 5 }),
  b("sflush_again", { "S_5", "S_6", "S_7", "S_8", "S_9" }, { play = 5 }),
  b("pair9", { "H_9", "S_9", "C_4", "D_3", "H_2" }, { play = 2 }),
}

local function build_battery(name)
  if name == "static" then return STATIC end
  if name == "short" then return SHORT end
  if name == "glassy" then return GLASSY end
  if name == "discardy" then return DISCARDY end
  if name == "seance" then return SEANCE end
  fatal("UNKNOWN BATTERY: ", name)
end

-- -------------------------------------------------------------------- main

local base = snapshot()
local emitted = 0
for _, combo in ipairs(COMBOS) do
  clear_jokers()
  clear_consumables()
  restore(base)
  if combo.dollars then G.GAME.dollars = combo.dollars end
  if combo.prob then G.GAME.probabilities.normal = combo.prob end
  if combo.tarot then G.GAME.consumeable_usage_total.tarot = combo.tarot end
  local joker_tokens = {}
  for _, spec in ipairs(combo.jokers) do
    if not G.P_CENTERS[spec.key] then fatal("UNKNOWN JOKER KEY: ", spec.key) end
    add_joker(spec.key, spec.edition)
    local jk = G.jokers.cards[#G.jokers.cards]
    local pin_tokens = {}
    for pk, pv in pairs(spec.pins or {}) do
      if pk == "mult" then jk.ability.mult = pv
      elseif pk == "x_mult" then jk.ability.x_mult = pv
      elseif pk == "caino_xmult" then jk.ability.caino_xmult = pv
      elseif pk == "extra_chips" then jk.ability.extra.chips = pv
      elseif pk == "extra" then jk.ability.extra = pv
      else fatal("UNKNOWN PIN: ", pk) end
      pin_tokens[#pin_tokens + 1] = pk .. "=" .. tostring(pv)
    end
    table.sort(pin_tokens)
    joker_tokens[#joker_tokens + 1] = spec.key
      .. (spec.edition and ("!" .. spec.edition) or "")
      .. (#pin_tokens > 0 and ("@" .. table.concat(pin_tokens, ",")) or "")
  end
  local ok, err = D.pump()
  if not ok then fatal("pump error after add_joker [", combo.id, "]: ", tostring(err)) end
  local jokers_field = table.concat(joker_tokens, "+")

  local battery = build_battery(combo.battery)
  for _, case in ipairs(battery) do
    clear_consumables()
    for _ = 1, (combo.fillers or 0) do
      local c = add_joker('c_pluto', nil, true)
      if c then c.filler_for_fixture = true end
    end
    local sort_floor = G.sort_id or 0
    craft_hand(case.cards)
    local pok, perr = D.pump()
    if not pok then fatal("pump error after craft [", combo.id, " ", case.name, "]: ", tostring(perr)) end
    pin_round(case.dused)
    local globals = capture_globals()
    local used = used_jokers_str()
    local specs = table.concat(case.cards, ",")
    if case.play then
      local cdelta, ddelta, aerr = play_n(case.play)
      if not cdelta then fatal("FATAL play [", combo.id, " ", case.name, "]: ", tostring(aerr)) end
      io.write("W6B\t", combo.id, "\t", jokers_field, "\t", case.name, "\tP", case.play,
        "\t", specs, "\t", globals, "\t", used, "\t", G.GAME.last_hand_played, "\t",
        string.format("%.0f", cdelta), "\t", string.format("%.17g", ddelta), "\t",
        joker_state_str(), "\t", cards_after_str(sort_floor), "\t",
        consumables_created_str(), "\t", levels_str(), "\n")
    else
      local ddelta, aerr = discard_n(case.discard)
      if not ddelta then fatal("FATAL discard [", combo.id, " ", case.name, "]: ", tostring(aerr)) end
      io.write("W6B\t", combo.id, "\t", jokers_field, "\t", case.name, "\tD", case.discard,
        "\t", specs, "\t", globals, "\t", used, "\t-\t0\t", string.format("%.17g", ddelta), "\t",
        joker_state_str(), "\t", cards_after_str(sort_floor), "\t",
        consumables_created_str(), "\t", levels_str(), "\n")
    end
    emitted = emitted + 1
  end
end
io.flush()
io.stderr:write("emitted ", emitted, " wave-6b joker fixtures\n")
