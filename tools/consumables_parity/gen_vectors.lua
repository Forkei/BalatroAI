-- Consumable (Tarot/Planet/Spectral) effect fixtures: every c_* card used
-- through the REAL Card:use_consumeable in the headless oracle.
--
-- Run from tools/headless_oracle:
--   luajit ../consumables_parity/gen_vectors.lua > ../../engine/tests/fixtures/consumables_vectors.tsv
--
-- Protocol (mirrors tools/joker_parity/gen_wave2.lua):
--   * crafted cards get crafted_for_fixture and are destroyed on cleanup;
--     the run's REAL cards stay in the deck; pump errors are FATAL.
--   * RNG streams are wiped (except seed/hashed_seed) at every `seq` start,
--     so the Rust replay reconstructs them from BalatroRng::new(seed).
--     Rows sharing a seq share stream state (stream-progression coverage).
--   * All list-shaped outputs are ordered by card sort_id — G.hand.cards
--     order is visual (align_cards sorts by T.x) and not reproducible.
--
-- Row format (25 TSV columns):
--   1 rowtype USE|CAN   2 seq   3 case name   4 consumable key
--   5 hand_before (front:enh:edition:seal ; '-'-padded, '~' empty)
--   6 levels_before (12 csv, engine HAND_TYPES order)
--   7 targets (1-based csv into hand_before, '-')
--   8 jokers_before (key:edition:eternal ; '~' empty)
--   9 dollars_before   10 fillers   11 last_tp_before ('-')
--   12 ecto_before   13 joker_sell_total   14 used_jokers (csv, '~' empty)
--   15 canuse (0/1)   16 blocked (0/1, Card:check_use)
--   -- USE rows only ('-' on CAN rows):
--   17 hand_after   18 levels_after   19 money_delta
--   20 consumables_after (center keys, '~' empty)
--   21 jokers_after (key:edition:eternal, '~' empty)
--   22 handlimit_delta   23 decklimit_delta   24 ecto_after
--   25 last_tp_after ('-')

local D = dofile("driver.lua")

-- The harness noops set_consumeable_usage. Put the game's own back (kept by the harness as H.real): its run-state half is
-- real (Fortune Teller reads consumeable_usage_total.tarot, Satellite counts consumeable_usage planets, The Fool reads
-- last_tarot_planet through a double-deferred write); its profile bookkeeping runs harmlessly on the harness profile.
_G.set_consumeable_usage = D.H.real.set_consumeable_usage

assert(D.new_run("TESTSEED"))
assert(D.select_blind())
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

local BASE_HAND_LIMIT = G.hand.config.card_limit
local BASE_DECK_LIMIT = G.deck.config.card_limit
local BASE_DOLLARS = G.GAME.dollars

-- Engine HAND_TYPES order (hand_eval.rs).
local HAND_ORDER = {
  'Flush Five', 'Flush House', 'Five of a Kind', 'Straight Flush',
  'Four of a Kind', 'Full House', 'Flush', 'Straight', 'Three of a Kind',
  'Two Pair', 'Pair', 'High Card',
}

local function fatal(...)
  io.stderr:write("FATAL: ", table.concat({ ... }, " "), "\n")
  os.exit(1)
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
  for _, area in ipairs({ G.hand, G.play, G.discard }) do
    for i = #area.cards, 1, -1 do
      local c = area.cards[i]
      area:remove_card(c)
      if c.crafted_for_fixture then c:remove() else G.deck:emplace(c) end
    end
  end
  for i = #G.playing_cards, 1, -1 do
    if G.playing_cards[i].REMOVED then table.remove(G.playing_cards, i) end
  end
  compact_registry()
end

local function clear_card_area(area)
  for i = #area.cards, 1, -1 do
    local c = area.cards[i]
    area:remove_card(c)
    c:remove()
  end
  compact_registry()
end

-- Wipe every pseudorandom stream so replay starts from pseudohash(key..seed).
local function wipe_streams()
  local keep = { seed = G.GAME.pseudorandom.seed, hashed_seed = G.GAME.pseudorandom.hashed_seed }
  for k in pairs(G.GAME.pseudorandom) do G.GAME.pseudorandom[k] = nil end
  G.GAME.pseudorandom.seed = keep.seed
  G.GAME.pseudorandom.hashed_seed = keep.hashed_seed
end

-- Pin every poker-hand level (closed form, common_events.lua:464-468).
local function pin_levels(levels)
  for i, name in ipairs(HAND_ORDER) do
    local h = G.GAME.hands[name]
    local lvl = (levels and levels[i]) or 1
    h.level = lvl
    h.mult = math.max(h.s_mult + h.l_mult * (h.level - 1), 1)
    h.chips = math.max(h.s_chips + h.l_chips * (h.level - 1), 0)
  end
end

local function levels_str()
  local t = {}
  for _, name in ipairs(HAND_ORDER) do t[#t + 1] = tostring(G.GAME.hands[name].level) end
  return table.concat(t, ",")
end

-- Craft a hand card from "H_9" / "S_5:m_gold" / "D_A:c_base:e_foil:Red".
-- Cards are laid out at increasing x so align_cards keeps craft order.
local function craft_hand(specs)
  clear_areas()
  for i, spec in ipairs(specs) do
    local parts = {}
    for p in spec:gmatch("[^:]+") do parts[#parts + 1] = p end
    local key, enh, edi, seal = parts[1], parts[2] or 'c_base', parts[3], parts[4]
    if enh == '-' then enh = 'c_base' end
    if edi == '-' then edi = nil end
    if seal == '-' then seal = nil end
    if not G.P_CARDS[key] then fatal("unknown card front", key) end
    if not G.P_CENTERS[enh] then fatal("unknown enhancement", enh) end
    local card = Card((i - 1) * 2, 0, G.CARD_W, G.CARD_H, G.P_CARDS[key], G.P_CENTERS[enh],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    if edi then card:set_edition({ [edi:gsub('^e_', '')] = true }, true, true) end
    if seal then card:set_seal(seal, true, true) end
    G.hand:emplace(card)
  end
end

-- Craft jokers from {"j_joker"} / {"j_joker","foil"} / {"j_joker",nil,true}.
local function craft_jokers(specs)
  clear_card_area(G.jokers)
  for _, spec in ipairs(specs or {}) do
    local key, edition, eternal = spec[1], spec[2], spec[3]
    if not G.P_CENTERS[key] then fatal("unknown joker key", key) end
    add_joker(key, edition, true, eternal)
  end
end

local function sorted_by_sort_id(cards)
  local t = {}
  for _, c in ipairs(cards) do t[#t + 1] = c end
  table.sort(t, function(a, b) return a.sort_id < b.sort_id end)
  return t
end

local function hand_cell(c)
  return string.format("%s:%s:%s:%s",
    c.config.card_key,
    c.config.center_key or 'c_base',
    (c.edition and c.edition.type) or '-',
    c.seal or '-')
end

-- Cards created before `floor` are the run's REAL deck cards: when an effect
-- empties the hand, SELECTING_HAND immediately re-draws from the deck, and
-- those draws must not be recorded as effect output.
local function hand_str(floor)
  local t = {}
  for _, c in ipairs(sorted_by_sort_id(G.hand.cards)) do
    if c.sort_id > floor then t[#t + 1] = hand_cell(c) end
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function joker_cell(c)
  return string.format("%s:%s:%s",
    c.config.center_key,
    (c.edition and c.edition.type) or '-',
    c.ability.eternal and 1 or 0)
end

local function jokers_str()
  local t = {}
  for _, c in ipairs(sorted_by_sort_id(G.jokers.cards)) do t[#t + 1] = joker_cell(c) end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function consumables_str()
  local t = {}
  for _, c in ipairs(sorted_by_sort_id(G.consumeables.cards)) do t[#t + 1] = c.config.center_key end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function used_jokers_str()
  local t = {}
  for k in pairs(G.GAME.used_jokers) do t[#t + 1] = k end
  table.sort(t)
  return #t > 0 and table.concat(t, ",") or "~"
end

local function joker_sell_total()
  local total = 0
  for _, jk in ipairs(G.jokers.cards) do
    if jk.ability.set == 'Joker' then total = total + jk.sell_cost end
  end
  return total
end

-- ---------------------------------------------------------------------------
-- Case battery
-- ---------------------------------------------------------------------------
-- Case fields: key, name, hand, targets, jokers, dollars, fillers, last_tp,
-- ecto, levels (12), seq (rows with the same seq share RNG streams),
-- can_only (record legality, skip the use).

local H5 = { "H_9", "S_5", "C_K", "D_3", "H_A" }
local CASES = {}
local function add(c) CASES[#CASES + 1] = c end

-- Enhancement tarots -------------------------------------------------------
local ENHANCERS = {
  { key = 'c_magician', max = 2 }, { key = 'c_empress', max = 2 },
  { key = 'c_heirophant', max = 2 }, { key = 'c_lovers', max = 1 },
  { key = 'c_chariot', max = 1 }, { key = 'c_justice', max = 1 },
  { key = 'c_devil', max = 1 }, { key = 'c_tower', max = 1 },
}
for _, e in ipairs(ENHANCERS) do
  local two = e.max >= 2
  add { key = e.key, name = e.key .. "_one", hand = H5, targets = { 2 } }
  add { key = e.key, name = e.key .. "_max",
    hand = { "H_9:m_gold", "S_5", "C_K:m_steel", "D_3", "H_A" },
    targets = two and { 1, 3 } or { 1 } }
  add { key = e.key, name = e.key .. "_keep_edition_seal",
    hand = { "H_9:c_base:e_foil:Red", "S_5", "C_K", "D_3", "H_A" }, targets = { 1 } }
  add { key = e.key, name = e.key .. "_on_stone",
    hand = { "H_9:m_stone", "S_5", "C_K", "D_3", "H_A" }, targets = { 1 } }
  add { key = e.key, name = e.key .. "_none_selected", hand = H5, targets = {}, can_only = true }
  add { key = e.key, name = e.key .. "_too_many", hand = H5,
    targets = two and { 1, 2, 3 } or { 1, 2 }, can_only = true }
end

-- Suit tarots ---------------------------------------------------------------
for _, k in ipairs({ 'c_star', 'c_moon', 'c_sun', 'c_world' }) do
  add { key = k, name = k .. "_one", hand = H5, targets = { 4 } }
  add { key = k, name = k .. "_three_mixed",
    hand = { "H_9:m_wild", "S_5:c_base:e_holo", "C_K", "D_3:c_base:-:Blue", "H_A" },
    targets = { 1, 2, 4 } }
  add { key = k, name = k .. "_already_suited",
    hand = { "D_2", "C_6", "H_7", "S_J", "D_Q" }, targets = { 1, 3, 5 } }
  add { key = k, name = k .. "_none_selected", hand = H5, targets = {}, can_only = true }
  add { key = k, name = k .. "_four_selected", hand = H5, targets = { 1, 2, 3, 4 }, can_only = true }
end

-- Strength / Death / Hanged Man --------------------------------------------
add { key = 'c_strength', name = "strength_ace_wrap", hand = { "H_A", "S_5", "C_K", "D_3", "H_9" }, targets = { 1 } }
add { key = 'c_strength', name = "strength_king_to_ace", hand = H5, targets = { 3 } }
add { key = 'c_strength', name = "strength_two", hand = { "H_9", "S_T", "C_2", "D_3", "H_A" }, targets = { 1, 2 } }
add { key = 'c_strength', name = "strength_keeps_mods",
  hand = { "H_5:m_lucky:e_polychrome:Gold", "S_5", "C_K", "D_3", "H_A" }, targets = { 1 } }
add { key = 'c_strength', name = "strength_none", hand = H5, targets = {}, can_only = true }
add { key = 'c_strength', name = "strength_three", hand = H5, targets = { 1, 2, 3 }, can_only = true }

add { key = 'c_death', name = "death_left_becomes_right",
  hand = { "H_9", "S_5:m_glass:e_foil:Red", "C_K", "D_3", "H_A" }, targets = { 1, 2 } }
add { key = 'c_death', name = "death_click_order_swapped",
  hand = { "H_9", "S_5:m_glass:e_foil:Red", "C_K", "D_3", "H_A" }, targets = { 2, 1 } }
add { key = 'c_death', name = "death_far_apart",
  hand = { "H_9:m_bonus", "S_5", "C_K", "D_3:c_base:-:Purple", "H_A" }, targets = { 4, 1 } }
add { key = 'c_death', name = "death_plain_over_stone",
  hand = { "H_9:m_stone", "S_5", "C_K", "D_3", "H_A" }, targets = { 1, 3 } }
add { key = 'c_death', name = "death_one_selected", hand = H5, targets = { 1 }, can_only = true }

add { key = 'c_hanged_man', name = "hanged_one", hand = H5, targets = { 3 } }
add { key = 'c_hanged_man', name = "hanged_two", hand = H5, targets = { 1, 5 } }
add { key = 'c_hanged_man', name = "hanged_glass",
  hand = { "H_9:m_glass", "S_5", "C_K:m_gold", "D_3", "H_A" }, targets = { 1, 3 } }
add { key = 'c_hanged_man', name = "hanged_small_hand", hand = { "H_2", "S_3" }, targets = { 1, 2 } }
add { key = 'c_hanged_man', name = "hanged_none", hand = H5, targets = {}, can_only = true }
add { key = 'c_hanged_man', name = "hanged_three", hand = H5, targets = { 1, 2, 3 }, can_only = true }

-- Hermit / Temperance -------------------------------------------------------
for _, d in ipairs({ 0, 13, 20, 47 }) do
  add { key = 'c_hermit', name = "hermit_" .. d, hand = H5, targets = {}, dollars = d }
end
add { key = 'c_hermit', name = "hermit_selected_ok", hand = H5, targets = { 1, 2 }, dollars = 8 }
add { key = 'c_temperance', name = "temperance_no_jokers", hand = H5, targets = {}, jokers = {} }
add { key = 'c_temperance', name = "temperance_two", hand = H5, targets = {},
  jokers = { { 'j_joker' }, { 'j_blueprint' } } }
add { key = 'c_temperance', name = "temperance_cap", hand = H5, targets = {},
  jokers = { { 'j_perkeo' }, { 'j_perkeo' }, { 'j_perkeo' }, { 'j_perkeo' }, { 'j_perkeo' }, { 'j_perkeo' } } }
add { key = 'c_temperance', name = "temperance_editions", hand = H5, targets = {},
  jokers = { { 'j_joker', 'foil' }, { 'j_greedy_joker', 'polychrome' } } }
add { key = 'c_temperance', name = "temperance_mid", hand = H5, targets = {},
  jokers = { { 'j_blueprint' }, { 'j_blueprint' }, { 'j_blueprint' } } }

-- Wheel of Fortune (shared seq: both branches over stream progression) ------
local WHEEL_J = { { 'j_joker' }, { 'j_greedy_joker' }, { 'j_lusty_joker' } }
for i = 1, 6 do
  add { key = 'c_wheel_of_fortune', name = "wheel_" .. i, seq = "wheel", hand = H5,
    targets = {}, jokers = WHEEL_J }
end
add { key = 'c_wheel_of_fortune', name = "wheel_excludes_foil", seq = "wheel", hand = H5,
  targets = {}, jokers = { { 'j_joker', 'foil' }, { 'j_greedy_joker' } } }
add { key = 'c_wheel_of_fortune', name = "wheel_single", seq = "wheel", hand = H5,
  targets = {}, jokers = { { 'j_wrathful_joker' } } }
add { key = 'c_wheel_of_fortune', name = "wheel_all_editioned", hand = H5, targets = {},
  jokers = { { 'j_joker', 'foil' }, { 'j_greedy_joker', 'holo' } }, can_only = true }
add { key = 'c_wheel_of_fortune', name = "wheel_no_jokers", hand = H5, targets = {},
  jokers = {}, can_only = true }

-- Judgement / Soul / Wraith --------------------------------------------------
for i = 1, 3 do
  add { key = 'c_judgement', name = "judgement_" .. i, seq = "jud", hand = H5, targets = {} }
end
add { key = 'c_judgement', name = "judgement_pool_excludes_owned", hand = H5, targets = {},
  jokers = { { 'j_joker' }, { 'j_greedy_joker' } } }
add { key = 'c_judgement', name = "judgement_full", hand = H5, targets = {},
  jokers = { { 'j_joker' }, { 'j_greedy_joker' }, { 'j_lusty_joker' }, { 'j_wrathful_joker' }, { 'j_gluttenous_joker' } },
  can_only = true }
add { key = 'c_soul', name = "soul_1", seq = "soul", hand = H5, targets = {} }
add { key = 'c_soul', name = "soul_2", seq = "soul", hand = H5, targets = {} }
add { key = 'c_soul', name = "soul_pool_excludes_owned", hand = H5, targets = {},
  jokers = { { 'j_perkeo' } } }
add { key = 'c_soul', name = "soul_full", hand = H5, targets = {},
  jokers = { { 'j_joker' }, { 'j_greedy_joker' }, { 'j_lusty_joker' }, { 'j_wrathful_joker' }, { 'j_gluttenous_joker' } },
  can_only = true }
add { key = 'c_wraith', name = "wraith_zero_dollars", seq = "wraith", hand = H5, targets = {}, dollars = 0 }
add { key = 'c_wraith', name = "wraith_dollars", seq = "wraith", hand = H5, targets = {}, dollars = 33 }
add { key = 'c_wraith', name = "wraith_again", seq = "wraith", hand = H5, targets = {}, dollars = 7 }
add { key = 'c_wraith', name = "wraith_full", hand = H5, targets = {},
  jokers = { { 'j_joker' }, { 'j_greedy_joker' }, { 'j_lusty_joker' }, { 'j_wrathful_joker' }, { 'j_gluttenous_joker' } },
  can_only = true }

-- The Fool / Emperor / High Priestess ---------------------------------------
add { key = 'c_fool', name = "fool_planet", hand = H5, targets = {}, last_tp = 'c_mercury' }
add { key = 'c_fool', name = "fool_tarot", hand = H5, targets = {}, last_tp = 'c_heirophant' }
add { key = 'c_fool', name = "fool_no_room", hand = H5, targets = {}, last_tp = 'c_devil', fillers = 2 }
add { key = 'c_fool', name = "fool_no_last", hand = H5, targets = {}, can_only = true }
add { key = 'c_fool', name = "fool_last_is_fool", hand = H5, targets = {}, last_tp = 'c_fool', can_only = true }
add { key = 'c_emperor', name = "emperor_two_slots", seq = "emp", hand = H5, targets = {} }
add { key = 'c_emperor', name = "emperor_one_slot", seq = "emp", hand = H5, targets = {}, fillers = 1 }
add { key = 'c_emperor', name = "emperor_no_slot", seq = "emp", hand = H5, targets = {}, fillers = 2 }
add { key = 'c_emperor', name = "emperor_again", seq = "emp", hand = H5, targets = {} }
add { key = 'c_emperor', name = "emperor_owned_tarots", hand = H5, targets = {}, fillers = 1 }
add { key = 'c_high_priestess', name = "priestess_two_slots", seq = "pri", hand = H5, targets = {} }
add { key = 'c_high_priestess', name = "priestess_one_slot", seq = "pri", hand = H5, targets = {}, fillers = 1 }
add { key = 'c_high_priestess', name = "priestess_again", seq = "pri", hand = H5, targets = {} }
add { key = 'c_high_priestess', name = "priestess_no_slot", seq = "pri", hand = H5, targets = {}, fillers = 2 }

-- Planets ---------------------------------------------------------------------
local PLANETS = {
  'c_mercury', 'c_venus', 'c_earth', 'c_mars', 'c_jupiter', 'c_saturn',
  'c_uranus', 'c_neptune', 'c_pluto', 'c_planet_x', 'c_ceres', 'c_eris',
}
for _, k in ipairs(PLANETS) do
  add { key = k, name = k .. "_base", hand = H5, targets = {} }
  local lv = {}
  for i = 1, 12 do lv[i] = (i % 2 == 0) and 3 or 1 end
  add { key = k, name = k .. "_prelevel3", hand = H5, targets = {}, levels = lv }
  local lz = {}
  for i = 1, 12 do lz[i] = 0 end
  add { key = k, name = k .. "_from_zero", hand = H5, targets = {}, levels = lz }
end
add { key = 'c_black_hole', name = "black_hole_base", hand = H5, targets = {} }
do
  local lv = {}
  for i = 1, 12 do lv[i] = i - 1 end
  add { key = 'c_black_hole', name = "black_hole_mixed", hand = H5, targets = {}, levels = lv }
end

-- Seals ----------------------------------------------------------------------
for _, s in ipairs({ { 'c_talisman' }, { 'c_deja_vu' }, { 'c_trance' }, { 'c_medium' } }) do
  local k = s[1]
  add { key = k, name = k .. "_plain", hand = H5, targets = { 2 } }
  add { key = k, name = k .. "_overwrite_seal",
    hand = { "H_9:c_base:-:Blue", "S_5", "C_K", "D_3", "H_A" }, targets = { 1 } }
  add { key = k, name = k .. "_on_enhanced",
    hand = { "H_9:m_glass:e_foil", "S_5", "C_K", "D_3", "H_A" }, targets = { 1 } }
  add { key = k, name = k .. "_none", hand = H5, targets = {}, can_only = true }
  add { key = k, name = k .. "_two", hand = H5, targets = { 1, 2 }, can_only = true }
end

-- Aura ------------------------------------------------------------------------
for i = 1, 4 do
  add { key = 'c_aura', name = "aura_" .. i, seq = "aura", hand = H5, targets = { i } }
end
add { key = 'c_aura', name = "aura_editioned_target",
  hand = { "H_9:c_base:e_holo", "S_5", "C_K", "D_3", "H_A" }, targets = { 1 }, can_only = true }
add { key = 'c_aura', name = "aura_two_selected", hand = H5, targets = { 1, 2 }, can_only = true }

-- Familiar / Grim / Incantation ------------------------------------------------
for _, f in ipairs({
  { key = 'c_familiar', n = 3 }, { key = 'c_grim', n = 2 }, { key = 'c_incantation', n = 4 },
}) do
  add { key = f.key, name = f.key .. "_five", seq = f.key, hand = H5, targets = {} }
  add { key = f.key, name = f.key .. "_again", seq = f.key, hand = H5, targets = {} }
  add { key = f.key, name = f.key .. "_two_cards", seq = f.key, hand = { "H_2", "S_3:m_glass" }, targets = {} }
  add { key = f.key, name = f.key .. "_eight", seq = f.key,
    hand = { "H_2", "S_3", "C_4", "D_5", "H_6", "S_7", "C_8", "D_9" }, targets = {} }
  add { key = f.key, name = f.key .. "_one_card", hand = { "H_2" }, targets = {}, can_only = true }
end

-- Sigil / Ouija -----------------------------------------------------------------
for _, k in ipairs({ 'c_sigil', 'c_ouija' }) do
  add { key = k, name = k .. "_five", seq = k, hand = H5, targets = {} }
  add { key = k, name = k .. "_again", seq = k,
    hand = { "H_2:m_bonus", "S_3", "C_4:c_base:e_foil", "D_5:c_base:-:Red", "H_6" }, targets = {} }
  add { key = k, name = k .. "_eight", seq = k,
    hand = { "H_2", "S_3", "C_4", "D_5", "H_6", "S_7", "C_8", "D_9" }, targets = {} }
  add { key = k, name = k .. "_two", seq = k, hand = { "H_A", "S_2" }, targets = {} }
  add { key = k, name = k .. "_one_card", hand = { "H_2" }, targets = {}, can_only = true }
end

-- Immolate ------------------------------------------------------------------------
add { key = 'c_immolate', name = "immolate_five", seq = "immolate", hand = H5, targets = {}, dollars = 4 }
add { key = 'c_immolate', name = "immolate_eight", seq = "immolate",
  hand = { "H_2", "S_3", "C_4", "D_5", "H_6", "S_7", "C_8", "D_9" }, targets = {}, dollars = 0 }
add { key = 'c_immolate', name = "immolate_four", seq = "immolate",
  hand = { "H_2", "S_3:m_glass", "C_4", "D_5" }, targets = {}, dollars = 11 }
add { key = 'c_immolate', name = "immolate_again", seq = "immolate", hand = H5, targets = {}, dollars = 2 }
add { key = 'c_immolate', name = "immolate_one_card", hand = { "H_2" }, targets = {}, can_only = true }

-- Ectoplasm / Hex / Ankh --------------------------------------------------------
add { key = 'c_ectoplasm', name = "ecto_first", seq = "ecto", hand = H5, targets = {},
  jokers = WHEEL_J, ecto = 1 }
add { key = 'c_ectoplasm', name = "ecto_second", seq = "ecto", hand = H5, targets = {},
  jokers = WHEEL_J, ecto = 2 }
add { key = 'c_ectoplasm', name = "ecto_excludes_editioned", seq = "ecto", hand = H5, targets = {},
  jokers = { { 'j_joker', 'polychrome' }, { 'j_greedy_joker' } }, ecto = 1 }
add { key = 'c_ectoplasm', name = "ecto_single", seq = "ecto", hand = H5, targets = {},
  jokers = { { 'j_lusty_joker' } }, ecto = 3 }
add { key = 'c_ectoplasm', name = "ecto_no_eligible", hand = H5, targets = {},
  jokers = { { 'j_joker', 'foil' } }, can_only = true }
add { key = 'c_hex', name = "hex_two", seq = "hex", hand = H5, targets = {}, jokers = WHEEL_J }
add { key = 'c_hex', name = "hex_eternal_survives", seq = "hex", hand = H5, targets = {},
  jokers = { { 'j_joker' }, { 'j_greedy_joker', nil, true }, { 'j_lusty_joker' } } }
add { key = 'c_hex', name = "hex_editioned_bystander", seq = "hex", hand = H5, targets = {},
  jokers = { { 'j_joker', 'foil' }, { 'j_greedy_joker' } } }
add { key = 'c_hex', name = "hex_single", seq = "hex", hand = H5, targets = {},
  jokers = { { 'j_wrathful_joker' } } }
add { key = 'c_hex', name = "hex_no_eligible", hand = H5, targets = {},
  jokers = { { 'j_joker', 'holo' } }, can_only = true }
add { key = 'c_ankh', name = "ankh_single", seq = "ankh", hand = H5, targets = {},
  jokers = { { 'j_joker' } } }
add { key = 'c_ankh', name = "ankh_three", seq = "ankh", hand = H5, targets = {}, jokers = WHEEL_J }
add { key = 'c_ankh', name = "ankh_eternal_survives", seq = "ankh", hand = H5, targets = {},
  jokers = { { 'j_joker' }, { 'j_greedy_joker', nil, true }, { 'j_lusty_joker' } } }
add { key = 'c_ankh', name = "ankh_editions", seq = "ankh", hand = H5, targets = {},
  jokers = { { 'j_joker', 'negative' }, { 'j_greedy_joker', 'foil' }, { 'j_lusty_joker' } } }
add { key = 'c_ankh', name = "ankh_no_jokers", hand = H5, targets = {}, jokers = {}, can_only = true }
add { key = 'c_ankh', name = "ankh_full_blocked", hand = H5, targets = {},
  jokers = { { 'j_joker' }, { 'j_greedy_joker' }, { 'j_lusty_joker' }, { 'j_wrathful_joker' }, { 'j_gluttenous_joker' } },
  can_only = true }

-- Cryptid -------------------------------------------------------------------------
add { key = 'c_cryptid', name = "cryptid_plain", hand = H5, targets = { 2 } }
add { key = 'c_cryptid', name = "cryptid_modded",
  hand = { "H_9:m_lucky:e_polychrome:Red", "S_5", "C_K", "D_3", "H_A" }, targets = { 1 } }
add { key = 'c_cryptid', name = "cryptid_stone",
  hand = { "H_9:m_stone", "S_5", "C_K", "D_3", "H_A" }, targets = { 1 } }
add { key = 'c_cryptid', name = "cryptid_none", hand = H5, targets = {}, can_only = true }
add { key = 'c_cryptid', name = "cryptid_two", hand = H5, targets = { 1, 2 }, can_only = true }

-- ---------------------------------------------------------------------------
-- Runner
-- ---------------------------------------------------------------------------

local emitted, prev_seq = 0, nil
for ci, case in ipairs(CASES) do
  local seq = case.seq or ("solo_" .. ci)

  -- Rebuild scene. Everything crafted/created this case has sort_id above
  -- this floor; real deck cards (possible auto-redraw) sit below it.
  local sort_floor = G.sort_id or 0
  clear_card_area(G.consumeables)
  craft_jokers(case.jokers)
  craft_hand(case.hand)
  local fillers = case.fillers or 0
  for _ = 1, fillers do add_joker('c_pluto', nil, true) end
  local used = add_joker(case.key, nil, true)
  if not used then fatal("could not craft", case.key) end

  local ok, err = D.pump()
  if not ok then fatal("pump after craft [", case.name, "]:", tostring(err)) end

  -- Verify visual order == sort_id order (Death's T.x assumption).
  for i = 2, #G.hand.cards do
    if G.hand.cards[i].sort_id <= G.hand.cards[i - 1].sort_id then
      fatal("hand order scrambled [", case.name, "]")
    end
  end
  if #G.hand.cards ~= #case.hand then fatal("hand size mismatch [", case.name, "]") end

  -- Pin state.
  G.GAME.dollars = case.dollars or BASE_DOLLARS
  G.GAME.last_tarot_planet = case.last_tp
  G.GAME.ecto_minus = case.ecto or 1
  -- change_size accumulates in real_card_limit (cardarea.lua:94-101);
  -- reset both or Ouija/Ectoplasm deltas bleed across rows.
  G.hand.config.card_limit = BASE_HAND_LIMIT
  G.hand.config.real_card_limit = nil
  G.deck.config.card_limit = BASE_DECK_LIMIT
  pin_levels(case.levels)
  if seq ~= prev_seq then wipe_streams() end
  prev_seq = seq

  -- Make sure Card:update ran on the used card (Temperance money,
  -- Wheel/Ecto/Hex eligible lists) with the final pinned state.
  used:update(1 / 60)

  -- Highlight targets (click order).
  G.hand:unhighlight_all()
  for _, t in ipairs(case.targets) do
    if not G.hand.cards[t] then fatal("bad target [", case.name, "]") end
    G.hand:add_to_highlighted(G.hand.cards[t])
  end

  -- skip_check=true: the locked/STOP_USE/play gate reads the permissive
  -- CONTROLLER stub as truthy in the harness; those gates are env-level.
  local canuse = used:can_use_consumeable(nil, true) and 1 or 0
  local blocked = used:check_use() and 1 or 0

  local hand_before = {}
  for _, c in ipairs(G.hand.cards) do hand_before[#hand_before + 1] = hand_cell(c) end
  local levels_before = levels_str()
  local jokers_before = jokers_str()
  local sell_total = joker_sell_total()
  local inputs = table.concat({
    seq, case.name, case.key,
    #hand_before > 0 and table.concat(hand_before, ";") or "~",
    levels_before,
    #case.targets > 0 and table.concat(case.targets, ",") or "-",
    jokers_before,
    tostring(G.GAME.dollars),
    tostring(fillers),
    case.last_tp or "-",
    tostring(G.GAME.ecto_minus),
    tostring(sell_total),
    used_jokers_str(),
    tostring(canuse),
    tostring(blocked),
  }, "\t")

  if case.can_only then
    io.write("CAN\t", inputs, "\t-\t-\t-\t-\t-\t-\t-\t-\t-\n")
    -- Un-craft the unused consumable.
    G.hand:unhighlight_all()
    G.consumeables:remove_card(used)
    used:remove()
    compact_registry()
  else
    if canuse ~= 1 then fatal("USE case not legal [", case.name, "]") end
    if blocked ~= 0 then fatal("USE case blocked [", case.name, "]") end
    local before_dollars = G.GAME.dollars
    local before_hand_limit = G.hand.config.card_limit
    local before_deck_limit = G.deck.config.card_limit
    G.FUNCS.use_card({ config = { ref_table = used } })
    ok, err = D.pump()
    if not ok then fatal("pump after use [", case.name, "]:", tostring(err)) end
    io.write("USE\t", inputs, "\t", table.concat({
      hand_str(sort_floor),
      levels_str(),
      tostring(G.GAME.dollars - before_dollars),
      consumables_str(),
      jokers_str(),
      tostring(G.hand.config.card_limit - before_hand_limit),
      tostring(G.deck.config.card_limit - before_deck_limit),
      tostring(G.GAME.ecto_minus or 1),
      G.GAME.last_tarot_planet or "-",
    }, "\t"), "\n")
  end
  emitted = emitted + 1
end

io.flush()
io.stderr:write("emitted ", emitted, " consumable fixtures\n")
