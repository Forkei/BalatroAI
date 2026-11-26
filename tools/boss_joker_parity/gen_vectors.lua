-- Boss x multi-joker scoring parity fixtures. Drives the REAL evaluate_play
-- in the headless oracle with a FORCED, ACTIVE boss blind (via Blind:set_blind
-- so the real per-boss set_blind / debuff_card / modify_hand / debuff_hand
-- logic runs), a crafted multi-joker stack (add_to_deck + emplace), and a
-- crafted hand, then records the exact scored chips (floor(chips*mult)) plus
-- the hand type. Neither boss_parity (<=2 jokers) nor joker_parity (no boss)
-- covers this interaction.
--
-- Run from tools/headless_oracle:
--   luajit ../boss_joker_parity/gen_vectors.lua > ../../engine/tests/fixtures/boss_joker_vectors.tsv
--
-- Optional: `luajit ... --trace` also emits, on stderr, the intermediate
-- (chips,mult) progression captured from update_hand_text at every scoring
-- effect (for bisecting an engine divergence).
--
-- Row format (TSV):
--   BJ <id> <boss_key> <jokers|-> <cards> <play_n> <lvl_hand|-> <lvl>
--      <played_hand|-> <played> <most_played> <hand> <score>
-- cards: comma-joined specs, "H_A" (base) or "H_6:m_gold" (enhanced).
-- jokers: '+'-joined center keys, '-' when empty.

local TRACE = false
for _, a in ipairs(arg or {}) do if a == '--trace' then TRACE = true end end

local D = dofile("driver.lua")

local function fatal(...)
  io.stderr:write(...); io.stderr:write("\n"); os.exit(1)
end

assert(D.new_run("TESTSEED"))
assert(D.select_blind())            -- Small blind, state SELECTING_HAND

-- Base pseudorandom snapshot taken right after new_run+select_blind, exactly
-- like joker_parity: the Rust replay uses a fresh BalatroRng::new("TESTSEED"),
-- so streams must start here and the sweep avoids RNG-consuming effects
-- (lucky/glass/misprint/business/space) to keep scoring deterministic.
local BASE = { pr = {}, chips = G.GAME.chips, dollars = G.GAME.dollars }
for k, v in pairs(G.GAME.pseudorandom) do BASE.pr[k] = v end

local function restore_base()
  for k in pairs(G.GAME.pseudorandom) do G.GAME.pseudorandom[k] = nil end
  for k, v in pairs(BASE.pr) do G.GAME.pseudorandom[k] = v end
  G.GAME.chips = BASE.chips
  G.GAME.dollars = BASE.dollars
end

-- Intermediate (chips,mult) trace via the (noop) update_hand_text: real
-- evaluate_play calls it after every effect with the running totals.
local trace_log = {}
_G.update_hand_text = function(_cfg, vals)
  if vals and (vals.chips or vals.mult) then
    trace_log[#trace_log + 1] = { c = vals.chips, m = vals.mult }
  end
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

local function clear_jokers()
  for i = #G.jokers.cards, 1, -1 do
    local c = G.jokers.cards[i]
    G.jokers:remove_card(c)
    c:remove()
  end
  compact_registry()
end

-- Card spec: "key[:enh[:edition[:seal]]]" — fields absent or "-" mean none.
--   enh: m_bonus/m_mult/m_steel/m_stone/... ; edition: e_foil/e_holo/
--   e_polychrome ; seal: Red/Gold/Blue/Purple.
local ED_KEY = { e_foil = 'foil', e_holo = 'holo', e_polychrome = 'polychrome',
  e_negative = 'negative' }
local function craft_hand(specs)
  clear_areas()
  for _, spec in ipairs(specs) do
    local p = {}
    for field in (spec .. ":"):gmatch("([^:]*):") do p[#p + 1] = field end
    local key = p[1]
    local enh = (p[2] and p[2] ~= '' and p[2] ~= '-') and p[2] or 'c_base'
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[key], G.P_CENTERS[enh],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    G.hand:emplace(card)
    if p[3] and p[3] ~= '' and p[3] ~= '-' then
      card:set_edition({ [ED_KEY[p[3]]] = true }, true, true)
    end
    if p[4] and p[4] ~= '' and p[4] ~= '-' then
      card:set_seal(p[4], true, true)
    end
    -- Apply the active boss debuff to the crafted card (set_blind already ran
    -- over the real playing_cards; crafted cards are new).
    G.GAME.blind:debuff_card(card)
  end
end

-- Joker spec: "key[@edition]" (edition: foil/holo/polychrome/negative).
local function add_joker(spec)
  local key, ed = spec:match("^([^@]+)@?(.*)$")
  if not G.P_CENTERS[key] then fatal("unknown joker key ", key) end
  local card = Card(G.jokers.T.x, G.jokers.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.jokers:emplace(card)
  if ed and ed ~= '' then card:set_edition({ [ed] = true }, true, true) end
end

local HAND_ORDER = { "Flush Five", "Flush House", "Five of a Kind",
  "Straight Flush", "Four of a Kind", "Full House", "Flush", "Straight",
  "Three of a Kind", "Two Pair", "Pair", "High Card" }

-- One scenario: activate boss, craft jokers+hand, optional level/played/most,
-- play the first play_n cards, record score.
local function run_scenario(sc)
  restore_base()
  clear_jokers()

  -- Re-init the current blind AS the requested boss (real set_blind logic).
  G.GAME.blind:set_blind(G.P_BLINDS[sc.boss])
  local ok, err = D.pump()
  if not ok then fatal("set_blind pump [", sc.boss, "]: ", tostring(err)) end
  G.GAME.blind.disabled = false
  G.GAME.blind.chips = 1e12                 -- never win mid-scenario

  for _, k in ipairs(sc.jokers or {}) do add_joker(k) end
  local jok, jerr = D.pump()
  if not jok then fatal("add_jokers pump: ", tostring(jerr)) end

  craft_hand(sc.cards)

  -- Reset all hand levels to a clean level-1 baseline, then apply overrides
  -- (the blind carries over state between scenarios).
  for _, name in ipairs(HAND_ORDER) do
    local h = G.GAME.hands[name]
    if h.level > 1 then level_up_hand(G.deck.cards[1], name, true, 1 - h.level) end
    h.played = 0
    h.played_this_round = 0
  end
  if sc.lvl then
    level_up_hand(G.deck.cards[1], sc.lvl[1], true, sc.lvl[2] - 1)
  end
  if sc.played then
    G.GAME.hands[sc.played[1]].played = sc.played[2]
  end
  G.GAME.current_round.most_played_poker_hand = sc.most_played or "High Card"

  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
  G.GAME.current_round.hands_played = 0

  trace_log = {}
  G.hand:unhighlight_all()
  for i = 1, sc.play do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before = G.GAME.chips
  G.FUNCS.play_cards_from_highlighted()
  local pok, perr = D.pump()
  if not pok then fatal("play [", sc.id, "]: ", tostring(perr)) end
  local score = G.GAME.chips - before

  local jstr = (#(sc.jokers or {}) > 0) and table.concat(sc.jokers, "+") or "-"
  io.write(table.concat({
    "BJ", sc.id, sc.boss, jstr, table.concat(sc.cards, ","), sc.play,
    sc.lvl and sc.lvl[1] or "-", sc.lvl and sc.lvl[2] or 1,
    sc.played and sc.played[1] or "-", sc.played and sc.played[2] or 0,
    sc.most_played or "High Card",
    G.GAME.last_hand_played, string.format("%.0f", score),
  }, "\t") .. "\n")

  if TRACE then
    local parts = {}
    for _, e in ipairs(trace_log) do
      parts[#parts + 1] = string.format("(c=%s,m=%s)",
        e.c and string.format("%.0f", e.c) or "-",
        e.m and string.format("%.2f", e.m) or "-")
    end
    io.stderr:write("TRACE ", sc.id, " ", sc.boss, " ", jstr, ": ",
      table.concat(parts, " "), "\n")
  end
end

----------------------------------------------------------------------------
-- Scenario matrix.
----------------------------------------------------------------------------
-- Joker-stack shapes (deterministic; no RNG-consuming jokers):
local STACKS = {
  xmult   = { "j_joker", "j_trio", "j_photograph", "j_abstract", "j_supernova" },
  addmult = { "j_joker", "j_jolly", "j_zany", "j_mad", "j_abstract" },
  percard = { "j_scholar", "j_walkie_talkie", "j_odd_todd", "j_even_steven", "j_scary_face" },
  chips   = { "j_sly", "j_banner", "j_odd_todd", "j_scholar", "j_supernova" },
  mixed5  = { "j_supernova", "j_hallucination", "j_scholar", "j_abstract", "j_sly" },
  small2  = { "j_scholar", "j_trio" },
}

-- Hands that trigger the above (aces for Scholar, trips for Trio, etc.):
local HANDS = {
  trips_A    = { cards = { "H_A", "S_A", "C_A", "D_3", "H_2" }, play = 3 },
  trips_A5   = { cards = { "H_A", "S_A", "C_A", "D_9", "H_9" }, play = 5 },
  two_pair_A = { cards = { "H_A", "S_A", "C_K", "D_K", "H_2" }, play = 5 },
  two_pair   = { cards = { "H_8", "S_8", "C_2", "D_2", "H_Q" }, play = 5 },
  flush_A    = { cards = { "H_A", "H_9", "H_7", "H_4", "H_2" }, play = 5 },
  full_house = { cards = { "H_A", "S_A", "C_A", "D_9", "H_9" }, play = 5 },
  faces      = { cards = { "H_K", "S_Q", "C_J", "D_3", "H_2" }, play = 3 },
  odds       = { cards = { "H_3", "S_5", "C_7", "D_9", "H_A" }, play = 5 },
}

local BOSSES = {
  "bl_house", "bl_flint", "bl_wall", "bl_needle", "bl_psychic", "bl_eye",
  "bl_window", "bl_club", "bl_goad", "bl_head", "bl_plant", "bl_pillar",
  "bl_mark", "bl_serpent", "bl_manacle",
}

local SCENARIOS = {}
local function add(sc) SCENARIOS[#SCENARIOS + 1] = sc end

-- Broad sweep: every boss x every stack, on a representative hand.
local id = 0
for _, boss in ipairs(BOSSES) do
  for shape, stack in pairs(STACKS) do
    -- pick a hand that lets the stack fire
    local hkey = (shape == "xmult" or shape == "small2") and "trips_A5"
      or (shape == "addmult") and "two_pair_A"
      or (shape == "percard") and "odds"
      or (shape == "chips") and "two_pair_A"
      or "trips_A5"
    local h = HANDS[hkey]
    id = id + 1
    add({ id = id, boss = boss, jokers = stack, cards = h.cards, play = h.play })
  end
end

-- Deeper: the mixed5 stack across MANY hands per boss (the House/Flint repro
-- shape) for a few key bosses.
for _, boss in ipairs({ "bl_house", "bl_flint", "bl_wall", "bl_psychic", "bl_eye" }) do
  for _, hkey in ipairs({ "trips_A", "trips_A5", "two_pair_A", "two_pair",
    "flush_A", "full_house", "faces", "odds" }) do
    local h = HANDS[hkey]
    id = id + 1
    add({ id = id, boss = boss, jokers = STACKS.mixed5,
      cards = h.cards, play = h.play })
  end
end

-- Level / played / most-played variations (Flint halving x level; Supernova).
for _, lvl in ipairs({ 1, 2, 3, 4 }) do
  id = id + 1
  add({ id = id, boss = "bl_flint", jokers = STACKS.mixed5,
    cards = HANDS.two_pair_A.cards, play = 5,
    lvl = { "Two Pair", lvl }, played = { "Two Pair", 2 } })
  id = id + 1
  add({ id = id, boss = "bl_house", jokers = STACKS.mixed5,
    cards = HANDS.trips_A.cards, play = 3,
    lvl = { "Three of a Kind", lvl }, played = { "Three of a Kind", 2 } })
end

-- The known-divergence repros (task header): The House trips-A + mixed5;
-- The Flint two-pair + [supernova,scholar,abstract,trio], across levels.
for _, lvl in ipairs({ 1, 2, 3 }) do
  for p = 1, 4 do
    id = id + 1
    add({ id = id, boss = "bl_house", jokers = STACKS.mixed5,
      cards = HANDS.trips_A.cards, play = 3,
      lvl = { "Three of a Kind", lvl }, played = { "Three of a Kind", p } })
    id = id + 1
    add({ id = id, boss = "bl_flint",
      jokers = { "j_supernova", "j_scholar", "j_abstract", "j_trio" },
      cards = HANDS.two_pair_A.cards, play = 5,
      lvl = { "Two Pair", lvl }, played = { "Two Pair", p } })
  end
end

-- Joker editions (the report's explicit suspect: "joker mult_mod /
-- x_mult_mod / edition effects") x boss, incl. The Flint modify_hand and the
-- suit/face debuff bosses. Foil (+50 chips) / Holo (+10 mult) apply pre
-- joker_main; Polychrome (x1.5 mult) applies AFTER joker-on-joker.
for _, boss in ipairs({ "bl_flint", "bl_house", "bl_wall", "bl_head", "bl_club" }) do
  id = id + 1
  add({ id = id, boss = boss,
    jokers = { "j_scholar@polychrome", "j_abstract", "j_joker@foil",
      "j_supernova", "j_trio@holo" },
    cards = { "H_A", "S_A", "C_A", "D_9", "H_9" }, play = 5 })
  id = id + 1
  add({ id = id, boss = boss,
    jokers = { "j_joker@polychrome", "j_joker@polychrome", "j_abstract@holo",
      "j_scholar@foil", "j_supernova" },
    cards = { "H_A", "S_A", "C_K", "D_K", "H_2" }, play = 5 })
end

-- Card editions + seals + enhancements x boss (Foil card +50 chips, Holo +10,
-- Polychrome x1.5; Red seal repeats a scoring card; Bonus +30, Mult +4).
for _, boss in ipairs({ "bl_flint", "bl_house", "bl_head", "bl_club", "bl_plant" }) do
  id = id + 1
  add({ id = id, boss = boss, jokers = STACKS.mixed5,
    cards = { "H_A:-:e_foil", "S_A:-:-:Red", "C_A:-:e_polychrome",
      "D_9:m_bonus", "H_9:m_mult" }, play = 5 })
  id = id + 1
  add({ id = id, boss = boss, jokers = STACKS.xmult,
    cards = { "H_K:-:e_holo", "S_K:-:e_polychrome", "C_2", "D_2:-:-:Red",
      "H_5" }, play = 5 })
end

-- Held Steel cards (x1.5 mult while held) under a boss: play 2, hold 3 steels.
for _, boss in ipairs({ "bl_flint", "bl_house", "bl_head", "bl_manacle" }) do
  id = id + 1
  add({ id = id, boss = boss, jokers = STACKS.mixed5,
    cards = { "H_A", "S_A", "C_K:m_steel", "D_K:m_steel", "H_Q:m_steel" },
    play = 2 })
end

-- Broad solo-joker x boss sweep: every deterministic (RNG-free, self-
-- contained) joker played SOLO under The Flint (modify_hand), The House
-- (no scoring effect — isolates any boss-path regression), and The Head
-- (debuffs hearts — exercises the per-card debuff skip against the joker's
-- individual/repetition effects). A joker that scores correctly with no boss
-- (its own joker_parity wave) but diverges here is a boss-interaction bug.
local SOLO = {
  "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll", "j_sly",
  "j_wily", "j_clever", "j_devious", "j_half", "j_abstract", "j_supernova",
  "j_even_steven", "j_odd_todd", "j_scary_face", "j_smiley", "j_wrathful_joker",
  "j_lusty_joker", "j_greedy_joker", "j_gluttenous_joker", "j_fibonacci",
  "j_scholar", "j_walkie_talkie", "j_banner", "j_mystic_summit", "j_baron",
  "j_photograph", "j_hack", "j_sock_and_buskin", "j_flower_pot",
  "j_seeing_double", "j_duo", "j_trio", "j_family", "j_order", "j_tribe",
  "j_triboulet", "j_raised_fist", "j_faceless", "j_square", "j_smeared",
  "j_four_fingers", "j_pareidolia", "j_splash", "j_hiker",
  "j_blackboard", "j_baseball", "j_swashbuckler",
}
-- NOTE: j_ancient (reset_ancient_card suit) and j_stencil (empty joker
-- slots) read run-state globals (ancient_suit / joker_slots) that this
-- self-contained harness does not plumb — they are validated by their own
-- joker_parity waves and end-to-end by boss_parity, so are excluded here.
-- P: full house (aces+kings, mixed suits incl. hearts). Q: heart straight
-- flush with faces (fully debuffed by The Head — every scoring card skipped).
local SOLO_HANDS = {
  { id = "P", cards = { "H_A", "S_A", "C_A", "D_K", "H_K" }, play = 5 },
  { id = "Q", cards = { "H_T", "H_J", "H_Q", "H_K", "H_A" }, play = 5 },
}
-- Bosses: Flint (modify_hand), House (no scoring effect), and all four
-- suit-debuff bosses (Head=hearts, Window=diamonds, Goad=spades, Club=clubs)
-- so the Smeared colour-group widening is exercised for BOTH the red and the
-- black group.
for _, boss in ipairs({ "bl_flint", "bl_house", "bl_head", "bl_window",
  "bl_goad", "bl_club" }) do
  for _, jk in ipairs(SOLO) do
    for _, h in ipairs(SOLO_HANDS) do
      id = id + 1
      add({ id = id, boss = boss, jokers = { jk }, cards = h.cards, play = h.play })
    end
  end
end

for _, sc in ipairs(SCENARIOS) do run_scenario(sc) end
io.flush()
io.stderr:write("boss x joker parity: ", #SCENARIOS, " scenarios\n")
