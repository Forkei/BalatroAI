-- Huge-number scoring vectors: the REAL evaluate_play / end_round / cash_out run
-- under the headless oracle on boards whose chips, mult and chips*mult sweep
-- 1e15 .. 1e300, overflow to inf and produce NaN (inf*0). Every scenario is a
-- fresh real run (D.new_run, so the Plasma Deck's real Back:apply_to_run and
-- final_scoring_step are used); state is injected with the same setters the
-- game itself writes (G.GAME.hands[h].chips/mult, ability.x_mult / mult /
-- extra.chips of the scaling jokers, G.GAME.chips / dollars / blind.chips).
--
-- Row (TSV), inputs as %.17g (exact round trip) / "inf" / "nan", outputs as f64 bits:
--   HS id name deck jokers cards play levels consumables observatory blind
--      chips0 dollars0 hands_left
--      | hand hand_chips mult chips_after dollars_after state1 dollars_cash state2
--   jokers: '+'-joined key[@edition][#x=V,m=V,c=V] in slot order
--           (x = ability.x_mult, m = ability.mult, c = ability.extra.chips)
--   cards: comma-joined 8 specs "H_9[:enh[:edition[:seal]]]"; the first `play` are played
--   levels: '|'-joined Hand=chips:mult overrides of G.GAME.hands (or '-')
--   hand_chips / mult: the last numeric chips / mult handed to update_hand_text
--     before the round-total update (i.e. after the Plasma balance step)
--   chips_after / dollars_after: G.GAME.chips / dollars right after the play settles
--   state1: SELECTING_HAND / ROUND_EVAL / GAME_OVER after the play
--   dollars_cash / state2: after the real cash_out when state1 == ROUND_EVAL ('-' otherwise)
--
-- Run from tools/headless_oracle, once per group (a fresh process each, the
-- mutated blind leaves the queues non-quiescent):
--   BALATRO_SRC=.../vendor/balatro_src/ luajit ../deep_parity/gen_scoring.lua [nojit] <group>
-- tools/deep_parity/gen_scoring.sh concatenates the groups into
-- engine/tests/fixtures/deep_scoring_vectors.tsv.

local ai = 1
if arg and arg[ai] == "nojit" then jit.off(); ai = ai + 1 end
local GROUP = arg[ai]
local ffi = require("ffi")
local inf, nan = math.huge, 0 / 0

local function bits(x)
  local d = ffi.new("double[1]", x)
  local u = ffi.cast("uint32_t*", d)
  return string.format("%08x%08x", u[1], u[0])
end
local function ser(x)
  if x ~= x then return "nan" end
  if x == inf then return "inf" end
  if x == -inf then return "-inf" end
  return (string.format("%.17g", x):gsub("e%+", "e"))
end

local D = dofile("driver.lua")

-- capture update_hand_text (a no-op stub in the harness)
local LOG = {}
update_hand_text = function(cfg, vals)
  if type(vals) == "table" then
    local e = {}
    if type(vals.chips) == "number" then e.chips = vals.chips end
    if type(vals.mult) == "number" then e.mult = vals.mult end
    if vals.chip_total ~= nil then e.total = true end
    LOG[#LOG + 1] = e
  end
end

local function state_name()
  for k, v in pairs(G.STATES) do if v == G.STATE then return k end end
  return tostring(G.STATE)
end

local ED_KEY = { e_foil = 'foil', e_holo = 'holo', e_polychrome = 'polychrome', e_negative = 'negative' }

local function clear_play_area()
  for _, area in ipairs({ G.hand, G.play, G.discard }) do
    for i = #area.cards, 1, -1 do
      local c = area.cards[i]
      area:remove_card(c)
      c:remove()
    end
  end
  for i = #G.playing_cards, 1, -1 do
    if G.playing_cards[i].REMOVED then table.remove(G.playing_cards, i) end
  end
end

local function craft_hand(specs)
  clear_play_area()
  for _, spec in ipairs(specs) do
    local p = {}
    for field in (spec .. ":"):gmatch("([^:]*):") do p[#p + 1] = field end
    local enh = (p[2] and p[2] ~= '' and p[2] ~= '-') and p[2] or 'c_base'
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[p[1]], G.P_CENTERS[enh],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    G.hand:emplace(card)
    if p[3] and p[3] ~= '' and p[3] ~= '-' then card:set_edition({ [ED_KEY[p[3]]] = true }, true, true) end
    if p[4] and p[4] ~= '' and p[4] ~= '-' then card:set_seal(p[4], true, true) end
    if p[5] == 'debuff' then card:set_debuff(true) end
  end
end

local function add_joker_spec(spec)
  local base, ov = spec:match("^([^#]*)#?(.*)$")
  local key, ed = base:match("^([^@]+)@?(.*)$")
  assert(G.P_CENTERS[key], "unknown joker " .. key)
  local card = Card(G.jokers.T.x, G.jokers.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.jokers:emplace(card)
  if ed ~= '' then card:set_edition({ [ed] = true }, true, true) end
  for k, v in ov:gmatch("(%a+)=([^,]+)") do
    local num = (v == "inf") and inf or tonumber(v)
    if k == "x" then card.ability.x_mult = num
    elseif k == "m" then card.ability.mult = num
    elseif k == "c" then card.ability.extra.chips = num
    else error("bad override " .. k) end
  end
end

local function add_consumable_spec(key)
  local card = Card(G.consumeables.T.x, G.consumeables.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.consumeables:emplace(card)
end

local out = io.stdout
local N = 0

local function scenario(sc)
  N = N + 1
  sc.id = N
  local deck = sc.deck or "b_red"
  assert(D.new_run("DEEPSCORE", { stake = 1, deck = deck }))
  assert(D.select_blind())
  local blind = sc.blind or 1e300
  local chips0 = sc.chips0 or 0
  local dollars0 = sc.dollars0 or 4
  local hands_left = sc.hands_left or 4
  G.GAME.blind.chips = blind
  G.GAME.blind.disabled = false
  G.GAME.chips = chips0
  G.GAME.dollars = dollars0
  G.GAME.current_round.hands_left = hands_left
  G.GAME.current_round.discards_left = 4
  G.GAME.used_vouchers.v_observatory = sc.observatory and true or nil
  local lv = {}
  for name, v in pairs(sc.levels or {}) do
    G.GAME.hands[name].chips = v[1]
    G.GAME.hands[name].mult = v[2]
    lv[#lv + 1] = name .. "=" .. ser(v[1]) .. ":" .. ser(v[2])
  end
  table.sort(lv)
  for _, j in ipairs(sc.jokers or {}) do add_joker_spec(j) end
  -- a consumable spec "key@pos" is USED on hand card `pos` (1-based) after the hand is crafted
  -- (Cryptid: two copies emplaced past the hand limit); plain "key" just sits in the slots
  local to_use = {}
  for _, c in ipairs(sc.consumables or {}) do
    local key, pos = c:match("^([^@]+)@(%d+)$")
    if key then to_use[#to_use + 1] = { key = key, pos = tonumber(pos) } else add_consumable_spec(c) end
  end
  assert(D.pump())
  craft_hand(sc.cards)
  G.hand:unhighlight_all()
  for _, u in ipairs(to_use) do
    add_consumable_spec(u.key)
    local cons = G.consumeables.cards[#G.consumeables.cards]
    G.hand:unhighlight_all()
    G.hand:add_to_highlighted(G.hand.cards[u.pos])
    G.FUNCS.use_card({ config = { ref_table = cons } })
    local ok_u, err_u = D.pump(sc.frames or 600)
    if not ok_u then error("scenario " .. N .. " [" .. sc.name .. "] use " .. u.key .. ": " .. tostring(err_u)) end
    G.hand:unhighlight_all()
  end
  for i = 1, sc.play do G.hand:add_to_highlighted(G.hand.cards[i]) end
  LOG = {}
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump(sc.frames or 600)
  if not ok then error("scenario " .. N .. " [" .. sc.name .. "]: " .. tostring(err)) end
  local hc, mu
  for _, e in ipairs(LOG) do
    if e.total then break end
    if e.chips then hc = e.chips end
    if e.mult then mu = e.mult end
  end
  local state1 = state_name()
  local chips_after, dollars_after = bits(G.GAME.chips), bits(G.GAME.dollars)
  local last_hand = G.GAME.last_hand_played
  local dollars_cash, state2 = "-", "-"
  if G.STATE == G.STATES.ROUND_EVAL then
    assert(D.cash_out())
    dollars_cash = bits(G.GAME.dollars)
    state2 = state_name()
  end
  out:write(table.concat({
    "HS", N, sc.name, deck, table.concat(sc.jokers or {}, "+"), table.concat(sc.cards, ","),
    sc.play, #lv > 0 and table.concat(lv, "|") or "-",
    #(sc.consumables or {}) > 0 and table.concat(sc.consumables, "+") or "-",
    sc.observatory and 1 or 0, ser(blind), ser(chips0), ser(dollars0), hands_left,
    last_hand, hc and bits(hc) or "-", mu and bits(mu) or "-",
    chips_after, dollars_after, state1, dollars_cash, state2,
  }, "\t") .. "\n")
end

----------------------------------------------------------------------------
-- Hands (8 cards, no RNG-dependent enhancement: no Glass / Lucky / Wheel).
----------------------------------------------------------------------------
local PAIR8 = { "H_9", "S_9", "H_5", "S_2", "C_7", "D_3", "C_4", "D_J" }
local HIGH8 = { "H_A", "S_9", "H_5", "S_2", "C_7", "D_3", "C_4", "D_J" }
local FLUSH8 = { "H_2", "H_5", "H_9", "H_J", "H_K", "S_3", "C_4", "D_6" }
local THREE8 = { "H_8", "S_8", "C_8", "D_3", "H_2", "S_5", "C_J", "D_K" }
local HIGH8D = { "H_A:-:-:-:debuff", "S_9", "H_5", "S_2", "C_7", "D_3", "C_4", "D_J" }
local STEELHELD = { "H_9", "S_9", "H_5", "S_2", "C_K:m_steel", "D_K:m_steel", "C_4", "D_J" }
local REDSEAL = { "H_K:-:-:Red", "S_K", "H_5", "S_2", "C_7", "D_3", "C_4", "D_J" }
local POLY = { "H_9:-:e_polychrome", "S_9:-:e_polychrome", "H_5", "S_2", "C_7", "D_3", "C_4", "D_J" }
local MULTCARDS = { "H_9:m_mult", "S_9:m_mult", "H_5:m_bonus", "S_2", "C_7:m_stone", "D_3", "C_4", "D_J" }

-- Hand-level magnitudes pushed far past anything a run reaches (chips, mult).
local LEVELS = {
  { 1e15, 1e15 }, { 1e30, 1e30 }, { 1e50, 1e50 }, { 1e100, 1e100 }, { 1e150, 1e150 },
  { 1e154, 1e154 }, { 1e155, 1e155 }, { 1e200, 1e2 }, { 1e300, 1e2 }, { 1e300, 1e10 },
  { 1.7e308, 1 }, { 1.7e308, 2 }, { 2, 1.7e308 }, { 1e308, 1e308 }, { 9007199254740993, 3 },
  { 0, 1e300 }, { 0, 1e308 }, { 1, 1e-300 },
}

if GROUP == "levels" or GROUP == "levels_plasma" then
  local deck = (GROUP == "levels_plasma") and "b_plasma" or "b_red"
  for _, lv in ipairs(LEVELS) do
    scenario({ name = "lvl_pair", deck = deck, cards = PAIR8, play = 2, levels = { Pair = lv }, blind = 1e300 })
    scenario({ name = "lvl_pair_win", deck = deck, cards = PAIR8, play = 2, levels = { Pair = lv }, blind = 300 })
    scenario({ name = "lvl_pair_over", deck = deck, cards = PAIR8, play = 2, levels = { Pair = lv },
      blind = 1e300, hands_left = 1 })
  end
  scenario({ name = "lvl_high_zero", deck = deck, cards = HIGH8, play = 1,
    levels = { ["High Card"] = { 0, 1e308 } }, blind = 300 })
  scenario({ name = "lvl_high_inf", deck = deck, cards = HIGH8, play = 1,
    levels = { ["High Card"] = { 0, 1e308 } }, blind = 1e300, jokers = { "j_hologram#x=1e10" } })
end

if GROUP == "xmult" or GROUP == "xmult_plasma" then
  local deck = (GROUP == "xmult_plasma") and "b_plasma" or "b_red"
  -- stacked x_mult scaling jokers (state set to V each): V^n * mult, overflow near V^n ~ 1e308
  for _, v in ipairs({ 1e5, 1e15, 1e30, 1e60, 1e75, 1e100, 1e154, 1e200, 1e300 }) do
    for _, n in ipairs({ 1, 2, 3, 5 }) do
      local js = {}
      local keys = { "j_hologram", "j_vampire", "j_lucky_cat", "j_obelisk", "j_constellation" }
      for i = 1, n do js[i] = keys[i] .. "#x=" .. ser(v) end
      scenario({ name = "xm_stack", deck = deck, jokers = js, cards = PAIR8, play = 2, blind = 1e300 })
    end
  end
  -- + mult / + chips state beside the xmult
  scenario({ name = "xm_mixed", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
    jokers = { "j_green_joker#m=1e300", "j_square#c=1e300", "j_hologram#x=1e5" } })
  scenario({ name = "xm_mixed2", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
    jokers = { "j_square#c=1.7e308", "j_runner#c=1.7e308", "j_joker" } })
  scenario({ name = "xm_chips_inf", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
    levels = { Pair = { 1.7e308, 2 } }, jokers = { "j_square#c=1.7e308", "j_runner#c=1.7e308" } })
  scenario({ name = "xm_inf_times_zero", deck = deck, cards = HIGH8, play = 1, blind = 300,
    levels = { ["High Card"] = { 0, 1 } }, jokers = { "j_hologram#x=1e300", "j_vampire#x=1e300" } })
  -- a debuffed card scores 0 chips; High Card at level 0 (The Arm) has 0 chips: chips = 0, mult = inf -> 0*inf = NaN
  for _, hl in ipairs({ 1, 4 }) do
    scenario({ name = "xm_nan_debuffed", deck = deck, cards = HIGH8D, play = 1, blind = 300, hands_left = hl,
      levels = { ["High Card"] = { 0, 1 } }, jokers = { "j_hologram#x=1e300", "j_vampire#x=1e300" } })
    scenario({ name = "xm_nan_chips_inf", deck = deck, cards = HIGH8D, play = 1, blind = 1e300, hands_left = hl,
      levels = { ["High Card"] = { 0, 1e308 } }, jokers = { "j_hologram#x=10", "j_vampire#x=10" } })
    scenario({ name = "xm_nan_prior_chips", deck = deck, cards = HIGH8D, play = 1, blind = 300, hands_left = hl,
      chips0 = 5, levels = { ["High Card"] = { 0, 1 } }, jokers = { "j_hologram#x=1e300", "j_vampire#x=1e300" } })
    scenario({ name = "xm_nan_dollar", deck = deck, cards = HIGH8D, play = 1, blind = 300, hands_left = hl,
      levels = { ["High Card"] = { 0, 1 } }, jokers = { "j_hologram#x=1e300", "j_vampire#x=1e300", "j_golden" } })
  end
  scenario({ name = "xm_inf_times_zero2", deck = deck, cards = PAIR8, play = 2, blind = 300,
    levels = { Pair = { 0, 1 } }, jokers = { "j_hologram#x=1e300", "j_vampire#x=1e300", "j_lucky_cat#x=1e300" } })
  -- Stone card held? chips stay >= 0; High Card level 0 has 0 chips and the card adds its rank
  -- edition multipliers
  scenario({ name = "xm_poly_inf", deck = deck, cards = POLY, play = 2, blind = 300,
    jokers = { "j_hologram#x=1e300", "j_vampire#x=1e300", "j_joker@polychrome", "j_cavendish@polychrome" } })
  scenario({ name = "xm_neg_edition", deck = deck, cards = PAIR8, play = 2, blind = 300,
    jokers = { "j_hologram@negative#x=1e150", "j_vampire@polychrome#x=1e150" } })
  scenario({ name = "xm_foil_holo", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
    jokers = { "j_square@foil#c=1e300", "j_green_joker@holo#m=1e300", "j_hologram#x=1e150" } })
end

if GROUP == "copy" or GROUP == "copy_plasma" then
  local deck = (GROUP == "copy_plasma") and "b_plasma" or "b_red"
  for _, v in ipairs({ 1e30, 1e100, 1e154, 1e200 }) do
    local x = ser(v)
    -- Blueprint copies its right neighbour; Brainstorm the leftmost; chains of copies
    scenario({ name = "cp_bp", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
      jokers = { "j_blueprint", "j_hologram#x=" .. x } })
    scenario({ name = "cp_bp_chain", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
      jokers = { "j_blueprint", "j_blueprint", "j_hologram#x=" .. x } })
    scenario({ name = "cp_bs", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
      jokers = { "j_hologram#x=" .. x, "j_brainstorm", "j_blueprint" } })
    scenario({ name = "cp_bs_bp", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
      jokers = { "j_vampire#x=" .. x, "j_blueprint", "j_hologram#x=" .. x, "j_brainstorm", "j_blueprint" } })
    scenario({ name = "cp_five", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
      jokers = { "j_hologram#x=" .. x, "j_brainstorm", "j_blueprint", "j_blueprint", "j_blueprint" } })
    scenario({ name = "cp_plus", deck = deck, cards = PAIR8, play = 2, blind = 1e300,
      jokers = { "j_blueprint", "j_square#c=" .. x, "j_blueprint", "j_green_joker#m=" .. x } })
  end
end

if GROUP == "cards" or GROUP == "cards_plasma" then
  local deck = (GROUP == "cards_plasma") and "b_plasma" or "b_red"
  -- retriggers x edition / seal / held x-mult on top of huge levels
  for _, lv in ipairs({ { 1e15, 1e15 }, { 1e100, 1e100 }, { 1e150, 1e150 }, { 1e300, 1e2 } }) do
    scenario({ name = "cd_steel_held", deck = deck, cards = STEELHELD, play = 2, blind = 1e300, levels = { Pair = lv },
      jokers = { "j_mime", "j_baron" } })
    scenario({ name = "cd_redseal", deck = deck, cards = REDSEAL, play = 2, blind = 1e300, levels = { Pair = lv },
      jokers = { "j_hack", "j_sock_and_buskin", "j_hanging_chad", "j_photograph" } })
    scenario({ name = "cd_poly", deck = deck, cards = POLY, play = 2, blind = 1e300, levels = { Pair = lv },
      jokers = { "j_hack", "j_hanging_chad", "j_photograph", "j_cavendish@polychrome" } })
    scenario({ name = "cd_mult_stone", deck = deck, cards = MULTCARDS, play = 5, blind = 1e300, levels = { Pair = lv },
      jokers = { "j_hack", "j_mime" } })
    scenario({ name = "cd_flush", deck = deck, cards = FLUSH8, play = 5, blind = 1e300, levels = { Flush = lv },
      jokers = { "j_hologram#x=1e50", "j_blueprint", "j_vampire#x=1e50", "j_brainstorm" } })
    scenario({ name = "cd_three", deck = deck, cards = THREE8, play = 3, blind = 1e300, levels = { ["Three of a Kind"] = lv },
      jokers = { "j_hologram#x=1e50", "j_blueprint", "j_cavendish", "j_brainstorm" } })
  end
end

if GROUP == "obs" or GROUP == "obs_plasma" then
  local deck = (GROUP == "obs_plasma") and "b_plasma" or "b_red"
  -- Observatory: x1.5 per held matching Planet (here 2 consumable slots, 2 planets; more via slot tests below)
  for _, lv in ipairs({ { 10, 2 }, { 1e100, 1e100 }, { 1e150, 1e150 }, { 1e300, 1e2 } }) do
    scenario({ name = "ob_pair2", deck = deck, cards = PAIR8, play = 2, blind = 1e300, levels = { Pair = lv },
      observatory = true, consumables = { "c_mercury", "c_mercury" } })
    scenario({ name = "ob_other", deck = deck, cards = PAIR8, play = 2, blind = 1e300, levels = { Pair = lv },
      observatory = true, consumables = { "c_mercury", "c_venus" } })
    scenario({ name = "ob_off", deck = deck, cards = PAIR8, play = 2, blind = 1e300, levels = { Pair = lv },
      observatory = false, consumables = { "c_mercury", "c_mercury" } })
    scenario({ name = "ob_x", deck = deck, cards = PAIR8, play = 2, blind = 1e300, levels = { Pair = lv },
      observatory = true, consumables = { "c_mercury", "c_mercury" },
      jokers = { "j_hologram#x=1e100", "j_vampire#x=1e100" } })
  end
end

if GROUP == "money" or GROUP == "money_plasma" then
  local deck = (GROUP == "money_plasma") and "b_plasma" or "b_red"
  -- dollars through interest / round end at huge values; blind cleared by a huge score
  for _, d in ipairs({ 0, 4, 24, 25, 1e15, 9007199254740993, 1e300, 1.7e308, inf }) do
    scenario({ name = "mo_win", deck = deck, cards = PAIR8, play = 2, blind = 300, dollars0 = d })
    scenario({ name = "mo_win_huge", deck = deck, cards = PAIR8, play = 2, blind = 300, dollars0 = d,
      levels = { Pair = { 1e100, 1e100 } } })
    scenario({ name = "mo_gold_card", deck = deck, cards = { "H_9", "S_9", "H_5:m_gold", "S_2:m_gold", "C_7", "D_3", "C_4", "D_J" },
      play = 2, blind = 300, dollars0 = d, jokers = { "j_golden", "j_to_the_moon", "j_cloud_9" } })
  end
  -- exact-boundary round clears: chips0 + score vs blind at 2^53 and 1e300 scales
  scenario({ name = "mo_edge_eq", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e15, 2 } },
    blind = 2e15 + 36, chips0 = 0 })
  scenario({ name = "mo_edge_lt", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e15, 2 } },
    blind = 2e15 + 38, chips0 = 0 })
  scenario({ name = "mo_chips0", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1, 1 } },
    blind = 1e300, chips0 = 1e300 })
  scenario({ name = "mo_chips0_inf", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1, 1 } },
    blind = 1e300, chips0 = inf })
  scenario({ name = "mo_blind_inf", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e150, 1e150 } },
    blind = inf, hands_left = 1,
    jokers = { "j_hologram#x=1e300", "j_vampire#x=1e300" } })
  scenario({ name = "mo_blind_inf2", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 10, 2 } },
    blind = inf, hands_left = 1 })
  scenario({ name = "mo_blind_nan", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e150, 1e150 } },
    blind = nan, hands_left = 1 })
  scenario({ name = "mo_blind_nan2", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e150, 1e150 } },
    blind = nan, hands_left = 4 })
  scenario({ name = "mo_bones", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 10, 2 } },
    blind = 40, hands_left = 1, jokers = { "j_mr_bones" } })
  scenario({ name = "mo_bones_inf", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e150, 1e150 } },
    blind = inf, hands_left = 1, jokers = { "j_mr_bones" } })
  scenario({ name = "mo_bones_nan", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e150, 1e150 } },
    blind = nan, hands_left = 1, jokers = { "j_mr_bones" } })
end

if GROUP == "edge" or GROUP == "edge_plasma" then
  local deck = (GROUP == "edge_plasma") and "b_plasma" or "b_red"
  -- score overflows to inf against an infinite requirement: inf - inf is NaN, the round is NOT cleared
  for _, hl in ipairs({ 1, 4 }) do
    scenario({ name = "ed_inf_inf", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e200, 1e200 } },
      blind = inf, hands_left = hl })
    scenario({ name = "ed_inf_inf_bones", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e200, 1e200 } },
      blind = inf, hands_left = hl, jokers = { "j_mr_bones" } })
    scenario({ name = "ed_inf_nan", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e200, 1e200 } },
      blind = nan, hands_left = hl })
    scenario({ name = "ed_inf_chips0", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 10, 2 } },
      blind = 1e300, chips0 = inf, hands_left = hl })
    scenario({ name = "ed_max_blind", deck = deck, cards = PAIR8, play = 2, levels = { Pair = { 1e200, 1e200 } },
      blind = 1.7976931348623157e308, hands_left = hl })
  end
end

if GROUP == "held" or GROUP == "held_plasma" then
  -- Large HELD hands (docs/NANEINF_FRONTIER.md "Real runs"): N red-seal steel Kings held in
  -- hand, far past the hand size (Cryptid copies are emplaced past the limit, The Serpent
  -- draws 3 per play), under Baron / Mime and their Blueprint / Brainstorm copies. Each held
  -- King triggers (1 + red seal + #Mime-type jokers) times, each trigger x1.5 (steel) and x1.5
  -- per Baron-type joker: 1.5^((1+B)(2+M)) per King. The played card is a lone 9 (High Card).
  local deck = (GROUP == "held_plasma") and "b_plasma" or "b_red"
  local scenario0 = scenario
  local function scenario(sc) sc.frames = 20000; return scenario0(sc) end
  local function held(n, extra)
    local cs = { "S_9" }
    local suits = { "H", "S", "D", "C" }
    for i = 1, n do cs[#cs + 1] = suits[(i - 1) % 4 + 1] .. "_K:m_steel:-:Red" end
    for _, e in ipairs(extra or {}) do cs[#cs + 1] = e end
    return cs
  end
  local SETS = {
    { "j_baron", "j_mime" },                                                    -- B 1, M 1
    { "j_blueprint", "j_baron", "j_mime", "j_brainstorm" },                      -- B 3, M 1
    { "j_baron", "j_blueprint", "j_mime", "j_blueprint" },                       -- B 1, M 2
    { "j_blueprint", "j_baron", "j_blueprint", "j_blueprint", "j_mime", "j_brainstorm" }, -- B 3, M 3
  }
  local KS = (deck == "b_plasma") and { 7, 20, 44, 57 } or { 1, 7, 20, 44, 57, 89 }
  for si, js in ipairs(SETS) do
    if deck ~= "b_plasma" or si ~= 2 then
      for _, k in ipairs(KS) do
        scenario({ name = "held_s" .. si .. "_k" .. k, deck = deck, jokers = js, cards = held(k), play = 1, blind = 1e300 })
      end
    end
  end
  -- other held-in-hand scorers beside Baron / Mime over a big hand
  for _, k in ipairs({ 12, 48 }) do
    scenario({ name = "held_moon_k" .. k, deck = deck, play = 1, blind = 1e300,
      jokers = { "j_shoot_the_moon", "j_mime", "j_baron" }, cards = held(k, { "H_Q", "S_Q:-:-:Red", "D_Q:m_steel" }) })
    scenario({ name = "held_fist_k" .. k, deck = deck, play = 2, blind = 1e300,
      jokers = { "j_raised_fist", "j_mime", "j_baron", "j_blueprint" }, cards = held(k, { "H_2:m_steel:-:Red", "S_3" }) })
    scenario({ name = "held_blackboard_k" .. k, deck = deck, play = 1, blind = 1e300,
      jokers = { "j_blackboard", "j_mime", "j_baron" }, cards = held(k) })
  end
  -- Cryptid built hands: a 7-card hand of steel red-seal Kings grows by 2 per Cryptid used on King #1
  -- (copy_card keeps enhancement / seal / edition; the copies are emplaced past the hand limit)
  for _, nc in ipairs({ 1, 2, 3, 6, 12 }) do
    local cons = {}
    for i = 1, nc do cons[#cons + 1] = "c_cryptid@2" end
    local cards = { "S_9" }
    for i = 1, 6 do cards[#cards + 1] = ({ "H", "S", "D", "C" })[(i - 1) % 4 + 1] .. "_K:m_steel:-:Red" end
    cards[#cards + 1] = "H_K:m_steel:e_polychrome:Red"
    scenario({ name = "held_cryptid_x" .. nc, deck = deck, play = 1, blind = 1e300, jokers = SETS[4],
      cards = cards, consumables = cons })
  end
  -- a Pair played over a held pile, a held pile that clears the blind, and one that hits a 1e300 blind
  scenario({ name = "held_pair_k44", deck = deck, play = 2, blind = 1e300,
    jokers = SETS[4], cards = (function() local c = held(44, { "H_9" }); table.insert(c, 2, "H_9"); table.remove(c); return c end)() })
  scenario({ name = "held_clear_k20", deck = deck, play = 1, blind = 5e60, jokers = SETS[2], cards = held(20) })
end

io.stderr:write("group ", GROUP, ": ", N, " scenarios\n")
