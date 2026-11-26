-- Planet-pool vectors: which Planet cards the REAL game offers after a given
-- hand type has (or has not) been played.
--
-- Planet X / Ceres / Eris (Five of a Kind / Flush House / Flush Five) carry
-- `config.softlock`: common_events.lua:2009 keeps them out of every Planet
-- pool (shop, Celestial packs, Blue Seal) until G.GAME.hands[<type>].played > 0.
-- Each scenario is a fresh real run (D.new_run on a real stake / deck): select
-- the blind, convert five hand cards in place to the target hand type
-- (Card:set_base, no RNG), play them (blind zeroed so the round clears), cash
-- out into the shop, then open SIX mega Celestial packs (30 Planet cards from
-- the `pl1` stream, each skipped) and record every pack's contents. Odd
-- scenarios redeem Telescope first: the first card of each pack is then the
-- Planet of the most-played visible hand (card.lua:1737-1751).
--
-- Row (TSV):
--   PL id seed deck stake target telescope last_hand played(12) visible(12) shop packs
--   played / visible: G.GAME.hands[h].played / .visible in HAND_ORDER (Flush Five
--   first), visible as 0/1; shop = the shop's joker area (center:edition:cost;..);
--   packs = for each opened pack  center=card,card,card,..  joined with ' | '
--   (a Planet card prints its center key)
-- Actions replayed by engine/tests/planet_pool_parity.rs: new run on (seed, deck,
-- stake), select_blind, convert the five cards, play (blind chips 0), cash_out,
-- redeem Telescope if flagged, open six mega Celestial packs.
--
-- Run from tools/headless_oracle:
--   BALATRO_SRC=.../vendor/balatro_src/ luajit ../deep_parity/gen_planet_pool.lua [nojit] > .../planet_pool_vectors.tsv

local ai = 1
if arg and arg[ai] == "nojit" then jit.off(); ai = ai + 1 end

local D = dofile("driver.lua")

local HAND_ORDER = {
  'Flush Five', 'Flush House', 'Five of a Kind', 'Straight Flush',
  'Four of a Kind', 'Full House', 'Flush', 'Straight', 'Three of a Kind',
  'Two Pair', 'Pair', 'High Card',
}

-- Five cards in play order that evaluate to exactly the named hand type.
local TARGETS = {
  { 'Flush Five', { 'H_K', 'H_K', 'H_K', 'H_K', 'H_K' } },
  { 'Flush House', { 'H_K', 'H_K', 'H_K', 'H_4', 'H_4' } },
  { 'Five of a Kind', { 'S_K', 'H_K', 'D_K', 'C_K', 'S_K' } },
  { 'Straight Flush', { 'S_5', 'S_6', 'S_7', 'S_8', 'S_9' } },
  { 'Four of a Kind', { 'S_9', 'H_9', 'D_9', 'C_9', 'H_2' } },
  { 'Full House', { 'S_9', 'H_9', 'D_9', 'C_4', 'H_4' } },
  { 'Flush', { 'H_2', 'H_5', 'H_9', 'H_J', 'H_K' } },
  { 'Straight', { 'S_5', 'H_6', 'D_7', 'C_8', 'S_9' } },
  { 'Three of a Kind', { 'S_9', 'H_9', 'D_9', 'C_4', 'H_J' } },
  { 'Two Pair', { 'S_9', 'H_9', 'D_4', 'C_4', 'H_J' } },
  { 'Pair', { 'S_9', 'H_9', 'D_4', 'C_J', 'H_2' } },
  { 'High Card', { 'S_9', 'H_2', 'D_4', 'C_J', 'H_7' } },
}

local DECKS = { "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost",
  "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic" }
local SEEDS = { "PLANETA", "PLANETB", "PLANETC", "PLANETD" }

local function state_name()
  for k, v in pairs(G.STATES) do if v == G.STATE then return k end end
  return tostring(G.STATE)
end

local function shop_str()
  local t = {}
  for _, c in ipairs(G.shop_jokers.cards) do
    t[#t + 1] = table.concat({ c.config.center_key or '-', c.edition and c.edition.type or '-', tostring(c.cost) }, ':')
  end
  return #t > 0 and table.concat(t, ";") or '-'
end

local function pack_contents()
  local t = {}
  for _, c in ipairs(G.pack_cards.cards) do t[#t + 1] = c.config.center_key end
  return table.concat(t, ",")
end

local function close_pack_area()
  if G.pack_cards and G.pack_cards.cards then
    for i = #G.pack_cards.cards, 1, -1 do
      local c = G.pack_cards.cards[i]
      G.pack_cards:remove_card(c)
      c:remove()
    end
    if G.pack_cards.remove then G.pack_cards:remove() end
    G.pack_cards = nil
  end
end

local N = 0
local function scenario(seed, deck, stake, target, telescope)
  N = N + 1
  assert(D.new_run(seed, { stake = stake, deck = deck }))
  assert(D.select_blind())
  assert(G.STATE == G.STATES.SELECTING_HAND)
  for i, key in ipairs(target[2]) do
    local card = G.hand.cards[i]
    card:set_base(G.P_CARDS[key])
  end
  G.GAME.blind.chips = 0
  local ok, err = D.play({ 1, 2, 3, 4, 5 })
  assert(ok, err)
  local last_hand = G.GAME.last_hand_played
  assert(last_hand == target[1], "scenario " .. N .. " played " .. tostring(last_hand) .. " wanted " .. target[1])
  assert(G.STATE == G.STATES.ROUND_EVAL, state_name())
  assert(D.cash_out())
  assert(G.STATE == G.STATES.SHOP, state_name())
  if telescope then G.GAME.used_vouchers.v_telescope = true end
  local shop = shop_str()
  local packs = {}
  for k = 1, 6 do
    G.GAME.dollars = 1000
    local def = G.P_CENTERS['p_celestial_mega_1']
    local card = Card(G.shop_booster.T.x, G.shop_booster.T.y, G.CARD_W * 1.27, G.CARD_H * 1.27, G.P_CARDS.empty, def,
      { bypass_discovery_center = true, bypass_discovery_ui = true })
    G.shop_booster:emplace(card)
    G.FUNCS.use_card({ config = { ref_table = card } })
    assert(D.pump())
    assert(G.STATE == G.STATES.PLANET_PACK, state_name())
    packs[#packs + 1] = pack_contents()
    G.FUNCS.skip_booster()
    assert(D.pump())
    close_pack_area()
    assert(G.STATE == G.STATES.SHOP, state_name())
  end
  local played, visible = {}, {}
  for _, name in ipairs(HAND_ORDER) do
    played[#played + 1] = tostring(G.GAME.hands[name].played)
    visible[#visible + 1] = G.GAME.hands[name].visible and "1" or "0"
  end
  io.write(table.concat({
    "PL", N, seed, deck, stake, target[1], telescope and 1 or 0, last_hand,
    table.concat(played, ","), table.concat(visible, ","), shop, table.concat(packs, " | "),
  }, "\t"), "\n")
  io.flush()
  -- leave the shop like a player (a stale shop area breaks the next new_run)
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
  assert(D.end_shop())
end

local n = 0
for _, seed in ipairs(SEEDS) do
  for ti, target in ipairs(TARGETS) do
    n = n + 1
    local deck = DECKS[(n - 1) % #DECKS + 1]
    local stake = (n - 1) % 8 + 1
    scenario(seed, deck, stake, target, n % 2 == 0)
  end
end
