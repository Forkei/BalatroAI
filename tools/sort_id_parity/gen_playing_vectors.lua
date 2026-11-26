-- sort_id parity for PLAYING cards created in the shop / in Standard packs.
--
-- A playing card sitting in the shop (Magic Trick / Illusion stock) or in an
-- opened Standard pack is already a constructed Card: its sort_id (G.sort_id,
-- card.lua:24) is fixed when the shop / pack is FILLED, and buying / picking
-- it keeps that id (button_callbacks.lua use_card: only playing_card is set).
-- Everything that orders playing cards by sort_id therefore sees CREATION
-- order: the deck's pseudoshuffle pre-sort (misc_functions.lua:206-217, runs
-- at every blind start), The Hook / Cerulean Bell / random_destroy picks
-- (pseudorandom_element), and the Idol / Mail / Castle target pools. This
-- generator drives the REAL game through acquisitions whose purchase order
-- differs from creation order and records, after every action:
--   * deck_order: EVERY playing card (deck+hand+discard) in sort_id order, as
--     front:enhancement:edition:seal — so a mis-ordered id shows up directly;
--   * hand: the dealt hand after select_blind — the deck shuffle's pre-sort
--     decides which cards are drawn.
--
-- Row (TSV):  SP <scenario> <seed> <action> <state> <dollars> <deck_order> <hand>
--
-- Run from tools/headless_oracle (BALATRO_SRC points at the vendor tree when
-- the checkout has none):
--   luajit ../sort_id_parity/gen_playing_vectors.lua > ../../engine/tests/fixtures/sort_id_playing_vectors.tsv

local D = dofile("driver.lua")

local function fatal(...)
  io.stderr:write(...); io.stderr:write("\n"); os.exit(1)
end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local SC, SEED

local function card_cell(c)
  return string.format("%s:%s:%s:%s", c.config.card_key,
    c.config.center_key or 'c_base', c.edition and c.edition.type or '-', c.seal or '-')
end

local function deck_order_str()
  local list = {}
  for _, c in ipairs(G.playing_cards) do
    if not c.REMOVED then list[#list + 1] = c end
  end
  table.sort(list, function(a, b) return a.sort_id < b.sort_id end)
  local t = {}
  for _, c in ipairs(list) do t[#t + 1] = card_cell(c) end
  return table.concat(t, ";")
end

local function hand_str()
  local t = {}
  for _, c in ipairs(G.hand.cards) do t[#t + 1] = c.config.card_key end
  return #t > 0 and table.concat(t, ";") or "~"
end

-- Rows are buffered per scenario: an incomplete scenario (no suitable shop
-- within the round budget, or a pump failure deep in the run) is discarded
-- whole, never half-written.
local BUF = {}
local LAST_DECK -- deck_order of the previous row; an unchanged one is written as "="

local function emit(action)
  local deck = deck_order_str()
  local shown = (deck == LAST_DECK) and "=" or deck
  LAST_DECK = deck
  BUF[#BUF + 1] = table.concat({
    "SP", SC, SEED, action, state_name(), string.format("%.17g", G.GAME.dollars),
    shown, hand_str(),
  }, "\t")
end

local function run_scenario(fn, seed)
  BUF = {}
  LAST_DECK = nil
  local ok, res = pcall(fn, seed)
  if ok and res ~= false then
    io.write(table.concat(BUF, "\n"), "\n")
    return true
  end
  io.stderr:write("scenario discarded: ", tostring(SC), " ", seed, " ",
    ok and "(condition not found)" or tostring(res), "\n")
  return false
end

local function act_start()
  assert(D.new_run(SEED))
  emit("start")
end

local function act_select_blind()
  assert(D.select_blind())
  emit("select_blind")
end

local function act_win_round()
  G.GAME.blind.chips = 0
  assert(D.play({ 1, 2, 3, 4, 5 }))
  assert(G.STATE == G.STATES.ROUND_EVAL, "expected ROUND_EVAL, got " .. state_name())
  emit("play:1.2.3.4.5")
end

local function act_cash_out()
  assert(D.cash_out())
  assert(G.STATE == G.STATES.SHOP, "expected SHOP, got " .. state_name())
  emit("cash_out")
end

local function act_end_shop()
  assert(D.end_shop())
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
  emit("end_shop")
end

local function act_set_dollars(n)
  G.GAME.dollars = n
  emit("set_dollars:" .. n)
end

local function act_force_voucher(key)
  G.GAME.current_round.voucher = key
  emit("force_voucher:" .. key)
end

local function act_buy_voucher()
  local v = G.shop_vouchers.cards and G.shop_vouchers.cards[1]
  if not v then fatal("no voucher") end
  G.FUNCS.use_card({ config = { ref_table = v } })
  assert(D.pump())
  emit("buy_voucher")
end

local function act_reroll()
  assert(D.reroll_shop())
  emit("reroll")
end

local function act_buy_playing(i)
  local c = G.shop_jokers.cards[i + 1]
  if not c then fatal("no shop card at ", tostring(i)) end
  G.FUNCS.buy_from_shop({ config = { ref_table = c } })
  assert(D.pump())
  emit("buy_playing:" .. i)
end

local function act_buy_pack(i)
  local p = G.shop_booster.cards[i + 1]
  if not p then fatal("no booster at ", tostring(i)) end
  G.FUNCS.use_card({ config = { ref_table = p } })
  assert(D.pump())
  emit("buy_pack:" .. i)
end

local function close_pack_area_if_done()
  local s = G.STATE
  if s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK
    or s == G.STATES.SPECTRAL_PACK or s == G.STATES.STANDARD_PACK
    or s == G.STATES.BUFFOON_PACK then
    return
  end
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

local function act_pack_pick(i)
  local card = G.pack_cards.cards[i + 1]
  if not card then fatal("no pack card at ", tostring(i)) end
  G.FUNCS.use_card({ config = { ref_table = card } })
  assert(D.pump())
  close_pack_area_if_done()
  emit("pack_pick:" .. i)
end

local function act_pack_skip()
  G.FUNCS.skip_booster()
  assert(D.pump())
  close_pack_area_if_done()
  emit("pack_skip")
end

-- ----------------------------------------------------------- shop search

local function is_playing(c)
  return c.ability.set == 'Default' or c.ability.set == 'Enhanced'
end

local function playing_slots()
  local t = {}
  for i, c in ipairs(G.shop_jokers.cards) do
    if is_playing(c) then t[#t + 1] = i - 1 end
  end
  return t
end

-- 0-based booster slot holding a Standard pack, or nil
local function standard_pack_slot()
  for i, c in ipairs(G.shop_booster.cards) do
    if c.ability.name and c.ability.name:find('Standard') then return i - 1 end
  end
  return nil
end

-- Win rounds until the shop fill satisfies `ok()`; returns false when not
-- found within max_rounds. Emits every action on the way.
local function advance_to_shop(ok, max_rounds)
  for _ = 1, max_rounds do
    act_select_blind()
    act_win_round()
    act_cash_out()
    if ok() then return true end
    act_set_dollars(100)
    act_end_shop()
    if G.STATE ~= G.STATES.BLIND_SELECT then return false end
  end
  return false
end

-- Scenario 1: Magic Trick owned; reroll until two playing cards are in the
-- shop; buy the LATER slot first (its id is higher), then the earlier one;
-- the next blind's deal depends on the deck's pre-shuffle sort.
local function reverse_buys(seed)
  SC, SEED = "reverse_buys", seed
  act_start()
  act_select_blind()
  act_win_round()
  act_force_voucher('v_magic_trick')
  act_cash_out()
  act_set_dollars(100)
  act_buy_voucher()
  for _ = 1, 150 do
    if #playing_slots() >= 2 then break end
    act_set_dollars(100)
    act_reroll()
  end
  local s = playing_slots()
  if #s < 2 then return false end -- discarded: budget exhausted
  act_set_dollars(100)
  act_buy_playing(s[2])
  act_buy_playing(s[1])
  act_end_shop()
  act_select_blind() -- deals: shuffle pre-sorts by sort_id
end

-- Scenario 2: Magic Trick owned from the previous shop. In a later shop whose
-- FILL holds a playing card and a Standard pack, pick the pack's first card
-- (created AFTER the shop playing card), THEN buy the shop playing card.
local function pack_then_shop(seed)
  SC, SEED = "pack_then_shop", seed
  act_start()
  act_select_blind()
  act_win_round()
  act_force_voucher('v_magic_trick')
  act_cash_out()
  act_set_dollars(100)
  act_buy_voucher()
  act_end_shop()
  local found = advance_to_shop(function()
    return #playing_slots() >= 1 and standard_pack_slot() ~= nil
  end, 24)
  if not found then
    io.stderr:write("pack_then_shop: no suitable shop in 24 rounds (seed ", seed, ")\n")
    return false
  end
  act_set_dollars(100)
  act_buy_pack(standard_pack_slot())
  act_pack_pick(0)
  -- a Mega pack allows a second pick; take the LAST card (reversed order)
  if G.STATE ~= G.STATES.SHOP then
    act_pack_pick(#G.pack_cards.cards - 1)
  end
  if G.STATE ~= G.STATES.SHOP then act_pack_skip() end
  act_set_dollars(100)
  act_buy_playing(playing_slots()[1])
  act_end_shop()
  act_select_blind()
  return true
end

-- ------------------------------------------------------------------ main

local REVERSE_SEEDS = { 'BALATRO1', 'OOOOO155', 'ZZZZZZZZ', '12345678', 'QWERTYUI', 'TESTSEED' }
local PACK_SEEDS = { 'BALATRO1', '12345678', 'SEEDSEED', 'TESTSEED', 'AAAAAAAA', '7NPU2LVS', 'QWERTYUI' }
local found = { reverse_buys = 0, pack_then_shop = 0 }

for _, seed in ipairs(REVERSE_SEEDS) do
  if run_scenario(reverse_buys, seed) then found.reverse_buys = found.reverse_buys + 1 end
end
for _, seed in ipairs(PACK_SEEDS) do
  if run_scenario(pack_then_shop, seed) then found.pack_then_shop = found.pack_then_shop + 1 end
end

io.stderr:write(string.format(
  "sort_id playing-card fixtures done @ %.1fs: reverse_buys=%d pack_then_shop=%d\n",
  os.clock(), found.reverse_buys, found.pack_then_shop))
