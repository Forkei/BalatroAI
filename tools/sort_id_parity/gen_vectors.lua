-- sort_id (creation-order) parity traces. Lua's pseudorandom_element sorts
-- Card candidates by Card.sort_id (misc_functions.lua:253-268) and
-- pseudoshuffle pre-sorts by it (:206-217); sort_id is the global creation
-- counter (card.lua:24), so a random pick over jokers/consumables depends on
-- when each Card was CONSTRUCTED, not on its slot. This generator drives the
-- REAL game (headless oracle) through scenarios where slot order !=
-- creation order and records, after every action, the full joker/consumable
-- rows INCLUDING the dense creation rank (rank of Card.sort_id inside its
-- area). The Rust test engine/tests/sort_id_parity.rs replays the identical
-- action tokens through balatro_engine::game::Game and must reproduce every
-- row: keys, editions, debuffs AND creation ranks (so both the pick results
-- and the engine's creation-order model are checked).
--
-- Row (TSV):
--   SI <scenario> <seed> <action> <state> <dollars> <hands_left>
--      <joker_slots> <cons_slots> <hand_size> <jokers> <consumables> <pick>
--   jokers       = key:edition:debuff:rank;...   ('~' when empty)
--   consumables  = key:edition:rank;...          ('~' when empty)
--   pick         = '-' or KIND/slot:rank,slot:rank,... : the candidate pool of
--                  the random pick this action fires (slots 0-based, in SLOT
--                  order, rank = creation rank in the area BEFORE the action).
--                  The test asserts the rank sequence is NOT ascending (a
--                  pick whose slot order equals creation order proves
--                  nothing) and equals the engine's own pre-action pool.
--
-- Run from tools/headless_oracle (vendor resolved via BALATRO_SRC when the
-- checkout has no vendor/ directory):
--   cd tools/headless_oracle
--   luajit ../sort_id_parity/gen_vectors.lua > ../../engine/tests/fixtures/sort_id_vectors.tsv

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

local SC, SEED -- current scenario name / seed

-- dense creation rank (1-based) of every card of `cards`, by Card.sort_id
local function ranks_of(cards)
  local order = {}
  for i, c in ipairs(cards) do order[i] = { id = c.sort_id, i = i } end
  table.sort(order, function(a, b) return a.id < b.id end)
  local rank = {}
  for r, e in ipairs(order) do rank[e.i] = r end
  return rank
end

local function jokers_str()
  local rk = ranks_of(G.jokers.cards)
  local t = {}
  for i, c in ipairs(G.jokers.cards) do
    t[#t + 1] = string.format("%s:%s:%d:%d", c.config.center_key,
      c.edition and c.edition.type or '-', c.debuff and 1 or 0, rk[i])
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function consumables_str()
  local rk = ranks_of(G.consumeables.cards)
  local t = {}
  for i, c in ipairs(G.consumeables.cards) do
    t[#t + 1] = string.format("%s:%s:%d", c.config.center_key,
      c.edition and c.edition.type or '-', rk[i])
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

-- pick pool descriptor from a list of slot indices (1-based Lua slots) of
-- `area_cards`
local function pool_str(kind, area_cards, slots)
  local rk = ranks_of(area_cards)
  local t = {}
  local ascending = true
  for i, s in ipairs(slots) do
    t[#t + 1] = string.format("%d:%d", s - 1, rk[s])
    if i > 1 and rk[s] < rk[slots[i - 1]] then ascending = false end
  end
  -- A pick whose slot order equals creation order proves nothing.
  if ascending then
    fatal("identity pick pool (slot order == creation order): ", kind, "/",
      table.concat(t, ","), " in scenario ", tostring(SC), " ", tostring(SEED))
  end
  return kind .. "/" .. table.concat(t, ",")
end

local function emit(action, pick)
  io.write(table.concat({
    "SI", SC, SEED, action, state_name(),
    string.format("%.17g", G.GAME.dollars),
    tostring(G.GAME.current_round.hands_left),
    tostring(G.jokers.config.card_limit),
    tostring(G.consumeables.config.card_limit),
    tostring(G.hand.config.card_limit),
    jokers_str(), consumables_str(), pick or "-",
  }, "\t"))
  io.write("\n")
end

-- ---------------------------------------------------------------- actions

local function act_start(boss)
  G.FORCE_BOSS = boss
  assert(D.new_run(SEED))
  emit("start:" .. (boss or "-"))
end

local function act_craft_joker(key)
  if not G.P_CENTERS[key] then fatal("unknown center ", key) end
  add_joker(key)
  assert(D.pump())
  emit("craft_joker:" .. key)
end

local function act_craft_consumable(key)
  add_joker(key)
  assert(D.pump())
  emit("craft_consumable:" .. key)
end

local function act_set_dollars(n)
  G.GAME.dollars = n
  emit("set_dollars:" .. n)
end

local function act_set_prob(n)
  G.GAME.probabilities.normal = n
  emit("set_prob:" .. n)
end

local function act_move_joker(from, to) -- 0-based slots
  local cards = G.jokers.cards
  local c = table.remove(cards, from + 1)
  table.insert(cards, to + 1, c)
  G.jokers:set_ranks()
  assert(D.pump())
  emit("move_joker:" .. from .. "." .. to)
end

-- Select the blind. `pick` describes the random pick the select fires.
local function act_select_blind(pick)
  assert(D.select_blind())
  emit("select_blind", pick)
end

-- Win the round instantly (zeroed requirement), then cash out into the shop.
local function act_win_round()
  G.GAME.blind.chips = 0
  assert(D.play({ 1, 2, 3, 4, 5 }))
  assert(G.STATE == G.STATES.ROUND_EVAL, "expected ROUND_EVAL, got " .. state_name())
  emit("play:1.2.3.4.5")
  assert(D.cash_out())
  assert(G.STATE == G.STATES.SHOP, "expected SHOP, got " .. state_name())
  emit("cash_out")
end

-- Play one card without winning (keeps the blind alive).
local function act_play_live(pos, pick)
  G.GAME.blind.chips = 1e300
  assert(D.play({ pos }))
  emit("play_live:" .. pos, pick)
end

local function act_end_shop(pick)
  assert(D.end_shop())
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
  emit("end_shop", pick)
end

local function act_reroll()
  assert(D.reroll_shop())
  emit("reroll")
end

local function act_sell_joker(i, pick)
  G.FUNCS.sell_card({ config = { ref_table = G.jokers.cards[i + 1] } })
  assert(D.pump())
  emit("sell_joker:" .. i, pick)
end

local function act_buy(kind, i) -- kind 'joker' | 'consumable'; i 0-based shop slot
  local c = G.shop_jokers.cards[i + 1]
  if not c then fatal("no shop card at ", tostring(i)) end
  G.FUNCS.buy_from_shop({ config = { ref_table = c } })
  assert(D.pump())
  emit("buy_" .. kind .. ":" .. i)
end

local function act_use_consumable(i, pick)
  local card = G.consumeables.cards[i + 1]
  if not card then fatal("no consumable at ", tostring(i)) end
  G.hand:unhighlight_all()
  card:update(1 / 60)
  if not card:can_use_consumeable(nil, true) or card:check_use() then
    fatal("use_consumable illegal: ", card.config.center_key)
  end
  G.FUNCS.use_card({ config = { ref_table = card } })
  assert(D.pump())
  emit("use_consumable:" .. i, pick)
end

local function act_buy_pack(i)
  local p = G.shop_booster.cards[i + 1]
  if not p then fatal("no booster at ", tostring(i)) end
  G.FUNCS.use_card({ config = { ref_table = p } })
  assert(D.pump())
  emit("buy_pack:" .. i)
end

-- Same harness leak workaround as gen_wave7 (booster UIBox teardown is a
-- stub): clear G.pack_cards once the pack state is left.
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

-- Jokers whose scoring/flow the engine implements AND that never reorder,
-- create or destroy other cards (so a scenario's only random picks are the
-- ones under test). All 150 jokers are implemented; this list only avoids
-- unrelated random effects in the scenario flow.
local QUIET = {}
for _, k in ipairs({
  'j_joker', 'j_greedy_joker', 'j_lusty_joker', 'j_wrathful_joker',
  'j_gluttenous_joker', 'j_jolly', 'j_zany', 'j_mad', 'j_crazy', 'j_droll',
  'j_sly', 'j_wily', 'j_clever', 'j_devious', 'j_crafty', 'j_half',
  'j_banner', 'j_mystic_summit', 'j_scary_face', 'j_abstract', 'j_even_steven',
  'j_odd_todd', 'j_scholar', 'j_supernova', 'j_green_joker', 'j_ride_the_bus',
  'j_blue_joker', 'j_walkie_talkie', 'j_fibonacci', 'j_photograph', 'j_wee',
  'j_baron', 'j_golden', 'j_cloud_9', 'j_ticket', 'j_smiley', 'j_arrowhead',
  'j_onyx_agate', 'j_bloodstone', 'j_rough_gem', 'j_flower_pot', 'j_duo',
  'j_trio', 'j_family', 'j_order', 'j_tribe', 'j_stuntman',
}) do QUIET[k] = true end

local function affordable(c)
  return c.cost <= G.GAME.dollars - G.GAME.bankrupt_at
end

-- 0-based shop slots (ascending) holding a card satisfying pred
local function shop_slots(pred)
  local t = {}
  for i, c in ipairs(G.shop_jokers.cards) do
    if pred(c) then t[#t + 1] = i - 1 end
  end
  return t
end

local function is_quiet_joker(c)
  return c.ability.set == 'Joker' and QUIET[c.config.center_key]
    and not (c.edition and c.edition.negative) and affordable(c)
end

local function is_plain_consumable(c)
  return c.ability.consumeable and (c.ability.set == 'Tarot' or c.ability.set == 'Planet')
    and c.config.center_key ~= 'c_fool' and affordable(c)
end

-- Reroll until >= 2 shop cards satisfy pred with distinct center keys;
-- returns the first two slots (a < b). Emits the rerolls.
local function find_pair(pred)
  for _ = 1, 400 do
    local s = shop_slots(pred)
    for x = 1, #s do
      for y = x + 1, #s do
        local a, b = G.shop_jokers.cards[s[x] + 1], G.shop_jokers.cards[s[y] + 1]
        if a.config.center_key ~= b.config.center_key then return s[x], s[y] end
      end
    end
    act_set_dollars(100)
    act_reroll()
  end
  fatal("no suitable shop pair found in 400 rerolls (seed ", SEED, ")")
end

-- ------------------------------------------------------------- scenarios

local function slots_all(area, except)
  local t = {}
  for i = 1, #area.cards do if i ~= except then t[#t + 1] = i end end
  return t
end

local function pool_nonderanked(area, pred)
  local t = {}
  for i, c in ipairs(area.cards) do if pred(c, i) then t[#t + 1] = i end end
  return t
end

-- Get through the small + big blinds of ante 1 (shops visited); `at_shop`
-- is called in each shop BEFORE end_shop with the blind number.
local function ante1_to_boss(at_shop)
  for n = 1, 2 do
    act_select_blind()
    act_win_round()
    act_set_dollars(100)
    if at_shop then at_shop(n) end
    act_end_shop()
  end
end

-- Buy two quiet shop jokers OUT of shop order (slot b first, then a < b).
local function buy_pair_reversed()
  local a, b = find_pair(is_quiet_joker)
  act_buy('joker', b)
  act_buy('joker', a)
end

-- Crimson Heart: jokers acquired out of shop order + crafted + moves; the
-- boss debuffs one joker at the initial deal and after every hand.
local function crimson(seed, moves, crafts)
  SC, SEED = "crimson", seed
  act_start('bl_final_heart')
  ante1_to_boss(function(n)
    if n == 1 then buy_pair_reversed() end
    if n == 2 then
      for _, k in ipairs(crafts) do act_craft_joker(k) end
    end
  end)
  local function crimson_slots()
    local n = #G.jokers.cards
    return pool_nonderanked(G.jokers, function(c) return (not c.debuff) or n < 2 end)
  end
  -- The previous pick decides the pool, so slot order may by chance equal
  -- creation order; when it does, reorder (a real move_joker action) first.
  local function crimson_pool()
    local slots = crimson_slots()
    local rk = ranks_of(G.jokers.cards)
    local ascending = true
    for i = 2, #slots do
      if rk[slots[i]] < rk[slots[i - 1]] then ascending = false end
    end
    if ascending then act_move_joker(slots[1] - 1, slots[#slots] - 1) end
    return pool_str("CRIMSON", G.jokers.cards, crimson_slots())
  end
  -- moves[i] = list of {from,to} applied before step i (1 = initial deal)
  local function apply_moves(step)
    for _, mv in ipairs(moves[step] or {}) do act_move_joker(mv[1], mv[2]) end
  end
  apply_moves(1)
  act_select_blind(crimson_pool())
  for step = 2, 4 do
    apply_moves(step)
    act_play_live(1, crimson_pool())
  end
  G.FORCE_BOSS = nil
end

-- Madness (select_blind of a non-boss blind destroys a random other joker).
local function madness(seed, crafts, moves1, moves2)
  SC, SEED = "madness", seed
  act_start(nil)
  -- First shop: out-of-order buys, then craft Madness + friends.
  act_select_blind()
  act_win_round()
  act_set_dollars(100)
  buy_pair_reversed()
  for _, k in ipairs(crafts) do act_craft_joker(k) end
  act_end_shop()
  for _, mv in ipairs(moves1) do act_move_joker(mv[1], mv[2]) end
  local function madness_pool()
    local self_slot
    for i, c in ipairs(G.jokers.cards) do
      if c.config.center_key == 'j_madness' then self_slot = i end
    end
    return pool_str("MADNESS", G.jokers.cards, pool_nonderanked(G.jokers,
      function(c, i) return i ~= self_slot and not c.ability.eternal end))
  end
  act_select_blind(madness_pool()) -- Big blind: Madness picks
  act_win_round()
  act_set_dollars(100)
  act_end_shop()
  for _, mv in ipairs(moves2) do act_move_joker(mv[1], mv[2]) end
  act_select_blind(madness_pool()) -- Boss blind: Madness does NOT fire
end

-- Invisible Joker: after 2 rounds held, selling it copies a random other
-- joker.
local function invisible(seed, crafts, moves)
  SC, SEED = "invisible", seed
  act_start(nil)
  act_craft_joker('j_invisible')
  for _, k in ipairs(crafts) do act_craft_joker(k) end
  for _, mv in ipairs(moves) do act_move_joker(mv[1], mv[2]) end
  for _ = 1, 2 do
    act_select_blind()
    act_win_round()
    act_set_dollars(100)
    act_end_shop()
  end
  -- selling Invisible needs invis_rounds >= 2 (two round ends held)
  local inv
  for i, c in ipairs(G.jokers.cards) do
    if c.config.center_key == 'j_invisible' then inv = i end
  end
  act_sell_joker(inv - 1, pool_str("INVISIBLE", G.jokers.cards, slots_all(G.jokers, inv)))
end

-- Ankh / Wheel of Fortune / Ectoplasm / Hex over crafted jokers.
local function consumable_picks(seed, crafts, moves, steps)
  SC, SEED = "consumable_picks", seed
  act_start(nil)
  for _, k in ipairs(crafts) do act_craft_joker(k) end
  for _, mv in ipairs(moves) do act_move_joker(mv[1], mv[2]) end
  act_set_prob(4) -- Wheel's 1-in-4 always succeeds (the draw is still made)
  for _, st in ipairs(steps) do
    -- st = { consumable key, optional moves before the use }
    for _, mv in ipairs(st.moves or {}) do act_move_joker(mv[1], mv[2]) end
    act_craft_consumable(st.key)
    local slot = #G.consumeables.cards - 1
    local pool
    if st.key == 'c_ankh' then
      pool = pool_str("ANKH", G.jokers.cards, slots_all(G.jokers))
    else
      local tag = ({ c_wheel_of_fortune = "WHEEL", c_ectoplasm = "ECTOPLASM",
        c_hex = "HEX" })[st.key]
      pool = pool_str(tag, G.jokers.cards, pool_nonderanked(G.jokers,
        function(c) return c.edition == nil end))
    end
    act_use_consumable(slot, pool)
  end
end

-- Perkeo: consumables bought OUT of shop order; Perkeo copies a random one
-- at every shop close.
local function perkeo(seed)
  SC, SEED = "perkeo", seed
  act_start(nil)
  act_select_blind()
  act_win_round()
  act_set_dollars(100)
  local a, b = find_pair(is_plain_consumable)
  act_buy('consumable', b)
  act_buy('consumable', a)
  act_craft_joker('j_perkeo')
  local function perkeo_pool()
    return pool_str("PERKEO", G.consumeables.cards, slots_all(G.consumeables))
  end
  act_end_shop(perkeo_pool())
  for _ = 1, 2 do
    act_select_blind()
    act_win_round()
    act_set_dollars(100)
    act_end_shop(perkeo_pool())
  end
end

-- Amber Acorn: the boss shuffles G.jokers; the shuffle's input is the
-- creation-ordered list, whatever the slot order.
local function amber(seed, crafts, moves)
  SC, SEED = "amber", seed
  act_start('bl_final_acorn')
  ante1_to_boss(function(n)
    if n == 1 then buy_pair_reversed() end
    if n == 2 then
      for _, k in ipairs(crafts) do act_craft_joker(k) end
    end
  end)
  for _, mv in ipairs(moves) do act_move_joker(mv[1], mv[2]) end
  act_select_blind(pool_str("AMBER", G.jokers.cards, slots_all(G.jokers)))
  G.FORCE_BOSS = nil
end

-- Booster-pack interleaving: shop joker bought, Buffoon pack opened and a
-- pack joker picked (created AFTER every shop card of this fill), then the
-- other shop joker (created BEFORE the pack) bought. Madness then picks.
local function pack_interleave(seed, pick_idx)
  SC, SEED = "pack_interleave", seed
  act_start(nil)
  act_select_blind()
  act_win_round()
  act_set_dollars(100)
  local a, b = find_pair(is_quiet_joker)
  act_buy('joker', b)
  -- first shop's first pack is the guaranteed Buffoon Pack
  act_buy_pack(0)
  act_pack_pick(pick_idx)
  act_buy('joker', a)
  act_craft_joker('j_madness')
  act_end_shop()
  local self_slot
  for i, c in ipairs(G.jokers.cards) do
    if c.config.center_key == 'j_madness' then self_slot = i end
  end
  act_select_blind(pool_str("MADNESS", G.jokers.cards, pool_nonderanked(G.jokers,
    function(c, i) return i ~= self_slot and not c.ability.eternal end)))
end

-- ------------------------------------------------------------------ main

-- crimson: crafts are quiet jokers; moves reorder before each pick step
crimson('TESTSEED', {
  [1] = { { 0, 2 } },
  [2] = { { 1, 0 } },
  [3] = { { 3, 1 } },
  [4] = { { 0, 3 } },
}, { 'j_greedy_joker', 'j_lusty_joker' })
crimson('AAAAAAAA', {
  [1] = { { 2, 0 } },
  [3] = { { 0, 1 }, { 2, 3 } },
  [4] = { { 3, 0 } },
}, { 'j_wrathful_joker', 'j_gluttenous_joker', 'j_half' })
crimson('7NPU2LVS', {
  [2] = { { 0, 1 } },
  [3] = { { 1, 3 } },
  [4] = { { 2, 0 } },
}, { 'j_jolly', 'j_zany' })
crimson('BALATRO1', {
  [1] = { { 1, 3 } },
  [2] = { { 0, 2 } },
  [4] = { { 3, 0 } },
}, { 'j_sly', 'j_wily', 'j_mad' })

madness('TESTSEED', { 'j_madness', 'j_greedy_joker', 'j_lusty_joker' },
  { { 0, 2 }, { 3, 0 } }, { { 1, 0 } })
madness('AAAAAAAA', { 'j_madness', 'j_wrathful_joker', 'j_half' },
  { { 4, 0 }, { 1, 2 } }, { { 2, 0 } })
madness('7NPU2LVS', { 'j_madness', 'j_jolly', 'j_zany' },
  { { 0, 3 } }, { { 0, 1 } })

invisible('TESTSEED', { 'j_greedy_joker', 'j_lusty_joker', 'j_wrathful_joker', 'j_half' },
  { { 0, 3 }, { 2, 0 } })
invisible('AAAAAAAA', { 'j_jolly', 'j_zany', 'j_mad' }, { { 3, 1 }, { 0, 2 } })
invisible('7NPU2LVS', { 'j_sly', 'j_wily', 'j_clever', 'j_devious' },
  { { 4, 0 }, { 1, 3 } })
invisible('BALATRO1', { 'j_crafty', 'j_droll', 'j_crazy' }, { { 1, 3 } })

consumable_picks('TESTSEED',
  { 'j_greedy_joker', 'j_lusty_joker', 'j_wrathful_joker', 'j_gluttenous_joker', 'j_half' },
  { { 0, 3 }, { 4, 1 } },
  {
    { key = 'c_wheel_of_fortune', moves = { { 2, 0 } } },
    { key = 'c_wheel_of_fortune', moves = { { 3, 1 } } },
    { key = 'c_ectoplasm', moves = { { 0, 4 } } },
    { key = 'c_ankh', moves = { { 1, 3 } } },
  })
consumable_picks('AAAAAAAA',
  { 'j_jolly', 'j_zany', 'j_mad', 'j_crazy', 'j_droll' },
  { { 0, 4 }, { 1, 3 } },
  {
    { key = 'c_wheel_of_fortune' },
    { key = 'c_wheel_of_fortune', moves = { { 0, 2 } } },
    { key = 'c_hex', moves = { { 1, 0 } } },
  })
consumable_picks('7NPU2LVS',
  { 'j_sly', 'j_wily', 'j_clever', 'j_devious', 'j_crafty' },
  { { 4, 0 }, { 2, 1 } },
  {
    { key = 'c_ectoplasm' },
    { key = 'c_hex', moves = { { 0, 3 } } },
  })
consumable_picks('BALATRO1',
  { 'j_greedy_joker', 'j_jolly', 'j_sly', 'j_half' },
  { { 3, 0 } },
  {
    { key = 'c_ankh', moves = { { 2, 0 } } },
    { key = 'c_ankh', moves = { { 0, 1 } } },
  })

perkeo('TESTSEED')
perkeo('AAAAAAAA')
perkeo('7NPU2LVS')
perkeo('BALATRO1')

amber('TESTSEED', { 'j_greedy_joker', 'j_lusty_joker' }, { { 0, 2 }, { 3, 1 } })
amber('AAAAAAAA', { 'j_wrathful_joker', 'j_half', 'j_jolly' }, { { 4, 0 } })

pack_interleave('TESTSEED', 1)
pack_interleave('AAAAAAAA', 0)

io.stderr:write('sort_id fixtures done @ ', string.format('%.1fs', os.clock()), '\n')
