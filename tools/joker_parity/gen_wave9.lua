-- Wave-9 game-flow parity traces (final wave): the REAL game driven through
-- rounds/shops/blind-selects with the last game-flow jokers — Ceremonial
-- Dagger (slice the right neighbor at blind select), Invisible Joker (round
-- counter + sell-duplicate), Perkeo (negative consumable copy at shop
-- close), To Do List (round-end re-roll of its paid hand), and Chicot /
-- Luchador (boss-blind disable at set_blind / on sale).
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave9.lua > ../../engine/tests/fixtures/game_actions_wave9_vectors.tsv
--
-- Row: W9 <seed> <action> <state> <dollars> <hands> <discards> <ante>
--      <round> <joker_slots> <cons_slots> <blind_name> <blind_disabled>
--      <deck_count> <jokers> <consumables>
--   jokers = key[m,xm,sell,todo,invis];...  (todo = paid hand or -,
--            invis = invis_rounds or 0)
--   consumables = key:sell:neg;...
--
-- To Do List's set_ability / re-roll pick from `pairs(G.GAME.hands)` — the
-- STANDALONE LuaJIT hash order, which differs from the shipped binary's.
-- The engine models the shipped order (scoring::HANDS_PAIRS_ORDER); to keep
-- the fixture in sync we re-map every To Do pick through the same draw index
-- into the shipped-order pool (see remap_todo). This mirrors the technique
-- the harness already uses for the Orbital draw.

local D = dofile("driver.lua")

local SHIPPED = {
  'Flush House', 'Full House', 'Flush', 'Pair', 'High Card',
  'Straight Flush', 'Straight', 'Two Pair', 'Flush Five',
  'Five of a Kind', 'Three of a Kind', 'Four of a Kind',
}

local function fatal(...)
  io.stderr:write(...); io.stderr:write("\n"); os.exit(1)
end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

-- Re-map the raw (standalone-order) to_do_poker_hand of `card` to the
-- shipped-order pick that shares the same RNG draw index, given the pool
-- exclusion used at the pick (`exclude` = the prior hand for a re-roll, nil
-- at creation), then overwrite the ability so later exclusions stay
-- consistent for BOTH oracle and engine.
local function remap_todo(card, exclude)
  local picked = card.ability.to_do_poker_hand
  if not picked then return end
  -- Standalone pool (pairs order) the pick used.
  local std = {}
  for k, v in pairs(G.GAME.hands) do
    if v.visible and k ~= exclude then std[#std + 1] = k end
  end
  local idx
  for i, k in ipairs(std) do
    if k == picked then idx = i; break end
  end
  if not idx then return end
  -- Shipped pool, same exclusion.
  local ship = {}
  for _, k in ipairs(SHIPPED) do
    if G.GAME.hands[k].visible and k ~= exclude then ship[#ship + 1] = k end
  end
  card.ability.to_do_poker_hand = ship[idx]
end

-- Keep every To Do List joker's ability in shipped-pairs order. On creation
-- (no prior shipped hand) re-map with no exclusion; after a re-roll (the raw
-- ability differs from the last shipped hand) re-map excluding the shipped
-- old hand — the same exclusion both oracle and engine use. Called before
-- every emit so it catches the re-roll whether it fires on the winning play
-- or at round end.
local function todo_sync()
  for _, jk in ipairs(G.jokers.cards) do
    if jk.config.center_key == 'j_todo_list' then
      if not jk._todo_shipped then
        remap_todo(jk, nil)
        jk._todo_shipped = jk.ability.to_do_poker_hand
      elseif jk.ability.to_do_poker_hand ~= jk._todo_shipped then
        remap_todo(jk, jk._todo_shipped)
        jk._todo_shipped = jk.ability.to_do_poker_hand
      end
    end
  end
end

local function jokers_str()
  local t = {}
  for _, jk in ipairs(G.jokers.cards) do
    local a = jk.ability
    local key = jk.config.center_key
    local todo = a.to_do_poker_hand or '-'
    local invis = a.invis_rounds or 0
    t[#t + 1] = string.format("%s[%.17g,%.17g,%.17g,%s,%d]",
      key, a.mult, a.x_mult, jk.sell_cost, todo, invis)
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function consumables_str()
  local t = {}
  for _, c in ipairs(G.consumeables.cards) do
    local neg = (c.edition and c.edition.negative) and 1 or 0
    t[#t + 1] = string.format("%s:%.17g:%d", c.config.center_key, c.sell_cost, neg)
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function emit(seed, action)
  todo_sync()
  -- The blind name/disabled flag are only stable while a blind is live
  -- (SELECTING_HAND); elsewhere G.GAME.blind is reset/empty. Gate the emit
  -- so oracle and engine compare the same window.
  local in_hand = (G.STATE == G.STATES.SELECTING_HAND)
  io.write(table.concat({
    "W9", seed, action, state_name(),
    string.format("%.17g", G.GAME.dollars),
    tostring(G.GAME.current_round.hands_left),
    tostring(G.GAME.current_round.discards_left),
    tostring(G.GAME.round_resets.ante),
    tostring(G.GAME.round or 0),
    tostring(G.jokers.config.card_limit),
    tostring(G.consumeables.config.card_limit),
    in_hand and tostring((G.GAME.blind and G.GAME.blind.name) or "-") or "-",
    (in_hand and G.GAME.blind and G.GAME.blind.disabled) and "true" or "false",
    tostring(#G.deck.cards),
    jokers_str(), consumables_str(),
  }, "\t"))
  io.write("\n")
end

-- ---------------------------------------------------------------- actions

local function act_craft_joker(seed, key)
  if not G.P_CENTERS[key] then fatal("unknown center ", key) end
  add_joker(key)
  assert(D.pump())
  emit(seed, "craft_joker:" .. key)
end

local function act_craft_consumable(seed, key)
  add_joker(key)
  assert(D.pump())
  emit(seed, "craft_consumable:" .. key)
end

local function act_select_blind(seed)
  assert(D.select_blind())
  emit(seed, "select_blind")
end

local function act_play(seed, positions)
  G.GAME.blind.chips = 0
  assert(D.play(positions))
  emit(seed, "play:" .. table.concat(positions, "."))
end

local function act_discard(seed, positions)
  assert(D.discard(positions))
  emit(seed, "discard:" .. table.concat(positions, "."))
end

local function act_cash_out(seed)
  assert(D.cash_out())
  emit(seed, "cash_out")
end

local function act_end_shop(seed)
  assert(D.end_shop())
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
  emit(seed, "end_shop")
end

local function act_set_dollars(seed, n)
  G.GAME.dollars = n
  emit(seed, "set_dollars:" .. n)
end

local function act_sell_joker(seed, i)
  G.FUNCS.sell_card({ config = { ref_table = G.jokers.cards[i + 1] } })
  assert(D.pump())
  emit(seed, "sell_joker:" .. i)
end

local function act_sell_consumable(seed, i)
  G.FUNCS.sell_card({ config = { ref_table = G.consumeables.cards[i + 1] } })
  assert(D.pump())
  emit(seed, "sell_consumable:" .. i)
end

-- Play WITHOUT auto-winning (keeps the blind live so mid-blind sells work).
local function act_play_live(seed, positions)
  G.GAME.blind.chips = 1e300
  assert(D.play(positions))
  emit(seed, "play_live:" .. table.concat(positions, "."))
end

-- ------------------------------------------------------------------- main

-- Ceremonial Dagger slices the joker to its right at EVERY blind select
-- (isolated: nothing else on board to protect).
local function scenario_ceremonial(seed)
  assert(D.new_run(seed))
  emit(seed, "start")
  act_craft_joker(seed, 'j_ceremonial') -- slot 0
  act_craft_joker(seed, 'j_joker')      -- slot 1 (first sacrifice)
  act_craft_joker(seed, 'j_ride_the_bus') -- slot 2 (second sacrifice)
  act_select_blind(seed) -- slices slot 1 (j_joker), mult += 2*sell
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
  act_set_dollars(seed, 40)
  act_end_shop(seed)
  act_select_blind(seed) -- slices slot 1 (ride_the_bus), mult += 2*sell
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
end

-- To Do List: its paid hand re-rolls each round end (dumped directly).
local function scenario_todo(seed)
  assert(D.new_run(seed))
  emit(seed, "start")
  act_craft_joker(seed, 'j_todo_list')
  for _ = 1, 4 do
    act_select_blind(seed)
    act_play(seed, { 1, 2, 3, 4, 5 })
    act_cash_out(seed) -- To Do re-rolls
    act_set_dollars(seed, 40)
    act_end_shop(seed)
  end
end

-- Invisible Joker: after >=2 rounds held, selling duplicates a random other
-- joker.
local function scenario_invisible(seed)
  assert(D.new_run(seed))
  emit(seed, "start")
  act_craft_joker(seed, 'j_invisible') -- slot 0
  act_craft_joker(seed, 'j_joker')     -- slot 1 (duplication target)
  act_select_blind(seed)
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed) -- invis_rounds -> 1
  act_set_dollars(seed, 40)
  act_end_shop(seed)
  act_select_blind(seed)
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed) -- invis_rounds -> 2
  act_set_dollars(seed, 40)
  act_sell_joker(seed, 0) -- sell Invisible -> duplicate
end

-- Perkeo: a consumable in inventory is negative-copied at shop close (must
-- be an actual shop — play a round first).
local function scenario_perkeo(seed)
  assert(D.new_run(seed))
  emit(seed, "start")
  act_select_blind(seed)
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed) -- -> SHOP
  act_set_dollars(seed, 40)
  act_craft_joker(seed, 'j_perkeo')
  act_craft_consumable(seed, 'c_fool')
  act_end_shop(seed) -- Perkeo copies c_fool as negative
  act_select_blind(seed)
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
end

-- Scenario 2 (boss flows): Chicot disables the boss at set_blind; Luchador
-- disables it when sold mid-blind.
local function scenario_boss(seed)
  assert(D.new_run(seed))
  emit(seed, "start")
  -- Reach the ante-1 boss (Small, Big, then Boss).
  act_select_blind(seed); act_play(seed, { 1, 2, 3, 4, 5 }); act_cash_out(seed)
  act_set_dollars(seed, 40); act_end_shop(seed)
  act_select_blind(seed); act_play(seed, { 1, 2, 3, 4, 5 }); act_cash_out(seed)
  act_set_dollars(seed, 40)
  -- Chicot in the shop -> boss auto-disabled at select.
  act_craft_joker(seed, 'j_chicot')
  act_end_shop(seed)
  act_select_blind(seed) -- Boss: Chicot disables it
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
  act_set_dollars(seed, 40)
  -- Sell Chicot, craft Luchador; next boss (ante 2) disabled by SELLING it
  -- mid-blind.
  act_sell_joker(seed, 0)
  act_end_shop(seed)
  act_select_blind(seed); act_play(seed, { 1, 2, 3, 4, 5 }); act_cash_out(seed)
  act_set_dollars(seed, 40); act_end_shop(seed)
  act_select_blind(seed); act_play(seed, { 1, 2, 3, 4, 5 }); act_cash_out(seed)
  act_set_dollars(seed, 40)
  act_craft_joker(seed, 'j_luchador')
  act_end_shop(seed)
  act_select_blind(seed) -- Boss (ante 2), still enabled
  act_play_live(seed, { 1 }) -- keep the blind alive
  act_sell_joker(seed, 0)    -- sell Luchador -> boss disabled
end

scenario_todo('TESTSEED')
scenario_invisible('AAAAAAAA')
scenario_perkeo('7NPU2LVS')
scenario_ceremonial('BALATRO1')
scenario_boss('ABCDEFGH')

io.stderr:write('wave-9 game-flow fixtures done @ ', string.format('%.1fs', os.clock()), '\n')
