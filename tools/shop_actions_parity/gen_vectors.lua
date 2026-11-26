-- Shop-actions parity traces: drives the REAL game (headless oracle)
-- through antes 1-3 with a fixed deterministic policy that exercises the
-- shop actions — buy joker / sell joker / reroll (cost escalation) / buy
-- voucher (apply_to_run effects) / buy pack (money only) — and records
-- state after every action. The Rust test engine/tests/shop_actions_parity.rs
-- replays the identical action tokens through balatro_engine::game::Game
-- and must match every line.
--
-- Blind rounds are fast-forwarded like item_gen_parity: select the blind,
-- zero its chip requirement, play hand positions 1-5 (the Rust replay
-- zeroes Game::blind.chips the same way), cash out into the shop.
--
-- Kept jokers are restricted to SAFE_KEEP: keys whose scoring/end-round
-- behavior is implemented in the engine (wave 1/2/3/5 parity suites) or
-- whose only effects are the game-side add_to_deck ones the engine now
-- models (Juggler/Drunkard/Chaos/Credit Card/To the Moon). Anything else
-- is bought and immediately sold (exercising the engine's inert
-- placeholder path without letting an unimplemented joker score).
-- Excluded on purpose: j_flash (reroll_shop hook), j_campfire
-- (selling_card hook), j_gift (extra_value), j_matador (debuffed_hand),
-- j_hologram, j_turtle_bean (end-round decay) — their shop-flow hooks are
-- not dispatched by the engine yet.
--
-- Output TSV rows:
--   T\tseed\taction\tstate\tdollars\tbankrupt\treroll_cost\thands\tdiscards
--     \thand_size\tante\tround\tjoker_limit\tshop\tvoucher\tboosters\towned
--   PK\tseed\tdollars           (after buy_pack: money only — pack opening
--                                is skipped in the engine, RNG diverges)
--   shop   = center:front:edition:cost;... ('-' outside the shop)
--   owned  = center:edition:sell_cost;...  ('-' when no jokers)
--
-- Run from tools/headless_oracle (harness resolves vendor paths there):
--   cd tools/headless_oracle
--   luajit ../shop_actions_parity/gen_vectors.lua > ../../engine/tests/fixtures/shop_actions_vectors.tsv

local D = dofile("driver.lua")

local SAFE_KEEP = {}
for _, k in ipairs({
  -- wave 1
  'j_joker', 'j_jolly', 'j_zany', 'j_mad', 'j_crazy', 'j_droll', 'j_sly',
  'j_wily', 'j_clever', 'j_devious', 'j_crafty', 'j_greedy_joker',
  'j_lusty_joker', 'j_wrathful_joker', 'j_gluttenous_joker', 'j_odd_todd',
  'j_even_steven', 'j_scholar', 'j_half', 'j_misprint', 'j_green_joker',
  'j_supernova', 'j_ride_the_bus', 'j_scary_face', 'j_smiley', 'j_abstract',
  'j_banner', 'j_mystic_summit',
  -- wave 2
  'j_walkie_talkie', 'j_fibonacci', 'j_bloodstone', 'j_arrowhead',
  'j_onyx_agate', 'j_rough_gem', 'j_ticket', 'j_wee', 'j_photograph',
  'j_baron', 'j_shoot_the_moon', 'j_popcorn', 'j_trousers', 'j_gros_michel',
  'j_cavendish', 'j_business',
  -- wave 3
  'j_duo', 'j_trio', 'j_family', 'j_order', 'j_tribe', 'j_flower_pot',
  'j_seeing_double', 'j_acrobat', 'j_ramen',
  -- wave 5
  'j_golden', 'j_rocket', 'j_delayed_grat', 'j_cloud_9', 'j_to_the_moon',
  'j_credit_card', 'j_egg', 'j_faceless', 'j_reserved_parking', 'j_mr_bones',
  'j_satellite', 'j_bootstraps',
  -- game-side add_to_deck effects only
  'j_juggler', 'j_drunkard', 'j_chaos',
}) do SAFE_KEEP[k] = true end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local function shop_cell(c)
  return table.concat({
    c.config.center_key or '-',
    (c.config.center_key == 'c_base' or (c.config.center_key or ''):match('^m_'))
      and (c.config.card_key or '-') or '-',
    c.edition and c.edition.type or '-',
    tostring(c.cost),
  }, ':')
end

local function shop_str()
  if not (G.shop and G.shop_jokers and G.shop_jokers.cards) then return '-' end
  local t = {}
  for _, c in ipairs(G.shop_jokers.cards) do t[#t + 1] = shop_cell(c) end
  return #t > 0 and table.concat(t, ';') or ''
end

local function voucher_str()
  if not (G.shop and G.shop_vouchers) then return '-' end
  local v = G.shop_vouchers.cards and G.shop_vouchers.cards[1]
  return v and (v.config.center_key .. ':' .. tostring(v.cost)) or '-'
end

local function boosters_str()
  if not (G.shop and G.shop_booster and G.shop_booster.cards) then return '-' end
  local t = {}
  for _, c in ipairs(G.shop_booster.cards) do
    t[#t + 1] = (c.config.center_key or '?') .. ':' .. tostring(c.cost)
  end
  return #t > 0 and table.concat(t, ';') or ''
end

local function owned_str()
  local t = {}
  for _, c in ipairs(G.jokers.cards) do
    t[#t + 1] = table.concat({
      c.config.center_key,
      c.edition and c.edition.type or '-',
      tostring(c.sell_cost),
    }, ':')
  end
  return #t > 0 and table.concat(t, ';') or '-'
end

local function in_shop()
  return G.STATE == G.STATES.SHOP
end

local function emit(seed, action)
  io.write(string.format("T\t%s\t%s\t%s\t%.0f\t%.0f\t%.0f\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s\n",
    seed, action, state_name(),
    G.GAME.dollars, G.GAME.bankrupt_at, G.GAME.current_round.reroll_cost,
    G.GAME.current_round.hands_left, G.GAME.current_round.discards_left,
    G.hand.config.card_limit,
    G.GAME.round_resets.ante, G.GAME.round or 0,
    G.jokers.config.card_limit,
    in_shop() and shop_str() or '-',
    in_shop() and voucher_str() or '-',
    in_shop() and boosters_str() or '-',
    owned_str()))
end

local function affordable(cost)
  return cost <= G.GAME.dollars - G.GAME.bankrupt_at
end

-- Buy the cheapest affordable Joker-set shop card (lowest index on ties);
-- keep it only when SAFE_KEEP, else sell it right back. Emits the actions.
local function buy_cheapest_joker(seed)
  local best, best_i = nil, nil
  for i, c in ipairs(G.shop_jokers.cards) do
    if c.ability.set == 'Joker' and (affordable(c.cost) or c.cost == 0) then
      local negative = c.edition and c.edition.negative
      local space = #G.jokers.cards < G.jokers.config.card_limit + (negative and 1 or 0)
      if space and (not best or c.cost < best.cost) then
        best, best_i = c, i
      end
    end
  end
  if not best then return end
  local key = best.config.center_key
  G.FUNCS.buy_from_shop({ config = { ref_table = best } })
  assert(D.pump())
  emit(seed, 'buy_joker:' .. (best_i - 1))
  if not SAFE_KEEP[key] then
    local n = #G.jokers.cards
    G.FUNCS.sell_card({ config = { ref_table = G.jokers.cards[n] } })
    assert(D.pump())
    emit(seed, 'sell_joker:' .. (n - 1))
  end
end

local function do_reroll(seed)
  local cost = G.GAME.current_round.reroll_cost
  if cost ~= 0 and not affordable(cost) then return end
  assert(D.reroll_shop())
  emit(seed, 'reroll')
end

local function set_dollars(seed, n)
  G.GAME.dollars = n
  emit(seed, 'set_dollars:' .. n)
end

local function buy_voucher(seed)
  local v = G.shop_vouchers.cards and G.shop_vouchers.cards[1]
  if not v then return end
  if not affordable(v.cost) then return end
  G.FUNCS.use_card({ config = { ref_table = v } })
  assert(D.pump())
  emit(seed, 'buy_voucher')
end

local function sell_first_joker(seed)
  if #G.jokers.cards == 0 then return end
  G.FUNCS.sell_card({ config = { ref_table = G.jokers.cards[1] } })
  assert(D.pump())
  emit(seed, 'sell_joker:0')
end

-- Real shop teardown: in the game the shop UIBox removal cascades into
-- CardArea:remove -> Card:remove for every unsold card, clearing their
-- used_jokers marks. The harness stubs UIBox, so do it explicitly
-- (same as tools/item_gen_parity/gen_vectors.lua).
local function close_shop_areas()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
end

local seeds = { 'TESTSEED', 'AAAAAAAA', '7NPU2LVS', 'ALEEB7HB', 'IGOTNOTH',
  'OOOOO155', 'BALATRO1', 'QWERTYUI' }

for _, seed in ipairs(seeds) do
  assert(D.new_run(seed))
  emit(seed, 'start')

  for round = 1, 9 do
    assert(G.STATE == G.STATES.BLIND_SELECT,
      seed .. ' round ' .. round .. ': expected BLIND_SELECT, got ' .. tostring(G.STATE))
    assert(D.select_blind())
    emit(seed, 'select_blind')
    -- Sell mid-blind once (round 5) to exercise selling during a round.
    if round == 5 and #G.jokers.cards > 0 then
      sell_first_joker(seed)
    end
    -- Win instantly: zero the requirement, then play a legal 5-card hand.
    G.GAME.blind.chips = 0
    assert(D.play({ 1, 2, 3, 4, 5 }))
    assert(G.STATE == G.STATES.ROUND_EVAL,
      seed .. ' round ' .. round .. ': expected ROUND_EVAL, got ' .. tostring(G.STATE))
    emit(seed, 'play')
    if round == 5 then
      -- Force the round-5 shop voucher so the Clearance Sale discount path
      -- (set_cost sweep over the open shop) is always exercised. Both sides
      -- overwrite the pre-rolled current_round.voucher before the shop
      -- opens; no RNG stream is touched.
      G.GAME.current_round.voucher = 'v_clearance_sale'
      emit(seed, 'force_voucher:v_clearance_sale')
    end
    assert(D.cash_out())
    assert(G.STATE == G.STATES.SHOP,
      seed .. ' round ' .. round .. ': expected SHOP, got ' .. tostring(G.STATE))
    emit(seed, 'cash_out')

    if round == 1 then
      buy_cheapest_joker(seed)
      do_reroll(seed)
    elseif round == 2 then
      set_dollars(seed, 30)
      buy_voucher(seed)
      do_reroll(seed)
    elseif round == 3 then
      set_dollars(seed, 25)
      do_reroll(seed)
      do_reroll(seed)
      buy_cheapest_joker(seed)
    elseif round == 4 then
      set_dollars(seed, 40)
      buy_voucher(seed)
      sell_first_joker(seed)
    elseif round == 5 then
      set_dollars(seed, 30)
      buy_voucher(seed) -- forced v_clearance_sale: discounts the open shop
      do_reroll(seed)
      buy_cheapest_joker(seed)
    elseif round == 6 then
      set_dollars(seed, 30)
      buy_voucher(seed)
    elseif round == 7 then
      buy_cheapest_joker(seed)
      do_reroll(seed)
    elseif round == 8 then
      set_dollars(seed, 30)
      buy_voucher(seed)
      sell_first_joker(seed)
    elseif round == 9 then
      -- Final action: buy a pack. The engine skips pack opening, so only
      -- the money is compared and the trace ends here.
      set_dollars(seed, 20)
      local p = G.shop_booster.cards and G.shop_booster.cards[1]
      if p then
        G.FUNCS.use_card({ config = { ref_table = p } })
        D.pump() -- pack-opening UI may not fully settle; money moves early
        io.write(string.format("PK\t%s\t%.0f\n", seed, G.GAME.dollars))
      end
      break
    end

    if round < 9 then
      assert(D.end_shop())
      close_shop_areas()
      emit(seed, 'end_shop')
    end
  end
  -- Tear down the final shop too: leftover G.shop_vouchers cards would
  -- leak into the NEXT seed's run-start voucher roll (the Voucher pool cull
  -- checks the live shop area, common_events.lua:1996-2000).
  close_shop_areas()
  io.stderr:write('seed ', seed, ' done @ ', string.format('%.1fs', os.clock()), '\n')
  io.stderr:flush()
end
