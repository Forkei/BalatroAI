-- Stake parity traces: drives the REAL game (headless oracle) at several
-- stakes (White=1 .. Gold=8) and records the stake-sensitive state that the
-- Rust engine must reproduce. engine/tests/stake_parity.rs replays the
-- identical tokens through balatro_engine::game::Game and matches every line.
--
-- IMPORTANT (certification): every run below is created through the driver's
-- D.new_run, which calls the REAL `G:start_run{stake=...}` (driver.lua:57).
-- That path runs Game:start_run's stake-modifier ladder (game.lua:2049-2059).
-- It does NOT use harness.lua's M.start_run helper (which hardcodes stake=1
-- and omits the ladder) — M.start_run is never invoked on the driver path.
--
-- Row types:
--   BR  seed stake ante amount            -- get_blind_amount(ante) (pure)
--   ST  seed stake discards blind_dollars blind_chips
--                                         -- start-of-run: Blue -1 discard,
--                                            Red small-blind $0, scaling*mult
--   T   seed stake action state dollars hands discards ante round
--         blind_chips blind_dollars shop owned
--       shop  = center:edition:cost:E:P:R ; ...   ('-' outside shop)
--       owned = center:edition:sell:E:P:R:tally:debuff ; ...  ('-' if none)
--       (E/P/R = eternal/perishable/rental as 0/1; tally = perish_tally)
--
-- Run from tools/headless_oracle (harness resolves vendor paths there):
--   cd tools/headless_oracle
--   luajit ../stake_parity/gen_vectors.lua > ../../engine/tests/fixtures/stake_vectors.tsv

local D = dofile("driver.lua")

-- Jokers whose scoring/end-round/add_to_deck behavior is implemented in the
-- engine (same domain as tools/shop_actions_parity SAFE_KEEP): kept jokers
-- must not perturb dollars/hands/discards vs the oracle. Kept so their
-- sticker dynamics (rental payment, perishable countdown) are observed
-- across rounds.
local SAFE_KEEP = {}
for _, k in ipairs({
  'j_joker', 'j_jolly', 'j_zany', 'j_mad', 'j_crazy', 'j_droll', 'j_sly',
  'j_wily', 'j_clever', 'j_devious', 'j_crafty', 'j_greedy_joker',
  'j_lusty_joker', 'j_wrathful_joker', 'j_gluttenous_joker', 'j_odd_todd',
  'j_even_steven', 'j_scholar', 'j_half', 'j_misprint', 'j_green_joker',
  'j_supernova', 'j_ride_the_bus', 'j_scary_face', 'j_smiley', 'j_abstract',
  'j_banner', 'j_mystic_summit',
  'j_walkie_talkie', 'j_fibonacci', 'j_bloodstone', 'j_arrowhead',
  'j_onyx_agate', 'j_rough_gem', 'j_ticket', 'j_wee', 'j_photograph',
  'j_baron', 'j_shoot_the_moon', 'j_popcorn', 'j_trousers', 'j_gros_michel',
  'j_cavendish', 'j_business',
  'j_duo', 'j_trio', 'j_family', 'j_order', 'j_tribe', 'j_flower_pot',
  'j_seeing_double', 'j_acrobat', 'j_ramen',
  'j_golden', 'j_rocket', 'j_delayed_grat', 'j_cloud_9', 'j_to_the_moon',
  'j_credit_card', 'j_egg', 'j_faceless', 'j_reserved_parking', 'j_mr_bones',
  'j_satellite', 'j_bootstraps',
  'j_juggler', 'j_drunkard', 'j_chaos',
}) do SAFE_KEEP[k] = true end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local function b01(x) return x and 1 or 0 end

local function shop_str()
  if not (G.STATE == G.STATES.SHOP and G.shop_jokers and G.shop_jokers.cards) then
    return '-'
  end
  local t = {}
  for _, c in ipairs(G.shop_jokers.cards) do
    t[#t + 1] = table.concat({
      c.config.center_key or '-',
      c.edition and c.edition.type or '-',
      tostring(c.cost),
      b01(c.ability and c.ability.eternal),
      b01(c.ability and c.ability.perishable),
      b01(c.ability and c.ability.rental),
    }, ':')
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
      b01(c.ability and c.ability.eternal),
      b01(c.ability and c.ability.perishable),
      b01(c.ability and c.ability.rental),
      tostring((c.ability and c.ability.perish_tally) or 0),
      b01(c.debuff),
    }, ':')
  end
  return #t > 0 and table.concat(t, ';') or '-'
end

local function emit_T(seed, stake, action)
  local cr = G.GAME.current_round
  io.write(string.format("T\t%s\t%d\t%s\t%s\t%.0f\t%d\t%d\t%d\t%d\t%.0f\t%.0f\t%s\t%s\n",
    seed, stake, action, state_name(),
    G.GAME.dollars,
    cr.hands_left, cr.discards_left,
    G.GAME.round_resets.ante, G.GAME.round or 0,
    G.GAME.blind and G.GAME.blind.chips or 0,
    G.GAME.blind and G.GAME.blind.dollars or 0,
    shop_str(), owned_str()))
end

local function affordable(cost)
  return cost <= G.GAME.dollars - G.GAME.bankrupt_at
end

-- Buy the cheapest affordable SAFE_KEEP Joker with slot space and KEEP it,
-- so its stickers persist across rounds. Emits the buy action.
local function buy_keep_joker(seed, stake)
  local best, best_i = nil, nil
  for i, c in ipairs(G.shop_jokers.cards) do
    if c.ability.set == 'Joker' and SAFE_KEEP[c.config.center_key]
      and (affordable(c.cost) or c.cost == 0) then
      local negative = c.edition and c.edition.negative
      local space = #G.jokers.cards < G.jokers.config.card_limit + (negative and 1 or 0)
      if space and (not best or c.cost < best.cost) then
        best, best_i = c, i
      end
    end
  end
  if not best then return end
  G.FUNCS.buy_from_shop({ config = { ref_table = best } })
  assert(D.pump())
  emit_T(seed, stake, 'buy_joker:' .. (best_i - 1))
end

-- Real shop teardown (UIBox stub): clear unsold cards' used_jokers marks.
local function close_shop_areas()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
end

-- ---------------------------------------------------------------------------
-- Part 1: BR + ST rows (all stakes; cheap — no rounds played).
-- ---------------------------------------------------------------------------
local pure_seeds = { 'TESTSEED', 'BALATRO1' }
for _, seed in ipairs(pure_seeds) do
  for stake = 1, 8 do
    assert(D.new_run(seed, { stake = stake }))
    for ante = 1, 12 do
      io.write(string.format("BR\t%s\t%d\t%d\t%.0f\n",
        seed, stake, ante, get_blind_amount(ante)))
    end
    -- Start-of-run: discards (Blue), then select Small to read its $reward
    -- (Red) and chips (scaling * mult=1 * ante_scaling).
    local start_discards = G.GAME.current_round.discards_left
    assert(D.select_blind())
    io.write(string.format("ST\t%s\t%d\t%d\t%.0f\t%.0f\n",
      seed, stake, start_discards,
      G.GAME.blind.dollars, G.GAME.blind.chips))
  end
end

-- ---------------------------------------------------------------------------
-- Part 2: driven dynamics traces. Stakes chosen to exercise each new sticker:
--   1 White (baseline: no stickers), 4 Black (eternal), 7 Orange
--   (eternal+perishable), 8 Gold (eternal+perishable+rental). Play through
--   ~9 rounds, keeping SAFE_KEEP jokers so rental payment and perishable
--   countdown are observed. Blind requirement is zeroed to fast-forward;
--   the Rust replay zeroes Game::blind.chips the same way.
-- ---------------------------------------------------------------------------
local dyn_seeds = { 'TESTSEED', 'AAAAAAAA', '7NPU2LVS', 'ALEEB7HB', 'BALATRO1' }
local dyn_stakes = { 1, 4, 7, 8 }

for _, seed in ipairs(dyn_seeds) do
  for _, stake in ipairs(dyn_stakes) do
    assert(D.new_run(seed, { stake = stake }))
    emit_T(seed, stake, 'start')
    for round = 1, 9 do
      if G.STATE ~= G.STATES.BLIND_SELECT then break end
      assert(D.select_blind())
      emit_T(seed, stake, 'select_blind')
      -- Win instantly: zero the requirement, play a legal 5-card hand.
      G.GAME.blind.chips = 0
      assert(D.play({ 1, 2, 3, 4, 5 }))
      if G.STATE ~= G.STATES.ROUND_EVAL then
        emit_T(seed, stake, 'stop_not_eval')
        break
      end
      emit_T(seed, stake, 'play')
      assert(D.cash_out())
      emit_T(seed, stake, 'cash_out')
      -- Fixed money so buys always afford; both sides replay set_dollars,
      -- so the next round's rental deduction is measured from here.
      G.GAME.dollars = 100
      emit_T(seed, stake, 'set_dollars:100')
      buy_keep_joker(seed, stake)
      close_shop_areas()
      assert(D.end_shop())
      emit_T(seed, stake, 'end_shop')
    end
  end
end
