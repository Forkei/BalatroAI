-- Challenge pool probes: starts ONE real challenge run (headless oracle, D.new_run(seed, {challenge = ...})) and drives
-- it through `rounds` rounds of instant wins (zero the blind, play five cards, cash out), recording what the item pools
-- produce under the challenge's restrictions (`banned_keys`, game.lua:2127-2148): the boss of every ante, the ante
-- vouchers, the Small / Big skip tags, both booster packs, the whole shop (jokers, consumables, playing cards) and
-- two rerolls. No rule, no purchase, no joker action is involved: it isolates the POOLS. engine/tests/
-- challenge_pool_parity.rs replays the same rolls with the engine's own constructor and item_gen and must match every row.
--
-- The rows are the ones of tools/item_gen_parity/gen_vectors.lua (RUN / START / ANTE / SHOP / RR), plus
-- RUN <challenge id> <seed> <rounds>.
--
-- Run from tools/headless_oracle (ONE scenario per LuaJIT process: the harness leaks state between runs):
--   cd tools/headless_oracle
--   luajit ../challenge_pools/gen_vectors.lua c_jokerless_1 POOLSEED1 23 > one.tsv
-- tools/challenge_pools/regen.sh runs all 20 challenges x 2 seeds and writes
-- engine/tests/fixtures/challenge_pool_vectors.tsv.

local D = dofile("driver.lua")

local cid = arg and arg[1] or "c_omelette_1"
local seed = arg and arg[2] or "POOLSEED1"
local rounds = tonumber(arg and arg[3] or "23")

local ch = G.CHALLENGES[get_challenge_int_from_id(cid)]
assert(ch, "unknown challenge " .. cid)

local function card_cell(c)
  return table.concat({
    c.config.center_key or '-',
    (c.config.center_key == 'c_base' or (c.config.center_key or ''):match('^m_'))
      and (c.config.card_key or '-') or '-',
    c.edition and c.edition.type or '-',
    tostring(c.cost),
  }, ':')
end

local function slots_str(area)
  local t = {}
  for _, c in ipairs(area.cards) do t[#t + 1] = card_cell(c) end
  return table.concat(t, ';')
end

local function emit_shop(round)
  local vc = G.shop_vouchers.cards[1]
  local packs = {}
  for _, c in ipairs(G.shop_booster.cards) do
    packs[#packs + 1] = (c.config.center_key or '?') .. ':' .. tostring(c.cost)
  end
  io.write('SHOP\t', round, '\t', G.GAME.round_resets.ante, '\t',
    slots_str(G.shop_jokers), '\t',
    vc and (vc.config.center_key .. ':' .. tostring(vc.cost)) or '-', '\t',
    table.concat(packs, ';'), '\n')
end

local function emit_ante_state(tag)
  io.write(tag, '\t', G.GAME.round_resets.ante, '\t',
    G.GAME.round_resets.blind_choices.Boss, '\t',
    G.GAME.current_round.voucher, '\t',
    G.GAME.round_resets.blind_tags.Small, '\t',
    G.GAME.round_resets.blind_tags.Big, '\n')
end

local function close_shop_areas()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
end

assert(D.new_run(seed, { challenge = ch }))
io.write('RUN\t', cid, '\t', seed, '\t', rounds, '\n')
io.write('START\t', G.GAME.round_resets.blind_choices.Boss, '\t',
  G.GAME.current_round.voucher, '\t',
  G.GAME.round_resets.blind_tags.Small, '\t',
  G.GAME.round_resets.blind_tags.Big, '\n')

for round = 1, rounds do
  assert(G.STATE == G.STATES.BLIND_SELECT,
    seed .. ' round ' .. round .. ': expected BLIND_SELECT, got ' .. tostring(G.STATE))
  local was_boss = G.GAME.blind_on_deck == 'Boss'
  assert(D.select_blind())
  G.GAME.blind.chips = 0
  local n = math.min(5, #G.hand.cards)
  local pos = {}
  for i = 1, n do pos[i] = i end
  assert(D.play(pos))
  assert(G.STATE == G.STATES.ROUND_EVAL,
    seed .. ' round ' .. round .. ': expected ROUND_EVAL, got ' .. tostring(G.STATE))
  assert(D.cash_out())
  assert(G.STATE == G.STATES.SHOP,
    seed .. ' round ' .. round .. ': expected SHOP, got ' .. tostring(G.STATE))

  if was_boss then emit_ante_state('ANTE') end
  emit_shop(round)

  local rerolls = ({ 1, 2, 0 })[(round - 1) % 3 + 1]
  for k = 1, rerolls do
    G.GAME.dollars = 100 -- rerolls are driven directly; keep money a non-issue
    assert(D.reroll_shop())
    io.write('RR\t', round, '\t', k, '\t', slots_str(G.shop_jokers), '\n')
  end
  G.GAME.dollars = 4 -- Luxury Tax: no hand size lost to the money poll between rounds

  assert(D.end_shop())
  close_shop_areas()
end
io.stderr:write(cid, ' ', seed, ' done @ ', string.format('%.1fs', os.clock()), '\n')
