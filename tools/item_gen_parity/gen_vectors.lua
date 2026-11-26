-- Item-generation parity vectors: drives the REAL game (headless oracle)
-- through antes 1-3 of full runs and records boss choices, ante vouchers,
-- blind tags, booster packs and full shop contents (including rerolls).
-- The Rust test engine/tests/item_gen_parity.rs replays the identical
-- sequence with balatro_engine::item_gen and must match every line.
--
-- Per seed, per round r = 1..9 (Small/Big/Boss x antes 1..3):
--   select blind -> zero its chip requirement -> play 5 cards -> cash out.
--   The cash-out opens the shop; on boss rounds the ante has already
--   advanced and the new voucher/tags/boss were rolled (end_round at
--   state_events.lua:263, cash_out at button_callbacks.lua:2949-2954).
--   After each shop the card areas are torn down with the real
--   CardArea:remove — in the real game the shop UIBox removal cascades
--   into it (engine/ui.lua:270 -> UIElement:remove -> CardArea:remove),
--   but the harness stubs UIBox, so without this the previous voucher
--   card would leak into the next voucher roll's exclusion check.
--
-- Output TSV rows:
--   POOL\t<name>\t<comma keys>          (once; raw pool order cross-check)
--   RUN\t<seed>\t<playing_card_rate>
--   START\t<boss>\t<voucher>\t<tagSmall>\t<tagBig>
--   ANTE\t<ante>\t<boss>\t<voucher>\t<tagSmall>\t<tagBig>   (after each boss)
--   SHOP\t<round>\t<ante>\t<slots>\t<voucher:cost>\t<pack:cost;pack:cost>
--   RR\t<round>\t<n>\t<slots>                                (reroll result)
--   slots = center:front:edition:cost joined by ';' ('-' where absent)
--
-- Run from tools/headless_oracle (harness resolves vendor paths there):
--   cd tools/headless_oracle
--   luajit ../item_gen_parity/gen_vectors.lua > ../../engine/tests/fixtures/item_gen_vectors.tsv

local D = dofile("driver.lua")

local function pool_row(name, t)
  local keys = {}
  for _, v in ipairs(t) do keys[#keys + 1] = v.key end
  io.write('POOL\t', name, '\t', table.concat(keys, ','), '\n')
end

-- Raw pool orders (validates content.rs ordering + membership).
pool_row('Joker1', G.P_JOKER_RARITY_POOLS[1])
pool_row('Joker2', G.P_JOKER_RARITY_POOLS[2])
pool_row('Joker3', G.P_JOKER_RARITY_POOLS[3])
pool_row('Joker4', G.P_JOKER_RARITY_POOLS[4])
pool_row('Tarot', G.P_CENTER_POOLS.Tarot)
pool_row('Planet', G.P_CENTER_POOLS.Planet)
pool_row('Spectral', G.P_CENTER_POOLS.Spectral)
pool_row('Voucher', G.P_CENTER_POOLS.Voucher)
pool_row('Tag', G.P_CENTER_POOLS.Tag)
pool_row('Booster', G.P_CENTER_POOLS.Booster)
do -- P_CARDS keys as pseudorandom_element sorts them
  local keys = {}
  for k in pairs(G.P_CARDS) do keys[#keys + 1] = k end
  table.sort(keys)
  io.write('POOL\tFRONTS\t', table.concat(keys, ','), '\n')
end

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

-- Real shop teardown (see header comment).
local function close_shop_areas()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
end

local seeds = {
  { 'TESTSEED', 0 }, { 'AAAAAAAA', 0 }, { '7NPU2LVS', 0 }, { 'ALEEB7HB', 0 },
  { 'IGOTNOTH', 0 }, { 'OOOOO155', 0 }, { 'BALATRO1', 0 }, { 'QWERTYUI', 0 },
  -- playing_card_rate bumped to exercise the Base-card shop path
  -- ('front' stream, c_base costs); mirrored in the Rust ctx.
  { 'CARDS888', 8 }, { 'ZZZZ4444', 8 },
}

for _, sd in ipairs(seeds) do
  local seed, pc_rate = sd[1], sd[2]
  assert(D.new_run(seed))
  if pc_rate > 0 then G.GAME.playing_card_rate = pc_rate end
  io.write('RUN\t', seed, '\t', pc_rate, '\n')
  io.write('START\t', G.GAME.round_resets.blind_choices.Boss, '\t',
    G.GAME.current_round.voucher, '\t',
    G.GAME.round_resets.blind_tags.Small, '\t',
    G.GAME.round_resets.blind_tags.Big, '\n')

  for round = 1, 9 do
    assert(G.STATE == G.STATES.BLIND_SELECT,
      seed .. ' round ' .. round .. ': expected BLIND_SELECT, got ' .. tostring(G.STATE))
    local was_boss = G.GAME.blind_on_deck == 'Boss'
    assert(D.select_blind())
    -- Win instantly: zero the requirement, then play a legal 5-card hand.
    G.GAME.blind.chips = 0
    assert(D.play({ 1, 2, 3, 4, 5 }))
    assert(G.STATE == G.STATES.ROUND_EVAL,
      seed .. ' round ' .. round .. ': expected ROUND_EVAL, got ' .. tostring(G.STATE))
    assert(D.cash_out())
    assert(G.STATE == G.STATES.SHOP,
      seed .. ' round ' .. round .. ': expected SHOP, got ' .. tostring(G.STATE))

    if was_boss then emit_ante_state('ANTE') end
    emit_shop(round)

    local rerolls = ({ 1, 2, 0 })[(round - 1) % 3 + 1]
    for n = 1, rerolls do
      G.GAME.dollars = 100 -- rerolls are driven directly; keep money a non-issue
      assert(D.reroll_shop())
      io.write('RR\t', round, '\t', n, '\t', slots_str(G.shop_jokers), '\n')
    end

    assert(D.end_shop())
    close_shop_areas()
  end
  io.stderr:write('seed ', seed, ' done @ ', string.format('%.1fs', os.clock()), '\n')
  io.stderr:flush()
end
