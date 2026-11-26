-- Tier-2 (starting-inventory) + Tier-3 (run-dynamic) deck parity traces.
-- Drives the REAL headless oracle and records the deck-sensitive state the
-- Rust engine must reproduce. engine/tests/deck_parity.rs (deck_tier_matches_
-- oracle) replays the identical tokens through balatro_engine and matches
-- every line.
--
-- Row types:
--   DI  deck seed cons_slots joker_slots hand_size dollars spectral_rate
--         boss voucher tag_small tag_big cons_csv vouchers_csv
--       -- start-of-run inventory snapshot (Magic/Nebula/Ghost/Zodiac +
--          Red control). cons_csv = starting consumable center keys in slot
--          order; vouchers_csv = SORTED used_vouchers. boss/voucher/tags
--          certify that the deck's redeemed vouchers gate the start-of-run
--          pool draws identically to the game. '-' marks an empty list.
--   DA  deck seed round kind tags_csv
--       -- Anaglyph: after each round's play (ROUND_EVAL), the G.GAME.tags
--          keys. A Double Tag appears only after the BOSS round is defeated.
--   DP  deck seed score
--       -- Plasma final_scoring_step balance: the single-play round score
--          (G.GAME.chips) of {1,2,3,4,5} on the small blind. Red control
--          scores chips*mult; Plasma scores floor((chips+mult)/2)^2.
--
-- Run from tools/headless_oracle:
--   luajit ../deck_parity/gen_tier.lua > ../../engine/tests/fixtures/deck_tier_vectors.tsv

local D = dofile("driver.lua")

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local function sorted_used_vouchers()
  local vs = {}
  for k, v in pairs(G.GAME.used_vouchers) do if v then vs[#vs + 1] = k end end
  table.sort(vs)
  return vs
end

local function csv(list)
  if #list == 0 then return '-' end
  return table.concat(list, ',')
end

local function cons_keys()
  local t = {}
  for _, c in ipairs(G.consumeables.cards) do t[#t + 1] = c.config.center_key end
  return t
end

local function tag_keys()
  local t = {}
  for _, tg in ipairs(G.GAME.tags or {}) do t[#t + 1] = tg.key end
  return t
end

-- ---------------------------------------------------------------------------
-- DI: Tier-2 starting-inventory snapshots (+ Red control).
-- ---------------------------------------------------------------------------
local inv_decks = { 'b_red', 'b_magic', 'b_nebula', 'b_ghost', 'b_zodiac' }
local inv_seeds = { 'TESTSEED', 'BALATRO1', 'AAAAAAAA' }

for _, seed in ipairs(inv_seeds) do
  for _, deck in ipairs(inv_decks) do
    assert(D.new_run(seed, { deck = deck, stake = 1 }))
    io.write(string.format("DI\t%s\t%s\t%d\t%d\t%d\t%.0f\t%g\t%s\t%s\t%s\t%s\t%s\t%s\n",
      deck, seed,
      G.consumeables.config.card_limit,
      G.jokers.config.card_limit,
      G.GAME.starting_params.hand_size,
      G.GAME.dollars,
      G.GAME.spectral_rate,
      G.GAME.round_resets.blind_choices.Boss,
      tostring(G.GAME.current_round.voucher),
      G.GAME.round_resets.blind_tags.Small,
      G.GAME.round_resets.blind_tags.Big,
      csv(cons_keys()),
      csv(sorted_used_vouchers())))
  end
end

-- ---------------------------------------------------------------------------
-- DA: Anaglyph Double-Tag-on-boss-defeat. Play through ante 1 (small, big,
-- boss) with the blind requirement zeroed to win instantly, dumping the run
-- tags after each round's play. The Double Tag appears only after the boss.
-- ---------------------------------------------------------------------------
local da_seeds = { 'TESTSEED', 'AAAAAAAA' }

for _, seed in ipairs(da_seeds) do
  assert(D.new_run(seed, { deck = 'b_anaglyph', stake = 1 }))
  for round = 1, 3 do
    if G.STATE ~= G.STATES.BLIND_SELECT then break end
    local kind = G.GAME.blind_on_deck  -- 'Small' / 'Big' / 'Boss'
    assert(D.select_blind())
    G.GAME.blind.chips = 0
    assert(D.play({ 1, 2, 3, 4, 5 }))
    assert(G.STATE == G.STATES.ROUND_EVAL, 'expected round eval after play')
    io.write(string.format("DA\t%s\t%s\t%d\t%s\t%s\n",
      'b_anaglyph', seed, round, kind, csv(tag_keys())))
    assert(D.cash_out())
    for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
      if a and a.cards then a:remove() end
    end
    assert(D.end_shop())
  end
end

-- ---------------------------------------------------------------------------
-- DP: Plasma final_scoring_step score balance. Play {1,2,3,4,5} on the small
-- blind (real requirement) and dump the round score. Red is the control.
-- ---------------------------------------------------------------------------
local dp_seeds = { 'TESTSEED', 'BALATRO1', 'AAAAAAAA' }

for _, seed in ipairs(dp_seeds) do
  for _, deck in ipairs({ 'b_red', 'b_plasma' }) do
    assert(D.new_run(seed, { deck = deck, stake = 1 }))
    assert(D.select_blind())
    assert(D.play({ 1, 2, 3, 4, 5 }))
    io.write(string.format("DP\t%s\t%s\t%.0f\n", deck, seed, G.GAME.chips))
  end
end
