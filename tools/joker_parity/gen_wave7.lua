-- Wave-7 game-flow parity traces (integration pass): the REAL game driven
-- through full rounds with crafted jokers/consumables, exercising every
-- newly wired flow — setting_blind (Madness/Burglar/Marble/Cartomancer/
-- Riff-raff), first_hand_drawn (Certificate), selling (Campfire/Diet
-- Cola), reroll (Flash Card), pack open/pick/skip (Hallucination/Red Card
-- + all five pack kinds' contents), consumable use (Constellation/Fortune
-- Teller/Glass Joker + tarots/planets/spectrals through the game),
-- end-of-round decay (Popcorn/Turtle Bean/Ice Cream/Ramen eaten/Campfire
-- reset/Egg/Gift), and blue/purple seals.
--
-- The Rust test engine/tests/game_actions_parity.rs replays the identical
-- action tokens through balatro_engine::game::Game and compares the full
-- dump after every action.
--
-- Row: W7 <seed> <action> <state> <dollars> <hands> <discards> <hand_size>
--      <ante> <round> <joker_slots> <cons_slots> <tarot_total> <prob>
--      <last_tp> <deck_count> <jokers> <consumables> <hand> <pack>
--      <levels>
--   jokers = key[m,xm,ch,ex,sell];...   consumables = key:sell;...
--   hand   = front:center:seal;... (hand order)   pack = center:front:edition:seal;...
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave7.lua > ../../engine/tests/fixtures/game_actions_vectors.tsv

local D = dofile("driver.lua")

-- The harness noops set_consumeable_usage. Put the game's own back (kept by the harness as H.real): its run-state half is
-- real (Fortune Teller reads consumeable_usage_total.tarot, Satellite counts consumeable_usage planets, The Fool reads
-- last_tarot_planet through a double-deferred write); its profile bookkeeping runs harmlessly on the harness profile.
_G.set_consumeable_usage = D.H.real.set_consumeable_usage

local function fatal(...)
  io.stderr:write(...)
  io.stderr:write("\n")
  os.exit(1)
end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local TRACK_EX = {}
for _, k in ipairs({
  'j_selzer', 'j_hiker', 'j_lucky_cat', 'j_obelisk', 'j_vampire',
  'j_vagabond', 'j_8_ball', 'j_space', 'j_fortune_teller', 'j_trading',
  'j_burnt', 'j_flash', 'j_red_card', 'j_campfire', 'j_constellation',
  'j_hologram', 'j_glass', 'j_caino', 'j_madness', 'j_marble',
  'j_hallucination', 'j_burglar', 'j_riff_raff',
}) do TRACK_EX[k] = true end

local function jokers_str()
  local t = {}
  for _, jk in ipairs(G.jokers.cards) do
    local a = jk.ability
    local key = jk.config.center_key
    local ch = (type(a.extra) == 'table' and a.extra.chips) or 0
    -- Egg keeps its sell bonus in extra_value; Rocket its payout in
    -- extra.dollars — both live in the Rust `chips` slot.
    if key == 'j_egg' then ch = a.extra_value or 0 end
    if key == 'j_rocket' then ch = a.extra.dollars end
    local xm = (key == 'j_caino') and (a.caino_xmult or 1) or a.x_mult
    local ex = 0
    if key == 'j_turtle_bean' then ex = a.extra.h_size
    elseif type(a.extra) == 'number' and TRACK_EX[key] then ex = a.extra end
    t[#t + 1] = string.format("%s[%.17g,%.17g,%.17g,%.17g,%.17g]",
      key, a.mult, xm, ch, ex, jk.sell_cost)
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function consumables_str()
  local t = {}
  for _, c in ipairs(G.consumeables.cards) do
    t[#t + 1] = string.format("%s:%.17g", c.config.center_key, c.sell_cost)
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function hand_str()
  local t = {}
  for _, c in ipairs(G.hand.cards) do
    t[#t + 1] = string.format("%s:%s:%s", c.config.card_key,
      c.config.center_key or 'c_base', c.seal or '-')
  end
  return #t > 0 and table.concat(t, ";") or "~"
end

local function pack_str()
  if not (G.pack_cards and G.pack_cards.cards and #G.pack_cards.cards > 0) then return "~" end
  local t = {}
  for _, c in ipairs(G.pack_cards.cards) do
    t[#t + 1] = string.format("%s:%s:%s:%s",
      c.config.center_key or '-', c.config.card_key or '-',
      (c.edition and c.edition.type) or '-', c.seal or '-')
  end
  return table.concat(t, ";")
end

local HAND_ORDER = {
  'Flush Five', 'Flush House', 'Five of a Kind', 'Straight Flush',
  'Four of a Kind', 'Full House', 'Flush', 'Straight', 'Three of a Kind',
  'Two Pair', 'Pair', 'High Card',
}
local function levels_str()
  local t = {}
  for _, name in ipairs(HAND_ORDER) do t[#t + 1] = tostring(G.GAME.hands[name].level) end
  return table.concat(t, ",")
end

local function emit(seed, action)
  io.write(table.concat({
    "W7", seed, action, state_name(),
    string.format("%.17g", G.GAME.dollars),
    tostring(G.GAME.current_round.hands_left),
    tostring(G.GAME.current_round.discards_left),
    tostring(G.hand.config.card_limit),
    tostring(G.GAME.round_resets.ante),
    tostring(G.GAME.round or 0),
    tostring(G.jokers.config.card_limit),
    tostring(G.consumeables.config.card_limit),
    tostring((G.GAME.consumeable_usage_total and G.GAME.consumeable_usage_total.tarot) or 0),
    string.format("%.17g", G.GAME.probabilities.normal),
    G.GAME.last_tarot_planet or "-",
    tostring(#G.deck.cards),
    jokers_str(), consumables_str(), hand_str(), pack_str(), levels_str(),
  }, "\t"))
  io.write("\n")
end

-- ---------------------------------------------------------------- actions

local function act_craft_joker(seed, key, edition)
  if not G.P_CENTERS[key] then fatal("unknown center ", key) end
  add_joker(key, edition)
  assert(D.pump())
  emit(seed, "craft_joker:" .. key .. (edition and (":" .. edition) or ""))
end

local function act_craft_consumable(seed, key)
  add_joker(key)
  assert(D.pump())
  emit(seed, "craft_consumable:" .. key)
end

-- Craft a playing card straight into the hand (seal-flow coverage).
local function act_craft_hand_card(seed, front, center, seal)
  local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[front], G.P_CENTERS[center],
    { playing_card = (G.playing_card or 0) + 1 })
  G.playing_card = (G.playing_card or 0) + 1
  if seal then card:set_seal(seal, true, true) end
  table.insert(G.playing_cards, card)
  G.hand:emplace(card)
  assert(D.pump())
  emit(seed, "craft_hand_card:" .. front .. ":" .. center .. ":" .. (seal or "-"))
end

local function act_select_blind(seed)
  assert(D.select_blind())
  emit(seed, "select_blind")
end

local function act_play(seed, positions)
  G.GAME.blind.chips = 0 -- fast-forward: any play wins the round
  assert(D.play(positions))
  emit(seed, "play:" .. table.concat(positions, "."))
end

local function act_play_blind_live(seed, positions)
  -- Play WITHOUT zeroing the blind (mid-round actions follow).
  G.GAME.blind.chips = 1e300
  assert(D.play(positions))
  emit(seed, "play_live:" .. table.concat(positions, "."))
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

local function act_reroll(seed)
  assert(D.reroll_shop())
  emit(seed, "reroll")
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

-- Use the LAST consumable slot (the just-crafted card; Cartomancer et al.
-- may have filled earlier slots).
local function act_use_last(seed, targets)
  return act_use_consumable_impl(seed, #G.consumeables.cards - 1, targets)
end

function act_use_consumable_impl(seed, i, targets)
  local card = G.consumeables.cards[i + 1]
  if not card then fatal("no consumable at ", tostring(i)) end
  G.hand:unhighlight_all()
  for _, t in ipairs(targets or {}) do
    G.hand:add_to_highlighted(G.hand.cards[t])
  end
  card:update(1 / 60)
  if not card:can_use_consumeable(nil, true) or card:check_use() then
    fatal("use_consumable illegal: ", card.config.center_key)
  end
  G.FUNCS.use_card({ config = { ref_table = card } })
  assert(D.pump())
  emit(seed, "use_consumable:" .. i ..
    ((targets and #targets > 0) and (":" .. table.concat(targets, ".")) or ""))
end

-- Force the two shop boosters to known keys BEFORE entering the shop is
-- impossible (they roll at shop fill); instead buy pack slot i whatever it
-- is — the Rust replay opens the same pack from the same streams.
local function act_buy_pack(seed, i)
  local p = G.shop_booster.cards[i + 1]
  if not p then fatal("no booster at ", tostring(i)) end
  G.FUNCS.use_card({ config = { ref_table = p } })
  assert(D.pump())
  emit(seed, "buy_pack:" .. i)
end

-- In the real game, closing a booster tears down G.pack_cards through the
-- booster UIBox removal cascade; the harness stubs UIBox, so the area
-- leaks stale contents into every later dump (engine correctly shows
-- none). Mirror the teardown whenever a pack action leaves the pack state
-- (same class of harness leak as the shop close in item_gen's generator).
local function close_pack_area_if_done()
  local s = G.STATE
  local in_pack = s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK
    or s == G.STATES.SPECTRAL_PACK or s == G.STATES.STANDARD_PACK
    or s == G.STATES.BUFFOON_PACK
  if in_pack then return end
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

local function act_pack_pick(seed, i, targets)
  local card = G.pack_cards.cards[i + 1]
  if not card then fatal("no pack card at ", tostring(i)) end
  G.hand:unhighlight_all()
  for _, t in ipairs(targets or {}) do
    G.hand:add_to_highlighted(G.hand.cards[t])
  end
  card:update(1 / 60)
  if card.ability.consumeable and (not card:can_use_consumeable(nil, true) or card:check_use()) then
    fatal("pack pick illegal: ", card.config.center_key)
  end
  G.FUNCS.use_card({ config = { ref_table = card } })
  assert(D.pump())
  close_pack_area_if_done()
  emit(seed, "pack_pick:" .. i ..
    ((targets and #targets > 0) and (":" .. table.concat(targets, ".")) or ""))
end

-- Pick the first legal pack card (no hand targets), else skip. Emits the
-- action actually taken, so the Rust replay follows the same path on every
-- seed.
local function act_pack_pick_or_skip(seed)
  for i, card in ipairs(G.pack_cards.cards) do
    local ok
    if card.ability.consumeable then
      G.hand:unhighlight_all()
      card:update(1 / 60)
      ok = card:can_use_consumeable(nil, true) and not card:check_use()
    elseif card.ability.set == 'Joker' then
      local negative = card.edition and card.edition.negative
      ok = #G.jokers.cards < G.jokers.config.card_limit + (negative and 1 or 0)
    else
      ok = true -- playing card -> deck
    end
    if ok then
      G.FUNCS.use_card({ config = { ref_table = card } })
      assert(D.pump())
      close_pack_area_if_done()
      emit(seed, "pack_pick:" .. (i - 1))
      return
    end
  end
  G.FUNCS.skip_booster()
  assert(D.pump())
  close_pack_area_if_done()
  emit(seed, "pack_skip")
end

local function act_pack_skip(seed)
  G.FUNCS.skip_booster()
  assert(D.pump())
  close_pack_area_if_done()
  emit(seed, "pack_skip")
end

-- -------------------------------------------------------------------- main

-- One scripted scenario per seed; scripts only use crafted jokers (never
-- shop stock) so they are seed-independent.
local SEEDS = { 'TESTSEED', 'AAAAAAAA', '7NPU2LVS', 'BALATRO1' }

for _, seed in ipairs(SEEDS) do
  assert(D.new_run(seed))
  emit(seed, "start")

  -- Round 1: setting_blind crew + certificate + hologram observer.
  act_craft_joker(seed, 'j_burglar')
  act_craft_joker(seed, 'j_marble')
  act_craft_joker(seed, 'j_certificate')
  act_craft_joker(seed, 'j_hologram')
  act_select_blind(seed)
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
  act_set_dollars(seed, 40)
  -- Flash Card scales on rerolls; Campfire on sales.
  act_craft_joker(seed, 'j_flash')
  act_craft_joker(seed, 'j_campfire')
  act_reroll(seed)
  act_reroll(seed)
  -- Sell the setting_blind crew (Campfire watches) — slots: burglar 0,
  -- marble 1, certificate 2 (hologram 3, flash 4, campfire 5).
  act_sell_joker(seed, 0)
  act_sell_joker(seed, 0)
  act_sell_joker(seed, 0)
  -- Packs: buy both shop boosters, skip the first (Red Card is crafted
  -- between), pick from the second when possible.
  act_craft_joker(seed, 'j_red_card')
  act_craft_joker(seed, 'j_hallucination')
  act_buy_pack(seed, 0)
  act_pack_skip(seed)
  act_buy_pack(seed, 0)
  act_pack_pick_or_skip(seed)
  if G.STATE ~= G.STATES.SHOP then
    -- Mega packs allow a second pick.
    act_pack_pick_or_skip(seed)
  end
  if G.STATE ~= G.STATES.SHOP then act_pack_skip(seed) end
  act_end_shop(seed)

  -- Round 2: sell down to one joker (Campfire watched round 1; these
  -- sales free slots for Riff-raff), then madness (slices), cartomancer +
  -- riff-raff creations at the blind select.
  act_sell_joker(seed, 0)
  act_sell_joker(seed, 0)
  act_sell_joker(seed, 0)
  act_sell_joker(seed, 0)
  act_craft_joker(seed, 'j_madness')
  act_craft_joker(seed, 'j_cartomancer')
  act_craft_joker(seed, 'j_riff_raff')
  act_select_blind(seed)
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
  act_set_dollars(seed, 30)
  -- Use the Cartomancer tarot if one landed (slot 0) mid-shop when it is
  -- untargeted-usable; selling is always legal.
  if #G.consumeables.cards > 0 then
    act_sell_consumable(seed, 0)
  end
  -- Both boosters (more pack-kind coverage — Arcana/Spectral deal the
  -- hand while open).
  act_buy_pack(seed, 0)
  act_pack_pick_or_skip(seed)
  if G.STATE ~= G.STATES.SHOP then act_pack_skip(seed) end
  act_buy_pack(seed, 0)
  act_pack_pick_or_skip(seed)
  if G.STATE ~= G.STATES.SHOP then act_pack_skip(seed) end
  act_end_shop(seed)

  -- Round 3: consumable users — constellation/fortune teller/glass.
  act_craft_joker(seed, 'j_constellation')
  act_craft_joker(seed, 'j_fortune_teller')
  act_craft_joker(seed, 'j_glass')
  act_select_blind(seed)
  act_craft_consumable(seed, 'c_mercury')
  act_use_last(seed, {})
  act_craft_consumable(seed, 'c_saturn')
  act_use_last(seed, {})
  act_craft_consumable(seed, 'c_fool')
  act_use_last(seed, {})
  act_craft_consumable(seed, 'c_justice')
  act_use_last(seed, { 1 })
  act_craft_consumable(seed, 'c_hanged_man')
  act_use_last(seed, { 1, 2 })
  act_craft_consumable(seed, 'c_devil')
  act_use_last(seed, { 3 })
  act_craft_consumable(seed, 'c_sigil')
  act_use_last(seed, {})
  act_craft_consumable(seed, 'c_grim')
  act_use_last(seed, {})
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
  act_set_dollars(seed, 30)
  act_buy_pack(seed, 0)
  act_pack_pick_or_skip(seed)
  if G.STATE ~= G.STATES.SHOP then act_pack_skip(seed) end
  act_end_shop(seed)

  -- Round 4: decay crew — popcorn/turtle bean/ice cream/gros michel +
  -- egg/gift/swashbuckler/diet cola; ramen eaten on a discard.
  act_craft_joker(seed, 'j_popcorn')
  act_craft_joker(seed, 'j_turtle_bean')
  act_craft_joker(seed, 'j_ice_cream')
  act_craft_joker(seed, 'j_egg')
  act_select_blind(seed)
  act_discard(seed, { 1 })
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
  act_set_dollars(seed, 30)
  act_sell_joker(seed, 0) -- popcorn out
  act_craft_joker(seed, 'j_gift')
  act_craft_joker(seed, 'j_swashbuckler')
  act_craft_joker(seed, 'j_diet_cola')
  act_end_shop(seed)

  -- Round 5: gift accrual + diet cola double tag on sale + ramen.
  act_select_blind(seed)
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
  act_craft_joker(seed, 'j_ramen')
  do
    -- Pin Ramen to the eaten threshold; the next discard eats it.
    local jk = G.jokers.cards[#G.jokers.cards]
    jk.ability.x_mult = 1.005
    emit(seed, "pin_ramen:1.005")
  end
  act_sell_joker(seed, #G.jokers.cards - 2) -- diet cola (double tag)
  -- Free the consumable slots (Cartomancer refills one per blind select)
  -- so round 6's purple/blue seal creations have room.
  while #G.consumeables.cards > 0 do
    act_sell_consumable(seed, 0)
  end
  act_end_shop(seed)

  -- Round 6: ramen eaten mid-blind; purple seal on a discard (creates a
  -- Tarot), blue seal held at round end (creates the played hand's
  -- Planet).
  act_select_blind(seed)
  act_craft_hand_card(seed, 'H_9', 'c_base', 'Purple')
  act_craft_hand_card(seed, 'D_8', 'c_base', 'Blue')
  act_discard(seed, { #G.hand.cards - 1 }) -- the crafted purple 9
  act_play(seed, { 1, 2, 3, 4, 5 })
  act_cash_out(seed)
  act_end_shop(seed)

  io.stderr:write('seed ', seed, ' done @ ', string.format('%.1fs', os.clock()), '\n')
  io.stderr:flush()
end
