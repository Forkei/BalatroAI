-- Scoring fixture generator: crafts hands (ranks/suits/enhancements/
-- editions/seals/levels), plays them through the REAL evaluate_play, and
-- records the scored chips. Output TSV for engine/tests/scoring_parity.rs.
--
-- Each scenario runs with a snapshot-restored RNG stream table and reset
-- round state, so scenarios are independent and reproducible.
--
-- Run: luajit gen_scoring_fixtures.lua > ../../engine/tests/fixtures/scoring_vectors.tsv

local D = dofile("driver.lua")
assert(D.new_run("TESTSEED"))
assert(D.select_blind())

-- Freeze the blind so rounds never end, and neutralize boss effects.
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

-- Snapshot RNG streams + counters for scenario independence.
local function snapshot()
  local snap = { pseudorandom = {}, chips = G.GAME.chips, dollars = G.GAME.dollars }
  for k, v in pairs(G.GAME.pseudorandom) do snap.pseudorandom[k] = v end
  return snap
end
local function restore(snap)
  for k in pairs(G.GAME.pseudorandom) do G.GAME.pseudorandom[k] = nil end
  for k, v in pairs(snap.pseudorandom) do G.GAME.pseudorandom[k] = v end
  G.GAME.chips = snap.chips
  G.GAME.dollars = snap.dollars
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
end

-- Empty the dealt hand into the discard so crafted cards are alone, and
-- compact the global node registries: without LÖVE's love.update culling,
-- G.I.* grow unboundedly and every G:update frame iterates them —
-- quadratic slowdown across scenarios.
local function compact_registry()
  for name, list in pairs(G.I) do
    if type(list) == 'table' and #list > 0 then
      local kept = {}
      for _, v in ipairs(list) do
        if not (type(v) == 'table' and v.REMOVED) then kept[#kept + 1] = v end
      end
      G.I[name] = kept
    end
  end
end

local function clear_hand()
  -- Crafted fixture cards are destroyed; the run's REAL cards are returned
  -- to the deck. (Destroying real cards drains the deck across scenarios
  -- until an empty hand + empty deck triggers a genuine GAME_OVER —
  -- adversarial-review-era bug.)
  for _, area in ipairs({ G.hand, G.play, G.discard }) do
    for i = #area.cards, 1, -1 do
      local c = area.cards[i]
      area:remove_card(c)
      if c.crafted_for_fixture then
        c:remove()
      else
        G.deck:emplace(c)
      end
    end
  end
  for i = #G.playing_cards, 1, -1 do
    if G.playing_cards[i].REMOVED then table.remove(G.playing_cards, i) end
  end
  compact_registry()
end

-- Craft a card into the hand. spec: {key='H_9', enh='m_glass'|nil,
-- edition='e_foil'|nil, seal='Red'|nil}
local function craft(spec)
  local card = Card(0, 0, G.CARD_W, G.CARD_H,
    G.P_CARDS[spec.key], G.P_CENTERS[spec.enh or 'c_base'],
    { playing_card = (G.playing_card or 0) + 1 })
  G.playing_card = (G.playing_card or 0) + 1
  if spec.edition then card:set_edition({ [spec.edition:sub(3)] = true }, true, true) end
  if spec.seal then card:set_seal(spec.seal, true, true) end
  card.crafted_for_fixture = true
  G.hand:emplace(card)
  return card
end

local function play_specs(specs, positions)
  clear_hand()
  local cards = {}
  for _, s in ipairs(specs) do cards[#cards + 1] = craft(s) end
  G.hand:unhighlight_all()
  for _, i in ipairs(positions or (function()
    local t = {} for i = 1, #specs do t[i] = i end return t
  end)()) do
    G.hand:add_to_highlighted(G.hand.cards[i])
  end
  local before = G.GAME.chips
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return G.GAME.chips - before
end

local function spec_str(specs)
  local t = {}
  for _, s in ipairs(specs) do
    t[#t + 1] = s.key .. ':' .. (s.enh or '-') .. ':' .. (s.edition or '-') .. ':' .. (s.seal or '-')
  end
  return table.concat(t, ',')
end

-- CRITICAL (from adversarial review): the game's pseudorandom() reseeds the
-- GLOBAL math.random state on every lucky/glass roll, so drawing scenario
-- specs lazily interleaved with plays collapses the "random" spec stream
-- into a fixed cycle (400 scenarios -> 16 unique). ALL specs are therefore
-- pre-generated up front, before any play consumes game RNG.
math.randomseed(424242)
local RANKS = { '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A' }
local SUITS = { 'S', 'H', 'C', 'D' }
local ENHS = { false, false, false, false, 'm_bonus', 'm_mult', 'm_wild', 'm_glass',
  'm_steel', 'm_stone', 'm_gold', 'm_lucky' }
local EDITIONS = { false, false, false, false, false, false, 'e_foil', 'e_holo', 'e_polychrome' }
local SEALS = { false, false, false, false, false, false, 'Gold', 'Red', 'Blue', 'Purple' }

local function rand_spec(key)
  return {
    key = key or (SUITS[math.random(4)] .. '_' .. RANKS[math.random(13)]),
    enh = ENHS[math.random(#ENHS)] or nil,
    edition = EDITIONS[math.random(#EDITIONS)] or nil,
    seal = SEALS[math.random(#SEALS)] or nil,
  }
end

-- Directed templates guaranteeing coverage of every hand type (crafted
-- duplicates are legal cards).
local TEMPLATES = {
  { 'H_7', 'S_7', 'C_7', 'D_7', 'H_7' }, -- five of a kind
  { 'H_7', 'H_7', 'H_7', 'H_7', 'H_7' }, -- flush five
  { 'H_7', 'H_7', 'H_7', 'H_4', 'H_4' }, -- flush house
  { 'H_5', 'H_6', 'H_7', 'H_8', 'H_9' }, -- straight flush
  { 'H_7', 'S_7', 'C_7', 'D_7', 'H_2' }, -- four of a kind
  { 'H_6', 'S_6', 'C_6', 'D_9', 'H_9' }, -- full house
  { 'H_2', 'H_5', 'H_9', 'H_J', 'H_K' }, -- flush
  { 'H_5', 'S_6', 'C_7', 'D_8', 'H_9' }, -- straight
  { 'H_8', 'S_8', 'C_8', 'D_3', 'H_2' }, -- three of a kind
  { 'H_8', 'S_8', 'C_2', 'D_2', 'H_K' }, -- two pair
  { 'H_9', 'S_9', 'C_4', 'D_3', 'H_2' }, -- pair (played whole)
}

-- Pre-generate every scenario.
local scenarios = {}
for _ = 1, 400 do
  local n = math.random(5)
  local specs = {}
  for i = 1, n do specs[i] = rand_spec() end
  scenarios[#scenarios + 1] = { kind = 'S', specs = specs }
end
for _, tpl in ipairs(TEMPLATES) do
  -- one clean pass + dressed passes with random modifiers
  scenarios[#scenarios + 1] = { kind = 'S', specs = (function()
    local t = {}
    for _, k in ipairs(tpl) do t[#t + 1] = { key = k } end
    return t
  end)() }
  for _ = 1, 8 do
    local specs = {}
    for _, k in ipairs(tpl) do specs[#specs + 1] = rand_spec(k) end
    scenarios[#scenarios + 1] = { kind = 'S', specs = specs }
  end
end
-- Steel-in-hand scenarios (steel cards may carry seals/editions: red-seal
-- steel retriggers are a known thin spot).
for _ = 1, 60 do
  local steels = {}
  for i = 1, math.random(3) do
    local s = rand_spec()
    s.enh = 'm_steel'
    steels[#steels + 1] = s
  end
  local plays = {}
  for i = 1, 3 do plays[i] = rand_spec() end
  scenarios[#scenarios + 1] = { kind = 'STEEL2', steels = steels, specs = plays }
end

local base_snap = snapshot()
local emitted = 0

for idx, sc in ipairs(scenarios) do
  restore(base_snap)
  if sc.kind == 'S' then
    local delta, err = play_specs(sc.specs)
    if not delta then error('scenario ' .. idx .. ' failed: ' .. tostring(err)) end
    io.write('S\t', spec_str(sc.specs), '\t', G.GAME.last_hand_played, '\t',
      string.format('%.0f', delta), '\n')
    emitted = emitted + 1
  else
    clear_hand()
    for _, s in ipairs(sc.steels) do craft(s) end
    for _, s in ipairs(sc.specs) do craft(s) end
    G.hand:unhighlight_all()
    for i = #sc.steels + 1, #sc.steels + #sc.specs do
      G.hand:add_to_highlighted(G.hand.cards[i])
    end
    local before = G.GAME.chips
    G.FUNCS.play_cards_from_highlighted()
    local ok, err = D.pump()
    if not ok then error('steel scenario ' .. idx .. ' failed: ' .. tostring(err)) end
    io.write('STEEL2\t', spec_str(sc.steels), '\t', spec_str(sc.specs), '\t',
      G.GAME.last_hand_played, '\t', string.format('%.0f', G.GAME.chips - before), '\n')
    emitted = emitted + 1
  end
  if idx % 50 == 0 then
    io.flush()
    io.stderr:write('progress ', idx, '/', #scenarios, ' @ ', string.format('%.1fs', os.clock()), '\n')
  end
end

-- Leveled-hand scenarios: level up (or DOWN — The Arm) a hand, then play.
-- Negative sequences exercise the level-0 clamp + closed-form recompute.
local LEVEL_CASES = {
  { hand = 'Pair', specs = { { key = 'S_9' }, { key = 'H_9' } }, levels = 3 },
  { hand = 'Flush', specs = { { key = 'H_2' }, { key = 'H_5' }, { key = 'H_9' }, { key = 'H_J' }, { key = 'H_K' } }, levels = 2 },
  { hand = 'High Card', specs = { { key = 'S_A' } }, levels = 5 },
  { hand = 'Pair', specs = { { key = 'S_9' }, { key = 'H_9' } }, levels = -1 },
  { hand = 'Pair', specs = { { key = 'S_9' }, { key = 'H_9' } }, levels = -3 },
  { hand = 'High Card', specs = { { key = 'S_A' } }, levels = -2 },
}
for _, lc in ipairs(LEVEL_CASES) do
  restore(base_snap)
  local before_level = G.GAME.hands[lc.hand].level
  level_up_hand(nil, lc.hand, true, lc.levels)
  local delta, err = play_specs(lc.specs)
  if delta then
    io.write('LEVEL\t', lc.hand, '\t', lc.levels, '\t', spec_str(lc.specs), '\t',
      string.format('%.0f', delta), '\n')
    emitted = emitted + 1
  end
  -- undo levels for next cases
  G.GAME.hands[lc.hand].level = before_level
  G.GAME.hands[lc.hand].mult = G.GAME.hands[lc.hand].s_mult
  G.GAME.hands[lc.hand].chips = G.GAME.hands[lc.hand].s_chips
end

io.stderr:write('emitted ', emitted, ' scoring fixtures\n')
