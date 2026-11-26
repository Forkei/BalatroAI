-- Start-kit parity traces: starts REAL runs (headless oracle) from SYNTHETIC
-- challenge tables that hold only jokers / consumeables / vouchers (and a
-- `dollars` rules modifier) - no deck field (the selected Back stays), no
-- custom rules - through the real Game:start_run challenge branch
-- (game.lua:2063-2100), then drives a scripted policy through the first two
-- antes (six blinds, shops included) and records the state after every
-- action. engine/tests/start_kit_parity.rs replays the identical action
-- tokens through Game::new_run_kit and compares every field.
--
-- Run from tools/headless_oracle (BALATRO_SRC points at vendor/balatro_src
-- when it is not beside the repo root):
--   cd tools/headless_oracle
--   luajit ../start_kit_parity/gen_vectors.lua GROUP SHARD NSHARDS > out.tsv
-- GROUP: jokers | vouchers | consumables | mixed | over | all
-- Shards split a group round-robin so several processes can run at once.
-- The committed fixture is the concatenation of every group/shard.
--
-- Rows (TSV):
--   S id seed stake deck mode dollars_delta kit
--       kit = j=key[@edition][@E];...|c=key;...|v=key;...   ('-' = empty)
--   T id action state dollars hands discards ante round chips blind_chips
--       hand_size joker_limit cons_limit reroll_cost free_rerolls
--       interest_cap interest_amount discount bankrupt probs rates
--       shop_max resets next_voucher used_vouchers jokers consumables
--       shop shop_voucher boosters hand deck_count levels
--
-- Departures from the bare Lua, all documented in engine/src/start_kit.rs:
--   * Card.apply_to_run(nil, center) crashes for Reroll Surplus / Glut
--     (card.lua:1927 reads self.ability.extra with self == nil). The generator
--     repairs `self` so the effect the redeem path has can be compared.
--   * To Do List picks its hand from pairs(G.GAME.hands) (standalone LuaJIT
--     hash order, not the shipped binary's): picks are re-mapped through the
--     same draw index into the shipped order (technique of
--     tools/tag_parity/gen_vectors.lua).
--   * The headless harness never tears down shop UIBoxes: closed explicitly.

local D = dofile("driver.lua")

local GROUP = arg and arg[1] or "all"
local FUZZ_N = tonumber(os.getenv('KIT_FUZZ_N') or '90')
local PILLAR_SEEDS = {}
for w in (os.getenv('KIT_PILLAR_SEEDS') or 'KKSUM8NL MYTBX0KJ GXSC1FNV 3S6WWRW0 1EZ5DHHO'):gmatch('%S+') do PILLAR_SEEDS[#PILLAR_SEEDS + 1] = w end
local PILLAR_TAROT_SEEDS = {}
for w in (os.getenv('KIT_PTAROT_SEEDS') or 'KKSUM8NL MYTBX0KJ GXSC1FNV 5U4RS4ZJ 3S6WWRW0 WL2XV7J7 XAWZR0H9 3JKY4MIF UT5SJ4BH B3WXICAQ 9PQS7IPX FH63PY34'):gmatch('%S+') do PILLAR_TAROT_SEEDS[#PILLAR_TAROT_SEEDS + 1] = w end
local WILD_SEEDS = {}
for w in (os.getenv('KIT_WILD_SEEDS') or '29326ML6 HQ0VY323 108IMZBG 7OS5AF3R 09FQUO6S BANND4YZ'):gmatch('%S+') do WILD_SEEDS[#WILD_SEEDS + 1] = w end
-- {seed, Hieroglyph kit}; searched for a Small / Big Orbital Tag at ante >= 2.
local ORBITAL_SEEDS = { { 'EJOOC102', true }, { '6DAY3EZL', false }, { 'GZGLB2JE', true },
  { 'S695G8D6', false }, { 'MQFBU6QJ', true }, { 'YU5YRBFK', true } }
local SHARD = tonumber(arg and arg[2] or 1)
local NSHARD = tonumber(arg and arg[3] or 1)

-- Repair of the nil-self crash (see header).
local orig_apply = Card.apply_to_run
Card.apply_to_run = function(self, center)
  if self == nil and center and (center.name == 'Reroll Surplus' or center.name == 'Reroll Glut') then
    self = { ability = { extra = center.config.extra } }
  end
  return orig_apply(self, center)
end

-- Debug aid: KIT_LOG_RNG=<substring> logs every pseudorandom(<key containing it>) to stderr.
do
  local pat = os.getenv('KIT_LOG_RNG')
  if pat then
    local orig = pseudorandom
    _G.pseudorandom = function(seed, predict)
      local r = orig(seed, predict)
      if type(seed) == 'string' and seed:find(pat, 1, true) then
        io.stderr:write(string.format('RNG %s %.17g\n', seed, r))
        if os.getenv('KIT_LOG_TB') then io.stderr:write(debug.traceback('', 2), '\n') end
      end
      return r
    end
  end
end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local function b01(x) return x and 1 or 0 end
local function num(x) return string.format("%.17g", x or 0) end

local SHIPPED = {
  'Flush House', 'Full House', 'Flush', 'Pair', 'High Card',
  'Straight Flush', 'Straight', 'Two Pair', 'Flush Five',
  'Five of a Kind', 'Three of a Kind', 'Four of a Kind',
}
local HAND_ORDER = {
  'Flush Five', 'Flush House', 'Five of a Kind', 'Straight Flush',
  'Four of a Kind', 'Full House', 'Flush', 'Straight', 'Three of a Kind',
  'Two Pair', 'Pair', 'High Card',
}

local function remap_todo(card, exclude)
  local picked = card.ability.to_do_poker_hand
  if not picked then return end
  local std = {}
  for k, v in pairs(G.GAME.hands) do
    if v.visible and k ~= exclude then std[#std + 1] = k end
  end
  local idx
  for i, k in ipairs(std) do
    if k == picked then idx = i; break end
  end
  if not idx then return end
  local ship = {}
  for _, k in ipairs(SHIPPED) do
    if G.GAME.hands[k].visible and k ~= exclude then ship[#ship + 1] = k end
  end
  card.ability.to_do_poker_hand = ship[idx]
end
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

local function shop_cell(c)
  return table.concat({
    c.config.center_key or '-',
    c.edition and c.edition.type or '-',
    tostring(c.cost),
    b01(c.ability and c.ability.eternal),
    b01(c.ability and c.ability.perishable),
    b01(c.ability and c.ability.rental),
  }, ':')
end

local function area_str(area, fn)
  if not (area and area.cards) then return '-' end
  local t = {}
  for _, c in ipairs(area.cards) do t[#t + 1] = fn(c) end
  return #t > 0 and table.concat(t, ';') or '-'
end

local function jokers_str()
  return area_str(G.jokers, function(c)
    local todo = '-'
    if c.config.center_key == 'j_todo_list' then todo = c._todo_shipped or c.ability.to_do_poker_hand or '-' end
    return table.concat({
      c.config.center_key,
      c.edition and c.edition.type or '-',
      b01(c.ability and c.ability.eternal),
      tostring(c.sell_cost),
      b01(c.debuff),
      tostring((c.ability and c.ability.perish_tally) or 0),
      todo,
      c.config.center_key == 'j_invisible' and tostring(c.ability.invis_rounds) or '-',
    }, ':')
  end)
end

local function cons_str()
  return area_str(G.consumeables, function(c)
    return c.config.center_key .. (c.edition and c.edition.negative and ':neg' or '')
  end)
end

local function used_vouchers_str()
  local t = {}
  for k, v in pairs(G.GAME.used_vouchers) do if v then t[#t + 1] = k end end
  table.sort(t)
  return #t > 0 and table.concat(t, ',') or '-'
end

local function hand_keys()
  local t = {}
  for _, c in ipairs(G.hand.cards) do t[#t + 1] = c.config.card_key end
  return #t > 0 and table.concat(t, ',') or '-'
end

local function levels_str()
  local t = {}
  for _, name in ipairs(HAND_ORDER) do
    local h = G.GAME.hands[name]
    t[#t + 1] = h.level .. ':' .. num(h.chips) .. ':' .. num(h.mult)
  end
  return table.concat(t, ',')
end

local function shop_voucher_str()
  local v = G.shop_vouchers and G.shop_vouchers.cards
  if not v or #v == 0 then return '-' end
  local t = {}
  for _, c in ipairs(v) do t[#t + 1] = c.config.center_key .. ':' .. c.cost end
  return table.concat(t, ';')
end

local function boosters_str()
  return area_str(G.shop_booster, function(c) return c.config.center_key .. ':' .. c.cost end)
end

local function in_shop() return G.STATE == G.STATES.SHOP end

local function emit(id, action)
  todo_sync()
  local cr = G.GAME.current_round
  local blind_chips = (G.GAME.blind and G.GAME.blind.chips) or 0
  local row = {
    'T', id, action, state_name(),
    num(G.GAME.dollars), cr.hands_left, cr.discards_left,
    G.GAME.round_resets.ante, G.GAME.round or 0,
    num(G.GAME.chips), num(blind_chips),
    G.hand.config.card_limit, G.jokers.config.card_limit, G.consumeables.config.card_limit,
    num(cr.reroll_cost), cr.free_rerolls,
    num(G.GAME.interest_cap), num(G.GAME.interest_amount),
    num(G.GAME.discount_percent), num(G.GAME.bankrupt_at),
    num(G.GAME.probabilities.normal),
    table.concat({ num(G.GAME.tarot_rate), num(G.GAME.planet_rate), num(G.GAME.edition_rate),
      num(G.GAME.playing_card_rate) }, ':'),
    G.GAME.shop.joker_max,
    G.GAME.round_resets.hands .. ':' .. G.GAME.round_resets.discards,
    cr.voucher or '-',
    used_vouchers_str(), jokers_str(), cons_str(),
    in_shop() and area_str(G.shop_jokers, shop_cell) or '-',
    in_shop() and shop_voucher_str() or '-',
    in_shop() and boosters_str() or '-',
    state_name() == 'SELECTING_HAND' and hand_keys() or '-',
    #G.deck.cards, levels_str(),
  }
  io.write(table.concat(row, '\t'), '\n')
end

local function affordable(cost)
  return cost <= G.GAME.dollars - G.GAME.bankrupt_at
end

local function close_shop_areas()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
  G.shop_jokers, G.shop_vouchers, G.shop_booster = nil, nil, nil
end

----------------------------------------------------------------------------
-- Kit <-> challenge table
----------------------------------------------------------------------------
local DECK_DOLLARS = { b_yellow = 10 }

local function challenge_of(sc)
  local ch = { id = 'c_kit_synthetic', name = 'Kit' }
  if #sc.jokers > 0 then
    ch.jokers = {}
    for _, j in ipairs(sc.jokers) do
      ch.jokers[#ch.jokers + 1] = { id = j.id, edition = j.edition, eternal = j.eternal or nil }
    end
  end
  if #sc.consumables > 0 then
    ch.consumeables = {}
    for _, c in ipairs(sc.consumables) do ch.consumeables[#ch.consumeables + 1] = { id = c } end
  end
  if #sc.vouchers > 0 then
    ch.vouchers = {}
    for _, v in ipairs(sc.vouchers) do ch.vouchers[#ch.vouchers + 1] = { id = v } end
  end
  if sc.dollars and sc.dollars ~= 0 then
    -- rules.modifiers dollars REPLACES starting_params.dollars (game.lua:2104)
    -- after the Back's additive bonus: the delta is relative to that.
    ch.rules = { modifiers = { { id = 'dollars', value = 4 + (DECK_DOLLARS[sc.deck] or 0) + sc.dollars } } }
  end
  return ch
end

local function kit_str(sc)
  local parts = {}
  local js = {}
  for _, j in ipairs(sc.jokers) do
    js[#js + 1] = j.id .. (j.edition and ('@' .. j.edition) or '') .. (j.eternal and '@E' or '')
  end
  parts[#parts + 1] = 'j=' .. table.concat(js, ';')
  parts[#parts + 1] = 'c=' .. table.concat(sc.consumables, ';')
  parts[#parts + 1] = 'v=' .. table.concat(sc.vouchers, ';')
  return table.concat(parts, '|')
end

----------------------------------------------------------------------------
-- Scripted policy
----------------------------------------------------------------------------
local function pos_list(t)
  local s = {}
  for _, p in ipairs(t) do s[#s + 1] = tostring(p - 1) end
  return table.concat(s, ',')
end

-- The harness noops set_consumeable_usage. Put the game's own back (kept by the harness as H.real): its run-state half is
-- real (Fortune Teller reads consumeable_usage_total.tarot, Satellite counts consumeable_usage planets, The Fool reads
-- last_tarot_planet through a double-deferred write); its profile bookkeeping runs harmlessly on the harness profile.
_G.set_consumeable_usage = D.H.real.set_consumeable_usage

-- Use consumables. mode 'free': those that need no highlighted card (planets,
-- Hermit, Temperance, ...), in the shop. mode 'hand': those that act on the hand
-- (highlight the first max_highlighted cards, or none for Familiar & co), right
-- after the blind was selected. Index shifts when one is consumed. skip_check:
-- the CONTROLLER.locked gate reads the permissive stub as truthy in the harness
-- (it is an env-level gate, not a rule).
local function try_use(id, mode, hand_last)
  local i = 1
  local guard = 0
  while G.consumeables.cards[i] and guard < 12 do
    guard = guard + 1
    local c = G.consumeables.cards[i]
    local cfg = c.ability.consumeable
    local mh = cfg and cfg.max_highlighted
    local hand_mode = (mh ~= nil) or (cfg and (c.ability.name == 'Familiar' or c.ability.name == 'Grim'
      or c.ability.name == 'Incantation' or c.ability.name == 'Immolate' or c.ability.name == 'Sigil'
      or c.ability.name == 'Ouija' or c.ability.name == 'Aura'))
    local picked = false
    if (mode == 'hand') == (hand_mode and true or false) then
      c:update(1 / 60)
      local targets = {}
      if mode == 'hand' then
        G.hand:unhighlight_all()
        local n = mh or 0
        if c.ability.name == 'Aura' then n = 1 end
        local k = math.min(n, #G.hand.cards)
        for t = 1, k do
          -- sc.hand_last: act on the LAST cards, so the card stays held (Blue
          -- Seal / Gold effects are held-in-hand effects) and is not played.
          local idx = hand_last and (#G.hand.cards - k + t) or t
          G.hand:add_to_highlighted(G.hand.cards[idx])
          targets[#targets + 1] = idx
        end
      end
      if c:can_use_consumeable(nil, true) and not c:check_use() then
        local before = #G.consumeables.cards
        G.FUNCS.use_card({ config = { ref_table = c } })
        local ok, perr = D.pump()
        if not ok and G.STATE ~= G.STATES.GAME_OVER then error('use failed in ' .. id .. ': ' .. tostring(perr)) end
        emit(id, 'use:' .. (i - 1) .. ':' .. pos_list(targets))
        picked = #G.consumeables.cards < before
      end
      if mode == 'hand' then G.hand:unhighlight_all() end
    end
    if not picked then i = i + 1 end
  end
end

local function run_scenario(sc)
  close_shop_areas()
  local ch = challenge_of(sc)
  io.write(table.concat({ 'S', sc.id, sc.seed, sc.stake, sc.deck, sc.mode, sc.dollars or 0, kit_str(sc) }, '\t'), '\n')
  local ok, err = D.new_run(sc.seed, { stake = sc.stake, deck = sc.deck, challenge = ch })
  if not ok then error('new_run failed for ' .. sc.id .. ': ' .. tostring(err)) end
  emit(sc.id, 'start')
  local round_target = sc.rounds or 6
  local safety = 0
  local hand_round = -1
  local discarded_round = -1
  local hand_use_round = -1
  while safety < 200 do
    safety = safety + 1
    if G.STATE == G.STATES.BLIND_SELECT then
      if (G.GAME.round or 0) >= round_target then
        emit(sc.id, 'stop')
        break
      end
      local kind = G.GAME.blind_on_deck
      if sc.skip_orbital and kind ~= 'Boss' and G.GAME.round_resets.blind_tags[kind] == 'tag_orbital' then
        -- Skip a Small / Big blind whose tag is the Orbital Tag (button_callbacks.lua:2740):
        -- the tag levels the hand drawn from the ante's 'orbital' stream.
        local t = Tag('tag_orbital', nil, kind)
        local e = { UIBox = { get_UIE_by_ID = function() return { config = { ref_table = t } } end } }
        G.FUNCS.skip_blind(e)
        assert(D.pump())
        emit(sc.id, 'skip_blind')
      else
        assert(D.select_blind())
        emit(sc.id, 'select_blind')
      end
    elseif G.STATE == G.STATES.SELECTING_HAND then
      local rnd = G.GAME.round or 0
      if sc.mode == 'ff' then
        G.GAME.blind.chips = 0
        emit(sc.id, 'zero')
      end
      local cr = G.GAME.current_round
      if hand_use_round ~= rnd and rnd >= (sc.use_round or 0) then
        hand_use_round = rnd
        try_use(sc.id, 'hand', sc.hand_last)
        cr = G.GAME.current_round
      end
      if cr.discards_left > 0 and #G.hand.cards >= 8 and discarded_round ~= rnd
        and (sc.mode == 'real' or rnd % 3 == 1) then
        discarded_round = rnd
        assert(D.discard({ 6, 7, 8 }))
        emit(sc.id, 'discard:5,6,7')
      else
        -- A losing last hand never reaches quiescence (game-over screen): the
        -- state itself is the signal.
        -- (a hand-acting consumable can leave fewer than five cards)
        local pos = {}
        for p = 1, math.min(5, #G.hand.cards) do pos[#pos + 1] = p end
        if #pos == 0 then
          emit(sc.id, 'stuck')
          break
        end
        local ok_play, perr = D.play(pos)
        if not ok_play and G.STATE ~= G.STATES.GAME_OVER then
          error('play failed in ' .. sc.id .. ': ' .. tostring(perr))
        end
        emit(sc.id, 'play:' .. pos_list(pos))
      end
    elseif G.STATE == G.STATES.ROUND_EVAL then
      assert(D.cash_out())
      emit(sc.id, 'cash_out')
      -- ---- shop policy ----
      if sc.dollars_floor then
        G.GAME.dollars = math.max(G.GAME.dollars, sc.dollars_floor)
        emit(sc.id, 'set_dollars:' .. math.floor(G.GAME.dollars))
      end
      try_use(sc.id, 'free')
      -- over the joker limit: sell the last non-eternal joker once
      if #G.jokers.cards > G.jokers.config.card_limit then
        for i = #G.jokers.cards, 1, -1 do
          if not G.jokers.cards[i].ability.eternal then
            G.FUNCS.sell_card({ config = { ref_table = G.jokers.cards[i] } })
            assert(D.pump())
            emit(sc.id, 'sell_joker:' .. (i - 1))
            break
          end
        end
      end
      local v = G.shop_vouchers.cards and G.shop_vouchers.cards[1]
      if v and affordable(v.cost) then
        G.FUNCS.use_card({ config = { ref_table = v } })
        assert(D.pump())
        emit(sc.id, 'buy_voucher')
      end
      -- cheapest affordable joker with room
      local best, best_i
      for i, c in ipairs(G.shop_jokers.cards) do
        if c.ability.set == 'Joker' and (affordable(c.cost) or c.cost == 0) then
          local negative = c.edition and c.edition.negative
          local space = #G.jokers.cards < G.jokers.config.card_limit + (negative and 1 or 0)
          if space and (not best or c.cost < best.cost) then best, best_i = c, i end
        end
      end
      if best then
        G.FUNCS.buy_from_shop({ config = { ref_table = best } })
        assert(D.pump())
        emit(sc.id, 'buy_joker:' .. (best_i - 1))
      end
      -- one reroll when it is affordable and money is left over
      local rc = G.GAME.current_round.reroll_cost
      if (rc == 0 or affordable(rc + 5)) and G.GAME.round % 2 == 1 then
        assert(D.reroll_shop())
        emit(sc.id, 'reroll')
      end
      assert(D.end_shop())
      close_shop_areas()
      emit(sc.id, 'end_shop')
    elseif G.STATE == G.STATES.GAME_OVER then
      emit(sc.id, 'game_over')
      break
    else
      error('unexpected state ' .. state_name() .. ' in ' .. sc.id)
    end
  end
  close_shop_areas()
end

----------------------------------------------------------------------------
-- Scenario generation
----------------------------------------------------------------------------
local SEEDS = { 'TESTSEED', 'AAAAAAAA', '7NPU2LVS', 'ALEEB7HB', 'IGOTNOTH',
  'OOOOO155', 'BALATRO1', 'QWERTYUI' }
local STAKES = { 1, 2, 3, 4, 5, 6, 7, 8 }
local DECKS = { 'b_red', 'b_blue', 'b_yellow', 'b_green', 'b_black', 'b_painted',
  'b_plasma', 'b_magic', 'b_nebula', 'b_zodiac', 'b_ghost' }
local EDITIONS = { false, 'foil', 'holo', 'polychrome', 'negative' }

local function pool_keys(set)
  local t = {}
  for _, c in ipairs(G.P_CENTER_POOLS[set]) do t[#t + 1] = c.key end
  return t
end

local lcg_state = 12345
local function rnd(n)
  lcg_state = (lcg_state * 1103515245 + 12345) % 2147483648
  return math.floor(lcg_state / 65536) % n + 1
end

local scenarios = {}
local function add(sc)
  sc.jokers = sc.jokers or {}
  sc.consumables = sc.consumables or {}
  sc.vouchers = sc.vouchers or {}
  sc.mode = sc.mode or 'ff'
  sc.dollars = sc.dollars or 0
  scenarios[#scenarios + 1] = sc
end

local jokers_all = pool_keys('Joker')
local vouchers_all = pool_keys('Voucher')
local consum_all = {}
for _, set in ipairs({ 'Tarot', 'Planet', 'Spectral' }) do
  for _, k in ipairs(pool_keys(set)) do consum_all[#consum_all + 1] = k end
end

-- Tier-2 -> tier-1 (game.lua:609-624).
local TIER2 = {
  v_overstock_plus = 'v_overstock_norm', v_liquidation = 'v_clearance_sale',
  v_glow_up = 'v_hone', v_reroll_glut = 'v_reroll_surplus', v_omen_globe = 'v_crystal_ball',
  v_observatory = 'v_telescope', v_nacho_tong = 'v_grabber', v_recyclomancy = 'v_wasteful',
  v_tarot_tycoon = 'v_tarot_merchant', v_planet_tycoon = 'v_planet_merchant',
  v_money_tree = 'v_seed_money', v_antimatter = 'v_blank', v_illusion = 'v_magic_trick',
  v_petroglyph = 'v_hieroglyph', v_retcon = 'v_directors_cut', v_palette = 'v_paint_brush',
}

local function cyc(list, i) return list[(i - 1) % #list + 1] end

if GROUP == 'jokers' or GROUP == 'all' then
  for i, key in ipairs(jokers_all) do
    local ed = cyc(EDITIONS, i)
    add({
      id = 'joker:' .. key, seed = cyc(SEEDS, i), stake = cyc(STAKES, i * 3), deck = cyc(DECKS, i * 2),
      jokers = { { id = key, edition = ed or nil, eternal = (i % 4 == 0) } },
      mode = (i % 3 == 0) and 'real' or 'ff',
    })
  end
end

if GROUP == 'vouchers' or GROUP == 'all' then
  local n = 0
  for _, key in ipairs(vouchers_all) do
    n = n + 1
    local kit = { TIER2[key], key }
    if not TIER2[key] then kit = { key } end
    add({
      id = 'voucher:' .. key, seed = cyc(SEEDS, n), stake = cyc(STAKES, n * 5), deck = cyc(DECKS, n),
      vouchers = kit, mode = (n % 4 == 0) and 'real' or 'ff', dollars_floor = 25,
    })
  end
  -- a tier-2 voucher WITHOUT its tier-1 (the Lua applies it anyway)
  for _, key in ipairs({ 'v_petroglyph', 'v_antimatter', 'v_nacho_tong' }) do
    n = n + 1
    add({ id = 'voucher_alone:' .. key, seed = cyc(SEEDS, n), stake = cyc(STAKES, n), deck = 'b_red',
      vouchers = { key } })
  end
  -- every voucher at once
  add({ id = 'voucher:all', seed = 'TESTSEED', stake = 1, deck = 'b_red', vouchers = vouchers_all,
    dollars_floor = 30 })
  add({ id = 'voucher:all', seed = 'BALATRO1', stake = 8, deck = 'b_zodiac', vouchers = vouchers_all,
    dollars_floor = 30 })
end

if GROUP == 'consumables' or GROUP == 'all' then
  for i = 1, #consum_all, 2 do
    local kit = { consum_all[i], consum_all[i + 1] }
    add({ id = 'cons:' .. consum_all[i], seed = cyc(SEEDS, i), stake = cyc(STAKES, i), deck = cyc(DECKS, i),
      consumables = kit, mode = 'ff' })
  end
  -- over the consumable limit (2, +1 Crystal Ball / Magic)
  add({ id = 'cons_over:planets', seed = 'TESTSEED', stake = 1, deck = 'b_red',
    consumables = { 'c_mercury', 'c_venus', 'c_earth', 'c_mars', 'c_jupiter' } })
  add({ id = 'cons_over:mixed', seed = 'AAAAAAAA', stake = 4, deck = 'b_nebula',
    consumables = { 'c_hermit', 'c_temperance', 'c_pluto', 'c_black_hole' } })
  add({ id = 'cons_over:vouch', seed = '7NPU2LVS', stake = 3, deck = 'b_magic',
    consumables = { 'c_fool', 'c_wraith', 'c_soul', 'c_hex' }, vouchers = { 'v_crystal_ball' } })
end

if GROUP == 'mixed' or GROUP == 'all' then
  for i = 1, 40 do
    local sc = { id = 'mixed:' .. i, seed = cyc(SEEDS, i + 3), stake = cyc(STAKES, i * 3 + 1),
      deck = cyc(DECKS, i * 5), mode = (i % 2 == 0) and 'real' or 'ff' }
    local nj = (i - 1) % 6               -- 0..5
    local used = {}
    sc.jokers = {}
    while #sc.jokers < nj do
      local k = jokers_all[rnd(#jokers_all)]
      if not used[k] then
        used[k] = true
        sc.jokers[#sc.jokers + 1] = { id = k, edition = EDITIONS[rnd(5)] or nil, eternal = rnd(4) == 1 }
      end
    end
    sc.consumables = {}
    for _ = 1, rnd(3) - 1 do sc.consumables[#sc.consumables + 1] = consum_all[rnd(#consum_all)] end
    sc.vouchers = {}
    for _ = 1, rnd(3) - 1 do
      local v = vouchers_all[rnd(#vouchers_all)]
      local dup = false
      for _, x in ipairs(sc.vouchers) do if x == v then dup = true end end
      if not dup then
        if TIER2[v] and not (function() for _, x in ipairs(sc.vouchers) do if x == TIER2[v] then return true end end end)() then
          sc.vouchers[#sc.vouchers + 1] = TIER2[v]
        end
        sc.vouchers[#sc.vouchers + 1] = v
      end
    end
    sc.dollars = rnd(19) - 4             -- -3 .. 15
    sc.dollars_floor = (i % 3 == 0) and 20 or nil
    add(sc)
  end
end

if GROUP == 'over' or GROUP == 'all' then
  -- joker kits over the slot limit, with and without extra slots
  for i, deck in ipairs({ 'b_red', 'b_black', 'b_painted', 'b_red', 'b_black', 'b_green' }) do
    local sc = { id = 'over:' .. i, seed = cyc(SEEDS, i), stake = cyc(STAKES, i * 2), deck = deck,
      jokers = {}, mode = (i % 2 == 0) and 'real' or 'ff', dollars_floor = 15 }
    for k = 1, 6 + i do
      sc.jokers[#sc.jokers + 1] = { id = jokers_all[(i * 17 + k * 7) % #jokers_all + 1],
        edition = (k == 3) and 'negative' or nil, eternal = (k == 2) }
    end
    -- distinct keys only
    local seen, uniq = {}, {}
    for _, j in ipairs(sc.jokers) do if not seen[j.id] then seen[j.id] = true; uniq[#uniq + 1] = j end end
    sc.jokers = uniq
    add(sc)
  end
  -- an empty kit is a plain start
  add({ id = 'empty', seed = 'TESTSEED', stake = 1, deck = 'b_red' })
  add({ id = 'empty', seed = 'BALATRO1', stake = 8, deck = 'b_magic' })
  -- the same joker twice (no Showman; add_joker does not care)
  add({ id = 'over:dup', seed = 'TESTSEED', stake = 1, deck = 'b_red',
    jokers = { { id = 'j_joker' }, { id = 'j_joker' }, { id = 'j_egg' } } })
  -- explicit edition / eternal matrix on one joker each
  for i, ed in ipairs({ 'foil', 'holo', 'polychrome', 'negative' }) do
    add({ id = 'edition:' .. ed, seed = cyc(SEEDS, i), stake = 1, deck = 'b_red',
      jokers = { { id = 'j_blueprint', edition = ed }, { id = 'j_ice_cream', edition = ed, eternal = true } } })
  end
  -- dollars delta over several decks (yellow: the modifier replaces 4 + 10)
  for i, d in ipairs({ 'b_red', 'b_yellow', 'b_green', 'b_black', 'b_plasma' }) do
    add({ id = 'dollars:' .. d, seed = cyc(SEEDS, i), stake = cyc(STAKES, i), deck = d,
      dollars = (i % 2 == 0) and 11 or -2, jokers = (i == 1) and { { id = 'j_credit_card' } } or nil })
  end
end

-- Review findings of the first package (the development log 12.13 follow-up):
-- targeted scenarios plus a randomized fuzz group over every deck.
local ALL_DECKS = { 'b_red', 'b_blue', 'b_yellow', 'b_green', 'b_black', 'b_magic', 'b_nebula',
  'b_ghost', 'b_abandoned', 'b_checkered', 'b_zodiac', 'b_painted', 'b_anaglyph', 'b_plasma',
  'b_erratic' }
local ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

if GROUP == 'review' or GROUP == 'all' then
  -- Mime doubles held-card end-of-round effects (state_events.lua:187-205): Gold
  -- cards made by Midas Mask are held in later hands; a Blue Seal made by Trance
  -- sits in the hand (acting on the LAST cards keeps it unplayed).
  for i, seed in ipairs({ 'TESTSEED', 'AAAAAAAA', '7NPU2LVS', 'ALEEB7HB' }) do
    add({ id = 'rev_mime_midas:' .. i, seed = seed, stake = 1, deck = 'b_red', mode = 'real',
      jokers = { { id = 'j_midas_mask' }, { id = 'j_mime' } }, rounds = 9 })
  end
  for i, seed in ipairs({ 'TESTSEED', 'BALATRO1', 'QWERTYUI', 'IGOTNOTH' }) do
    add({ id = 'rev_mime_trance:' .. i, seed = seed, stake = 1, deck = 'b_red', mode = 'ff',
      jokers = { { id = 'j_mime' } }, consumables = { 'c_trance', 'c_trance' }, hand_last = true })
  end
  add({ id = 'rev_gold_nomime:1', seed = 'TESTSEED', stake = 1, deck = 'b_red', mode = 'real',
    jokers = { { id = 'j_midas_mask' } }, rounds = 9 })
  -- Erosion reads G.GAME.starting_deck_size = #G.playing_cards (game.lua:2375): 40 on Abandoned.
  for i, deck in ipairs({ 'b_abandoned', 'b_abandoned', 'b_checkered', 'b_red' }) do
    add({ id = 'rev_erosion:' .. i, seed = cyc(SEEDS, i), stake = 1, deck = deck, mode = 'real',
      jokers = { { id = 'j_erosion' } } })
  end
  -- Ceremonial Dagger frees a slot for the Riff-raff to its right (joker_buffer - 1).
  for i, seed in ipairs({ 'TESTSEED', 'AAAAAAAA', '7NPU2LVS' }) do
    add({ id = 'rev_dagger_riff:' .. i, seed = seed, stake = 1, deck = 'b_red', mode = 'ff',
      jokers = { { id = 'j_joker' }, { id = 'j_joker' }, { id = 'j_ceremonial' }, { id = 'j_mime' },
        { id = 'j_riff_raff' } } })
  end
  -- The Pillar debuffs cards played this ante, but set_ability (Midas Mask, Vampire)
  -- replaces the ability table and so drops the flag. Seeds searched for a Pillar
  -- boss with the engine (rounds 6: ante 2 boss).
  for i, seed in ipairs(PILLAR_SEEDS) do
    add({ id = 'rev_midas_pillar:' .. i, seed = seed, stake = 1, deck = 'b_red', mode = 'ff',
      jokers = { { id = 'j_midas_mask' }, { id = 'j_vampire' } } })
  end
  -- The enhancement Tarots call set_ability too (card.lua:1143): used in the
  -- Pillar boss round on cards played earlier this ante, the flag is gone.
  for i, seed in ipairs(PILLAR_TAROT_SEEDS) do
    add({ id = 'rev_pillar_tarot:' .. i, seed = seed, stake = 1, deck = 'b_red', mode = 'ff',
      consumables = { 'c_empress', 'c_heirophant' }, use_round = 3, hand_last = (i % 2 == 0), rounds = 4 })
  end
  -- Fortune Teller / Satellite read the consumable usage counters.
  add({ id = 'rev_fortune:1', seed = 'TESTSEED', stake = 1, deck = 'b_red', mode = 'real',
    jokers = { { id = 'j_fortune_teller' }, { id = 'j_satellite' } },
    consumables = { 'c_hermit', 'c_mercury' } })
  add({ id = 'rev_fortune:2', seed = 'AAAAAAAA', stake = 3, deck = 'b_magic', mode = 'real',
    jokers = { { id = 'j_fortune_teller' }, { id = 'j_satellite' } },
    consumables = { 'c_mars', 'c_temperance' } })
  -- Wild card + suit jokers, Lovers (Wild) and Sun (Hearts) used in the round.
  for i, seed in ipairs(WILD_SEEDS) do
    add({ id = 'rev_wild:' .. i, seed = seed, stake = 1, deck = 'b_red', mode = 'real',
      jokers = { { id = 'j_bloodstone' }, { id = 'j_stuntman' }, { id = 'j_scary_face' },
        { id = 'j_vagabond' } },
      consumables = { 'c_lovers', 'c_sun' } })
  end
end

if GROUP == 'orbital' or GROUP == 'all' then
  -- Orbital Tag taken at the blind select (ante >= 2), after a Hieroglyph start
  -- (ante 0: the blind-select draws of the 'orbital' stream start there) and after
  -- a plain start. Seeds were searched for a Small/Big Orbital Tag.
  for i, e in ipairs(ORBITAL_SEEDS) do
    add({ id = 'orbital:' .. i, seed = e[1], stake = 1, deck = 'b_red', mode = 'ff', rounds = 12,
      skip_orbital = true, vouchers = e[2] and { 'v_hieroglyph' } or nil })
  end
end

if GROUP == 'fuzz' or GROUP == 'all' then
  -- Random kits over all decks and stakes, real blinds, the full policy.
  lcg_state = tonumber(os.getenv('KIT_FUZZ_LCG') or '987654321')   -- another value = a scouting batch
  for i = 1, (FUZZ_N or 90) do
    local sc = { id = 'fuzz:' .. i, mode = (i % 5 == 0) and 'ff' or 'real' }
    local sd = {}
    for _ = 1, 8 do local k = rnd(#ALPHA); sd[#sd + 1] = ALPHA:sub(k, k) end
    sc.seed = table.concat(sd)
    sc.stake = (i % 3 == 0) and (6 + rnd(3) - 1) or rnd(8)
    sc.deck = ALL_DECKS[rnd(#ALL_DECKS)]
    sc.jokers = {}
    local used = {}
    for _ = 1, rnd(6) - 1 do
      local k = jokers_all[rnd(#jokers_all)]
      if not used[k] then
        used[k] = true
        sc.jokers[#sc.jokers + 1] = { id = k, edition = (rnd(4) == 1) and EDITIONS[rnd(5)] or nil,
          eternal = rnd(6) == 1 }
      end
    end
    sc.consumables = {}
    for _ = 1, rnd(3) - 1 do sc.consumables[#sc.consumables + 1] = consum_all[rnd(#consum_all)] end
    sc.vouchers = {}
    for _ = 1, rnd(3) - 1 do
      local v = vouchers_all[rnd(#vouchers_all)]
      local have = {}
      for _, x in ipairs(sc.vouchers) do have[x] = true end
      if not have[v] then
        if TIER2[v] and not have[TIER2[v]] then sc.vouchers[#sc.vouchers + 1] = TIER2[v] end
        sc.vouchers[#sc.vouchers + 1] = v
      end
    end
    sc.dollars = (rnd(3) == 1) and (rnd(15) - 3) or 0
    sc.dollars_floor = (rnd(2) == 1) and 40 or nil
    sc.hand_last = (rnd(2) == 1)
    sc.rounds = (rnd(3) == 1) and 9 or 6
    add(sc)
  end
end

-- Unique ids (a scenario is selected by id).
do
  local count = {}
  for _, sc in ipairs(scenarios) do count[sc.id] = (count[sc.id] or 0) + 1 end
  local seen = {}
  for _, sc in ipairs(scenarios) do
    if count[sc.id] > 1 then
      seen[sc.id] = (seen[sc.id] or 0) + 1
      sc.id = sc.id .. '#' .. seen[sc.id]
    end
  end
end

-- 4th argument: '=ID' runs exactly that scenario, 'LIST' prints every id,
-- anything else is a substring filter (debugging). run_all.py runs ONE
-- scenario per process: scenarios must not share a process, because the
-- harness leaks state between runs (events queued by one run fire in the
-- next; observed as a different shop in the same scenario).
local ONLY = arg and arg[4]
if ONLY == 'LIST' then
  for _, sc in ipairs(scenarios) do io.write(sc.id, '\n') end
  os.exit(0)
end
local ran = 0
for idx, sc in ipairs(scenarios) do
  local pick = true
  if ONLY then
    if ONLY:sub(1, 1) == '=' then pick = (sc.id == ONLY:sub(2)) else pick = sc.id:find(ONLY, 1, true) ~= nil end
  end
  if (idx - 1) % NSHARD == SHARD - 1 and pick then
    run_scenario(sc)
    ran = ran + 1
    io.stderr:write(string.format('%s %s done (%d) %.1fs\n', GROUP, sc.id, ran, os.clock()))
    io.stderr:flush()
  end
end
