-- Endless-mode traces, hand-type edition: the same real-game endless runs as
-- gen_endless.lua (ante 1 -> the ante-8 win -> as deep as the run survives, the
-- requirement turns NaN at ante 39), but the hand TYPE matters:
--   * the hand-level boost differs per hand type: chips = b * 4 * 2^ka and
--     mult = b / 4 * 2^kb with ka + kb = k = 12 - rank (High Card 0 ... Flush
--     Five 11), so the score of a play identifies the type that was scored;
--   * every Small / Big blind plays a CRAFTED hand of the type (round + run
--     offset) mod 12: the first five hand cards are converted in place
--     (Card:set_base, no RNG, persistent like Strength / the suit Tarots) to
--     Flush Five, Flush House, Five of a Kind, ... High Card; boss blinds play
--     the first five cards as they come (no set_base: the boss debuffs);
--   * Celestial packs in the shop are bought and the first card picked (mega: a
--     second one), so Planet pools (softlock Planet X / Ceres / Eris), Telescope
--     and Observatory are in play, and the shop dump carries sticker flags.
-- Records the state after every action; engine/tests/deep_endless_hv_parity.rs
-- replays the identical action tokens through balatro_engine::game::Game and
-- matches every column.
--
-- Row (TSV):
--   H seed deck stake action state chips dollars hands discards ante round blind
--     blind_chips won deck_n boss tag_small tag_big voucher shop packs
--     pack_cards played levels last_hand
--   chips / dollars / blind_chips: f64 bits; blind = blind key while a hand is in
--   play, '-' otherwise; shop / voucher / packs only in the SHOP ('-' elsewhere);
--   shop jokers are center:edition:cost:flags (flags e / p / r = eternal /
--   perishable / rental, '-' none); pack_cards = the open pack's centers joined
--   with ',' ('~' none); played / levels = the 12 hand types' played counter /
--   level in Flush Five .. High Card order; last_hand = G.GAME.last_hand_played
-- Actions:
--   start, select_blind, craft:<5 front keys joined by '.'> (hand positions 1-5
--   converted in place), boost:<bits> (hand type h gets chips = bits*4*2^ka_h and
--   mult = bits/4*2^kb_h, level reset to 1 so The Arm does nothing),
--   play:<positions .-joined>, continue, cash_out, set_dollars:<n>, reroll,
--   buy_voucher, buy_pack:<i>, pack_pick:<i>, pack_skip, end_shop, game_over
--
-- Boost policy: before EVERY play the type of the five cards about to be played
-- is evaluated (G.FUNCS.get_poker_hand_info) and b is chosen so that the
-- hand-level score (exact for the Plasma balance too) is P: P = f * requirement
-- with f = 1.25 / plays (plays cycling 1 / 2 / 4 capped by the hands left) on
-- Small & Big and f = 16 on every boss; the last planned play (or the last hand
-- left) is topped up to 1.25 * what is still missing. When the requirement is
-- NaN b = 1e150.
--
-- Run from tools/headless_oracle:
--   BALATRO_SRC=.../vendor/balatro_src/ luajit ../deep_parity/gen_endless_hv.lua [nojit] <seed> <stake> <deck> <offset> [max_rounds]
-- tools/deep_parity/gen_endless_hv.sh runs the set.

local ai = 1
if arg and arg[ai] == "nojit" then jit.off(); ai = ai + 1 end
local SEED, STAKE, DECK = arg[ai], tonumber(arg[ai + 1]), arg[ai + 2]
local OFFSET = tonumber(arg[ai + 3]) or 0
local MAX_ROUNDS = tonumber(arg[ai + 4]) or 140
local ffi = require("ffi")
local inf, nan = math.huge, 0 / 0

local function bits(x)
  local d = ffi.new("double[1]", x)
  local u = ffi.cast("uint32_t*", d)
  return string.format("%08x%08x", u[1], u[0])
end

local D = dofile("driver.lua")

local function state_name()
  for k, v in pairs(G.STATES) do if v == G.STATE then return k end end
  return tostring(G.STATE)
end

local function shop_str()
  if not (G.STATE == G.STATES.SHOP and G.shop_jokers and G.shop_jokers.cards) then return '-' end
  local t = {}
  for _, c in ipairs(G.shop_jokers.cards) do
    local fl = (c.ability.eternal and 'e' or '') .. (c.ability.perishable and 'p' or '') .. (c.ability.rental and 'r' or '')
    t[#t + 1] = table.concat({ c.config.center_key or '-', c.edition and c.edition.type or '-', tostring(c.cost),
      fl ~= '' and fl or '-' }, ':')
  end
  return #t > 0 and table.concat(t, ';') or ''
end

local function voucher_str()
  if not (G.STATE == G.STATES.SHOP and G.shop_vouchers and G.shop_vouchers.cards) then return '-' end
  local t = {}
  for _, c in ipairs(G.shop_vouchers.cards) do t[#t + 1] = c.config.center_key .. ':' .. tostring(c.cost) end
  return #t > 0 and table.concat(t, ';') or ''
end

local function packs_str()
  if not (G.STATE == G.STATES.SHOP and G.shop_booster and G.shop_booster.cards) then return '-' end
  local t = {}
  for _, c in ipairs(G.shop_booster.cards) do t[#t + 1] = (c.config.center_key or '?') .. ':' .. tostring(c.cost) end
  return #t > 0 and table.concat(t, ';') or ''
end

local function blind_key()
  if G.STATE == G.STATES.SELECTING_HAND and G.GAME.blind and G.GAME.blind.config and G.GAME.blind.config.blind then
    return G.GAME.blind.config.blind.key or G.GAME.blind.name
  end
  return '-'
end

-- #G.deck.cards counted by card identity. The headless harness (stubbed UI
-- events) occasionally leaves one card in the deck area twice after a boss round
-- (the card is still ONE card in G.playing_cards); the real game moves cards
-- between areas and cannot do that. DUPS counts the artifact for the log.
local DUPS = 0
local function deck_count()
  local seen, n = {}, 0
  for _, c in ipairs(G.deck.cards) do
    if seen[c] then DUPS = DUPS + 1 else seen[c] = true; n = n + 1 end
  end
  return n
end

local HAND_ORDER = {
  'Flush Five', 'Flush House', 'Five of a Kind', 'Straight Flush', 'Four of a Kind', 'Full House',
  'Flush', 'Straight', 'Three of a Kind', 'Two Pair', 'Pair', 'High Card',
}
local HAND_K = {}
for i, name in ipairs(HAND_ORDER) do HAND_K[name] = 12 - i end

local function pack_cards_str()
  if not (G.pack_cards and G.pack_cards.cards and #G.pack_cards.cards > 0) then return '~' end
  local t = {}
  for _, c in ipairs(G.pack_cards.cards) do t[#t + 1] = c.config.center_key or '?' end
  return table.concat(t, ',')
end

local function counters_str(field)
  local t = {}
  for _, name in ipairs(HAND_ORDER) do t[#t + 1] = tostring(G.GAME.hands[name][field]) end
  return table.concat(t, ',')
end

local function emit(action)
  local cr = G.GAME.current_round
  io.write(table.concat({
    "H", SEED, DECK, STAKE, action, state_name(),
    bits(G.GAME.chips), bits(G.GAME.dollars), cr.hands_left, cr.discards_left,
    G.GAME.round_resets.ante, G.GAME.round or 0, blind_key(),
    bits(G.GAME.blind and G.GAME.blind.chips or 0), G.GAME.won and 1 or 0, deck_count(),
    G.GAME.round_resets.blind_choices.Boss or '-',
    (G.GAME.round_resets.blind_tags and G.GAME.round_resets.blind_tags.Small) or '-',
    (G.GAME.round_resets.blind_tags and G.GAME.round_resets.blind_tags.Big) or '-',
    G.GAME.current_round.voucher or '-',
    shop_str() .. '|' .. voucher_str() .. '|' .. packs_str(),
    pack_cards_str(), counters_str('played'), counters_str('level'), G.GAME.last_hand_played or '-',
  }, "\t") .. "\n")
  io.flush()
end

local function close_shop_areas()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
end

local function affordable(cost) return cost <= G.GAME.dollars - G.GAME.bankrupt_at end

local function fail(msg)
  io.stderr:write("FATAL ", msg, "\n")
  for qn, q in pairs(G.E_MANAGER.queues or {}) do
    for _, ev in ipairs(q) do
      if ev.blocking then
        local info = ev.func and debug.getinfo(ev.func, "S")
        io.stderr:write(string.format("  blocking event q=%s trigger=%s delay=%s at %s:%s\n", qn, tostring(ev.trigger),
          tostring(ev.delay), info and info.short_src or "?", info and info.linedefined or "?"))
      end
    end
  end
  io.stderr:write("  state ", state_name(), " chips ", tostring(G.GAME.chips), " won ", tostring(G.GAME.won), "\n")
  os.exit(1)
end

assert(D.new_run(SEED, { stake = STAKE, deck = DECK }))
emit("start")

-- Five cards per hand type (play order) that evaluate to exactly that type.
local TARGETS = {
  ['Flush Five'] = { 'H_K', 'H_K', 'H_K', 'H_K', 'H_K' },
  ['Flush House'] = { 'H_K', 'H_K', 'H_K', 'H_4', 'H_4' },
  ['Five of a Kind'] = { 'S_K', 'H_K', 'D_K', 'C_K', 'S_K' },
  ['Straight Flush'] = { 'S_5', 'S_6', 'S_7', 'S_8', 'S_9' },
  ['Four of a Kind'] = { 'S_9', 'H_9', 'D_9', 'C_9', 'H_2' },
  ['Full House'] = { 'S_9', 'H_9', 'D_9', 'C_4', 'H_4' },
  ['Flush'] = { 'H_2', 'H_5', 'H_9', 'H_J', 'H_K' },
  ['Straight'] = { 'S_5', 'H_6', 'D_7', 'C_8', 'S_9' },
  ['Three of a Kind'] = { 'S_9', 'H_9', 'D_9', 'C_4', 'H_J' },
  ['Two Pair'] = { 'S_9', 'H_9', 'D_4', 'C_4', 'H_J' },
  ['Pair'] = { 'S_9', 'H_9', 'D_4', 'C_J', 'H_2' },
  ['High Card'] = { 'S_9', 'H_2', 'D_4', 'C_J', 'H_7' },
}

local function in_pack()
  local s = G.STATE
  return s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK or s == G.STATES.SPECTRAL_PACK
    or s == G.STATES.STANDARD_PACK or s == G.STATES.BUFFOON_PACK
end

-- In the real game closing a booster tears G.pack_cards down through the booster
-- UIBox removal cascade; the harness stubs UIBox, so mirror the teardown.
local function close_pack_area_if_done()
  if in_pack() then return end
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

local round_idx = 0
local did_boost = false
local round_plays, plays_done = 1, 0
local plasma = DECK == 'b_plasma'
local safety = 0
while safety < 5000 do
  safety = safety + 1
  if G.STATE == G.STATES.BLIND_SELECT then
    if round_idx >= MAX_ROUNDS then break end
    round_idx = round_idx + 1
    did_boost = false
    assert(D.select_blind())
    emit("select_blind")
  elseif G.STATE == G.STATES.SELECTING_HAND then
    local req = G.GAME.blind.chips
    local is_boss = G.GAME.blind.boss
    if not did_boost then
      did_boost = true
      plays_done = 0
      -- plays needed 1 / 2 / 4 (as many as the hands left allow: Hieroglyph and
      -- The Needle cut them)
      local hl = G.GAME.current_round.hands_left
      local choices = {}
      for _, p in ipairs({ 1, 2, 4 }) do if p <= hl then choices[#choices + 1] = p end end
      round_plays = choices[(round_idx % #choices) + 1]
      if not is_boss and #G.hand.cards >= 5 then
        -- convert the first five hand cards to the round's hand type
        local target = HAND_ORDER[((round_idx + OFFSET) % 12) + 1]
        local keys = TARGETS[target]
        for i, key in ipairs(keys) do G.hand.cards[i]:set_base(G.P_CARDS[key]) end
        emit("craft:" .. table.concat(keys, "."))
      end
    end
    -- play five cards, always including a Cerulean Bell forced card
    local pos, used = {}, {}
    for i, c in ipairs(G.hand.cards) do
      if c.ability and c.ability.forced_selection then pos[#pos + 1] = i; used[i] = true end
    end
    for i = 1, #G.hand.cards do
      if #pos >= math.min(5, #G.hand.cards) then break end
      if not used[i] then pos[#pos + 1] = i; used[i] = true end
    end
    table.sort(pos)
    -- hand type about to be played, then the hand-level boost for it
    local cards = {}
    for i, p in ipairs(pos) do cards[i] = G.hand.cards[p] end
    local text = G.FUNCS.get_poker_hand_info(cards)
    local k = HAND_K[text]
    local boost
    if req ~= req or req == inf then
      boost = 1e150
    else
      local f = is_boss and 16 or (1.25 / round_plays)
      local P = f * req
      if plays_done >= round_plays - 1 or G.GAME.current_round.hands_left <= 1 then
        P = math.max(P, 1.25 * (req - G.GAME.chips))
      end
      local ka = math.floor(k / 2)
      local kb = k - ka
      if plasma then
        boost = math.sqrt(P) / (2 * 2 ^ ka + 2 ^ kb / 8)
      else
        boost = math.sqrt(P / 2 ^ k)
      end
      if boost < 1 then boost = 1 end
    end
    for name, h in pairs(G.GAME.hands) do
      local kk = HAND_K[name]
      local ka = math.floor(kk / 2)
      local kb = kk - ka
      h.level = 1
      h.chips = boost * 4 * 2 ^ ka
      h.mult = boost / 4 * 2 ^ kb
    end
    emit("boost:" .. bits(boost))
    plays_done = plays_done + 1
    local ok, err = D.play(pos)
    local pressed = false
    if not ok and G.SETTINGS.paused and G.OVERLAY_MENU then
      -- The ante-8 win opens the "You Win!" overlay (paused = true, the round-eval
      -- events wait behind it). A player presses "Keep Playing" (exit_overlay_menu).
      G.FUNCS.exit_overlay_menu()
      pressed = true
      ok, err = D.pump()
    end
    if not ok then fail("play pump: " .. tostring(err)) end
    local tok = {}
    for i, p in ipairs(pos) do tok[i] = tostring(p) end
    emit("play:" .. table.concat(tok, "."))
    if pressed then emit("continue") end
  elseif G.STATE == G.STATES.ROUND_EVAL then
    assert(D.cash_out())
    emit("cash_out")
  elseif G.STATE == G.STATES.SHOP then
    G.GAME.dollars = 1000
    emit("set_dollars:1000")
    local cost = G.GAME.current_round.reroll_cost
    if round_idx % 2 == 0 and (cost == 0 or affordable(cost)) then
      assert(D.reroll_shop())
      emit("reroll")
    end
    local v = G.shop_vouchers.cards and G.shop_vouchers.cards[1]
    if v and affordable(v.cost) and round_idx % 3 ~= 0 then
      G.FUNCS.use_card({ config = { ref_table = v } })
      assert(D.pump())
      emit("buy_voucher")
    end
    -- Celestial packs: buy, take the first card (a second one from a mega pack), skip the rest
    for _ = 1, 2 do
      local idx, card
      for i, c in ipairs(G.shop_booster.cards or {}) do
        if (c.config.center_key or ''):find('celestial') and (affordable(c.cost) or c.cost == 0) then idx, card = i, c; break end
      end
      if not idx then break end
      G.FUNCS.use_card({ config = { ref_table = card } })
      assert(D.pump())
      emit("buy_pack:" .. (idx - 1))
      for _ = 1, 2 do
        if not (in_pack() and G.pack_cards and #G.pack_cards.cards > 0) then break end
        G.hand:unhighlight_all()
        local pc = G.pack_cards.cards[1]
        pc:update(1 / 60)
        if pc.ability.consumeable and (not pc:can_use_consumeable(nil, true) or pc:check_use()) then break end
        G.FUNCS.use_card({ config = { ref_table = pc } })
        assert(D.pump())
        close_pack_area_if_done()
        emit("pack_pick:0")
      end
      if in_pack() then
        G.FUNCS.skip_booster()
        assert(D.pump())
        close_pack_area_if_done()
        emit("pack_skip")
      end
    end
    close_shop_areas()
    assert(D.end_shop())
    emit("end_shop")
  elseif G.STATE == G.STATES.GAME_OVER then
    emit("game_over")
    break
  else
    fail("unexpected state " .. state_name())
  end
end
io.stderr:write(string.format("%s deck %s stake %d: %d rounds, ante %d, state %s, duplicate deck entries seen %d\n", SEED, DECK,
  STAKE, round_idx, G.GAME.round_resets.ante, state_name(), DUPS))
