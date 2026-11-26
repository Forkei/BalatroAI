-- Endless-mode traces: drives the REAL game (headless oracle) from ante 1 through
-- the ante-8 win and on, as deep as the run survives (the requirement itself
-- overflows to NaN at ante 39 and the run then dies), with a scripted policy
-- and debug-boosted hand levels so one to four plays clear every blind. Records
-- the state after every action; engine/tests/deep_endless_parity.rs replays the
-- identical action tokens through balatro_engine::game::Game and matches every
-- column bit for bit.
--
-- Row (TSV):
--   E seed deck stake action state chips dollars hands discards ante round blind
--     blind_chips won deck_n boss tag_small tag_big voucher shop packs
--   chips / dollars / blind_chips: f64 bits; blind = blind key while a hand is in
--   play, '-' otherwise; shop / voucher / packs only in the SHOP ('-' elsewhere)
-- Actions:
--   start, select_blind, boost:<bits>:<level1>  (every hand's chips = bits*4 and
--   mult = bits/4, level reset to 1 so The Arm does nothing), play:<positions .-joined>,
--   cash_out, set_dollars:<n>, reroll, buy_voucher, end_shop, game_over
--
-- Boost policy per round: product (chips*mult) = f * requirement with f = 1.25 / plays,
-- plays cycling 1 / 2 / 4 (capped by the hands left) on Small & Big and f = 16 on every boss (The Flint
-- divides the product by 4, one-hand bosses need the first play to clear). When the
-- requirement is NaN the boost is 1e150.
--
-- Run from tools/headless_oracle:
--   BALATRO_SRC=.../vendor/balatro_src/ luajit ../deep_parity/gen_endless.lua [nojit] <seed> <stake> <deck> [max_rounds]
-- tools/deep_parity/gen_endless.sh runs the committed set.

local ai = 1
if arg and arg[ai] == "nojit" then jit.off(); ai = ai + 1 end
local SEED, STAKE, DECK = arg[ai], tonumber(arg[ai + 1]), arg[ai + 2]
local MAX_ROUNDS = tonumber(arg[ai + 3]) or 140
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
    t[#t + 1] = table.concat({ c.config.center_key or '-', c.edition and c.edition.type or '-', tostring(c.cost) }, ':')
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

local function emit(action)
  local cr = G.GAME.current_round
  io.write(table.concat({
    "E", SEED, DECK, STAKE, action, state_name(),
    bits(G.GAME.chips), bits(G.GAME.dollars), cr.hands_left, cr.discards_left,
    G.GAME.round_resets.ante, G.GAME.round or 0, blind_key(),
    bits(G.GAME.blind and G.GAME.blind.chips or 0), G.GAME.won and 1 or 0, deck_count(),
    G.GAME.round_resets.blind_choices.Boss or '-',
    (G.GAME.round_resets.blind_tags and G.GAME.round_resets.blind_tags.Small) or '-',
    (G.GAME.round_resets.blind_tags and G.GAME.round_resets.blind_tags.Big) or '-',
    G.GAME.current_round.voucher or '-',
    shop_str() .. '|' .. voucher_str() .. '|' .. packs_str(),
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

local round_idx = 0
local did_boost = false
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
    if not did_boost then
      did_boost = true
      local req = G.GAME.blind.chips
      local is_boss = G.GAME.blind.boss
      -- plays needed 1 / 2 / 4 (as many as the hands left allow: Hieroglyph and
      -- The Needle cut them), f = 1.25 / plays so the last play lands 25% over
      local hl = G.GAME.current_round.hands_left
      local choices = {}
      for _, p in ipairs({ 1, 2, 4 }) do if p <= hl then choices[#choices + 1] = p end end
      local plays = choices[(round_idx % #choices) + 1]
      local f = is_boss and 16 or (1.25 / plays)
      local boost
      if req ~= req or req == inf then boost = 1e150 else boost = math.sqrt(f * req) end
      if boost < 1 then boost = 1 end
      for name, h in pairs(G.GAME.hands) do
        h.level = 1
        h.chips = boost * 4
        h.mult = boost / 4
      end
      emit("boost:" .. bits(boost))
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
