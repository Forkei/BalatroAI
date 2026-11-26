-- Replay a recorded ACTION SEQUENCE of a real run through the REAL game code (headless oracle), on a chosen profile,
-- and dump the observable state after every step as one JSON line.
--
--   cd tools/headless_oracle
--   BALATRO_SRC=.../vendor/balatro_src/ luajit replay_actions.lua CMDS.tsv > states.jsonl
--
-- CMDS.tsv (tab separated, one command per line, `#` starts a comment); the first field is a step id echoed in the output
-- (a step with id `-` prints nothing: it is a helper such as a hand arrangement before a play; a step with id `+` is a trailing helper,
-- e.g. the joker-order macro after a step: it prints the state AGAIN under the id of the step before it, and a later line wins). The vocabulary is the one of
-- engine/examples/replay_cli.rs (so a log of a lockstep run can be turned into this file, see harness/oracle_lockstep.py):
--   new_run  SEED  STAKE(1..8)  DECK_KEY(b_red)  PROFILE(fresh | full | sub=<unlocked keys +>|<discovered keys +>)
--   select_blind | skip_blind | play P,P,.. | discard P,P,.. (0-based hand positions) | cash_out | end_shop | reroll
--   buy_joker I | buy_consumable I | buy_playing_card I | buy_voucher_at K | buy_pack I | buy_and_use_consumable I
--   sell_joker I | sell_consumable I | use_consumable I [T,T,..] | pack_pick I [T,T,..] | pack_skip | reroll_boss | noop
--   rearrange_hand P,P,.. (perm[k] = old index of the card now at k, 0-based; real drags) | rearrange_jokers P,P,.. (array replacement
--   like balatrobot's `rearrange`) | move_joker FROM TO
-- Output: one line per non-helper step: `{"step":ID,"cmd":"...","ok":true,<state>}`; `"ok":false,"err":..` when the oracle could not
-- do it (the replay stops).
--
-- The PROFILE of `full` is what G.FUNCS.unlock_all leaves (`Unlock All` of the game's settings menu): every P_CENTERS / P_BLINDS / P_TAGS entry
-- unlocked + discovered. `fresh` is the boot state of a new profile.

local D = dofile("driver.lua")

local function fatal(...)
  io.stderr:write("FATAL: ", table.concat({ ... }, " "), "\n")
  os.exit(1)
end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

-- ---------------------------------------------------------------- JSON
local function jnum(x)
  if x ~= x then return '"nan"' end
  if x == math.huge then return '"inf"' end
  if x == -math.huge then return '"-inf"' end
  if x == math.floor(x) and math.abs(x) < 1e15 then return string.format("%d", x) end
  return string.format("%.17g", x)
end
local function jstr(s)
  return '"' .. tostring(s):gsub('[%c"\\]', function(c) return string.format("\\u%04x", c:byte()) end) .. '"'
end
local function is_array(t)
  local n = 0
  for _ in pairs(t) do n = n + 1 end
  if n == 0 then return true end
  for i = 1, n do if t[i] == nil then return false end end
  return true
end
local function enc(v)
  local tv = type(v)
  if tv == "number" then return jnum(v) end
  if tv == "boolean" then return v and "true" or "false" end
  if tv == "string" then return jstr(v) end
  if tv == "table" then
    if is_array(v) then
      local t = {}
      for i, x in ipairs(v) do t[i] = enc(x) end
      return "[" .. table.concat(t, ",") .. "]"
    end
    local keys = {}
    for k in pairs(v) do keys[#keys + 1] = tostring(k) end
    table.sort(keys)
    local t = {}
    for _, k in ipairs(keys) do
      local x = v[k]
      if x == nil then x = v[tonumber(k)] end
      t[#t + 1] = jstr(k) .. ":" .. enc(x)
    end
    return "{" .. table.concat(t, ",") .. "}"
  end
  return "null"
end

-- The harness noops set_consumeable_usage. Put the game's own back (kept by the harness as H.real): its run-state half is
-- real (Fortune Teller reads consumeable_usage_total.tarot, Satellite counts consumeable_usage planets, The Fool reads
-- last_tarot_planet through a double-deferred write); its profile bookkeeping runs harmlessly on the harness profile.
_G.set_consumeable_usage = D.H.real.set_consumeable_usage

-- ---------------------------------------------------------------- the shipped game's Flint
-- ORACLE_SHIPPED_FLINT=1 reproduces what the Steamodded 1.0.0~BETA-1814a game does at The Flint (the development log 29.28): its
-- Blind:modify_hand wrapper (smods/src/overrides.lua:2624) puts the halved chips / mult into the globals only, the scoring
-- parameters keep the unhalved base, so the halving never reaches the score. Used to prove that this alone explains the live
-- differences of VL18P82N (moves 70 / 71) and SCANG001 (moves 196 / 197).
if os.getenv("ORACLE_SHIPPED_FLINT") then
  local vanilla = Blind.modify_hand
  function Blind:modify_hand(cards, poker_hands, text, mult, hand_chips)
    local m, c, modded = vanilla(self, cards, poker_hands, text, mult, hand_chips)
    if self.name == "The Flint" then return mult, hand_chips, modded end
    return m, c, modded
  end
end

-- ---------------------------------------------------------------- profile
local ORIG = {}
for k, v in pairs(G.P_CENTERS) do ORIG[k] = { unlocked = v.unlocked, discovered = v.discovered, alerted = v.alerted } end
local ORIG_B, ORIG_T = {}, {}
for k, v in pairs(G.P_BLINDS) do ORIG_B[k] = { unlocked = v.unlocked, discovered = v.discovered, alerted = v.alerted } end
for k, v in pairs(G.P_TAGS) do ORIG_T[k] = { unlocked = v.unlocked, discovered = v.discovered, alerted = v.alerted } end

local function split(s, sep)
  local t = {}
  for part in (s or ""):gmatch("[^" .. sep .. "]+") do t[#t + 1] = part end
  return t
end

local function unlock_all_entries(tab)
  for _, v in pairs(tab) do
    local playable = not (v.demo or v.wip)
    if playable then v.alerted, v.discovered, v.unlocked = true, true, true end
  end
end

local function apply_profile(profile)
  for k, v in pairs(G.P_CENTERS) do v.unlocked, v.discovered, v.alerted = ORIG[k].unlocked, ORIG[k].discovered, ORIG[k].alerted end
  for k, v in pairs(G.P_BLINDS) do v.unlocked, v.discovered, v.alerted = ORIG_B[k].unlocked, ORIG_B[k].discovered, ORIG_B[k].alerted end
  for k, v in pairs(G.P_TAGS) do v.unlocked, v.discovered, v.alerted = ORIG_T[k].unlocked, ORIG_T[k].discovered, ORIG_T[k].alerted end
  if profile == "full" then
    for _, tab in ipairs({ G.P_CENTERS, G.P_BLINDS, G.P_TAGS }) do unlock_all_entries(tab) end
  elseif profile:sub(1, 4) == "sub=" then
    local u, d = profile:sub(5):match("^([^|]*)|(.*)$")
    for _, k in ipairs(split(u, "+")) do
      if not G.P_CENTERS[k] then fatal("unknown center ", k) end
      G.P_CENTERS[k].unlocked = true
    end
    for _, k in ipairs(split(d, "+")) do
      local c = G.P_CENTERS[k] or G.P_TAGS[k]
      if not c then fatal("unknown center ", k) end
      c.discovered = true
    end
  elseif profile ~= "fresh" then
    fatal("bad profile ", profile)
  end
end

-- ---------------------------------------------------------------- helpers
local function in_pack()
  local s = G.STATE
  return s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK or s == G.STATES.SPECTRAL_PACK
    or s == G.STATES.STANDARD_PACK or s == G.STATES.BUFFOON_PACK
end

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

local function clear_shop_areas()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
end

local function pos1(csv) -- 0-based "a,b,c" -> 1-based list
  local t = {}
  for p in (csv or ""):gmatch("%d+") do t[#t + 1] = tonumber(p) + 1 end
  return t
end

local function highlight(pos)
  G.hand:unhighlight_all()
  for _, i in ipairs(pos) do
    local c = G.hand.cards[i]
    if not c then return false end
    local already = false
    for _, h in ipairs(G.hand.highlighted) do if h == c then already = true end end
    if not already then G.hand:add_to_highlighted(c) end
  end
  return true
end

-- ---------------------------------------------------------------- dump
local ED = { "foil", "holo", "polychrome", "negative" }
local function edition_of(c)
  if not c.edition then return nil end
  for _, e in ipairs(ED) do if c.edition[e] then return e end end
  return c.edition.type
end

local function ability_nums(a)
  local s = {}
  for k, v in pairs(a or {}) do
    if type(v) == "number" then s[k] = v
    elseif type(v) == "table" and k == "extra" then
      for k2, v2 in pairs(v) do
        if type(v2) == "number" then s["extra." .. k2] = v2 end
      end
    elseif type(v) == "table" and (k == "extra") == false and k ~= "immutable" then
      -- skip nested tables other than extra
    end
  end
  if type(a and a.extra) == "number" then s.extra = a.extra end
  return s
end

local function card_row(c, with_ab)
  local r = {
    key = c.config.card_key or c.config.center_key,
    center = c.config.center_key,
    edition = edition_of(c),
    seal = c.seal,
    debuff = c.debuff or false,
    cost = c.cost,
    sell = c.sell_cost,
    eternal = c.ability and c.ability.eternal or false,
    perishable = (c.ability and c.ability.perishable) and c.ability.perish_tally or nil,
    rental = c.ability and c.ability.rental or false,
  }
  if c.config.center_key and c.config.center_key:match("^m_") then r.enhancement = c.config.center_key end
  if with_ab then r.ab = ability_nums(c.ability) end
  return r
end

local function area_rows(area, with_ab)
  local t = {}
  for _, c in ipairs(area and area.cards or {}) do t[#t + 1] = card_row(c, with_ab) end
  return t
end

local function dump()
  local cr = G.GAME.current_round
  local s = { state = state_name(), dollars = G.GAME.dollars, chips = G.GAME.chips, ante = G.GAME.round_resets.ante,
    round = G.GAME.round }
  if G.STATE == G.STATES.GAME_OVER then
    s.jokers = area_rows(G.jokers, true) -- (the run is over, but a perishable tally / rental has still ticked: end_round ticks them before the game-over branch)
    return s
  end
  s.hands_left, s.discards_left = cr.hands_left, cr.discards_left
  s.hand_size = G.hand.config.card_limit
  s.joker_slots = G.jokers.config.card_limit
  s.consumable_slots = G.consumeables.config.card_limit
  s.deck_count = #G.deck.cards
  s.hand = area_rows(G.hand)
  s.jokers = area_rows(G.jokers, true)
  s.consumables = area_rows(G.consumeables)
  local hl = {}
  for name, h in pairs(G.GAME.hands) do
    hl[name] = { level = h.level, chips = h.chips, mult = h.mult, played = h.played }
  end
  s.hand_levels = hl
  if G.GAME.blind and G.STATE == G.STATES.SELECTING_HAND then
    s.blind = { name = G.GAME.blind.name, chips = G.GAME.blind.chips, disabled = G.GAME.blind.disabled or false }
  end
  local bs = G.GAME.round_resets.blind_states
  s.blind_states = { Small = bs.Small, Big = bs.Big, Boss = bs.Boss }
  s.boss_key = G.GAME.round_resets.blind_choices.Boss
  local uv = {}
  for k, v in pairs(G.GAME.used_vouchers) do if v then uv[#uv + 1] = k end end
  table.sort(uv)
  s.used_vouchers = uv
  local tags = {}
  for _, t in ipairs(G.GAME.tags or {}) do tags[#tags + 1] = t.key end
  s.tags = tags
  if G.STATE == G.STATES.SHOP and G.shop_jokers then
    s.shop = { cards = area_rows(G.shop_jokers), vouchers = area_rows(G.shop_vouchers), packs = area_rows(G.shop_booster) }
    s.reroll_cost = cr.reroll_cost
  end
  if in_pack() and G.pack_cards then
    s.pack = { cards = area_rows(G.pack_cards), choices_left = G.GAME.pack_choices }
  end
  s.probabilities_normal = G.GAME.probabilities.normal
  return s
end

-- ---------------------------------------------------------------- executors
local EX = {}

function EX.select_blind() return D.select_blind() end

function EX.skip_blind()
  local kind = G.GAME.blind_on_deck
  local key = G.GAME.round_resets.blind_tags[kind]
  local t = Tag(key, nil, kind)
  local e = { UIBox = { get_UIE_by_ID = function() return { config = { ref_table = t } } end } }
  G.FUNCS.skip_blind(e)
  return D.pump()
end

function EX.play(a)
  if not highlight(pos1(a[1])) then return false, "bad positions" end
  G.FUNCS.play_cards_from_highlighted()
  return D.pump()
end

function EX.discard(a)
  if not highlight(pos1(a[1])) then return false, "bad positions" end
  G.FUNCS.discard_cards_from_highlighted()
  return D.pump()
end

function EX.cash_out() return D.cash_out() end

function EX.end_shop()
  local ok, err = D.end_shop()
  clear_shop_areas()
  return ok, err
end

function EX.reroll() return D.reroll_shop() end

local function shop_buy(a)
  local c = G.shop_jokers and G.shop_jokers.cards[tonumber(a[1]) + 1]
  if not c then return false, "no shop card " .. tostring(a[1]) end
  G.FUNCS.buy_from_shop({ config = { ref_table = c } })
  return D.pump()
end
EX.buy_joker, EX.buy_consumable, EX.buy_playing_card = shop_buy, shop_buy, shop_buy

function EX.buy_and_use_consumable(a)
  local c = G.shop_jokers and G.shop_jokers.cards[tonumber(a[1]) + 1]
  if not c then return false, "no shop card" end
  G.FUNCS.buy_from_shop({ config = { ref_table = c, id = "buy_and_use" } })
  return D.pump()
end

function EX.buy_voucher_at(a)
  local c = G.shop_vouchers and G.shop_vouchers.cards[tonumber(a[1]) + 1]
  if not c then return false, "no voucher " .. tostring(a[1]) end
  G.FUNCS.use_card({ config = { ref_table = c } })
  return D.pump()
end

function EX.buy_pack(a)
  local p = G.shop_booster and G.shop_booster.cards[tonumber(a[1]) + 1]
  if not p then return false, "no pack" end
  G.FUNCS.use_card({ config = { ref_table = p } })
  return D.pump()
end

function EX.sell_joker(a)
  local c = G.jokers.cards[tonumber(a[1]) + 1]
  if not c then return false, "no joker" end
  G.FUNCS.sell_card({ config = { ref_table = c } })
  return D.pump()
end

function EX.sell_consumable(a)
  local c = G.consumeables.cards[tonumber(a[1]) + 1]
  if not c then return false, "no consumable" end
  G.FUNCS.sell_card({ config = { ref_table = c } })
  return D.pump()
end

function EX.use_consumable(a)
  local card = G.consumeables.cards[tonumber(a[1]) + 1]
  if not card then return false, "no consumable" end
  if not highlight(pos1(a[2])) then return false, "bad targets" end
  card:update(1 / 60) -- the game's own Use button refreshes the card first; a refused use is the engine's / the mod's business
  G.FUNCS.use_card({ config = { ref_table = card } })
  return D.pump()
end

function EX.pack_pick(a)
  local card = G.pack_cards and G.pack_cards.cards[tonumber(a[1]) + 1]
  if not card then return false, "no pack card" end
  if not highlight(pos1(a[2])) then return false, "bad targets" end
  G.FUNCS.use_card({ config = { ref_table = card } })
  local ok, err = D.pump()
  close_pack_area_if_done()
  return ok, err
end

function EX.pack_skip()
  G.FUNCS.skip_booster()
  local ok, err = D.pump()
  close_pack_area_if_done()
  return ok, err
end

function EX.reroll_boss()
  G.FUNCS.reroll_boss()
  return D.pump()
end

function EX.noop() return D.pump() end

function EX.rearrange_hand(a)
  local order = pos1(a[1])
  return D.rearrange(order)
end

local function rearrange_array(area, a)
  local old = area.cards
  local new = {}
  for _, i in ipairs(pos1(a[1])) do new[#new + 1] = old[i] end
  if #new ~= #old then return false, "bad permutation" end
  area.cards = new
  for i, card in ipairs(new) do
    if card.ability then card.ability.order = i end
    if card.config and card.config.center then card.config.center.order = i end
  end
  return D.pump()
end
function EX.rearrange_jokers(a) return rearrange_array(G.jokers, a) end

function EX.move_joker(a)
  local from, to = tonumber(a[1]) + 1, tonumber(a[2]) + 1
  local c = table.remove(G.jokers.cards, from)
  table.insert(G.jokers.cards, to, c)
  for i, card in ipairs(G.jokers.cards) do
    if card.ability then card.ability.order = i end
    if card.config and card.config.center then card.config.center.order = i end
  end
  return D.pump()
end

-- ---------------------------------------------------------------- main
local path = arg and arg[1] or fatal("usage: replay_actions.lua CMDS.tsv")
local fh = assert(io.open(path, "r"))
local n = 0
local LAST_ID = nil
for line in fh:lines() do
  if line ~= "" and line:sub(1, 1) ~= "#" then
    local f = {}
    for x in (line .. "\t"):gmatch("([^\t]*)\t") do f[#f + 1] = x end
    local id, cmd = f[1], f[2]
    local args = {}
    for i = 3, #f do args[#args + 1] = f[i] end
    local ok, err
    if cmd == "new_run" then
      G.OVERLAY_MENU = nil
      G.SETTINGS.paused = false
      apply_profile(args[4] or "fresh")
      ok, err = D.new_run(args[1], { stake = tonumber(args[2]), deck = args[3] })
      clear_shop_areas()
    else
      local f_ = EX[cmd]
      if not f_ then fatal("bad command ", cmd) end
      ok, err = f_(args)
    end
    -- the game-over overlay and the win overlay (ante 8 boss beaten) pause the game: events queued before them never drain
    if not ok and tostring(err):find("frame cap") and (G.STATE == G.STATES.GAME_OVER or G.GAME.won) then ok = true end
    if id ~= "-" then
      local s = dump()
      if id == "+" then id = LAST_ID end -- a trailing helper (the joker-order macro after the step): the step's state is re-dumped
      LAST_ID = id
      s.step, s.cmd, s.ok = tonumber(id) or id, cmd, ok and true or false
      if not ok then s.err = tostring(err) end
      io.write(enc(s), "\n")
      io.flush()
    end
    if not ok then os.exit(2) end
    n = n + 1
  end
end
