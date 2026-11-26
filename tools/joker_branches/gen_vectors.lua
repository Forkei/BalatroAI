-- Joker-branch fidelity sweep: oracle side.
--
-- Drives the REAL game (headless LuaJIT oracle) through scripted programs for
-- EVERY joker (150) and records, after every action, the whole observable
-- state (score, money, hand, jokers, consumables, hand levels, tags, deck
-- counts, ...). engine/tests/joker_branch_parity.rs replays the identical
-- action tokens through balatro_engine::game::Game and requires every field
-- of every row to match. Nothing in the Rust side is read to build a program:
-- the matrix is "every joker x every context battery", decided by TEST.
--
-- Run (one command regenerates everything: tools/joker_branches/regen.sh):
--   cd tools/headless_oracle
--   BALATRO_SRC=.../vendor/balatro_src/ luajit ../joker_branches/gen_vectors.lua \
--       [--shard I/N] [--only j_key,j_key] [--programs a,b,...] > shard.tsv
--
-- Output rows (TSV):
--   SC   <id> <seed> <boss|-> <joker_key> <program>        scenario header
--   ST   <id> <idx> <token> <observation>                  one per action
--   ERR  <id> <idx> <token> <message>                      oracle failure (scenario aborted)
--   COV  <ability.name> <context> <reached> <fired>        coverage of calculate_joker
--   COVX <ability.name> <site>    <reached> <fired>        add_to_deck / remove_from_deck / dollar bonus
-- <observation> is `name=value|...` (see `observe`).
--
-- Tokens (the SAME grammar is executed by the Rust test):
--   joker:KEY[@edition][+perished]   cons:KEY   dollars:N   hands:N   discards:N
--   craft:I=SPEC,I=SPEC...  SPEC = H_K[/enh[/edition[/seal]]]  (mutates hand card I, 1-based)
--   select  play:P  live:P  discard:P  cash  endshop  reroll  skip
--   buyj:I  buyc:I  buypack:I  pick:I[:T]  skippack  sellj:I  sellc:I  use:I[:T]  (I 0-based, P/T 1-based dotted)
-- `play:` zeroes the blind first (the round is won by that play), `live:`
-- sets it to 1e300 (the round continues).

local D = dofile("driver.lua")
if os.getenv("JB_DT") then
  -- diagnostic: pump with a different frame length (the shipped game runs at ~1/60)
  local dt = tonumber(os.getenv("JB_DT"))
  D.pump = function(max_frames)
    local stable, last_chips = 0, nil
    for i = 1, max_frames or math.floor(600 * 0.1 / dt) do
      local ok, err = pcall(function() G:update(dt) end)
      if not ok then return false, err end
      local blocking = 0
      for _, q in pairs(G.E_MANAGER.queues or {}) do
        for _, ev in ipairs(q) do if ev.blocking then blocking = blocking + 1 end end
      end
      local chips = G.GAME and G.GAME.chips or 0
      if blocking == 0 and chips == last_chips then
        stable = stable + 1
        if stable >= math.floor(0.6 / dt) then return true end
      else
        stable = 0
      end
      last_chips = chips
    end
    return false, "pump frame cap reached without quiescence"
  end
end
if os.getenv("JB_GAMESPEED") then G.SETTINGS.GAMESPEED = tonumber(os.getenv("JB_GAMESPEED")) end

----------------------------------------------------------------------------
-- args
----------------------------------------------------------------------------
local SHARD_I, SHARD_N = 0, 1
local ONLY, PROGS = nil, nil
local STOP_AFTER = nil -- --stop-after <scenario id>: exit after that scenario (bisecting history-dependent oracle state)
local FULL = false -- --full: print the whole observation instead of its hash
do
  local i = 1
  local a = arg or {}
  while i <= #a do
    if a[i] == "--shard" then
      local x, y = a[i + 1]:match("^(%d+)/(%d+)$")
      SHARD_I, SHARD_N = tonumber(x), tonumber(y)
      i = i + 2
    elseif a[i] == "--only" then
      ONLY = {}
      for k in a[i + 1]:gmatch("[^,]+") do ONLY[k] = true end
      i = i + 2
    elseif a[i] == "--stop-after" then
      STOP_AFTER = a[i + 1]
      i = i + 2
    elseif a[i] == "--full" then
      FULL = true
      i = i + 1
    elseif a[i] == "--programs" then
      PROGS = {}
      for k in a[i + 1]:gmatch("[^,]+") do PROGS[k] = true end
      i = i + 2
    else
      i = i + 1
    end
  end
end

local function fatal(...)
  io.stderr:write("FATAL: ", table.concat({ ... }, " "), "\n")
  os.exit(1)
end

----------------------------------------------------------------------------
-- coverage hooks (calculate_joker contexts / other joker sites)
----------------------------------------------------------------------------
local COV, COVX = {}, {}
local function cov_add(t, name, ctx, reached, fired)
  t[name] = t[name] or {}
  local e = t[name][ctx] or { 0, 0 }
  e[1] = e[1] + reached
  e[2] = e[2] + fired
  t[name][ctx] = e
end

local function snap_ability(a)
  local s = {}
  for k, v in pairs(a) do
    local tv = type(v)
    if tv == "number" or tv == "boolean" or tv == "string" then
      s[k] = v
    elseif tv == "table" and k == "extra" then
      for k2, v2 in pairs(v) do
        local t2 = type(v2)
        if t2 == "number" or t2 == "boolean" or t2 == "string" then s["extra." .. k2] = v2 end
      end
    end
  end
  if type(a.extra) ~= "table" then s.extra = a.extra end
  return s
end
local function snap_changed(a, b)
  for k, v in pairs(a) do if b[k] ~= v then return true end end
  for k, v in pairs(b) do if a[k] ~= v then return true end end
  return false
end

local CTX_FLAGS = { "open_booster", "buying_card", "selling_self", "selling_card", "reroll_shop",
  "ending_shop", "skip_blind", "skipping_booster", "playing_card_added", "first_hand_drawn",
  "setting_blind", "destroying_card", "cards_destroyed", "remove_playing_cards",
  "using_consumeable", "debuffed_hand", "pre_discard", "discard", "end_of_round" }
local function ctx_name(c)
  for _, f in ipairs(CTX_FLAGS) do if c[f] then return f end end
  if c.individual then
    if c.cardarea == G.play then return "individual.play" end
    return "individual.hand"
  end
  if c.repetition then return "repetition" end
  if c.other_joker then return "other_joker" end
  if c.before then return "main.before" end
  if c.after then return "main.after" end
  return "main.joker_main"
end

-- A branch "fires" when it returns an effect, changes the joker's own ability,
-- or changes the world: money, hands / discards, the joker / consumable rows,
-- the creation buffers, the hand levels, the blind, the playing cards, or it
-- queues an event (creations, destruction, delayed scaling all go through
-- G.E_MANAGER).
local function world()
  local q = 0
  for _, v in pairs(G.E_MANAGER.queues) do q = q + #v end
  local lv = 0
  for _, h in pairs(G.GAME.hands) do lv = lv + h.level * 1000 + h.played end
  local cr = G.GAME.current_round
  return table.concat({ tostring(G.GAME.dollars), tostring(cr.hands_left), tostring(cr.discards_left),
    #G.jokers.cards, #G.consumeables.cards, tostring(G.GAME.joker_buffer or 0),
    tostring(G.GAME.consumeable_buffer or 0), lv, (G.GAME.blind and G.GAME.blind.disabled) and 1 or 0, q,
    #G.hand.cards, #G.playing_cards, tostring(G.GAME.probabilities.normal) }, ",")
end

local orig_cj = Card.calculate_joker
function Card:calculate_joker(context)
  if self.ability and self.ability.set == "Joker" and not self.debuff then
    local before = snap_ability(self.ability)
    local w0 = world()
    local ret = orig_cj(self, context)
    local name = self.ability.name
    local cn = ctx_name(context)
    if context.blueprint then cn = "bp:" .. cn end
    local fired = (ret ~= nil) or snap_changed(before, snap_ability(self.ability)) or (world() ~= w0)
    cov_add(COV, name, cn, 1, fired and 1 or 0)
    return ret
  end
  return orig_cj(self, context)
end

local function hook_site(fname, site)
  local orig = Card[fname]
  Card[fname] = function(self, ...)
    local r = orig(self, ...)
    if self.ability and self.ability.set == "Joker" then
      cov_add(COVX, self.ability.name, site, 1, (r ~= nil and r ~= 0) and 1 or 0)
    end
    return r
  end
end
hook_site("add_to_deck", "add_to_deck")
hook_site("remove_from_deck", "remove_from_deck")
hook_site("calculate_dollar_bonus", "dollar_bonus")

-- Boss-blind methods (blind.lua): reached / fired per (boss, method), reported as
-- COVX rows named "Blind <boss name>". A method "fires" when it returns a truthy
-- value, sets `triggered`, or changes the world fingerprint above.
local function hook_blind(fname)
  local orig = Blind[fname]
  if not orig then return end
  Blind[fname] = function(self, ...)
    local w0 = world()
    local r1, r2, r3 = orig(self, ...)
    if self.boss and self.name and self.name ~= "" then
      local fired = (r1 ~= nil and r1 ~= false) or (r2 ~= nil) or (r3 ~= nil) or self.triggered or (world() ~= w0)
      cov_add(COVX, "Blind " .. self.name, fname, 1, fired and 1 or 0)
    end
    return r1, r2, r3
  end
end
for _, fn in ipairs({ "debuff_hand", "press_play", "drawn_to_hand", "stay_flipped", "modify_hand", "disable",
  "defeat", "debuff_card", "set_blind" }) do hook_blind(fn) end

-- The harness noops set_consumeable_usage. Put the game's own back (kept by the harness as H.real): its run-state half is
-- real (Fortune Teller reads consumeable_usage_total.tarot, Satellite counts consumeable_usage planets, The Fool reads
-- last_tarot_planet through a double-deferred write); its profile bookkeeping runs harmlessly on the harness profile.
_G.set_consumeable_usage = D.H.real.set_consumeable_usage

----------------------------------------------------------------------------
-- observation
----------------------------------------------------------------------------
-- Canonical number text, byte-identical to the Rust test's `fmt_num`:
-- integral and |x| < 1e15 -> plain integer; otherwise the shortest
-- round-tripping `d.ddde<exp>` (what Rust's `{:e}` prints).
local function num(x)
  if x == nil then return "nil" end
  if x ~= x then return "nan" end
  if x == math.huge then return "inf" end
  if x == -math.huge then return "-inf" end
  if x == math.floor(x) and math.abs(x) < 1e15 then return string.format("%d", x) end
  local s
  for p = 0, 16 do
    s = string.format("%." .. p .. "e", x)
    if tonumber(s) == x then break end
  end
  local m, e = s:match("^(-?[%d%.]+)e([+-]%d+)$")
  if m:find("%.") then
    m = m:gsub("0+$", "")
    m = m:gsub("%.$", "")
  end
  return m .. "e" .. tostring(tonumber(e))
end

local bit = require("bit")
-- 32-bit FNV-1a of the observation (mirrored in the Rust test).
local function fnv32(s)
  local h = bit.tobit(2166136261)
  for i = 1, #s do
    h = bit.bxor(h, s:byte(i))
    h = bit.tobit(bit.lshift(h, 24) + bit.lshift(h, 8) + bit.lshift(h, 7)
      + bit.lshift(h, 4) + bit.lshift(h, 1) + h)
  end
  return bit.tohex(h)
end

local function state_name()
  local s = G.STATE
  if s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK or s == G.STATES.SPECTRAL_PACK
    or s == G.STATES.STANDARD_PACK or s == G.STATES.BUFFOON_PACK then
    return "PACK_OPEN"
  end
  for k, v in pairs(G.STATES) do
    if v == s then return k end
  end
  return tostring(s)
end

local SUIT = { Hearts = "H", Diamonds = "D", Clubs = "C", Spades = "S" }
local function card_obs(c)
  local enh = c.config.center.key
  if enh == "c_base" then enh = "-" else enh = enh:gsub("^m_", "") end
  return table.concat({
    SUIT[c.base.suit] .. c.base.id,
    enh,
    c.edition and c.edition.type or "-",
    c.seal or "-",
    c.debuff and "1" or "0",
    (c.facing == "back") and "1" or "0",
    num(c.ability.perma_bonus or 0),
  }, ":")
end

local function joker_obs(c)
  local a = c.ability
  return table.concat({
    c.config.center_key,
    c.edition and c.edition.type or "-",
    num(c.sell_cost),
    c.debuff and "1" or "0",
    a.eternal and "1" or "0",
    a.perishable and num(a.perish_tally) or "-",
    a.rental and "1" or "0",
    a.to_do_poker_hand or "-",
  }, ":")
end

local function cons_obs(c)
  return table.concat({ c.config.center_key, (c.edition and c.edition.negative) and "1" or "0", num(c.sell_cost) }, ":")
end

local HAND_ORDER = { "Flush Five", "Flush House", "Five of a Kind", "Straight Flush", "Four of a Kind",
  "Full House", "Flush", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card" }

local function list(area, f)
  local t = {}
  for _, c in ipairs(area and area.cards or {}) do t[#t + 1] = f(c) end
  return #t > 0 and table.concat(t, ";") or "~"
end

-- To Do List picks its hand from `pairs(G.GAME.hands)` - the STANDALONE LuaJIT
-- hash order, which differs from the shipped binary's (the engine models the
-- shipped order). Re-map every pick through the same draw index into the
-- shipped-order pool (technique of tools/joker_parity/gen_wave9.lua); the
-- re-map runs before every observation, so the ability is shipped-order
-- before any later play / re-roll reads it.
local SHIPPED = { 'Flush House', 'Full House', 'Flush', 'Pair', 'High Card',
  'Straight Flush', 'Straight', 'Two Pair', 'Flush Five', 'Five of a Kind',
  'Three of a Kind', 'Four of a Kind' }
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

-- copy_card (Ankh / Invisible Joker / Perkeo copies) re-runs set_ability (one
-- `to_do` draw is consumed) and then overwrites the ability with the ORIGINAL's
-- table: the copy holds the original's pick, which the sync above has already
-- re-mapped to the shipped order. Syncing the original first and marking the
-- copy as synced keeps the copy from being re-mapped a second time.
do
  local orig_copy = copy_card
  _G.copy_card = function(other, ...)
    if other and other.config and other.config.center_key == "j_todo_list" then todo_sync() end
    local nc = orig_copy(other, ...)
    if nc and nc.config and nc.config.center_key == "j_todo_list" then
      nc._todo_shipped = nc.ability.to_do_poker_hand
    end
    return nc
  end
end

if os.getenv("JB_DEBUG_CREATE") then
  local orig_create = create_card
  _G.create_card = function(_type, area, legendary, rarity, skip_materialize, soulable, forced_key, key_append)
    local c = orig_create(_type, area, legendary, rarity, skip_materialize, soulable, forced_key, key_append)
    if _type == "Tarot" then
      local used = {}
      for k, v in pairs(G.GAME.used_jokers) do if k:find("^c_") and v then used[#used + 1] = k end end
      table.sort(used)
      io.stderr:write(string.format("T=%.2f ", G.TIMERS.TOTAL), "CREATE Tarot ", tostring(key_append), " -> ", c.config.center_key, " used_jokers={", table.concat(used, ","), "}\n")
    end
    return c
  end
end

local function observe()
  if G.STATE == G.STATES.GAME_OVER then
    -- The game-over overlay pauses the game: events queued before it (end-of-round
    -- hand-size changes, extinctions) are skipped forever, so the rest of the
    -- state is whatever the interrupted event chain left. Only the facts that
    -- exist at the moment the run ends are observable.
    return table.concat({ "st=GAME_OVER", "dol=" .. num(G.GAME.dollars), "chips=" .. num(G.GAME.chips),
      "ante=" .. num(G.GAME.round_resets.ante), "rnd=" .. num(G.GAME.round or 0) }, "|")
  end
  todo_sync()
  local cr = G.GAME.current_round
  local lv = {}
  for _, h in ipairs(HAND_ORDER) do
    local hh = G.GAME.hands[h]
    if hh.level ~= 1 or hh.played > 0 then
      lv[#lv + 1] = string.format("%s=%d/%d/%d", h, hh.level, hh.played, hh.played_this_round)
    end
  end
  local tags = {}
  for _, t in ipairs(G.GAME.tags or {}) do tags[#tags + 1] = t.key end
  local in_hand = (G.STATE == G.STATES.SELECTING_HAND)
  local bl = "-"
  if in_hand and G.GAME.blind then
    bl = (G.GAME.blind.name or "-") .. (G.GAME.blind.disabled and "!" or "")
  end
  local pc = #G.playing_cards
  local parts = {
    "st=" .. state_name(),
    "dol=" .. num(G.GAME.dollars),
    "chips=" .. num(G.GAME.chips),
    "hl=" .. num(cr.hands_left),
    "dl=" .. num(cr.discards_left),
    "hsz=" .. num(G.hand.config.card_limit),
    "js=" .. num(G.jokers.config.card_limit),
    "cs=" .. num(G.consumeables.config.card_limit),
    "ante=" .. num(G.GAME.round_resets.ante),
    "rnd=" .. num(G.GAME.round or 0),
    "pc=" .. pc,
    "deck=" .. #G.deck.cards,
    "disc=" .. #G.discard.cards,
    "pn=" .. num(G.GAME.probabilities.normal),
    "rr=" .. num(cr.reroll_cost),
    "bl=" .. bl,
    "lv=" .. (#lv > 0 and table.concat(lv, ",") or "~"),
    "tags=" .. (#tags > 0 and table.concat(tags, ",") or "~"),
    "hand=" .. list(G.hand, card_obs),
    "jk=" .. list(G.jokers, joker_obs),
    "cons=" .. list(G.consumeables, cons_obs),
  }
  return table.concat(parts, "|")
end

----------------------------------------------------------------------------
-- state helpers copied from the other generators (harness teardown stubs)
----------------------------------------------------------------------------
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

local function split(s, sep)
  local t = {}
  for f in (s .. sep):gmatch("([^" .. sep .. "]*)" .. sep) do t[#t + 1] = f end
  return t
end

local function positions(arg)
  local t = {}
  for p in arg:gmatch("%d+") do t[#t + 1] = tonumber(p) end
  return t
end

local function highlight(pos)
  G.hand:unhighlight_all()
  for _, i in ipairs(pos) do
    local c = G.hand.cards[i]
    if not c then return false end
    -- A click on an already highlighted card un-highlights it, and a forced
    -- (Cerulean Bell) card refuses that (cardarea.lua:188): the UI never
    -- holds a card twice.
    local already = false
    for _, h in ipairs(G.hand.highlighted) do if h == c then already = true end end
    if not already then G.hand:add_to_highlighted(c) end
  end
  return true
end

-- The harness leaves shop areas behind after leaving the shop.
local function clear_shop_areas()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
end

----------------------------------------------------------------------------
-- token execution. Each executor returns true when the action was legal and
-- executed; nil when it must be skipped (nothing is recorded).
----------------------------------------------------------------------------
local ED_KEY = { foil = "foil", holo = "holo", polychrome = "polychrome", negative = "negative",
  e_foil = "foil", e_holo = "holo", e_polychrome = "polychrome", e_negative = "negative" }

local EX = {}

function EX.joker(arg)
  local spec, flags = arg:match("^([^+]*)(.*)$")
  local key, ed = spec:match("^([^@]+)@?(.*)$")
  if not G.P_CENTERS[key] then fatal("unknown joker ", key) end
  local limit = G.jokers.config.card_limit + ((ed == "negative") and 1 or 0)
  if #G.jokers.cards >= limit then return nil end
  local card = add_joker(key, ed ~= "" and ed or nil)
  if flags:find("%+perished") then
    -- an EXPIRED perishable joker is the persistent debuff (card.lua:527 keeps it
    -- through every blind re-evaluation); a plain set_debuff is undone by the
    -- set_blind event every add_to_deck / remove_from_deck queues.
    card:set_perishable(true)
    if card.ability.perishable then
      card.ability.perish_tally = 0
      card:set_debuff(true)
    end
  end
  return D.pump()
end

function EX.cons(arg)
  if not G.P_CENTERS[arg] then fatal("unknown consumable ", arg) end
  if #G.consumeables.cards >= G.consumeables.config.card_limit then return nil end
  add_joker(arg)
  return D.pump()
end

function EX.dollars(arg) G.GAME.dollars = tonumber(arg); return true end
function EX.prob(arg) G.GAME.probabilities.normal = tonumber(arg); return true end
-- enhlow:N turns every playing card of rank <= N (deck, hand, discard) into a
-- Bonus card: 16 enhanced cards for Driver's License at N = 5.
function EX.enhlow(arg)
  local n = tonumber(arg)
  for _, c in ipairs(G.playing_cards) do
    if c.base.id <= n then c:set_ability(G.P_CENTERS.m_bonus, nil, true) end
  end
  return true
end

function EX.blind(arg) G.GAME.blind.chips = tonumber(arg); return true end

-- try:P plays WITHOUT touching the blind's chip target (a hand that may lose).
function EX.try(arg)
  if G.STATE ~= G.STATES.SELECTING_HAND or G.GAME.current_round.hands_left < 1 then return nil end
  local pos = positions(arg)
  if #pos < 1 or #pos > 5 or not highlight(pos) then return nil end
  G.FUNCS.play_cards_from_highlighted(); return D.pump()
end

function EX.hands(arg) G.GAME.current_round.hands_left = tonumber(arg); return true end
function EX.discards(arg) G.GAME.current_round.discards_left = tonumber(arg); return true end

function EX.craft(arg)
  if G.STATE ~= G.STATES.SELECTING_HAND then return nil end
  for item in arg:gmatch("[^,]+") do
    local i = item:match("^(%d+)=")
    if not G.hand.cards[tonumber(i)] then return nil end
  end
  for item in arg:gmatch("[^,]+") do
    local i, spec = item:match("^(%d+)=(.*)$")
    local card = G.hand.cards[tonumber(i)]
    local p = split(spec, "/")
    card:set_base(G.P_CARDS[p[1]])
    local enh = (p[2] and p[2] ~= "" and p[2] ~= "-") and p[2] or "c_base"
    card:set_ability(G.P_CENTERS[enh], nil, true)
    if p[3] and p[3] ~= "" and p[3] ~= "-" then card:set_edition({ [ED_KEY[p[3]]] = true }, true, true) end
    if p[4] and p[4] ~= "" and p[4] ~= "-" then card:set_seal(p[4], true, true) end
  end
  return true
end

function EX.select()
  if G.STATE ~= G.STATES.BLIND_SELECT then return nil end
  return D.select_blind()
end

function EX.play(arg)
  if G.STATE ~= G.STATES.SELECTING_HAND or G.GAME.current_round.hands_left < 1 then return nil end
  local pos = positions(arg)
  if #pos < 1 or #pos > 5 or not highlight(pos) then return nil end
  G.GAME.blind.chips = 0
  G.FUNCS.play_cards_from_highlighted(); return D.pump()
end

function EX.live(arg)
  if G.STATE ~= G.STATES.SELECTING_HAND or G.GAME.current_round.hands_left < 1 then return nil end
  local pos = positions(arg)
  if #pos < 1 or #pos > 5 or not highlight(pos) then return nil end
  G.GAME.blind.chips = 1e300
  if os.getenv("JB_DEBUG") then
    local t = {}
    for _, c in ipairs(G.hand.highlighted) do t[#t + 1] = c.base.suit:sub(1, 1) .. c.base.id .. (c.ability.forced_selection and "*" or "") end
    io.stderr:write("PLAY ", arg, " -> ", table.concat(t, " "), "\n")
  end
  G.FUNCS.play_cards_from_highlighted(); return D.pump()
end

function EX.discard(arg)
  if G.STATE ~= G.STATES.SELECTING_HAND or G.GAME.current_round.discards_left < 1 then return nil end
  local pos = positions(arg)
  if #pos < 1 or #pos > 5 or not highlight(pos) then return nil end
  G.FUNCS.discard_cards_from_highlighted(); return D.pump()
end

function EX.cash()
  if G.STATE ~= G.STATES.ROUND_EVAL then return nil end
  return D.cash_out()
end

function EX.endshop()
  if G.STATE ~= G.STATES.SHOP then return nil end
  local ok, err = D.end_shop()
  clear_shop_areas()
  return ok, err
end

function EX.reroll()
  if G.STATE ~= G.STATES.SHOP then return nil end
  if G.GAME.dollars - G.GAME.bankrupt_at < G.GAME.current_round.reroll_cost
    and G.GAME.current_round.free_rerolls < 1 then return nil end
  return D.reroll_shop()
end

-- tags:A,B forces the skip tags of the Small / Big blinds (the Boss Tag needs
-- the blind-select UI the harness lacks; tag effects have their own suite).
function EX.tags(arg)
  local a, b = arg:match("^([^,]+),([^,]+)$")
  G.GAME.round_resets.blind_tags.Small = a
  G.GAME.round_resets.blind_tags.Big = b
  return true
end

function EX.skip()
  if G.STATE ~= G.STATES.BLIND_SELECT then return nil end
  local kind = G.GAME.blind_on_deck
  if kind == "Boss" then return nil end
  local key = G.GAME.round_resets.blind_tags[kind]
  local t = Tag(key, nil, kind)
  local e = { UIBox = { get_UIE_by_ID = function() return { config = { ref_table = t } } end } }
  G.FUNCS.skip_blind(e)
  return D.pump()
end

local function afford(card)
  return G.GAME.dollars - G.GAME.bankrupt_at >= card.cost
end

function EX.buyj(arg)
  if G.STATE ~= G.STATES.SHOP then return nil end
  local c = G.shop_jokers and G.shop_jokers.cards[tonumber(arg) + 1]
  if not c or not afford(c) then return nil end
  local ok_slot = #G.jokers.cards < G.jokers.config.card_limit
    or (c.edition and c.edition.negative) or c.ability.set ~= "Joker"
  if c.ability.set == "Joker" and not ok_slot then return nil end
  if c.ability.consumeable and #G.consumeables.cards >= G.consumeables.config.card_limit
    and not (c.edition and c.edition.negative) then return nil end
  G.FUNCS.buy_from_shop({ config = { ref_table = c } })
  return D.pump()
end
EX.buyc = EX.buyj

function EX.buypack(arg)
  if G.STATE ~= G.STATES.SHOP then return nil end
  local p = G.shop_booster and G.shop_booster.cards[tonumber(arg) + 1]
  if not p or not afford(p) then return nil end
  G.FUNCS.use_card({ config = { ref_table = p } })
  local r1, r2 = D.pump()
  if os.getenv("JB_DEBUG") then
    local t, c = {}, {}
    for _, k in ipairs(G.pack_cards and G.pack_cards.cards or {}) do t[#t + 1] = k.config.center_key end
    for _, k in ipairs(G.consumeables.cards) do c[#c + 1] = k.config.center_key end
    io.stderr:write("GS=", tostring(G.SETTINGS.GAMESPEED), " ")
    io.stderr:write("BUYPACK ", p.config.center_key, " pack=", table.concat(t, ","), " cons=", table.concat(c, ","), "\n")
  end
  return r1, r2
end

local function can_use(card)
  card:update(1 / 60)
  return card:can_use_consumeable(nil, true) and not card:check_use()
end

function EX.pick(arg)
  if not in_pack() then return nil end
  local parts = split(arg, ":")
  local card = G.pack_cards and G.pack_cards.cards[tonumber(parts[1]) + 1]
  if not card then return nil end
  local tg = parts[2] and positions(parts[2]) or {}
  if not highlight(tg) then return nil end
  if card.ability.consumeable then
    if not can_use(card) then return nil end
  elseif card.ability.set == "Joker" then
    local neg = card.edition and card.edition.negative
    if #G.jokers.cards >= G.jokers.config.card_limit + (neg and 1 or 0) then return nil end
  end
  G.FUNCS.use_card({ config = { ref_table = card } })
  local ok, err = D.pump()
  close_pack_area_if_done()
  return ok, err
end

function EX.skippack()
  if not in_pack() then return nil end
  G.FUNCS.skip_booster()
  local ok, err = D.pump()
  close_pack_area_if_done()
  return ok, err
end

function EX.sellj(arg)
  local c = G.jokers.cards[tonumber(arg) + 1]
  if not c or c.ability.eternal then return nil end
  G.FUNCS.sell_card({ config = { ref_table = c } })
  return D.pump()
end

function EX.sellc(arg)
  local c = G.consumeables.cards[tonumber(arg) + 1]
  if not c then return nil end
  G.FUNCS.sell_card({ config = { ref_table = c } })
  return D.pump()
end

function EX.use(arg)
  local parts = split(arg, ":")
  local card = G.consumeables.cards[tonumber(parts[1]) + 1]
  if not card then return nil end
  local tg = parts[2] and positions(parts[2]) or {}
  if #tg > 0 and G.STATE ~= G.STATES.SELECTING_HAND then return nil end
  if not highlight(tg) then return nil end
  if not can_use(card) then return nil end
  G.FUNCS.use_card({ config = { ref_table = card } })
  return D.pump()
end

----------------------------------------------------------------------------
-- scenario runner
----------------------------------------------------------------------------
local OUT = {}
local function w(...) OUT[#OUT + 1] = table.concat({ ... }, "\t") end

local SC_ID, SC_IDX, SC_ABORT, SC_ROWS

local function X(token)
  if SC_ABORT then return false end
  local verb, arg = token:match("^([%a]+):?(.*)$")
  local f = EX[verb]
  if not f then fatal("bad token ", token) end
  local ok, err = f(arg)
  if ok == nil and err == nil then return false end -- skipped (illegal here)
  if not ok and G.STATE == G.STATES.GAME_OVER and tostring(err):find("frame cap") then
    -- The game-over overlay pauses the game: events queued before it (a
    -- Turtle Bean / Cavendish removal, hand-size changes) are skipped forever
    -- by Event:handle (event.lua:48), so the pump never reaches quiescence.
    -- The run is over; record the state as it stands (the engine stops too).
    ok = true
  end
  if not ok then
    if tostring(err):find("frame cap") then
      -- diagnostics: which events never drained (inspect only: do not run them)
      for qn, q in pairs(G.E_MANAGER.queues or {}) do
        for _, ev in ipairs(q) do
          if ev.blocking and ev.func then
            local di = debug.getinfo(ev.func, "S")
            io.stderr:write(string.format("STUCK %s %s trigger=%s delay=%s %s:%d\n", SC_ID, qn, tostring(ev.trigger),
              tostring(ev.delay), di.short_src, di.linedefined))
          end
        end
      end
    end
    SC_ROWS[#SC_ROWS + 1] = table.concat({ "ERR", SC_ID, SC_IDX, token, tostring(err) }, "	")
    SC_ABORT = true
    return false
  end
  SC_IDX = SC_IDX + 1
  local obs = observe()
  SC_ROWS[#SC_ROWS + 1] = table.concat({ "ST", SC_ID, SC_IDX, token, FULL and obs or fnv32(obs) }, "\t")
  if G.STATE == G.STATES.GAME_OVER then SC_ABORT = true end
  return true
end

local function run_scenario(id, seed, boss, jkey, program, body)
  SC_ID, SC_IDX, SC_ABORT, SC_ROWS = id, 0, false, {}
  -- A scenario that ended in GAME_OVER leaves the game-over overlay behind
  -- (G.OVERLAY_MENU). The real game exits the overlay before a new run; while
  -- it is set `Card:set_ability` skips `G.GAME.used_jokers[...] = true`
  -- (card.lua:350), so every LATER scenario of the same process could be dealt
  -- duplicates of jokers it owns (found by diffing shard output against fresh
  -- single-scenario runs).
  G.OVERLAY_MENU = nil
  G.GAME_OVER_UI = nil
  -- exit_overlay_menu also un-pauses: events created while paused are skipped by
  -- Event:handle (event.lua:48), a stale `paused` left behind by a game-over
  -- overlay froze every later scenario's extinction / cleanup events.
  G.SETTINGS.paused = false
  if G.E_MANAGER then G.E_MANAGER:clear_queue() end -- Game:delete_run (game.lua:1182); keeps the permanent no_delete events
  G.FORCE_BOSS = boss
  local ok, err = D.new_run(seed)
  G.FORCE_BOSS = nil
  if not ok then fatal("new_run: ", tostring(err)) end
  clear_shop_areas()
  SC_ROWS[1] = table.concat({ "SC", id, seed, boss or "-", jkey, program }, "\t")
  local obs0 = observe()
  SC_ROWS[2] = table.concat({ "ST", id, 0, "start", FULL and obs0 or fnv32(obs0) }, "\t")
  local okb, errb = pcall(body)
  if not okb then
    SC_ROWS[#SC_ROWS + 1] = table.concat({ "ERR", SC_ID, SC_IDX, "lua-error", tostring(errb) }, "\t")
  end
  for _, r in ipairs(SC_ROWS) do OUT[#OUT + 1] = r end
end

----------------------------------------------------------------------------
-- programs
----------------------------------------------------------------------------
-- Eight-card crafts: the first 8 hand cards are overwritten, then 1..N are played.
local function C8(...) return "craft:" .. table.concat({ ... }, ",") end
local function cards(list) -- {"H_K", "S_Q/m_glass", ...} -> "1=H_K,2=S_Q/m_glass"
  local t = {}
  for i, s in ipairs(list) do t[#t + 1] = i .. "=" .. s end
  return "craft:" .. table.concat(t, ",")
end

-- hand shapes: {name, cards (8), played positions}
local SHAPES = {
  pairK     = { { "D_K", "H_K", "S_Q", "C_J", "H_7", "D_5", "S_3", "C_2" }, "1.2" },
  hiA       = { { "H_A", "D_K", "S_Q", "C_J", "H_T", "D_5", "S_3", "C_2" }, "1" },
  twopair   = { { "H_9", "S_9", "D_4", "C_4", "S_K", "H_Q", "D_J", "C_T" }, "1.2.3.4.5" },
  trips8    = { { "H_8", "S_8", "D_8", "C_3", "H_2", "S_K", "H_K", "D_K" }, "1.2.3.4.5" },
  straight  = { { "H_5", "S_6", "D_7", "C_8", "H_9", "S_Q", "C_J", "D_T" }, "1.2.3.4.5" },
  flushenh  = { { "H_A", "H_K/m_bonus", "H_9/m_mult", "H_5/c_base/e_foil", "H_2/c_base/-/Red", "S_K/m_steel", "D_Q/m_gold", "C_J" }, "1.2.3.4.5" },
  fullJ     = { { "H_J", "S_J", "D_J", "C_4", "H_4", "S_6", "D_6", "C_6" }, "1.2.3.4.5" },
  quadT     = { { "H_T", "S_T", "D_T", "C_T", "H_3", "S_2", "D_2", "C_A" }, "1.2.3.4.5" },
  sflush    = { { "S_5", "S_6", "S_7", "S_8", "S_9", "H_K", "H_Q", "H_J" }, "1.2.3.4.5" },
  five      = { { "H_K", "S_K", "D_K", "C_K", "H_K/c_base/e_polychrome", "S_Q", "D_J", "C_T" }, "1.2.3.4.5" },
  flushfive = { { "H_Q", "H_Q", "H_Q", "H_Q", "H_Q/m_glass", "S_A", "D_A", "C_A" }, "1.2.3.4.5" },
  four2     = { { "H_2", "S_2", "D_2", "C_3", "H_A", "S_K", "D_Q", "C_J" }, "1.2.3.4" },
  mixedenh  = { { "H_3/m_lucky", "S_3/m_glass", "D_3/m_stone", "C_3/m_wild", "H_9", "S_K", "D_Q", "C_J" }, "1.2.3.4" },
  six       = { { "H_6", "S_2", "D_3", "C_4", "H_8", "S_K", "D_Q", "C_J" }, "1" },
  faces3    = { { "H_K/c_base/e_holo", "S_Q", "D_J/c_base/-/Gold", "C_4", "H_4", "S_9", "D_8", "C_7" }, "1.2.3" },
  glassfaces = { { "H_K/m_glass", "S_K/m_glass", "D_Q/m_glass", "C_J/m_glass", "H_4/m_glass", "D_8", "S_9", "C_2" }, "1.2.3.4.5" },
  goldplay  = { { "H_K/m_gold", "S_K/m_gold", "D_Q/m_gold/e_foil", "C_J/m_steel", "H_4/m_steel", "D_8/m_gold", "S_9/m_lucky", "C_2/m_gold/-/Gold" }, "1.2.3.4.5" },
  facesdisc = { { "H_K", "S_Q", "D_J", "C_J", "H_4", "D_8", "S_9", "C_2" }, "1.2.3" },
  pairA     = { { "H_A", "D_A", "S_K", "C_Q", "H_J", "D_T", "S_9", "C_8" }, "1.2" },
  pair8     = { { "H_8", "D_8", "S_3", "C_3", "H_5", "D_4", "S_2", "C_T" }, "1.2" },
  pair3     = { { "H_3", "D_3", "S_5", "C_7", "H_9", "D_A", "S_2", "C_T" }, "1.2" },
  pairT4    = { { "H_T", "D_T", "S_4", "C_4", "H_5", "D_6", "S_2", "C_7" }, "1.2" },
  redseals  = { { "H_K/c_base/-/Red", "S_K/c_base/-/Red", "D_5/m_mult/-/Red", "C_5/m_bonus/e_foil/Blue", "H_2/c_base/-/Purple", "S_9", "D_8", "C_7" }, "1.2.3.4" },
  holdfx    = { { "H_2", "S_3", "D_5", "C_6", "H_8", "S_K/m_steel", "D_Q/m_gold", "C_K/m_steel" }, "1.2" },
}

local function shape(name, final)
  local s = SHAPES[name]
  X(cards(s[1]))
  X((final and "play:" or "live:") .. s[2])
end

local function shop_actions(dol)
  X("dollars:" .. dol)
  X("reroll")
  X("buyj:0")
  X("buyj:1")
  X("buypack:0")
  if in_pack() then
    -- first legal card, else skip
    local picked = false
    for i = 0, 4 do
      if not picked and G.pack_cards and G.pack_cards.cards[i + 1] then
        local card = G.pack_cards.cards[i + 1]
        local tg = ""
        if card.ability.consumeable and G.hand and #G.hand.cards > 0 then
          -- tarots needing targets: use the first two hand cards
          local need = card.ability.consumeable.max_highlighted
          if need then tg = ":" .. (need >= 2 and "1.2" or "1") end
        end
        if X("pick:" .. i .. tg) then picked = true end
      end
    end
    if in_pack() then X("skippack") end
  end
  X("buypack:1")
  if in_pack() then
    local picked = false
    for i = 0, 4 do
      if not picked and G.pack_cards and G.pack_cards.cards[i + 1] then
        if X("pick:" .. i) then picked = true end
      end
    end
    if in_pack() then X("skippack") end
  end
end

local PROGRAMS = {}

-- Program a: the broad battery (3 rounds, shops between, sell at the end).
function PROGRAMS.a(J)
  X("joker:" .. J)
  X("dollars:23")
  X("select")
  X("discard:1")
  shape("pairK")
  shape("flushenh")
  X("craft:6=S_K,7=D_Q,8=C_J")
  X("discard:6.7.8")
  shape("fullJ", true)
  X("cash")
  shop_actions(60)
  X("endshop")
  X("select")
  shape("six")
  shape("twopair")
  shape("quadT")
  shape("sflush", true)
  X("cash")
  shop_actions(60)
  X("endshop")
  X("select")
  shape("trips8")
  shape("straight")
  shape("five")
  shape("four2", true)
  X("cash")
  X("dollars:60")
  X("sellj:0")
  X("endshop")
end

-- Program b: rank / suit / seal specific shapes, held-in-hand effects.
function PROGRAMS.b(J)
  X("joker:" .. J)
  X("dollars:7")
  X("select")
  X("hands:9")
  X("discards:5")
  shape("hiA")
  shape("pairA")
  shape("pair8")
  shape("pair3")
  shape("pairT4")
  shape("faces3")
  X("discards:3")
  X("craft:1=H_J,2=D_J,3=S_5,4=C_5,5=H_2,6=S_2,7=D_3,8=C_4")
  X("discard:1.2.3")
  X("discard:4.5")
  X("hands:4")
  shape("redseals")
  shape("mixedenh")
  shape("holdfx")
  shape("flushfive", true)
  X("cash")
  X("dollars:40")
  X("endshop")
  X("select")
  X("hands:2")
  shape("sflush")
  shape("pairK", true)
  X("cash")
end

-- Program c: Blueprint / Brainstorm chains around the joker.
function PROGRAMS.c(J)
  X("joker:j_blueprint")
  X("joker:" .. J)
  X("joker:j_brainstorm")
  X("dollars:23")
  X("select")
  X("discard:1")
  shape("pairK")
  shape("flushenh")
  X("craft:6=S_K,7=D_Q,8=C_J")
  X("discard:6.7.8")
  shape("six")
  shape("holdfx", true)
  X("cash")
  X("dollars:60")
  X("sellc:0")
  X("sellj:2")
  X("sellj:1")
  X("endshop")
  X("select")
  shape("five")
  shape("redseals", true)
  X("cash")
end

-- Program d: foil / holo / polychrome / negative editions on the joker, plus
-- sale values.
function PROGRAMS.d(J)
  X("joker:" .. J .. "@polychrome")
  X("joker:" .. J .. "@negative")
  X("joker:" .. J .. "@holo")
  X("dollars:23")
  X("select")
  shape("pairK")
  shape("flushenh")
  shape("fullJ", true)
  X("cash")
  X("dollars:60")
  X("sellj:2")
  X("sellj:0")
  X("endshop")
end

-- Program e: round-end / dollar / interest flows over several rounds, with the
-- joker debuffed in the middle (a debuffed joker contributes nothing).
function PROGRAMS.e(J)
  X("joker:" .. J)
  X("joker:" .. J .. "+perished")
  X("dollars:11")
  X("select")
  shape("pairK")
  shape("flushenh", true)
  X("cash")
  X("dollars:30")
  X("endshop")
  X("select")
  shape("trips8")
  shape("straight", true)
  X("cash")
  X("dollars:30")
  X("sellj:0")
  X("sellj:0")
  X("endshop")
end

-- Program s: skip blind / tag flow with the joker.
function PROGRAMS.s(J)
  X("joker:" .. J)
  X("dollars:15")
  X("tags:tag_investment,tag_investment")
  X("skip")
  X("select")
  shape("pairK")
  shape("fullJ", true)
  X("cash")
  X("dollars:30")
  X("endshop")
  X("skip")
  X("select")
  shape("trips8", true)
  X("cash")
end

-- Program f: boss blind (forced) with the joker: Matador and friends.
function PROGRAMS.f(J)
  X("joker:" .. J)
  X("dollars:23")
  X("select")
  shape("pairK", true)
  X("cash")
  X("dollars:30")
  X("endshop")
  X("select")
  shape("trips8", true)
  X("cash")
  X("dollars:30")
  X("endshop")
  X("select")      -- the forced boss
  X("hands:6")
  shape("hiA")
  shape("pairK")
  shape("flushenh")
  shape("straight", true)
  X("cash")
end

-- Consumable battery: each consumable used with the joker present.
local USE = {
  { "c_hanged_man", "1.2" }, { "c_strength", "1" }, { "c_empress", "1.2" }, { "c_death", "1.2" },
  { "c_fool", "" }, { "c_mercury", "" }, { "c_pluto", "" }, { "c_familiar", "" },
  { "c_grim", "" }, { "c_incantation", "" }, { "c_immolate", "" }, { "c_sigil", "" },
  { "c_ouija", "" }, { "c_cryptid", "1" }, { "c_judgement", "" }, { "c_wheel_of_fortune", "" },
  { "c_hermit", "" }, { "c_temperance", "" }, { "c_ankh", "" }, { "c_ectoplasm", "" },
  { "c_black_hole", "" }, { "c_lovers", "1" }, { "c_magician", "1.2" }, { "c_chariot", "1" },
  { "c_tower", "1" }, { "c_justice", "1" }, { "c_devil", "1" }, { "c_star", "1.2.3" },
  { "c_moon", "1.2.3" }, { "c_sun", "1.2.3" }, { "c_world", "1.2.3" }, { "c_heirophant", "1.2" },
  { "c_aura", "1" }, { "c_talisman", "1" }, { "c_deja_vu", "1" }, { "c_trance", "1" },
  { "c_medium", "1" }, { "c_wraith", "" }, { "c_soul", "" },
}
function PROGRAMS.u(J)
  X("joker:" .. J)
  X("dollars:23")
  X("select")
  X("hands:9")
  X("discards:9")
  X(cards(SHAPES.pairK[1]))
  for _, u in ipairs(USE) do
    X("cons:" .. u[1])
    local tg = u[2]
    X("use:0" .. (tg ~= "" and (":" .. tg) or ""))
    -- keep the hand re-craftable and the slots free
    while #G.consumeables.cards > 0 do
      if not X("sellc:0") then break end
    end
    if G.STATE ~= G.STATES.SELECTING_HAND then break end
    if #G.hand.cards >= 8 then X(cards(SHAPES.pairK[1])) end
  end
  X("live:1.2")
end

-- Program o: Oops! All 6s and friends that change `probabilities.normal`
-- are exercised by running the luck jokers with Oops present.
function PROGRAMS.o(J)
  X("joker:j_oops")
  X("joker:" .. J)
  X("dollars:23")
  X("select")
  X("discard:1")
  shape("mixedenh")
  shape("flushenh")
  shape("pairK")
  shape("six")
  shape("hiA", true)
  X("cash")
  shop_actions(60)
  X("endshop")
end

-- Program p: `probabilities.normal` forced to 1000 so every chance gate
-- (Lucky, Glass, Bloodstone, 8 Ball, Space Joker, Business Card, Hallucination,
-- Gros Michel, Wheel of Fortune, The Wheel, ...) fires: the branches a
-- natural seed rarely reaches are exercised deterministically.
function PROGRAMS.p(J)
  X("joker:" .. J)
  X("prob:1000")
  X("dollars:23")
  X("select")
  X("hands:9")
  X("discards:5")
  X("discard:1")
  shape("mixedenh")
  shape("glassfaces")
  X("craft:1=H_J/m_glass,2=D_J,3=S_5,4=C_5,5=H_2,6=S_2,7=D_3,8=C_4")
  X("discard:1.2.3")
  shape("faces3")
  shape("redseals")
  shape("pair8")
  shape("flushenh", true)
  X("cash")
  shop_actions(60)
  X("endshop")
  X("select")
  shape("six")
  shape("trips8")
  shape("hiA", true)
  X("cash")
  shop_actions(60)
  X("endshop")
end

-- Program r (rich): gold / steel / lucky cards scored and held, three faces
-- discarded, a consumable used with the joker present, Driver's License
-- (16 enhanced cards), a first discard (Burnt Joker), a boss round.
function PROGRAMS.r(J)
  X("joker:" .. J)
  X("dollars:30")
  X("enhlow:5")
  X("select")
  X("hands:9")
  X("discards:9")
  X(cards(SHAPES.facesdisc[1]))
  X("discard:1.2.3")
  shape("goldplay")
  X("cons:c_hermit"); X("use:0")
  X("cons:c_strength"); X("use:0:1")
  shape("holdfx")
  shape("pairK", true)
  X("cash")
  shop_actions(60)
  X("endshop")
  X("select")
  X("hands:9")
  shape("goldplay")
  shape("trips8", true)
  X("cash")
end

local PROG_ORDER = { "a", "b", "c", "d", "e", "s", "f", "u", "o", "p", "r" }

----------------------------------------------------------------------------
-- main
----------------------------------------------------------------------------
local jokers = {}
for _, c in ipairs(G.P_CENTER_POOLS.Joker) do jokers[#jokers + 1] = c.key end
table.sort(jokers)

-- ante-1 bosses used by program f (forced via G.FORCE_BOSS).
local BOSSES = { "bl_psychic", "bl_hook", "bl_flint" }

-- Scenario -> shard. Plain `n % N` would give one shard only the programs whose
-- index shares a factor with N (and the heaviest battery to one process); the
-- extra term rotates each joker's ten programs across the shards.
local function mine(n) return (n + math.floor(n / 10)) % SHARD_N == SHARD_I end

local n = 0
for ji, key in ipairs(jokers) do
  if not ONLY or ONLY[key] then
    for _, p in ipairs(PROG_ORDER) do
      if not PROGS or PROGS[p] then
        local seeds = { string.format("JB%03d%s", ji, p) }
        for si, seed in ipairs(seeds) do
          n = n + 1
          if mine(n) then
            local boss = nil
            if p == "f" then boss = BOSSES[(ji - 1) % #BOSSES + 1] end
            local id = string.format("%s.%s.%d", key, p, si)
            run_scenario(id, seed, boss, key, p, function() PROGRAMS[p](key) end)
            io.write(table.concat(OUT, "\n"), "\n")
            OUT = {}
            io.flush()
            if STOP_AFTER == id then os.exit(0) end
          end
        end
      end
    end
  end
end

-- Extra scenario families (joker key column = the family name):
--  boss.<bl_key>  every boss blind (28) against a fixed joker stack with the
--                 hands / discards / consumables a boss reacts to;
--  x.<name>       cross-joker interactions found by review (Dagger + Riff-raff
--                 in a full row, Matador + dollar readers, ...).
local EXTRA = {}
do
  local bosses = {}
  for k, v in pairs(G.P_BLINDS) do
    if v.boss then bosses[#bosses + 1] = k end
  end
  table.sort(bosses)
  for bi, bk in ipairs(bosses) do
    EXTRA[#EXTRA + 1] = { id = "boss." .. bk, key = "boss", program = "m", boss = bk,
      seed = string.format("JBM%03d", bi), body = function()
        X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_juggler")
        X("dollars:23")
        -- Small and Big blinds are played (a skip would hand out a random tag,
        -- and the Boss Tag needs the blind-select UI the harness lacks).
        X("select"); shape("hiA", true); X("cash"); X("dollars:23"); X("endshop")
        X("select"); shape("hiA", true); X("cash"); X("dollars:23"); X("endshop")
        X("select")
        X("hands:9"); X("discards:9")
        shape("pairK")
        shape("hiA")
        shape("flushenh")
        shape("six")
        X("craft:1=H_J,2=D_J,3=S_5,4=C_5,5=H_2,6=S_2,7=D_3,8=C_4")
        X("discard:1.2.3")
        shape("fullJ")
        X("sellj:3")   -- Verdant Leaf lifts its debuff when a joker is sold; Juggler's hand size goes
        shape("pairK")
        shape("trips8")
        X("hands:2")
        shape("sflush")
        shape("straight", true)
        X("cash")
        X("dollars:30")
        X("endshop")
      end }
  end
  -- Every boss again, now DISABLED mid-round (Luchador sold after two hands):
  -- Blind:disable undoes hand size / hands / discards / face-down / chips.
  for bi, bk in ipairs(bosses) do
    EXTRA[#EXTRA + 1] = { id = "bossd." .. bk, key = "boss", program = "m", boss = bk,
      seed = string.format("JBD%03d", bi), body = function()
        X("joker:j_luchador"); X("joker:j_bull"); X("joker:j_juggler")
        X("dollars:23")
        X("select"); shape("hiA", true); X("cash"); X("dollars:23"); X("endshop")
        X("select"); shape("hiA", true); X("cash"); X("dollars:23"); X("endshop")
        X("select")
        X("hands:9"); X("discards:9")
        shape("pairK")
        shape("hiA")
        X("sellj:0")
        shape("flushenh")
        shape("six")
        X("craft:1=H_J,2=D_J,3=S_5,4=C_5,5=H_2,6=S_2,7=D_3,8=C_4")
        X("discard:1.2.3")
        shape("fullJ")
        shape("trips8")
        shape("straight", true)
        X("cash")
      end }
  end
  local X1 = {
    dagger_riff = { "joker:j_ceremonial", "joker:j_joker", "joker:j_riff_raff", "joker:j_banner", "joker:j_egg" },
    dagger_riff2 = { "joker:j_ceremonial", "joker:j_joker", "joker:j_banner", "joker:j_egg", "joker:j_riff_raff" },
    dagger_riff3 = { "joker:j_ceremonial", "joker:j_joker", "joker:j_riff_raff" },
    riff_full = { "joker:j_riff_raff", "joker:j_joker", "joker:j_banner", "joker:j_egg", "joker:j_half" },
    riff_dagger = { "joker:j_riff_raff", "joker:j_ceremonial", "joker:j_joker", "joker:j_egg", "joker:j_half" },
    bp_riff_dagger = { "joker:j_blueprint", "joker:j_ceremonial", "joker:j_riff_raff", "joker:j_joker" },
    hallu = { "joker:j_hallucination" },
    hallu_riff = { "joker:j_hallucination", "joker:j_riff_raff" },
    bull_boot_park = { "joker:j_reserved_parking", "joker:j_bull", "joker:j_bootstraps", "joker:j_business" },
    cartomancer = { "joker:j_cartomancer", "joker:j_hallucination", "joker:j_riff_raff" },
    mark_pareidolia = { "joker:j_pareidolia", "joker:j_scary_face", "joker:j_photograph" },
    house_pareidolia = { "joker:j_pareidolia", "joker:j_sock_and_buskin", "joker:j_triboulet" },
    -- copy_card re-runs set_ability: a copied To Do List consumes one `to_do` draw.
    todo_ankh = { "joker:j_todo_list", "cons:c_ankh", "use:0" },
    todo_ankh2 = { "joker:j_todo_list", "joker:j_todo_list", "cons:c_ankh", "use:0" },
    -- The Wheel face-down roll reads probabilities.normal (blind.lua:608):
    -- Oops! All 6s (2) and a forced 7 (every card face down).
    wheel_oops = { "joker:j_oops", "joker:j_joker" },
    wheel_p7 = { "prob:7", "joker:j_joker" },
    wheel_plain = { "joker:j_joker" },
    -- Caino: glass shatter / consumable destruction / discard destruction.
    caino_glass = { "joker:j_caino", "prob:4" },
    caino_trading = { "joker:j_caino", "joker:j_trading", "joker:j_glass" },
    -- Matador with each debuffing boss (the program f batteries use three).
    matador_hand_bosses = { "joker:j_matador", "joker:j_bull", "joker:j_bootstraps", "joker:j_business" },
  }
  local X1_BOSS = { mark_pareidolia = "bl_mark", house_pareidolia = "bl_house", wheel_oops = "bl_wheel",
    wheel_p7 = "bl_wheel", wheel_plain = "bl_wheel", matador_hand_bosses = "bl_psychic" }
  local names = {}
  for k in pairs(X1) do names[#names + 1] = k end
  table.sort(names)
  for ni, nm in ipairs(names) do
    EXTRA[#EXTRA + 1] = { id = "x." .. nm, key = "x", program = "x", boss = X1_BOSS[nm], seed = string.format("JBX%03d", ni),
      body = function()
        for _, t in ipairs(X1[nm]) do X(t) end
        X("dollars:60")
        X("select")
        shape("pairK")
        shape("faces3")
        X("craft:1=H_J,2=D_J,3=S_5,4=C_5,5=H_2,6=S_2,7=D_3,8=C_4")
        X("discard:1.2.3")
        shape("holdfx", true)
        X("cash")
        shop_actions(80)
        X("endshop")
        X("select")
        shape("pairK")
        shape("flushenh", true)
        X("cash")
        shop_actions(80)
        X("endshop")
        X("select")
        shape("trips8", true)
        X("cash")
      end }
  end
end
-- Hand-written flows around the non-scoring joker / boss interactions.
local function skip_two_blinds()
  X("select"); shape("hiA", true); X("cash"); X("dollars:23"); X("endshop")
  X("select"); shape("hiA", true); X("cash"); X("dollars:23"); X("endshop")
end
local CUSTOM = {
  -- Mr. Bones: saved at >= 25% of the blind (then gone), lost below it.
  bones_saved = { "bl_psychic", function()
    X("joker:j_mr_bones"); X("dollars:10"); X("select"); X("hands:1")
    X(cards(SHAPES.pairK[1])); X("blind:200"); X("try:1.2")
    X("cash"); X("endshop"); X("select"); X("hands:1")
    X(cards(SHAPES.pairK[1])); X("blind:100000"); X("try:1.2")
  end },
  bones_lost = { nil, function()
    X("joker:j_mr_bones"); X("select"); X("hands:1")
    X(cards(SHAPES.pairK[1])); X("blind:1000"); X("try:1.2")
  end },
  -- Luchador sold during a boss blind disables it; Chicot disables it on entry.
  luchador_boss = { "bl_psychic", function()
    X("joker:j_luchador"); X("dollars:23"); skip_two_blinds(); X("select")
    shape("pairK"); X("sellj:0"); shape("pairK"); shape("flushenh", true); X("cash")
  end },
  chicot_boss = { "bl_psychic", function()
    X("joker:j_chicot"); X("dollars:23"); skip_two_blinds(); X("select")
    shape("pairK"); shape("flushenh", true); X("cash")
  end },
  chicot_wall = { "bl_wall", function()
    X("joker:j_chicot"); X("joker:j_joker"); X("dollars:23"); skip_two_blinds(); X("select")
    shape("pairK"); shape("flushenh", true); X("cash")
  end },
  -- Caino after each destroying consumable (Hanged Man, Familiar, Grim,
  -- Incantation, Immolate): the x_mult shows in the score of the next hand.
  caino_consumables = { nil, function()
    X("joker:j_caino"); X("select"); X("hands:9"); X("discards:9")
    local steps = { { "c_hanged_man", "1.2" }, { "c_familiar", "" }, { "c_grim", "" }, { "c_incantation", "" },
      { "c_immolate", "" } }
    for _, st in ipairs(steps) do
      X(cards(SHAPES.pairK[1]))
      X("cons:" .. st[1]); X("use:0" .. (st[2] ~= "" and (":" .. st[2]) or ""))
      X(cards(SHAPES.pairK[1])); X("live:1.2")
    end
  end },
  -- Hallucination's Tarot is created when the pack OPENS, before the pack's
  -- own cards, and its center is then in `used_jokers`, so the pack cannot
  -- deal that Tarot again (no Showman): packs opened back to back with a
  -- forced 1-in-1 Hallucination expose the creation order through the cards
  -- the picks produce. Three seeds (x.hallu_packs1..3), 10 packs each.
  hallu_packs1 = { nil, function()
    X("joker:j_hallucination"); X("prob:1000"); X("dollars:200")
    X("select"); shape("pairK", true); X("cash")
    for round = 1, 6 do
     for _ = 1, 2 do
      X("dollars:200")
      if G.shop_booster and G.shop_booster.cards[1] then
        X("buypack:0")
        for i = 0, 4 do
          if in_pack() and G.pack_cards and G.pack_cards.cards[i + 1] then
            local card = G.pack_cards.cards[i + 1]
            local tg = ""
            if card.ability.consumeable and G.hand and #G.hand.cards > 0 then
              local need = card.ability.consumeable.max_highlighted
              if need then tg = ":" .. (need >= 2 and "1.2" or "1") end
            end
            if X("pick:" .. i .. tg) then break end
          end
        end
        if in_pack() then X("skippack") end
        while #G.consumeables.cards > 0 do if not X("sellc:0") then break end end
      end
     end
     X("endshop"); X("select"); X("hands:9"); shape("hiA", true); X("cash")
    end
  end },
  hallu_packs2 = { nil, function()
    X("joker:j_hallucination"); X("prob:1000"); X("dollars:200")
    X("select"); shape("pairK", true); X("cash")
    for round = 1, 6 do
     for _ = 1, 2 do
      X("dollars:200")
      if G.shop_booster and G.shop_booster.cards[1] then
        X("buypack:0")
        for i = 0, 4 do
          if in_pack() and G.pack_cards and G.pack_cards.cards[i + 1] then
            local card = G.pack_cards.cards[i + 1]
            local tg = ""
            if card.ability.consumeable and G.hand and #G.hand.cards > 0 then
              local need = card.ability.consumeable.max_highlighted
              if need then tg = ":" .. (need >= 2 and "1.2" or "1") end
            end
            if X("pick:" .. i .. tg) then break end
          end
        end
        if in_pack() then X("skippack") end
        while #G.consumeables.cards > 0 do if not X("sellc:0") then break end end
      end
     end
     X("endshop"); X("select"); X("hands:9"); shape("hiA", true); X("cash")
    end
  end },
  hallu_packs3 = { nil, function()
    X("joker:j_hallucination"); X("prob:1000"); X("dollars:200")
    X("select"); shape("pairK", true); X("cash")
    for round = 1, 6 do
     for _ = 1, 2 do
      X("dollars:200")
      if G.shop_booster and G.shop_booster.cards[1] then
        X("buypack:0")
        for i = 0, 4 do
          if in_pack() and G.pack_cards and G.pack_cards.cards[i + 1] then
            local card = G.pack_cards.cards[i + 1]
            local tg = ""
            if card.ability.consumeable and G.hand and #G.hand.cards > 0 then
              local need = card.ability.consumeable.max_highlighted
              if need then tg = ":" .. (need >= 2 and "1.2" or "1") end
            end
            if X("pick:" .. i .. tg) then break end
          end
        end
        if in_pack() then X("skippack") end
        while #G.consumeables.cards > 0 do if not X("sellc:0") then break end end
      end
     end
     X("endshop"); X("select"); X("hands:9"); shape("hiA", true); X("cash")
    end
  end },
  -- Satellite pays $1 per distinct Planet used (calculate_dollar_bonus).
  satellite_planets = { nil, function()
    X("joker:j_satellite"); X("joker:j_constellation"); X("select")
    X("cons:c_mercury"); X("use:0"); X("cons:c_venus"); X("use:0"); X("cons:c_mercury"); X("use:0")
    shape("pairK", true); X("cash")
  end },
  -- Glass Joker: a Hanged Man on glass cards (using_consumeable) and a
  -- glass shatter in play (remove_playing_cards), with Caino listening too.
  glass_hanged = { nil, function()
    X("joker:j_glass"); X("joker:j_caino"); X("prob:1000"); X("select"); X("hands:9")
    X("craft:1=H_K/m_glass,2=D_K/m_glass,3=S_Q/m_glass,4=C_J,5=H_7,6=D_5,7=S_3,8=C_2")
    X("cons:c_hanged_man"); X("use:0:1.2")
    X("craft:1=H_Q/m_glass,2=D_Q/m_glass,3=S_Q,4=C_J,5=H_7,6=D_5,7=S_3,8=C_2"); X("live:1.2.3")
    X("craft:1=H_K,2=D_K/m_glass,3=S_Q,4=C_J,5=H_7,6=D_5,7=S_3,8=C_2"); X("discard:2")
  end },
  -- Campfire: grows on every sale, resets when a boss is defeated.
  campfire_boss = { "bl_psychic", function()
    X("joker:j_campfire"); X("joker:j_joker"); X("joker:j_banner"); X("dollars:23")
    X("sellj:2"); X("sellj:1"); skip_two_blinds(); X("select")
    shape("pairK"); shape("flushenh", true); X("cash")
  end },
  -- Diet Cola sold: a free Double Tag; Invisible Joker after two rounds.
  diet_cola = { nil, function()
    X("joker:j_diet_cola"); X("joker:j_joker"); X("dollars:23"); X("sellj:0")
    X("select"); shape("pairK"); shape("flushenh", true); X("cash"); X("endshop")
  end },
  invisible_sold = { nil, function()
    X("joker:j_invisible"); X("joker:j_banner"); X("joker:j_todo_list"); X("dollars:23"); skip_two_blinds()
    X("sellj:0"); X("select"); shape("pairK", true); X("cash")
  end },
  perkeo_shop = { nil, function()
    X("joker:j_perkeo"); X("cons:c_strength"); X("cons:c_hermit"); X("dollars:10")
    X("select"); shape("pairK", true); X("cash"); X("endshop"); X("select"); shape("hiA", true); X("cash")
  end },
  -- Mystic Summit with no discards left, Red Card on a skipped pack,
  -- Superposition on an Ace straight, Trading Card on a one-card first discard.
  summit_nodiscard = { nil, function()
    X("joker:j_mystic_summit"); X("joker:j_banner"); X("select"); X("discards:0")
    shape("pairK"); shape("flushenh", true)
  end },
  red_card_skip = { nil, function()
    X("joker:j_red_card"); X("dollars:60"); X("select"); shape("pairK", true); X("cash")
    X("buypack:0"); X("skippack"); X("buypack:1"); X("skippack"); X("endshop")
    X("select"); shape("pairK"); shape("hiA", true); X("cash")
  end },
  superposition_ace = { nil, function()
    X("joker:j_superposition"); X("select")
    X("craft:1=H_A,2=S_K,3=D_Q,4=C_J,5=H_T,6=D_5,7=S_3,8=C_2"); X("live:1.2.3.4.5")
    X("craft:1=H_A,2=S_2,3=D_3,4=C_4,5=H_5,6=D_9,7=S_3,8=C_2"); X("live:1.2.3.4.5")
  end },
  trading_first = { nil, function()
    X("joker:j_trading"); X("joker:j_caino"); X("select")
    X("craft:1=H_K,2=S_Q,3=D_J,4=C_4,5=H_5,6=D_9,7=S_3,8=C_2"); X("discard:1"); X("discard:2")
    shape("pairK", true); X("cash")
  end },
  -- Chicot sold before the boss: the debuff returns; Luchador + Chicot.
  chicot_luchador = { "bl_hook", function()
    X("joker:j_chicot"); X("joker:j_luchador"); X("dollars:23"); skip_two_blinds(); X("select")
    shape("pairK"); X("sellj:1"); shape("hiA"); shape("flushenh", true); X("cash")
  end },
}
do
  local names = {}
  for k in pairs(CUSTOM) do names[#names + 1] = k end
  table.sort(names)
  for ni, nm in ipairs(names) do
    EXTRA[#EXTRA + 1] = { id = "x." .. nm, key = "x", program = "x", boss = CUSTOM[nm][1],
      seed = string.format("JBY%03d", ni), body = CUSTOM[nm][2] }
  end
end
for _, e in ipairs(EXTRA) do
  if (not ONLY or ONLY[e.key] or ONLY[e.id]) and (not PROGS or PROGS[e.program]) then
    n = n + 1
    if mine(n) then
      run_scenario(e.id, e.seed, e.boss, e.key, e.program, e.body)
      io.write(table.concat(OUT, "\n"), "\n")
      OUT = {}
      io.flush()
    end
  end
end

for name, t in pairs(COV) do
  for ctx, e in pairs(t) do io.write(string.format("COV\t%s\t%s\t%d\t%d\n", name, ctx, e[1], e[2])) end
end
for name, t in pairs(COVX) do
  for ctx, e in pairs(t) do io.write(string.format("COVX\t%s\t%s\t%d\t%d\n", name, ctx, e[1], e[2])) end
end
io.stderr:write(string.format("joker-branch shard %d/%d done: %d scenarios @ %.1fs\n", SHARD_I, SHARD_N, n, os.clock()))
