-- Challenge scenario family (the development log 29.26). Spliced into a patched copy of gen_vectors.lua by
-- challenge_regen.sh, BEFORE `local CUSTOM = {` (it needs X, EX, in_pack, afford, clear_shop_areas, num, fnv32 ...
-- of the generator as upvalues). Everything here runs the REAL game: a scenario id `x.ch_<short>_<kind><k>` starts
-- the real challenge `c_<short>_1` of G.CHALLENGES through D.new_run(seed, {challenge = ...}) (game.lua:2063-2148),
-- then drives a scripted policy that emits the generator's token grammar (plus `buyv:I`, below).
--
--   <short>  the challenge id without `c_` and `_1`: omelette city rich knife xray mad_world luxury non_perishable
--            medusa double_nothing typecast inflation bram_poker fragile monolith blast_off five_card
--            golden_needle cruelty jokerless
--   <kind>   s = start: two rounds (blind select, play, cash out, shop, voucher / joker / pack / reroll, next blind)
--            r = run: 12 rounds with shops, packs, rerolls, skipped blinds with tags, discards, consumables
--
-- Extra observation fields (CH_EXTRA, appended to every row by the sed patch of challenge_regen.sh): the signed hand
-- size, joker_rate, inflation, pinned flags, bankrupt_at, the deck's ORDER and its multiset (digests), the blind
-- choices (tags, boss) and the next voucher at the blind select, the shop rows with cost and stickers.
--
-- Token added to the grammar: buyv:I   redeem shop voucher I (0 = the front card).

----------------------------------------------------------------------------
-- token: buyv
----------------------------------------------------------------------------
function EX.buyv(arg)
  if G.STATE ~= G.STATES.SHOP then return nil end
  local v = G.shop_vouchers and G.shop_vouchers.cards[tonumber(arg) + 1]
  if not v or not afford(v) then return nil end
  G.FUNCS.use_card({ config = { ref_table = v } })
  return D.pump()
end

-- token: buyu:I   `buy and use` of shop card I (a consumable): G.FUNCS.buy_from_shop with id 'buy_and_use', which pays,
-- runs the inflation step and then `use_card` (button_callbacks.lua:2408-2474). The UI shows the button only for a
-- consumable the player can afford and `can_use_consumeable()`.
function EX.buyu(arg)
  if G.STATE ~= G.STATES.SHOP then return nil end
  local c = G.shop_jokers and G.shop_jokers.cards[tonumber(arg) + 1]
  if not c or not c.ability.consumeable or not afford(c) then return nil end
  c:update(1 / 60)
  if not c:can_use_consumeable() then return nil end
  G.FUNCS.buy_from_shop({ config = { ref_table = c, id = "buy_and_use" } })
  return D.pump()
end

-- token: voucher:KEY   redeem voucher KEY the way a challenge kit does (game.lua:2089-2100): `used_vouchers` and
-- `Card.apply_to_run(nil, center)`, no price, no inflation step, no shop card.
function EX.voucher(arg)
  if not G.P_CENTERS[arg] then fatal("unknown voucher ", arg) end
  G.GAME.used_vouchers[arg] = true
  Card.apply_to_run(nil, G.P_CENTERS[arg])
  return D.pump()
end

-- token: jmove:F.T   drag joker F (1-based slot) so that it lands at slot T, the real mechanism: the dragged card
-- keeps the x the cursor gives it (`states.drag.is`), CardArea:align_cards lays every other joker out by array index and
-- then table.sorts the array by `T.x + T.w/2 - 100 * sort_id` for PINNED cards (cardarea.lua:528), so the new order falls
-- out of the sort (a pinned joker always ends leftmost). Same technique as D.drag for the hand.
function EX.jmove(arg)
  local f, t = arg:match("^(%d+)%.(%d+)$")
  f, t = tonumber(f), tonumber(t)
  local cards = G.jokers.cards
  if not f or not cards[f] or t < 1 or t > #cards or f == t then return nil end
  local card = cards[f]
  local others = {}
  for _, c in ipairs(cards) do if c ~= card then others[#others + 1] = c end end
  local function centre(c) return c.T.x + c.T.w / 2 end
  local lo = others[t - 1] and centre(others[t - 1]) or nil
  local hi = others[t] and centre(others[t]) or nil
  local x
  if lo and hi then x = (lo + hi) / 2
  elseif lo then x = lo + 1
  else x = hi - 1 end
  card.states.drag.is = true
  card.T.x = x - card.T.w / 2
  G.jokers:align_cards()
  card.states.drag.is = false
  G.jokers:align_cards()
  return D.pump()
end

----------------------------------------------------------------------------
-- observation extras
----------------------------------------------------------------------------
local function ch_card_key(c)
  local enh = c.config.center.key
  if enh == "c_base" then enh = "-" else enh = enh:gsub("^m_", "") end
  return table.concat({ SUIT[c.base.suit] .. c.base.id, enh, c.edition and c.edition.type or "-", c.seal or "-",
    c.debuff and "1" or "0" }, ":")
end

local function ch_shop_cell(c)
  local key = c.config.center_key
  if c.base and c.config.card_key then key = key .. "/" .. c.config.card_key end
  return table.concat({ key, c.edition and c.edition.type or "-", num(c.cost), c.ability.eternal and "1" or "0",
    c.ability.perishable and "1" or "0", c.ability.rental and "1" or "0" }, ":")
end

function CH_EXTRA()
  local g = G.GAME
  local parts = {}
  parts[#parts + 1] = "rhs=" .. num(G.hand.config.real_card_limit or G.hand.config.card_limit)
  parts[#parts + 1] = "jr=" .. num(g.joker_rate)
  parts[#parts + 1] = "inf=" .. num(g.inflation or 0)
  parts[#parts + 1] = "bk=" .. num(g.bankrupt_at)
  local pin = {}
  for _, c in ipairs(G.jokers.cards) do pin[#pin + 1] = c.pinned and "1" or "0" end
  parts[#parts + 1] = "pin=" .. (#pin > 0 and table.concat(pin, ",") or "~")
  -- the deck: draw order (front to back) and the multiset of every playing card
  local order, all = {}, {}
  for _, c in ipairs(G.deck.cards) do order[#order + 1] = ch_card_key(c) end
  for _, c in ipairs(G.playing_cards) do all[#all + 1] = ch_card_key(c) end
  table.sort(all)
  parts[#parts + 1] = "dko=" .. fnv32(table.concat(order, ";"))
  parts[#parts + 1] = "dks=" .. fnv32(table.concat(all, ";"))
  if G.STATE == G.STATES.BLIND_SELECT then
    local rr = g.round_resets
    parts[#parts + 1] = "bt=" .. table.concat({ rr.blind_tags.Small or "-", rr.blind_tags.Big or "-",
      rr.blind_choices.Boss or "-" }, ",")
    parts[#parts + 1] = "nv=" .. (g.current_round.voucher or "-")
  else
    parts[#parts + 1] = "bt=-"
    parts[#parts + 1] = "nv=-"
  end
  if G.STATE == G.STATES.SHOP then
    local function row(area, f)
      local t = {}
      for _, c in ipairs(area and area.cards or {}) do t[#t + 1] = f(c) end
      return #t > 0 and table.concat(t, ";") or "~"
    end
    parts[#parts + 1] = "shop=" .. row(G.shop_jokers, ch_shop_cell)
    parts[#parts + 1] = "vch=" .. row(G.shop_vouchers, function(c) return c.config.center_key .. ":" .. num(c.cost) end)
    parts[#parts + 1] = "bst=" .. row(G.shop_booster, function(c) return c.config.center_key .. ":" .. num(c.cost) end)
  else
    parts[#parts + 1] = "shop=-"
    parts[#parts + 1] = "vch=-"
    parts[#parts + 1] = "bst=-"
  end
  return table.concat(parts, "|")
end

----------------------------------------------------------------------------
-- starting a real challenge run
----------------------------------------------------------------------------
-- id `x.ch_<short>_...`: the challenge `c_<short>_1`. The Challenge Deck is selected by the challenge itself
-- (game.lua:2037), so nothing leaks from one scenario to the next.
function CH_NEW_RUN(id, seed)
  for _, c in ipairs(G.CHALLENGES) do
    local short = c.id:match("^c_(.*)_1$")
    if short and id:sub(1, #("x.ch_" .. short .. "_")) == "x.ch_" .. short .. "_" then
      clear_shop_areas()
      G.shop_jokers, G.shop_vouchers, G.shop_booster = nil, nil, nil
      -- `_k<stake>`: the same challenge at another stake (the UI only starts challenges at White, `start_run`
      -- accepts any: the modifiers REPLACE the ladder's starting parameters, game.lua:2049-2104)
      local stake = tonumber(id:match("^x%.ch_" .. short .. "_k(%d)"))
      return D.new_run(seed, { challenge = c, stake = stake })
    end
  end
  fatal("no challenge for scenario id ", id)
end

----------------------------------------------------------------------------
-- the scripted policy
----------------------------------------------------------------------------
local function ch_pos_str(t)
  table.sort(t)
  local s = {}
  for _, p in ipairs(t) do s[#s + 1] = tostring(p) end
  return table.concat(s, ".")
end

-- Positions of a reasonable 5-card play from the live hand: a flush when 5 non-stone cards share a suit, else the
-- biggest rank group plus the highest kickers.
local function ch_best_play()
  local hand = G.hand.cards
  local groups, bysuit = {}, {}
  for i, c in ipairs(hand) do
    if c.config.center.key ~= "m_stone" then
      local id = c.base.id
      groups[id] = groups[id] or {}
      table.insert(groups[id], i)
      bysuit[c.base.suit] = bysuit[c.base.suit] or {}
      table.insert(bysuit[c.base.suit], i)
    end
  end
  for _, list in pairs(bysuit) do
    if #list >= 5 then
      local t = {}
      for k = 1, 5 do t[k] = list[k] end
      return t
    end
  end
  local order = {}
  for id, list in pairs(groups) do order[#order + 1] = { id = id, list = list } end
  table.sort(order, function(a, b)
    if #a.list ~= #b.list then return #a.list > #b.list end
    return a.id > b.id
  end)
  local t = {}
  for _, g in ipairs(order) do
    for _, p in ipairs(g.list) do
      if #t < 5 then t[#t + 1] = p end
    end
  end
  if #t == 0 then
    for i = 1, math.min(5, #hand) do t[#t + 1] = i end
  end
  return t
end

local function ch_pack_policy()
  for _ = 1, 6 do
    if not in_pack() then break end
    local picked = false
    local n = #(G.pack_cards and G.pack_cards.cards or {})
    for i = 0, n - 1 do
      local card = G.pack_cards.cards[i + 1]
      local tg = ""
      if card and card.ability.consumeable and G.hand and #G.hand.cards > 0 then
        local need = card.ability.consumeable.max_highlighted
        if need then tg = ":" .. (need >= 2 and "1.2" or "1") end
      end
      if X("pick:" .. i .. tg) then picked = true; break end
    end
    if not picked then break end
  end
  if in_pack() then X("skippack") end
end

-- Use the consumables that act on the hand (right after the blind was selected) or on nothing (planets, Hermit...).
local function ch_use_consumables(in_hand)
  local i = 0
  local guard = 0
  while G.consumeables.cards[i + 1] and guard < 8 do
    guard = guard + 1
    local c = G.consumeables.cards[i + 1]
    local mh = c.ability.consumeable and c.ability.consumeable.max_highlighted
    local nm = c.ability.name
    local tg = ""
    local want = true
    if in_hand then
      if mh then tg = ":" .. (mh >= 2 and "1.2" or "1")
      elseif nm == "Familiar" or nm == "Grim" or nm == "Incantation" or nm == "Immolate" or nm == "Sigil"
        or nm == "Ouija" or nm == "Aura" then tg = ""
      else want = false end
    else
      if mh or nm == "Familiar" or nm == "Grim" or nm == "Incantation" or nm == "Immolate" or nm == "Sigil"
        or nm == "Ouija" or nm == "Aura" then want = false end
    end
    local before = #G.consumeables.cards
    if want and X("use:" .. i .. tg) then
      if #G.consumeables.cards >= before then i = i + 1 end
    else
      i = i + 1
    end
  end
end

local function ch_play_round(style, rnd)
  -- one or two consumables on the hand, a discard, `live` plays, then the winning play
  if style.consumables then ch_use_consumables(true) end
  if G.STATE ~= G.STATES.SELECTING_HAND then return end
  if style.discard and G.GAME.current_round.discards_left > 0 and #G.hand.cards >= 5 and rnd % 2 == 0 then
    X("discard:" .. #G.hand.cards - 2 .. "." .. #G.hand.cards - 1 .. "." .. #G.hand.cards)
  end
  local lives = style.lives or 0
  while lives > 0 and G.STATE == G.STATES.SELECTING_HAND and G.GAME.current_round.hands_left > 1 do
    X("live:" .. ch_pos_str(ch_best_play()))
    lives = lives - 1
  end
  if G.STATE == G.STATES.SELECTING_HAND then
    X("play:" .. ch_pos_str(ch_best_play()))
  end
end

local function ch_shop_policy(style, rnd)
  if style.topup and G.GAME.dollars < style.topup then X("dollars:" .. style.topup) end
  if style.consumables then ch_use_consumables(false) end
  if not style.novoucher then X("buyv:0") end
  -- cheapest affordable cards of the joker row (jokers, consumables, playing cards), up to `buys`
  for _ = 1, style.buys or 2 do
    local best, bi
    for i, c in ipairs(G.shop_jokers and G.shop_jokers.cards or {}) do
      if afford(c) and (not best or c.cost < best.cost) then best, bi = c, i end
    end
    if not best or not X("buyj:" .. (bi - 1)) then break end
  end
  -- packs
  for pi = 0, 1 do
    local p = G.shop_booster and G.shop_booster.cards[pi + 1]
    if p and afford(p) and (style.packs == "all" or (style.packs == "alt" and (rnd + pi) % 2 == 0)) then
      if X("buypack:" .. pi) then
        if in_pack() then ch_pack_policy() end
        if G.STATE ~= G.STATES.SHOP then return end
      end
    end
  end
  if style.consumables and G.STATE == G.STATES.SHOP then ch_use_consumables(false) end
  -- one reroll (and a purchase from the new row) when money is left over
  local rc = G.GAME.current_round.reroll_cost
  if style.rerolls and G.STATE == G.STATES.SHOP and G.GAME.dollars - G.GAME.bankrupt_at >= rc + 5 then
    if X("reroll") then
      local best, bi
      for i, c in ipairs(G.shop_jokers and G.shop_jokers.cards or {}) do
        if afford(c) and (not best or c.cost < best.cost) then best, bi = c, i end
      end
      if best then X("buyj:" .. (bi - 1)) end
    end
  end
  -- sell the first non-eternal joker sometimes (sell value, joker count, slot room)
  if style.sells and G.STATE == G.STATES.SHOP and rnd % style.sells == 0 then
    for i, c in ipairs(G.jokers.cards) do
      if not c.ability.eternal then X("sellj:" .. (i - 1)); break end
    end
  end
  if G.STATE == G.STATES.SHOP then X("endshop") end
end

-- Drive the run until `rounds` rounds were played (checked at the blind select), the run ends, or the guard trips.
function CH_RUN(style)
  local blinds = 0
  local guard = 0
  while guard < 600 do
    guard = guard + 1
    local st = G.STATE
    if st == G.STATES.GAME_OVER then return
    elseif st == G.STATES.BLIND_SELECT then
      if (G.GAME.round or 0) >= (style.rounds or 1e9) then return end
      if style.stop and style.stop() then return end
      blinds = blinds + 1
      local kind = G.GAME.blind_on_deck
      local tag = kind ~= "Boss" and G.GAME.round_resets.blind_tags[kind] or nil
      local ante = G.GAME.round_resets.ante
      local skip = style.skip and tag and tag ~= "tag_boss"
        and ((kind == "Small" and ante % 2 == 0) or (kind == "Big" and ante % 3 == 0))
      if skip then
        if not X("skip") then X("select") end
      else
        X("select")
      end
    elseif st == G.STATES.SELECTING_HAND then
      ch_play_round(style, G.GAME.round or 0)
    elseif st == G.STATES.ROUND_EVAL then
      if not X("cash") then return end
    elseif st == G.STATES.SHOP then
      ch_shop_policy(style, G.GAME.round or 0)
    elseif in_pack() then
      ch_pack_policy()
    else
      return
    end
  end
end

----------------------------------------------------------------------------
-- the scenarios
----------------------------------------------------------------------------
local CH_SHORT = { "omelette", "city", "rich", "knife", "xray", "mad_world", "luxury", "non_perishable", "medusa",
  "double_nothing", "typecast", "inflation", "bram_poker", "fragile", "monolith", "blast_off", "five_card",
  "golden_needle", "cruelty", "jokerless" }
-- the challenges without a custom rule: 15 Minute City, On a Knife's Edge, Medusa, Fragile, Monolith
-- plus the two with only `rules.modifiers` (Blast Off, Five-Card Draw): their `rules.custom` is empty too
local CH_NO_RULE = { city = true, knife = true, medusa = true, fragile = true, monolith = true,
  blast_off = true, five_card = true }

local CH_START_SEEDS = { "CHSTART1", "CHSTART2", "CHSTART3" }
local CH_RUN_SEEDS = { "CHRUNAAA", "CHRUNBBB", "CHRUNCCC", "CHRUNDDD" }

CH_SCENARIOS = {}
for _, short in ipairs(CH_SHORT) do
  for k, seed in ipairs(CH_START_SEEDS) do
    CH_SCENARIOS["ch_" .. short .. "_s" .. k] = { nil, function()
      CH_RUN({ rounds = 2, buys = 1, packs = "alt", rerolls = true })
    end, seed }
  end
  local seeds = CH_NO_RULE[short] and CH_RUN_SEEDS or { CH_RUN_SEEDS[1] }
  for k, seed in ipairs(seeds) do
    local style = { rounds = 12, buys = 2, packs = "alt", rerolls = true, discard = true, lives = 1, skip = true,
      consumables = true, sells = 4 }
    if CH_NO_RULE[short] then style.topup = 30 end
    CH_SCENARIOS["ch_" .. short .. "_r" .. k] = { nil, function() CH_RUN(style) end, seed }
  end
end

-- The same challenge at another stake (`_k<stake>`): the stake ladder (Blue's -1 discard, Black / Orange / Gold shop stickers,
-- Red's Small blind reward ...) runs first and `rules.modifiers` replace its results.
for _, e in ipairs({ { "blast_off", 5 }, { "five_card", 5 }, { "golden_needle", 8 }, { "rich", 2 }, { "city", 8 },
  { "fragile", 7 }, { "monolith", 6 }, { "blast_off", 8 }, { "knife", 4 } }) do
  CH_SCENARIOS["ch_" .. e[1] .. "_k" .. e[2]] = { nil, function()
    CH_RUN({ rounds = 3, buys = 2, packs = "alt", rerolls = true, topup = (e[1] ~= "rich") and 30 or nil })
  end, "CHSTAKE" .. e[2] .. string.sub(e[1], 1, 2) }
end

-- On a Knife's Edge, hand-written: the joker area keeps the pinned Ceremonial Dagger leftmost whatever is dragged
-- (jmove), added (joker:), copied (Ankh) or eaten.
CH_SCENARIOS.ch_knife_x1 = { nil, function()
  X("joker:j_joker"); X("joker:j_greedy_joker"); X("joker:j_blueprint")
  X("jmove:3.1"); X("jmove:1.4"); X("jmove:4.2"); X("jmove:2.3"); X("jmove:1.2")
  X("select")          -- the Dagger eats the joker to its right
  X("jmove:3.1"); X("jmove:1.3")
  CH_RUN({ rounds = 2, buys = 2, packs = "alt", rerolls = true })
end, "CHKNIFEX" }
CH_SCENARIOS.ch_knife_x2 = { nil, function()
  -- a second (unpinned) Dagger next to the pinned one, a Negative joker, drags around them
  X("joker:j_ceremonial"); X("joker:j_joker@negative"); X("joker:j_mime")
  X("jmove:4.1"); X("jmove:2.4"); X("jmove:3.2")
  X("select"); X("jmove:2.1")
  X("dollars:100"); X("play:1.2.3.4.5"); X("cash"); X("jmove:1.2"); X("endshop")
end, "CHKNIFEY" }
for k, seed in ipairs({ "KNIFEAK1", "KNIFEAK2", "KNIFEAK3", "KNIFEAK4", "KNIFEAK5", "KNIFEAK6" }) do
  -- Ankh copies a random joker and destroys the others: a copy of the pinned Dagger is pinned too
  CH_SCENARIOS["ch_knife_a" .. k] = { nil, function()
    X("joker:j_joker"); X("joker:j_mime"); X("cons:c_ankh"); X("use:0")
    X("jmove:2.1"); X("select"); X("play:1.2.3.4.5"); X("cash")
    X("joker:j_banner"); X("jmove:2.1"); X("endshop"); X("select")
  end, seed }
end

-- (the CH_LIST listing lives at the end of challenge_hand_custom.lua, the last file challenge_regen.sh splices)
