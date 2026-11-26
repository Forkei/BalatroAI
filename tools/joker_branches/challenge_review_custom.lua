-- Challenge scenario family, ADVERSARIAL REVIEW (the development log 29.26, "Review"). Spliced LAST into a patched copy of
-- gen_vectors.lua by challenge_review_regen.sh (after challenge_custom.lua, challenge_rules_custom.lua and challenge_hand_custom.lua, whose own
-- CH_LIST tail the script cuts off: this file carries the tail). It adds a DIFFERENT scripted policy than the builders used and
-- scenarios aimed at breaking the build; every scenario is the REAL game started as the real challenge (CH_NEW_RUN of
-- challenge_custom.lua), one LuaJIT process per scenario, the full observation + the CH_EXTRA fields after every action.
--
-- The builders' policy (CH_RUN) plays one "best" hand per round with the blind zeroed (`play`) or set unbeatable (`live`): it never
-- loses a round, buys at most two items, never targets a consumable at a chosen card and stops after 12 rounds (ante 4). This policy
-- (RV.run) is seeded and RANDOM: it plays honest hands (`try`: the blind keeps its real chips, so a round can be lost and the run
-- can end), discards random cards, crafts exotic hand cards, uses consumables with random targets, skips blinds for their tags,
-- buys anything affordable in any order (jokers, consumables, vouchers, packs, buy-and-use), rerolls, sells, drags jokers, tops
-- the money up and opens every pack with random picks. Its random numbers come from its own LCG (never math.random: the game
-- uses that stream).
--
-- Scenario ids (all `x.ch_<short>_<kind>`; the kinds avoid the `k<digit>` stake parse of CH_NEW_RUN):
--   rva<k> rvb<k> rvc<k>        three random styles per challenge (a: up to 26 rounds with a mercy play on the last hand, b: honest play
--                               to the end, c: 20 rounds, heavy shopping)
--   rtboss_<bl>                 the boss blind forced at ante 1 for every boss the challenge does not ban, a 3-round run
--   rtbossch_<bl> / rtbosslu_<bl>  the same with Chicot / a sold Luchador (the boss disabled), for the rule challenges
--   rtj_<joker>                 every joker x Rich get Richer (the dollar cap, 5 hand shapes, money 7) / x Double or Nothing (3 random rounds)
--   rtcure_<consumable>         every Tarot and Spectral on a perma-debuffed card of Double or Nothing
--   rt_*                        the traps (see below)

do
RV = {}

local function lcg_state(str)
  local s = 7
  for i = 1, #str do s = (s * 131 + str:byte(i)) % 2147483629 end
  return s + 17
end

function RV.new(str)
  local st = lcg_state(str)
  local r = {}
  function r.int(n) st = (st * 48271) % 2147483647; return (math.floor(st / 7) % n) + 1 end
  function r.chance(p) return r.int(1000) <= p * 1000 end
  return r
end

local function pick_positions(r, n, kmin, kmax)
  kmax = math.min(kmax, n)
  if kmax < 1 then return nil end
  kmin = math.min(math.max(kmin or 1, 1), kmax)
  local k = kmin + r.int(kmax - kmin + 1) - 1
  local pool = {}
  for i = 1, n do pool[i] = i end
  local out = {}
  for _ = 1, k do out[#out + 1] = table.remove(pool, r.int(#pool)) end
  return ch_pos_str(out)
end

-- OPEN ITEM (29.26 Review): under The Cerulean Bell the forced card stays highlighted while a Tarot is used (the real hand keeps it
-- selected), so a targeted Tarot also acts on the forced card; the engine / the environment act on the chosen targets only. The policy
-- therefore never uses a targeted consumable while a forced card is in hand.
local function forced_in_hand()
  if G.GAME and G.GAME.blind and G.GAME.blind.name == "Cerulean Bell" and not G.GAME.blind.disabled then return true end
  for _, c in ipairs(G.hand and G.hand.cards or {}) do if c.ability and c.ability.forced_selection then return true end end
  return false
end

local function targets_for(r, card, nhand)
  local c = card.ability and card.ability.consumeable
  local mh = c and c.max_highlighted
  if not mh or nhand < 1 then return "" end
  if forced_in_hand() then return nil end
  local p = pick_positions(r, nhand, c.min_highlighted or 1, mh)
  return p and (":" .. p) or ""
end

local RANKS, SUITS = { "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A" }, { "H", "D", "C", "S" }
local ENHS = { "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky" }
local EDS = { "e_foil", "e_holo", "e_polychrome" }
local SEALS = { "Red", "Gold", "Blue", "Purple" }

local function rv_craft(r)
  local nh = #G.hand.cards
  if nh < 1 then return end
  local items = {}
  local used = {}
  for _ = 1, 1 + r.int(3) - 1 do
    local i = r.int(nh)
    if not used[i] then
      used[i] = true
      local spec = SUITS[r.int(4)] .. "_" .. RANKS[r.int(13)]
      local enh = r.chance(0.6) and ENHS[r.int(#ENHS)] or "c_base"
      local ed = r.chance(0.3) and EDS[r.int(#EDS)] or "-"
      local seal = r.chance(0.3) and SEALS[r.int(#SEALS)] or "-"
      items[#items + 1] = i .. "=" .. spec .. "/" .. enh .. "/" .. ed .. "/" .. seal
    end
  end
  if #items > 0 then X("craft:" .. table.concat(items, ",")) end
end

local function rv_use(r, in_hand)
  local n = #G.consumeables.cards
  if n < 1 then return end
  local i = r.int(n) - 1
  local card = G.consumeables.cards[i + 1]
  local tg = ""
  if in_hand then tg = targets_for(r, card, #G.hand.cards) end
  if tg == nil then return end
  X("use:" .. i .. tg)
end

local function rv_pack(r, style)
  local fails = 0
  for _ = 1, 8 do
    if not in_pack() then return end
    local n = G.pack_cards and #G.pack_cards.cards or 0
    if n == 0 then break end
    if r.chance(style.pskippack or 0.15) then break end
    local i = r.int(n) - 1
    local card = G.pack_cards.cards[i + 1]
    local tg = ""
    if card and card.ability.consumeable and G.hand and #G.hand.cards > 0 then tg = targets_for(r, card, #G.hand.cards) end
    if tg == nil or not X("pick:" .. i .. tg) then
      fails = fails + 1
      if fails > 4 then break end
    end
  end
  if in_pack() then X("skippack") end
end

local function rv_hand(r, style)
  if r.chance(style.pcons or 0.3) then rv_use(r, true) end
  if G.STATE ~= G.STATES.SELECTING_HAND then return end
  if style.pcraft and r.chance(style.pcraft) then rv_craft(r) end
  for _ = 1, 2 do
    if G.STATE == G.STATES.SELECTING_HAND and G.GAME.current_round.discards_left > 0 and #G.hand.cards >= 1
      and r.chance(style.pdisc or 0.3) then
      local p = pick_positions(r, #G.hand.cards, 1, 5)
      if p then X("discard:" .. p) end
    end
  end
  if G.STATE ~= G.STATES.SELECTING_HAND then return end
  local nh = #G.hand.cards
  if nh < 1 then X("try:1"); return end
  local pos
  if r.chance(style.pbest or 0.6) then pos = ch_pos_str(ch_best_play()) else pos = pick_positions(r, nh, 1, 5) end
  local rd = G.GAME.round or 0
  r.rm = r.rm or {}
  if style.pmercy and r.rm[rd] == nil then r.rm[rd] = r.chance(style.pmercy) end   -- a per-round mercy: this round may not be lost
  local mercy = ((style.mercy or r.rm[rd]) and G.GAME.current_round.hands_left <= 1) or r.chance(style.pwin or 0)
  X((mercy and "play:" or "try:") .. pos)
end

local function rv_shop(r, style)
  if r.chance(style.ptop or 0) then X("money:" .. (style.topmin or 20) + r.int(style.topspan or 130)) end
  for _ = 1, style.shopn or 6 do
    if G.STATE ~= G.STATES.SHOP then break end
    local a = r.int(12)
    local jn = G.shop_jokers and #G.shop_jokers.cards or 0
    local vn = G.shop_vouchers and #G.shop_vouchers.cards or 0
    local pn = G.shop_booster and #G.shop_booster.cards or 0
    if a <= 2 and jn > 0 then X("buyj:" .. (r.int(jn) - 1))
    elseif a == 3 and vn > 0 then X("buyv:" .. (r.int(vn) - 1))
    elseif a == 4 and jn > 0 then X("buyu:" .. (r.int(jn) - 1))
    elseif (a == 5 or a == 6) and pn > 0 then
      if X("buypack:" .. (r.int(pn) - 1)) and in_pack() then rv_pack(r, style) end
    elseif a == 7 or a == 12 then X("reroll")
    elseif a == 8 and #G.jokers.cards > 0 then X("sellj:" .. (r.int(#G.jokers.cards) - 1))
    elseif a == 9 and #G.consumeables.cards > 0 then X("sellc:" .. (r.int(#G.consumeables.cards) - 1))
    elseif a == 10 then rv_use(r, false)
    elseif a == 11 and #G.jokers.cards >= 2 then
      local f, t = r.int(#G.jokers.cards), r.int(#G.jokers.cards)
      if f ~= t then X("jmove:" .. f .. "." .. t) end
    end
  end
  if G.STATE == G.STATES.SHOP then X("endshop") end
end

-- the main loop: run until `style.rounds` rounds were started (checked at a blind select), the run ends, or nothing legal happens
function RV.run(style)
  local r = RV.new(style.rng or "RVDEFAULT")
  local last, same = -1, 0
  for _ = 1, style.steps or 2500 do
    local st = G.STATE
    if st == G.STATES.GAME_OVER then return end
    if SC_IDX == last then same = same + 1 else same = 0 end
    last = SC_IDX
    if same >= 6 then return end
    if st == G.STATES.BLIND_SELECT then
      if (G.GAME.round or 0) >= (style.rounds or 1e9) then return end
      local kind = G.GAME.blind_on_deck
      local tag = kind ~= "Boss" and G.GAME.round_resets.blind_tags[kind] or nil
      if tag and tag ~= "tag_boss" and r.chance(style.pskip or 0) then
        if not X("skip") then X("select") end
      else
        X("select")
      end
    elseif st == G.STATES.SELECTING_HAND then
      rv_hand(r, style)
    elseif st == G.STATES.ROUND_EVAL then
      if not X("cash") then return end
    elseif st == G.STATES.SHOP then
      rv_shop(r, style)
    elseif in_pack() then
      rv_pack(r, style)
    else
      return
    end
  end
end

RV.STYLES = {
  a = { rounds = 26, mercy = true, pwin = 0.12, pbest = 0.6, pcons = 0.35, pcraft = 0.12, pdisc = 0.4, pskip = 0.25, shopn = 7,
        ptop = 0.5, pskippack = 0.2 },
  b = { rounds = 30, mercy = false, pmercy = 0.6, pwin = 0, pbest = 0.85, pcons = 0.3, pcraft = 0.05, pdisc = 0.5, pskip = 0.1, shopn = 6,
        ptop = 0.2, pskippack = 0.1 },
  c = { rounds = 20, mercy = true, pwin = 0.3, pbest = 0.4, pcons = 0.5, pcraft = 0.25, pdisc = 0.3, pskip = 0.4, shopn = 10,
        ptop = 0.7, pskippack = 0.1 },
}

local function style_of(k, extra)
  local s = {}
  for a, b in pairs(RV.STYLES[k]) do s[a] = b end
  for a, b in pairs(extra or {}) do s[a] = b end
  return s
end

local function sc(name, boss, seed, body) CH_SCENARIOS["ch_" .. name] = { boss, body, seed } end

----------------------------------------------------------------------------
-- the random runs: 20 challenges x 3 styles
----------------------------------------------------------------------------
for ci, short in ipairs(CH_SHORT) do
  for _, k in ipairs({ "a", "b", "c" }) do
    local id = short .. "_rv" .. k
    local style = style_of(k, { rng = id })
    if short == "luxury" then style.topmin, style.topspan = 0, 60 end   -- the hand size follows the money: stay around the 50 dollar game over
    if short == "golden_needle" or short == "rich" then style.topmin, style.topspan = 5, 40 end
    sc(id, nil, string.format("RV%s%02d", k:upper(), ci), function() RV.run(style) end)
  end
end

----------------------------------------------------------------------------
-- every boss x every challenge (3 rounds: Small, Big, the forced boss), banned bosses skipped
----------------------------------------------------------------------------
local BOSSES = {}
for k, v in pairs(G.P_BLINDS) do if v.boss then BOSSES[#BOSSES + 1] = k end end
table.sort(BOSSES)
local BANNED_BOSS = { mad_world = { bl_plant = true }, non_perishable = { bl_final_leaf = true }, typecast = { bl_final_leaf = true },
  jokerless = { bl_final_acorn = true, bl_final_heart = true, bl_final_leaf = true } }
local RULE_CH = { rich = true, xray = true, luxury = true, double_nothing = true, golden_needle = true, inflation = true, knife = true,
  typecast = true }
for ci, short in ipairs(CH_SHORT) do
  for bi, bk in ipairs(BOSSES) do
    if not (BANNED_BOSS[short] and BANNED_BOSS[short][bk]) then
      local seed = string.format("RB%02d%02d%s", ci, bi, "A")
      local style = style_of("a", { rounds = 3, rng = short .. bk, pskip = 0 })
      if short == "luxury" then style.topmin, style.topspan = 0, 40 end
      sc(short .. "_rtboss_" .. bk:gsub("^bl_", ""), bk, seed, function() RV.run(style) end)
      if RULE_CH[short] and (short == "rich" or short == "xray" or short == "luxury" or short == "double_nothing") then
        local style2 = style_of("a", { rounds = 3, rng = short .. bk .. "ch", pskip = 0 })
        if short == "luxury" then style2.topmin, style2.topspan = 0, 40 end
        sc(short .. "_rtbossch_" .. bk:gsub("^bl_", ""), bk, string.format("RC%02d%02d%s", ci, bi, "A"),
          function() X("joker:j_chicot"); RV.run(style2) end)
        sc(short .. "_rtbosslu_" .. bk:gsub("^bl_", ""), bk, string.format("RL%02d%02d%s", ci, bi, "A"), function()
          X("joker:j_luchador")
          local s2 = style_of("a", { rounds = 2, rng = short .. bk .. "lu", pskip = 0 })
          if short == "luxury" then s2.topmin, s2.topspan = 0, 40 end
          RV.run(s2)                                   -- Small and Big; stops at the Boss blind select
          if G.STATE == G.STATES.BLIND_SELECT then
            X("select")
            for i, c in ipairs(G.jokers.cards) do
              if c.config.center_key == "j_luchador" then X("sellj:" .. (i - 1)); break end   -- the sale disables the boss
            end
            s2.rounds = 3
            RV.run(s2)
          end
        end)
      end
    end
  end
end

----------------------------------------------------------------------------
-- every joker x the dollar cap (Rich get Richer, money 7) / x the permanent debuff (Double or Nothing)
----------------------------------------------------------------------------
local JOKERS = {}
for _, c in ipairs(G.P_CENTER_POOLS.Joker) do JOKERS[#JOKERS + 1] = c.key end
table.sort(JOKERS)
for ji, jk in ipairs(JOKERS) do
  local short = jk:gsub("^j_", "")
  sc("rich_rtj_" .. short, nil, string.format("RJ%03d", ji), function()
    X("joker:" .. jk); X("money:7"); X("select")
    X("hands:9"); X("discards:5")
    shape("pairK"); shape("flushenh"); shape("fullJ"); shape("faces3"); shape("redseals")
    X("money:3"); shape("six"); X("money:0"); shape("twopair")
    X("money:20"); shape("sflush", true); X("cash")
  end)
  sc("double_nothing_rtj_" .. short, nil, string.format("RD%03d", ji), function()
    X("joker:" .. jk)
    RV.run({ rounds = 3, mercy = true, pwin = 0.1, pbest = 0.7, pcons = 0.2, pdisc = 0.2, pskip = 0, shopn = 4, ptop = 0.3,
      pskippack = 0.2, rng = "dnj" .. jk })
  end)
end

----------------------------------------------------------------------------
-- every Tarot and Spectral on a perma-debuffed card (Double or Nothing)
----------------------------------------------------------------------------
local function debuffed_positions(n)
  local out, other = {}, {}
  for i, c in ipairs(G.hand.cards) do
    if c.ability and c.ability.perma_debuff then out[#out + 1] = i else other[#other + 1] = i end
  end
  return out, other
end
local CONS = {}
for _, c in ipairs(G.P_CENTER_POOLS.Tarot) do CONS[#CONS + 1] = c.key end
for _, c in ipairs(G.P_CENTER_POOLS.Spectral) do CONS[#CONS + 1] = c.key end
for ki, key in ipairs(CONS) do
  for variant = 1, 2 do
    sc("double_nothing_rtcure_" .. key:gsub("^c_", "") .. "_" .. variant, nil, string.format("RK%03d%d", ki, variant), function()
      -- round 1 marks 15+ cards (three live plays and the winning one), round 2 deals marked cards back
      X("select"); X("hands:9")
      for _ = 1, 4 do X("live:" .. ch_pos_str(ch_best_play())) end
      X("play:" .. ch_pos_str(ch_best_play())); X("cash"); X("endshop"); X("select")
      local d, o = debuffed_positions()
      X("cons:" .. key)
      local card = G.consumeables.cards[1]
      local mh = card and card.ability.consumeable and card.ability.consumeable.max_highlighted
      local tg = ""
      if mh then
        local want = {}
        local src = (variant == 1) and d or o        -- variant 1: the marked cards, variant 2: clean ones
        for i = 1, math.min(mh, #src) do want[#want + 1] = src[i] end
        if #want < (card.ability.consumeable.min_highlighted or 1) then
          for _, i in ipairs((variant == 1) and o or d) do
            if #want < mh and #want < (card.ability.consumeable.min_highlighted or 1) then want[#want + 1] = i end
          end
        end
        if #want > 0 then tg = ":" .. ch_pos_str(want) end
      end
      X("use:0" .. tg)
      X("try:" .. ch_pos_str(ch_best_play())); X("try:" .. ch_pos_str(ch_best_play()))
      X("play:" .. ch_pos_str(ch_best_play())); X("cash")
    end)
  end
end

----------------------------------------------------------------------------
-- every joker x the other rules whose timing the builders modelled by hand (a 3-round random run with the joker)
----------------------------------------------------------------------------
for ji, jk in ipairs(JOKERS) do
  local short = jk:gsub("^j_", "")
  for _, ch in ipairs({ "luxury", "golden_needle", "inflation", "xray" }) do
    sc(ch .. "_rtj_" .. short, nil, string.format("R%s%03d", ch:sub(1, 1):upper(), ji), function()
      X("joker:" .. jk)
      local st = { rounds = 3, mercy = true, pwin = 0.1, pbest = 0.7, pcons = 0.3, pdisc = 0.4, pskip = 0.2, shopn = 6, ptop = 0.3,
        pskippack = 0.2, rng = ch .. jk }
      if ch == "luxury" then st.topmin, st.topspan = 0, 40 end
      if ch == "golden_needle" then st.topmin, st.topspan = 5, 30 end
      RV.run(st)
    end)
  end
end

----------------------------------------------------------------------------
-- the traps
----------------------------------------------------------------------------
-- Amber Acorn x the pinned Ceremonial Dagger / Madness: the Dagger and Madness pick their victim SYNCHRONOUSLY at setting_blind
-- (state_events.lua:331-333), the Acorn's three shuffles are queued events (blind.lua:190-205) that run later
for k = 1, 6 do
  sc("knife_rt_acorn" .. k, "bl_final_acorn", "RTAC0" .. k, function()
    X("joker:j_joker"); X("joker:j_mime"); if k >= 3 then X("joker:j_banner") end
    if k >= 5 then X("joker:j_blueprint") end
    X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select")                                   -- the forced Amber Acorn
    X("try:" .. ch_pos_str(ch_best_play())); X("play:" .. ch_pos_str(ch_best_play())); X("cash"); X("endshop")
  end)
end
-- the same with a full board at the Acorn (the Dagger's victim is the right neighbour BEFORE the shuffle): 4 jokers after the pinned Dagger
for k = 7, 16 do
  sc("knife_rt_acorn" .. k, "bl_final_acorn", string.format("RTAC%02d", k), function()
    X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    for _, jk in ipairs({ "j_joker", "j_mime", "j_banner", "j_blueprint", "j_greedy_joker", "j_lusty_joker", "j_scary_face" }) do
      if #G.jokers.cards < G.jokers.config.card_limit and ((k + #jk) % 3 ~= 0 or #G.jokers.cards < 3) then X("joker:" .. jk) end
    end
    X("select")
    X("try:" .. ch_pos_str(ch_best_play())); X("play:" .. ch_pos_str(ch_best_play())); X("cash"); X("endshop")
  end)
end
for k = 1, 4 do
  sc("five_card_rt_acornmad" .. k, "bl_final_acorn", "RTAM0" .. k, function()
    X("joker:j_madness"); X("joker:j_joker"); X("joker:j_mime"); X("joker:j_banner")
    if k >= 3 then X("joker:j_ceremonial") end
    X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select")
    X("try:" .. ch_pos_str(ch_best_play())); X("play:" .. ch_pos_str(ch_best_play())); X("cash"); X("endshop")
  end)
end

-- The Crimson Heart debuffs one random joker per hand and the debuff stays until `Blind:defeat` (an event of evaluate_round, AFTER the joker
-- dollar bonuses were read: `calculate_dollar_bonus` returns nothing for a debuffed joker, card.lua:1656)
for k = 1, 5 do
  sc("five_card_rt_crimson" .. k, "bl_final_heart", "RTCH0" .. k, function()
    X("joker:j_golden"); if k >= 2 then X("joker:j_cloud_9") end; if k >= 3 then X("joker:j_rocket") end; if k >= 4 then X("joker:j_satellite") end
    X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select"); X("live:" .. ch_pos_str(ch_best_play())); X("live:" .. ch_pos_str(ch_best_play())); X("play:" .. ch_pos_str(ch_best_play())); X("cash")
    X("endshop"); X("select"); X("play:1.2.3.4.5"); X("cash")
  end)
end

-- the dollar cap with The Tooth / The Ox / The Flint / The Psychic at the edge amounts
for m = 0, 8 do
  for _, bk in ipairs({ "bl_tooth", "bl_ox", "bl_flint", "bl_psychic" }) do
    sc("rich_rt_" .. bk:gsub("^bl_", "") .. m, bk, string.format("RT%s%d", bk:sub(4, 5):upper(), m), function()
      X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop"); X("select"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
      X("money:" .. m); X("select")
      X("try:" .. ch_pos_str(ch_best_play())); X("try:" .. ch_pos_str(ch_best_play())); X("play:" .. ch_pos_str(ch_best_play())); X("cash")
    end)
  end
end

-- Luxury Tax around every threshold of the hand size: the money set at the blind select, then plays / discards / a sale
for _, m in ipairs({ -30, -6, -5, -4, -1, 0, 1, 4, 5, 6, 9, 10, 11, 14, 15, 19, 20, 24, 25, 29, 30, 34, 35, 39, 40, 44, 45, 46, 49, 50, 51, 60 }) do
  sc("luxury_rt_m" .. (m < 0 and ("n" .. -m) or tostring(m)), nil, string.format("RM%03d", m + 40), function()
    X("select"); X("money:" .. m)
    X("discard:1.2"); X("try:" .. ch_pos_str(ch_best_play())); X("money:" .. (m + 5)); X("try:" .. ch_pos_str(ch_best_play()))
    X("money:" .. (m - 7)); X("play:" .. ch_pos_str(ch_best_play())); X("cash")
    X("money:" .. (m + 12)); X("reroll"); X("endshop"); X("select"); X("try:" .. ch_pos_str(ch_best_play()))
  end)
end

-- the shop and pack pools over many rerolls and packs, every challenge (the bans: every pool is hit)
local function pools_body(short)
  return function()
    local r = RV.new("pools" .. short)
    local style = { pskippack = 0.1 }
    for _ = 1, 9 do
      if G.STATE ~= G.STATES.BLIND_SELECT then break end
      X("select")
      if G.STATE == G.STATES.SELECTING_HAND then X("play:" .. ch_pos_str(ch_best_play())) end
      if G.STATE == G.STATES.ROUND_EVAL then X("cash") end
      if G.STATE == G.STATES.SHOP then
        X("money:400")
        for _ = 1, 10 do X("reroll") end
        for pi = 0, 1 do
          if G.STATE == G.STATES.SHOP and X("buypack:" .. pi) and in_pack() then rv_pack(r, style) end
        end
        for _ = 1, 4 do
          if G.STATE == G.STATES.SHOP and #G.shop_jokers.cards > 0 then X("buyj:" .. (r.int(#G.shop_jokers.cards) - 1)) end
        end
        if G.STATE == G.STATES.SHOP then X("endshop") end
      end
    end
  end
end
for ci, short in ipairs(CH_SHORT) do sc(short .. "_rt_pools", nil, string.format("RP%02d", ci), pools_body(short)) end

-- the whole game: every blind won (the zeroed blind) through ante 8 and past it, random shopping
for ci, short in ipairs(CH_SHORT) do
  sc(short .. "_rt_win", nil, string.format("RW%02d", ci), function()
    RV.run({ rounds = 29, pwin = 1, pbest = 0.8, pcons = 0.3, pdisc = 0.2, pskip = 0.1, shopn = 6, ptop = 0.4, pskippack = 0.2,
      topmin = 10, topspan = 40, rng = "win" .. short })
  end)
end

-- Typecast: the ante-4 boss with Mr. Bones, Hieroglyph / Petroglyph in several orders, more jokers than slots left
for k = 1, 6 do
  sc("typecast_rt_hier" .. k, nil, string.format("RTH%03d", k), function()
    X("joker:j_mr_bones"); X("joker:j_joker"); X("joker:j_stuntman@negative")
    local st = { rounds = 11, pwin = 1, pbest = 0.8, pskip = 0, shopn = 3, ptop = 0.5, pskippack = 0.3, rng = "tc" .. k }
    RV.run(st)                                  -- up to the ante-4 boss select
    if G.STATE == G.STATES.BLIND_SELECT then
      X("select")
      if k % 2 == 1 then X("voucher:v_hieroglyph") else X("voucher:v_petroglyph") end
      X("try:" .. ch_pos_str(ch_best_play())); X("play:" .. ch_pos_str(ch_best_play())); X("cash")
      if k >= 3 then X("voucher:v_hieroglyph") end
      X("endshop")
      st.rounds = 17
      RV.run(st)
    end
  end)
end

-- Inflation x skip tags that open packs, give vouchers, coupons, rerolls
local TAGPAIRS = { { "tag_coupon", "tag_charm" }, { "tag_voucher", "tag_meteor" }, { "tag_buffoon", "tag_ethereal" }, { "tag_d_six", "tag_standard" },
  { "tag_coupon", "tag_voucher" }, { "tag_juggle", "tag_economy" }, { "tag_investment", "tag_top_up" }, { "tag_negative", "tag_double" },
  { "tag_charm", "tag_charm" }, { "tag_voucher", "tag_voucher" }, { "tag_meteor", "tag_buffoon" }, { "tag_handy", "tag_garbage" } }
for ti, tp in ipairs(TAGPAIRS) do
  sc("inflation_rt_tags" .. ti, nil, string.format("RTT%03d", ti), function()
    X("tags:" .. tp[1] .. "," .. tp[2])
    X("skip")
    if in_pack() then rv_pack(RV.new("tg" .. ti), { pskippack = 0.1 }) end
    X("skip")
    if in_pack() then rv_pack(RV.new("tg2" .. ti), { pskippack = 0.1 }) end
    RV.run({ rounds = 4, mercy = true, pwin = 0.3, pbest = 0.7, pcons = 0.3, pskip = 0, shopn = 8, ptop = 0.8, pskippack = 0.1, rng = "inf" .. ti })
  end)
end

-- Fragile: every card shatters (probability level 100): the deck empties, the deal with no card left
for k = 1, 3 do
  sc("fragile_rt_shatter" .. k, nil, string.format("RTF%03d", k), function()
    X("prob:100")
    RV.run({ rounds = 14, mercy = true, pwin = 0.2, pbest = 0.8, pcons = 0.1, pdisc = 0.1, pskip = 0.2, shopn = 5, ptop = 0.3, pskippack = 0.3,
      rng = "frag" .. k })
  end)
end

-- the first shop's first pack is p_buffoon_normal_<math.random(1, 2)> (unseeded): normalize it in the oracle too, so that the HASH of an
-- observation (the committed fixture stores hashes) is reproducible
local ch_extra_orig = CH_EXTRA
function CH_EXTRA()
  local s = (ch_extra_orig():gsub("p_buffoon_normal_2", "p_buffoon_normal_1")) .. "|won=" .. (G.GAME.won and "1" or "0")
  if os.getenv("RV_UJ") then   -- debugging aid: G.GAME.used_jokers (jokers and consumables)
    local t = {}
    for k, v in pairs(G.GAME.used_jokers) do if v and (k:match("^j_") or (k:match("^c_") and k ~= "c_base")) then t[#t + 1] = k end end
    table.sort(t)
    s = s .. "|uj=" .. table.concat(t, ",")
  end
  if os.getenv("RV_DK") then   -- debugging aid: the playing cards, sorted
    local t = {}
    for _, c in ipairs(G.playing_cards) do t[#t + 1] = ch_card_key(c) end
    table.sort(t)
    s = s .. "|dk=" .. table.concat(t, ";")
  end
  return s
end

-- The ante-8 boss falling shows the win overlay and pauses the game (win_game, state_events.lua:111-117): a player presses
-- "Keep Playing" (exit_overlay_menu), as tools/deep_parity/gen_endless.lua does. The pump of a token that ends in the win
-- does the same, so that the run goes on (endless) and the state after the win is compared.
-- The real game removes the open pack's UIBox (`G.booster_pack:remove()`, which takes the pack's CardArea and its leftover cards with it) in
-- `G.FUNCS.end_consumeable` (button_callbacks.lua:2576), 0.2 s after the pack ended and BEFORE anything else happens: the next skip tag's pack
-- (Double Tag + Charm Tag: two Mega Arcana packs in a row) opens later and finds the leftover cards gone from `G.GAME.used_jokers`. The harness
-- has no UIBox to remove, and the generator's own cleanup (`close_pack_area_if_done`) runs only after the pump, when the second pack has
-- already replaced `G.pack_cards` and the first pack's cards would stay "used" for good (found by x.ch_monolith_rvc).
local end_consumeable0 = G.FUNCS.end_consumeable
G.FUNCS.end_consumeable = function(e, delayfac)
  if G.pack_cards and G.pack_cards.cards then
    for i = #G.pack_cards.cards, 1, -1 do
      local c = G.pack_cards.cards[i]
      G.pack_cards:remove_card(c)
      c:remove()
    end
  end
  return end_consumeable0(e, delayfac)
end

if os.getenv("RV_DBG") then   -- debugging aid
  local cash0 = EX.cash
  EX.cash = function(arg)
    local q = 0
    for _, qq in pairs(G.E_MANAGER.queues or {}) do q = q + #qq end
    local f = io.open(os.getenv("RV_DBG"), "a"); f:write(string.format("CASH won=%s paused=%s round_dollars=%s dollars=%s queue=%d overlay=%s\n", tostring(G.GAME.won), tostring(G.SETTINGS.paused),
      tostring(G.GAME.current_round.dollars), tostring(G.GAME.dollars), q, tostring(G.OVERLAY_MENU)))
    local nt, nn = "-", 0
    for _, j in ipairs(G.jokers.cards) do if j.ability.name == "Cloud 9" then nt = tostring(j.ability.nine_tally) end end
    for _, c in ipairs(G.playing_cards) do if c:get_id() == 9 then nn = nn + 1 end end
    f:write(string.format("   stage=%s run=%s nine_tally=%s nines=%d\n", tostring(G.STAGE), tostring(G.STAGES.RUN), nt, nn)); f:close()
    return cash0(arg)
  end
end

if os.getenv("RV_DBG2") then   -- debugging aid: who turns a playing card's debuff on
  local dc0 = Blind.debuff_card
  Blind.debuff_card = function(self, card, fb)
    local before = card.debuff
    local r = dc0(self, card, fb)
    if (not before) and card.debuff and card.base then
      local f = io.open(os.getenv("RV_DBG2"), "a")
      f:write(string.format("DEBUFF ON idx=%s card=%s%s\n%s\n", tostring(SC_IDX), tostring(card.base.suit), tostring(card.base.id), debug.traceback("", 2)))
      f:close()
    end
    return r
  end
end

local pump0 = D.pump
D.pump = function(...)
  local ok, err = pump0(...)
  if not ok and G.GAME and G.GAME.won and G.OVERLAY_MENU and G.SETTINGS.paused then
    G.FUNCS.exit_overlay_menu()
    -- (the cash-out screen's last row, the one that stores the round's dollars, is a delayed non-blocking event: a second
    -- quiescence pass lets it land before the next token, as the seconds a player spends on the screen do)
    local ok2, err2 = pump0(...)
    for _ = 1, 3 do if ok2 then ok2, err2 = pump0(...) end end
    return ok2, err2
  end
  return ok, err
end

end
-- (the CH_LIST listing: challenge_review_regen.sh cut the one of challenge_hand_custom.lua)
if os.getenv("CH_LIST") then
  local ids = {}
  for k in pairs(CH_SCENARIOS) do ids[#ids + 1] = "x." .. k end
  table.sort(ids)
  io.write(table.concat(ids, "\n"), "\n")
  os.exit(0)
end
