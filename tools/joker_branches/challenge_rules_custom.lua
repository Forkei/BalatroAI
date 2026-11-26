-- Challenge scenario family, package 2 (the development log 29.26, "money and shop rules"). Spliced by
-- challenge_regen.sh right AFTER challenge_custom.lua (it uses CH_SCENARIOS, CH_RUN, ch_shop_policy,
-- ch_pack_policy, CH_RUN_SEEDS of that file and X, cards, shape, SHAPES, in_pack, skip_two_blinds of the generator).
--
-- Every scenario is the REAL game started as the real challenge `c_<short>_1` (id `x.ch_<short>_<kind>`), one
-- LuaJIT process per scenario. Kinds here: r<k> more full runs (k = 2..4), l<k> long Typecast runs (16 rounds, through
-- the ante-4 boss and past it), k<stake> the start at another stake, t_<name> hand-written scenarios, one per rule
-- and per trap of the development log 29.26:
--
--   no_reward / no_reward_specific   omelette_t_inv, cruelty_t_inv (Investment tags pay at a boss that pays nothing),
--                                    cruelty_t_skipsel, cruelty_k2 / omelette_k3 (the table shared with the stake)
--   no_extra_hand_money, no_interest omelette_t_money, mad_world_t_money, cruelty_t_money (money at the round end with
--                                    hands left and 50 dollars; a joker's round-end dollars still pay)
--   no_shop_jokers                   bram_poker_t_tags (Rare / Uncommon Tag still make shop jokers), bram_poker_t_make
--                                    (Wraith, Judgement, Soul are not shop jokers), jokerless_t_negative
--   inflation                        inflation_t_shop, _t_tagpack (Charm / Meteor Tag packs), _t_coupon, _t_astro,
--                                    _t_egg, _t_cards (playing cards, buy and use), _t_sell, inflation_k8 (rentals)
--   discard_cost                     golden_needle_t_hook (The Hook's forced discards are free), _t_debt (below the
--                                    bankrupt line), _t_faceless (discard payouts), _t_zero
--   all_eternal                      non_perishable_t_make (Wraith / Judgement / Riff-raff; a debug-added joker is
--                                    NOT eternal), _t_soul (Soul, Ankh's copy), _t_tags (Buffoon and Top-up Tag), non_perishable_k7 / k8
--   set_eternal_ante / set_joker_slots_ante   typecast_l1 (16 rounds), _l2 (Mr. Bones saves the ante-4 boss), _l3
--                                    (Hieroglyph: the ante comes back to 4 and the rule fires again), _l4 (a Negative joker
--                                    sold at 0 slots: the limit is -1, Joker Stencil at a negative free-slot count)

do
local function sc(name, boss, seed, body) CH_SCENARIOS["ch_" .. name] = { boss, body, seed } end

-- sell the first sellable joker until `n` joker slots are free
local function make_room(n)
  local guard = 0
  while G.jokers.config.card_limit - #G.jokers.cards < n and guard < 8 do
    guard = guard + 1
    local sold = false
    for i, c in ipairs(G.jokers.cards) do
      if not c.ability.eternal then sold = X("sellj:" .. (i - 1)); break end
    end
    if not sold then break end
  end
end

local function pack_if_open() if in_pack() then ch_pack_policy() end end

----------------------------------------------------------------------------
-- more full runs: seeds 2..4 of the nine challenges whose money / shop rules are now built (the first seed is r1)
----------------------------------------------------------------------------
local RUN_SHORTS = { "omelette", "mad_world", "cruelty", "bram_poker", "jokerless", "inflation", "golden_needle",
  "non_perishable", "typecast" }
local PACKS = { "all", "alt", "all" }
for _, short in ipairs(RUN_SHORTS) do
  for k = 2, 4 do
    local style = { rounds = 12, buys = 2, packs = PACKS[k - 1], rerolls = true, discard = true, lives = 1, skip = true,
      consumables = true, sells = 4, topup = 30 }
    sc(short .. "_r" .. k, nil, CH_RUN_SEEDS[k], function() CH_RUN(style) end)
  end
end

----------------------------------------------------------------------------
-- the start at other stakes (the stake ladder first, the challenge's rules after it)
----------------------------------------------------------------------------
for _, e in ipairs({ { "cruelty", 2, 3 }, { "omelette", 3, 3 }, { "omelette", 2, 3 }, { "inflation", 8, 5 },
  { "non_perishable", 7, 5 }, { "non_perishable", 8, 5 }, { "jokerless", 8, 3 }, { "bram_poker", 8, 4 },
  { "typecast", 4, 3 }, { "mad_world", 8, 3 }, { "golden_needle", 4, 3 } }) do
  sc(e[1] .. "_k" .. e[2], nil, "CRSTK" .. e[2] .. string.sub(e[1], 1, 3), function()
    CH_RUN({ rounds = e[3], buys = 2, packs = "alt", rerolls = true, topup = 30, consumables = true })
  end)
end

----------------------------------------------------------------------------
-- no_reward / no_reward_specific
----------------------------------------------------------------------------
-- Investment Tags pay $25 each when a boss falls, whether or not the boss itself pays (Blind.dollars is the only row
-- the rule zeroes)
local function investment()
  X("tags:tag_investment,tag_investment"); X("skip"); X("skip"); X("select")
  shape("pairK"); shape("pairA", true); X("cash"); X("endshop")
end
sc("omelette_t_inv", nil, "CRINV001", investment)
sc("cruelty_t_inv", nil, "CRINV002", investment)
-- the Small blind skipped for its tag, the Big blind played (no reward), then the Boss (pays) and a second ante's Small
sc("cruelty_t_skipsel", nil, "CRSKIP01", function()
  X("skip"); X("select"); shape("pairK"); shape("pairA", true); X("cash"); X("endshop")
  X("select"); shape("pairK"); shape("pairA", true); X("cash"); X("endshop")
  X("select"); shape("pairK"); shape("pairA", true); X("cash"); X("endshop")
end)

----------------------------------------------------------------------------
-- no_extra_hand_money / no_interest: the money after a round won with hands left and 50 dollars in hand
----------------------------------------------------------------------------
local function money_body(extra)
  return function()
    if extra then extra() end
    X("select"); X("dollars:50"); shape("pairK", true); X("cash")
    X("dollars:23"); X("endshop")
    X("select"); X("dollars:8"); shape("pairK"); shape("pairA", true); X("cash")
    X("endshop")
  end
end
sc("omelette_t_money", nil, "CRMONEY1", money_body())
sc("mad_world_t_money", nil, "CRMONEY2", money_body(function() X("joker:j_golden") end))
sc("cruelty_t_money", nil, "CRMONEY3", money_body(function() X("joker:j_golden") end))

----------------------------------------------------------------------------
-- no_shop_jokers (joker_rate 0)
----------------------------------------------------------------------------
-- the Rare and Uncommon Tag still hand out shop jokers (the tag interception comes before the rate table)
sc("bram_poker_t_tags", nil, "CRBRAM01", function()
  X("tags:tag_rare,tag_uncommon"); X("skip"); X("skip"); X("select")
  shape("pairK"); shape("pairA", true); X("cash")
  X("buyj:0"); X("buyj:1"); X("reroll"); X("buyj:0"); X("buyj:1"); X("buypack:0"); pack_if_open()
  X("endshop")
  X("select"); shape("pairK", true); X("cash")
  ch_shop_policy({ buys = 3, packs = "all", rerolls = true, topup = 30 }, 1)
end)
-- Wraith / Judgement / Soul make jokers with no help from the shop rate
sc("bram_poker_t_make", nil, "CRBRAM02", function()
  X("sellc:0"); X("sellc:0")
  X("cons:c_wraith"); X("use:0"); X("cons:c_judgement"); X("use:0"); X("cons:c_soul"); X("use:0")
  X("select"); shape("pairK", true); X("cash"); X("endshop")
end)
-- Jokerless: no slot, a Negative joker at 0 slots (+1), two of them, selling them back to 0, Joker Stencil
sc("jokerless_t_negative", nil, "CRJOKL01", function()
  X("joker:j_joker")                       -- refused: no slot
  X("joker:j_stencil@negative"); X("joker:j_joker@negative")
  X("select"); shape("pairK"); shape("pairA", true); X("cash")
  X("sellj:1"); X("sellj:0")
  X("endshop")
  X("joker:j_stencil@negative"); X("select"); shape("pairK", true); X("cash"); X("endshop")
end)

----------------------------------------------------------------------------
-- inflation
----------------------------------------------------------------------------
local INF_STYLE = { buys = 3, packs = "all", rerolls = true, consumables = true, topup = 60, sells = 1 }
sc("inflation_t_shop", nil, "CRINFL01", function()
  X("select"); shape("pairK", true); X("cash"); ch_shop_policy(INF_STYLE, 1)
  X("select"); shape("pairK", true); X("cash"); ch_shop_policy(INF_STYLE, 2)
  X("select"); shape("pairK", true); X("cash"); ch_shop_policy(INF_STYLE, 3)
end)
-- packs opened by tags inflate too (Charm and Meteor Tag: use_card -> Card:open)
sc("inflation_t_tagpack", nil, "CRINFL02", function()
  X("tags:tag_charm,tag_meteor"); X("skip"); pack_if_open(); X("skip"); pack_if_open()
  X("select"); shape("pairK", true); X("cash"); ch_shop_policy(INF_STYLE, 1)
end)
-- a coupon makes the first shop's cards free: their price stays 0 through the sweeps, buying one still inflates
sc("inflation_t_coupon", nil, "CRINFL03", function()
  X("tags:tag_coupon,tag_d_six"); X("skip"); X("skip")
  X("select"); shape("pairK", true); X("cash")
  X("buyj:0"); X("buypack:0"); pack_if_open(); X("buyj:0"); X("buypack:0"); pack_if_open(); X("reroll"); X("buyj:0")
  ch_shop_policy(INF_STYLE, 1)
  X("select"); shape("pairK", true); X("cash"); ch_shop_policy(INF_STYLE, 2)
end)
-- Astronomer: Planet cards and Celestial packs stay at 0 whatever the inflation
sc("inflation_t_astro", nil, "CRINFL04", function()
  X("joker:j_astronomer"); X("select"); shape("pairK", true); X("cash")
  ch_shop_policy({ buys = 4, packs = "all", rerolls = true, consumables = true, topup = 60 }, 1)
  X("select"); shape("pairK", true); X("cash")
  ch_shop_policy({ buys = 4, packs = "all", rerolls = true, consumables = true, topup = 60 }, 2)
end)
-- Egg and Gift Card grow the sell value on top of the inflated price
sc("inflation_t_egg", nil, "CRINFL05", function()
  X("joker:j_egg"); X("joker:j_gift")
  X("select"); shape("pairK", true); X("cash"); ch_shop_policy(INF_STYLE, 1)
  X("select"); shape("pairK", true); X("cash"); ch_shop_policy(INF_STYLE, 2)
end)
-- Magic Trick / Illusion: playing cards in the shop (buying one inflates), buy and use
sc("inflation_t_cards", nil, "CRINFL06", function()
  X("voucher:v_magic_trick"); X("voucher:v_illusion")
  X("select"); shape("pairK", true); X("cash"); X("dollars:80")
  for _ = 1, 3 do X("buyu:0"); X("buyu:1"); X("buyj:0") end
  X("buyj:1"); X("buyj:0"); X("reroll")
  for _ = 1, 3 do X("buyu:0"); X("buyu:1"); X("buyj:0") end
  X("sellc:0"); X("endshop")
  X("select"); shape("pairK", true); X("cash"); X("dollars:80")
  for _ = 1, 3 do X("buyu:0"); X("buyu:1"); X("buyj:0") end
  X("reroll"); X("buyj:0"); X("buyj:1"); X("endshop")
end)
-- selling does not inflate, an owned joker's / consumable's sell value follows the counter
sc("inflation_t_sell", nil, "CRINFL07", function()
  X("select"); shape("pairK", true); X("cash"); X("dollars:60"); X("buyv:0"); X("buyj:0"); X("buyj:0")
  X("sellj:0"); X("sellc:0"); X("sellc:0"); X("buyj:0"); X("sellj:0"); X("endshop")
end)

----------------------------------------------------------------------------
-- discard_cost (Golden Needle: one hand, six discards, ten dollars, Credit Card)
----------------------------------------------------------------------------
-- The Hook's forced discards after a hand cost nothing; a discard of the player costs one, the hands money
-- is not touched. (hands:3 makes a hand left to discard after the Hook.)
sc("golden_needle_t_hook", "bl_hook", "CRHOOK01", function()
  skip_two_blinds()
  X("select"); X("hands:3"); X("discard:1.2.3"); shape("pairK"); X("discard:1.2"); shape("pairA"); shape("pairK", true)
  X("cash"); X("endshop")
end)
-- money below the bankrupt line (-20 with the Credit Card): a discard has no money gate
sc("golden_needle_t_debt", nil, "CRDEBT01", function()
  X("dollars:-18"); X("select"); X("discard:1.2.3.4.5"); X("discard:1.2.3.4.5"); X("discard:1.2.3.4.5")
  X("discard:1.2.3.4.5"); shape("pairK", true); X("cash"); X("buyj:0"); X("buyv:0"); X("reroll"); X("endshop")
end)
-- the discard payouts (Faceless Joker, Mail-In Rebate) come first, the cost last: the sum is what shows
sc("golden_needle_t_faceless", nil, "CRFACE01", function()
  X("joker:j_faceless"); X("joker:j_mail"); X("select")
  X(cards(SHAPES.facesdisc[1])); X("discard:1.2.3"); X(cards(SHAPES.facesdisc[1])); X("discard:1.2.3")
  X(cards(SHAPES.facesdisc[1])); X("discard:1.2.3"); shape("pairK", true); X("cash"); X("endshop")
end)
-- all six discards from nothing, then a round and a shop
sc("golden_needle_t_zero", nil, "CRZERO01", function()
  X("dollars:0"); X("select")
  for _ = 1, 6 do X("discard:1.2.3.4.5") end
  shape("pairK", true); X("cash"); X("endshop")
  X("select"); shape("pairK", true); X("cash"); X("endshop")
end)

----------------------------------------------------------------------------
-- all_eternal
----------------------------------------------------------------------------
-- creation paths: Wraith, Judgement (Area::Other), Riff-raff (blind select); Ankh's copy is in _t_soul; a joker added by the debug
-- helper (`add_joker`, as the challenge kit does) is NOT eternal
sc("non_perishable_t_make", nil, "CRNONP01", function()
  X("joker:j_joker"); X("cons:c_wraith"); X("use:0"); X("cons:c_judgement"); X("use:0"); X("joker:j_riff_raff")
  X("select"); shape("pairK", true); X("cash")
  X("cons:c_ankh"); X("use:0")
  X("endshop")
end)
sc("non_perishable_t_soul", nil, "CRNONP02", function()
  X("cons:c_soul"); X("use:0"); X("joker:j_joker"); X("cons:c_ankh"); X("use:0")
  X("select"); shape("pairK", true); X("cash"); X("endshop")
end)
-- a Buffoon Tag (a Mega Buffoon pack) and the Top-up Tag (two Common jokers)
sc("non_perishable_t_tags", nil, "CRNONP03", function()
  X("tags:tag_buffoon,tag_top_up"); X("skip"); pack_if_open(); X("skip")
  X("select"); shape("pairK", true); X("cash")
  ch_shop_policy({ buys = 3, packs = "all", rerolls = true, topup = 30 }, 1)
end)

----------------------------------------------------------------------------
-- Typecast: set_eternal_ante = 4, set_joker_slots_ante = 4 (fire when a Boss falls at ante 4)
----------------------------------------------------------------------------
local TC_STYLE = { buys = 2, packs = "alt", rerolls = true, discard = true, lives = 1, skip = false, consumables = true,
  sells = 4, topup = 30 }
local function style_with(t) local s = {} for k, v in pairs(TC_STYLE) do s[k] = v end for k, v in pairs(t) do s[k] = v end return s end
local function at_boss4() return G.GAME.round_resets.ante == 4 and G.GAME.blind_on_deck == "Boss" end

-- the plain long run: ante 4 boss at round 12, then 4 more rounds with 0 joker slots
sc("typecast_l1", nil, "CRTYPE01", function() CH_RUN(style_with({ rounds = 16 })) end)

-- Mr. Bones saves the ante-4 boss (the round is lost at 25 % or more of the blind): the rule fires on the save too
sc("typecast_l2", nil, "CRTYPE02", function()
  CH_RUN(style_with({ stop = at_boss4 }))
  make_room(1)
  X("joker:j_mr_bones")
  X("select"); X("hands:1"); X(cards(SHAPES.pairK[1])); X("blind:200"); X("try:1.2")
  CH_RUN(style_with({ rounds = 14 }))
end)

-- Hieroglyph brings the ante back to 4 after the first firing; Antimatter gives a slot back; the next ante-4 boss fires
-- the rule again (new eternal jokers, the slots set to 0 once more)
sc("typecast_l3", nil, "CRTYPE03", function()
  CH_RUN(style_with({ stop = at_boss4 }))
  X("select"); X(cards(SHAPES.pairA[1])); X("play:1.2"); X("cash")
  X("voucher:v_hieroglyph"); X("voucher:v_antimatter")
  X("buyj:0"); X("buyj:1"); X("endshop")
  CH_RUN(style_with({ rounds = 15, novoucher = true }))
  CH_RUN(style_with({ rounds = 16, novoucher = true }))
end)

-- a Negative non-eternal-compatible joker (Gros Michel) held when the slots go to 0: sold, the limit is -1, a Negative
-- joker is refused by the debug helper; Joker Stencil scores with a negative free-slot count
sc("typecast_l4", nil, "CRTYPE04", function()
  CH_RUN(style_with({ stop = at_boss4 }))
  make_room(2)
  X("joker:j_gros_michel@negative"); X("joker:j_stencil")
  X("select"); X(cards(SHAPES.pairA[1])); X("play:1.2"); X("cash")
  for i, c in ipairs(G.jokers.cards) do
    if c.config.center_key == "j_gros_michel" then X("sellj:" .. (i - 1)); break end
  end
  X("joker:j_joker@negative")   -- refused: 0 slots left of the limit -1 (the debug helper checks the limit)
  X("endshop")
  X("select"); shape("pairK", true); X("cash"); X("endshop")
  X("select"); shape("pairK", true); X("cash")
  ch_shop_policy(style_with({ buys = 3, packs = "all" }), 13)
end)

-- (the CH_LIST listing sits at the end of challenge_hand_custom.lua, the last file challenge_regen.sh splices)
end
