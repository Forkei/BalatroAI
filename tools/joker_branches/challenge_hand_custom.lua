-- Challenge scenario family, package 3 (the development log 29.26, "the hand and scoring rules"). Spliced by
-- challenge_regen.sh after challenge_custom.lua and challenge_rules_custom.lua (it uses CH_SCENARIOS, CH_RUN,
-- ch_shop_policy, ch_pack_policy, CH_RUN_SEEDS of the first and X, EX, cards, shape, SHAPES, in_pack, skip_two_blinds of
-- the generator). It is the LAST file spliced: the CH_LIST listing sits at its end.
--
-- Every scenario is the REAL game started as the real challenge `c_<short>_1` (id `x.ch_<short>_<kind>`), one LuaJIT
-- process per scenario. Kinds as in the rules file; the rules of this package:
--
--   chips_dollar_cap (rich)         rich_t_*: the cap at several dollar amounts, The Tooth, The Ox, The Flint, Bull,
--                                   negative money, a payout inside the hand
--   flipped_cards (xray)            xray_t_*: the pack deal, The Wheel (the 'wheel' roll comes first), The Manacle's
--                                   draws, growth draws, cards created straight into the hand (no roll)
--   debuff_played_cards (double_nothing)  double_nothing_t_*: which effects cure the mark (enhancement Tarots: set_ability),
--                                   which keep it (Strength, suit Tarots, Sigil / Ouija), Death, DNA, Cryptid, bosses
--   minus_hand_size_per_X_dollar (luxury)  luxury_t_*: the order of the per-frame poll against every money change
--
-- Token added: money:N   change the money to N through `ease_dollars` (a real payout / charge event) and pump, so the
-- frame poll of the hand size runs as it does in play (`dollars:N` assigns directly and the poll runs in the NEXT token's
-- pump; it stays available for the other challenges).

----------------------------------------------------------------------------
-- token: money
----------------------------------------------------------------------------
function EX.money(arg)
  local n = tonumber(arg)
  ease_dollars(n - G.GAME.dollars)
  return D.pump()
end

do
local function sc(name, boss, seed, body) CH_SCENARIOS["ch_" .. name] = { boss, body, seed } end

local function pack_if_open() if in_pack() then ch_pack_policy() end end

----------------------------------------------------------------------------
-- Luxury Tax: hand size = 10 - floor(dollars / 5), polled every frame (cardarea.lua:243-251)
----------------------------------------------------------------------------
local GOLD5 = { "H_K/-/-/Gold", "S_Q/-/-/Gold", "D_J/-/-/Gold", "C_T/-/-/Gold", "H_9/-/-/Gold", "S_3", "D_5", "C_2" }
local FACES3 = { "H_K", "S_Q", "D_J", "C_4", "H_4", "D_8", "S_9", "C_2" }

-- money earned INSIDE a play (gold seals): the refill after the play, with the limit the poll has set by then
sc("luxury_t_play_gain", nil, "CRLUX001", function()
  X("select"); X(cards(GOLD5)); X("live:1.2.3.4.5"); X("live:1.2"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
end)
-- money earned at a DISCARD (Faceless Joker: three faces, $5), a Mail-In Rebate (rank payout)
sc("luxury_t_discard_gain", nil, "CRLUX002", function()
  X("joker:j_faceless"); X("select"); X(cards(FACES3)); X("discard:1.2.3"); X(cards(FACES3)); X("discard:1.2.3")
  X(cards(FACES3)); X("discard:1.2.3"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
end)
-- money lost / won in the middle of the round (the `money` token: a real ease event): growth draws, a hand over its limit
sc("luxury_t_mid", nil, "CRLUX003", function()
  X("money:30"); X("select"); X("live:1.2"); X("money:4"); X("live:1.2"); X("money:19"); X("live:1.2.3"); X("money:2")
  X("live:1.2"); X("money:60"); X("live:1.2"); X("money:0"); X("play:1.2.3")
end)
-- selling a joker mid-round and Hermit (money up) / the Tooth (money down) / the Ox (money to 0)
sc("luxury_t_sell", nil, "CRLUX004", function()
  X("joker:j_joker"); X("joker:j_egg"); X("select"); X("live:1.2"); X("sellj:1"); X("live:1.2"); X("sellj:0"); X("live:1.2")
  X("play:1.2.3")
  X("cash"); X("endshop")
end)
sc("luxury_t_hermit", nil, "CRLUX005", function()
  X("money:14"); X("cons:c_hermit"); X("select"); X("live:1.2"); X("use:0"); X("live:1.2"); X("play:1.2.3")
  X("cash"); X("cons:c_hermit"); X("use:0"); X("endshop")
end)
sc("luxury_t_tooth", "bl_tooth", "CRLUX006", function()
  skip_two_blinds()
  X("money:24"); X("select"); X("live:1.2.3.4.5"); X("live:1.2.3.4.5"); X("money:9"); X("live:1.2.3.4.5"); X("play:1.2")
  X("cash"); X("endshop")
end)
sc("luxury_t_ox", "bl_ox", "CRLUX007", function()
  skip_two_blinds()
  X("money:24"); X("select"); X("live:1"); X("live:1.2"); X("money:12"); X("live:1"); X("play:1.2")
  X("cash"); X("endshop")
end)
-- the end of the round, the cash-out and the shop: purchases that cross a multiple of 5
sc("luxury_t_shop", nil, "CRLUX008", function()
  X("select"); X("play:1.2"); X("cash"); X("money:15"); X("buyj:0"); X("buyj:1"); X("reroll"); X("sellj:0"); X("money:21")
  X("buypack:0"); pack_if_open(); X("buypack:1"); pack_if_open(); X("endshop")
  X("select"); X("live:1.2"); X("play:1.2.3")
end)
-- packs: the Arcana / Spectral hand deal uses the limit at the moment of the deal
sc("luxury_t_pack", nil, "CRLUX009", function()
  X("select"); X("play:1.2"); X("cash"); X("money:15"); X("buypack:0"); pack_if_open(); X("buypack:1"); pack_if_open()
  X("money:30"); X("reroll"); X("buypack:0"); pack_if_open(); X("endshop")
end)
-- 50 dollars: no hand at all; 49: one card; negative money: bigger hands
sc("luxury_t_fifty", nil, "CRLUX010", function()
  X("money:50"); X("select")
end)
sc("luxury_t_fortynine", nil, "CRLUX011", function()
  X("money:49"); X("select"); X("live:1"); X("money:44"); X("live:1"); X("money:-6"); X("live:1.2.3.4.5"); X("money:-1")
  X("play:1.2.3.4.5"); X("cash"); X("endshop")
end)
sc("luxury_t_negative", nil, "CRLUX012", function()
  X("money:-3"); X("select"); X("live:1.2"); X("money:-12"); X("live:1.2"); X("money:7"); X("play:1.2.3")
  X("cash"); X("money:-14"); X("endshop"); X("select")
end)
-- a hand that empties at a limit of 0 (the run ends)
sc("luxury_t_zero", nil, "CRLUX013", function()
  X("money:40"); X("select"); X("live:1.2"); X("money:50"); X("live:1")
end)
-- tags that pay at a skip, the blind-select screen
sc("luxury_t_skip", nil, "CRLUX014", function()
  X("money:12"); X("tags:tag_economy,tag_juggle"); X("skip"); X("skip"); X("select"); X("live:1.2"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
-- the poll against boss draws: The Serpent (draws 3), The Hook, The Wheel, the Manacle
sc("luxury_t_serpent", "bl_serpent", "CRLUX015", function()
  skip_two_blinds()
  X("money:22"); X("select"); X("live:1.2"); X("discard:1.2"); X("money:3"); X("live:1.2"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
sc("luxury_t_manacle", "bl_manacle", "CRLUX016", function()
  skip_two_blinds()
  X("money:17"); X("joker:j_luchador"); X("select"); X("live:1.2"); X("sellj:0"); X("live:1.2"); X("money:2"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
sc("luxury_t_juggle", nil, "CRLUX017", function()
  X("money:23"); X("tags:tag_juggle,tag_juggle"); X("skip"); X("skip"); X("select"); X("live:1.2"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
sc("luxury_t_stuntman", nil, "CRLUX018", function()
  X("joker:j_stuntman"); X("money:18"); X("select"); X("live:1.2"); X("sellj:0"); X("live:1.2"); X("money:30"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
sc("luxury_t_stuntman_zero", nil, "CRLUX019", function()
  X("joker:j_stuntman@negative"); X("joker:j_stuntman@negative"); X("money:25"); X("select")
end)
-- Business Card / Reserved Parking style payouts inside a play, a Golden Joker at the round end
sc("luxury_t_golden", nil, "CRLUX020", function()
  X("joker:j_golden"); X("joker:j_reserved_parking"); X("select"); X("live:1.2"); X("play:1.2.3")
  X("cash"); X("endshop"); X("select"); X("live:1.2.3"); X("play:1.2")
  X("cash"); X("endshop")
end)

-- Luxury Tax, more: Arcana / Spectral pack deals (the limit at the moment of the deal), The Hook, Mail-In Rebate and
-- Trading Card (discard payouts: the refill after a discard is dealt with the limit of BEFORE the payout)
local function rank_letter(id) return ({ [10] = "T", [11] = "J", [12] = "Q", [13] = "K", [14] = "A" })[id] or tostring(id) end
local function pack_kind(card) return card.config.center.kind end

-- up to three shops: buy the first Arcana / Spectral pack found (money:N before it moves the limit across a multiple of 5)
local function arcana_body(m1, m2)
  return function()
    for round = 1, 3 do
      X("select"); X("play:1.2"); X("cash")
      X("money:" .. m1)
      local bought = false
      for pi = 0, 1 do
        local p = G.shop_booster and G.shop_booster.cards[pi + 1]
        if p and (pack_kind(p) == "Arcana" or pack_kind(p) == "Spectral") and not bought then
          bought = X("buypack:" .. pi)
          if bought then pack_if_open() end
        end
      end
      if bought then X("money:" .. m2); X("reroll"); pack_if_open(); X("endshop"); X("select"); return end
      X("endshop")
    end
  end
end
for k, seed in ipairs({ "CRLAR001", "CRLAR002", "CRLAR003", "CRLAR004", "CRLAR005", "CRLAR006", "CRLAR007", "CRLAR008" }) do
  sc("luxury_t_arcana" .. k, nil, seed, arcana_body(({ 16, 15, 20, 25, 11, 6, 30, 12 })[k], 9))
end
-- tags that open the packs at the blind select (Charm: Mega Arcana, Ethereal: Spectral) with money crossing a multiple
sc("luxury_t_tagpack", nil, "CRLTP001", function()
  X("money:13"); X("tags:tag_charm,tag_ethereal"); X("skip"); pack_if_open(); X("money:8"); X("skip"); pack_if_open()
  X("select"); X("live:1.2"); X("play:1.2.3"); X("cash"); X("endshop")
end)
-- The Hook discards two cards after every play; Faceless Joker (three faces) and Mail-In Rebate (matching ranks) pay at a discard
sc("luxury_t_hook", "bl_hook", "CRLHK001", function()
  skip_two_blinds()
  X("joker:j_faceless"); X("joker:j_mail"); X("money:11"); X("select")
  X("live:1.2"); X("discard:1.2.3"); X("live:1.2"); X("discard:1.2.3"); X("play:1.2.3"); X("cash"); X("endshop")
end)
sc("luxury_t_mail", nil, "CRLML001", function()
  X("joker:j_mail"); X("select")
  local r = rank_letter(G.GAME.current_round.mail_card.id)
  local L = { "H_" .. r, "S_" .. r, "D_" .. r, "C_" .. r, "H_" .. r .. "/m_bonus", "S_5", "D_6", "C_7" }
  X(cards(L)); X("discard:1.2.3.4.5"); X(cards(L)); X("discard:1.2.3"); X("money:21"); X(cards(L)); X("discard:1.2.3.4.5")
  X("play:1.2.3"); X("cash"); X("endshop")
end)
sc("luxury_t_trading", nil, "CRLTR001", function()
  X("joker:j_trading"); X("select"); X("discard:1"); X("discard:1.2"); X("money:8"); X("discard:1.2.3"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
-- a discard that leaves the hand over its limit, then a play that refills to the NEW limit
sc("luxury_t_discard_play", nil, "CRLDP001", function()
  X("joker:j_faceless"); X("money:3"); X("select")
  X(cards(FACES3)); X("discard:1.2.3"); X(cards(FACES3)); X("live:1.2"); X(cards(FACES3)); X("discard:1.2.3")
  X(cards(FACES3)); X("discard:1.2.3"); X(cards(FACES3)); X("live:1.2"); X("play:1.2.3")
  X("cash"); X("endshop")
end)

----------------------------------------------------------------------------
-- Rich get Richer: `mod_chips` caps every chip write at max(dollars, 0)
----------------------------------------------------------------------------
-- one strong hand after another at several amounts of money (the money is set before each play; payouts land after)
sc("rich_t_cap", nil, "CRRICH01", function()
  X("select"); X("hands:12")
  local order = { "flushenh", "five", "straight", "fullJ", "quadT", "twopair", "sflush", "goldplay", "redseals", "mixedenh" }
  local money = { 100, 60, 25, 12, 5, 1, 0, -4, 1000, 33, 7, 2 }
  for i, m in ipairs(money) do
    local s = SHAPES[order[(i - 1) % #order + 1]]
    X(cards(s[1])); X("dollars:" .. m); X("live:" .. s[2])
  end
  X("dollars:100"); X(cards(SHAPES.pairK[1])); X("play:1.2")
  X("cash"); X("endshop")
end)
-- The Tooth: -$1 per card BEFORE the scoring, so the cap is the money after it (and 0 when it goes below)
sc("rich_t_tooth", "bl_tooth", "CRRICH02", function()
  skip_two_blinds()
  X("select"); X("hands:12")
  for _, m in ipairs({ 100, 12, 6, 5, 3, 0, 40 }) do
    X(cards(SHAPES.flushenh[1])); X("dollars:" .. m); X("live:1.2.3.4.5")
    X(cards(SHAPES.pairK[1])); X("dollars:" .. m); X("live:1.2")
  end
  X(cards(SHAPES.twopair[1])); X("play:1.2.3.4.5"); X("cash"); X("endshop")
end)
-- The Ox: the most played hand (the High Card of the two blinds before) zeroes the money, so it scores nothing; another hand
-- type is capped by the money as it is
sc("rich_t_ox", "bl_ox", "CRRICH03", function()
  skip_two_blinds()
  X("select"); X("hands:12")
  X(cards(SHAPES.hiA[1])); X("dollars:50"); X("live:1")
  X(cards(SHAPES.pairK[1])); X("dollars:30"); X("live:1.2")
  X(cards(SHAPES.hiA[1])); X("dollars:20"); X("live:1")
  X(cards(SHAPES.twopair[1])); X("dollars:9"); X("live:1.2.3.4.5")
  X(cards(SHAPES.hiA[1])); X("dollars:0"); X("play:1")
  X("cash"); X("endshop")
end)
-- The Flint halves the CAPPED base chips (state_events.lua:641-646), not the cap of the halved value
sc("rich_t_flint", "bl_flint", "CRRICH04", function()
  skip_two_blinds()
  X("select"); X("hands:12")
  for _, m in ipairs({ 100, 8, 3, 1, 0, 20 }) do
    X(cards(SHAPES.pairK[1])); X("dollars:" .. m); X("live:1.2")
    X(cards(SHAPES.fullJ[1])); X("dollars:" .. m); X("live:1.2.3.4.5")
  end
  X(cards(SHAPES.pairK[1])); X("play:1.2"); X("cash"); X("endshop")
end)
-- Bull reads the money (plus the payouts of the hand so far: Gold seals pay inside the play); the cap uses the money the
-- scoring STARTS with. Banner, Odd Todd and Scary Face (individual chips), a foil joker (edition chips)
sc("rich_t_jokers", nil, "CRRICH05", function()
  X("joker:j_bull"); X("joker:j_scary_face"); X("joker:j_banner"); X("joker:j_odd_todd"); X("joker:j_joker@foil")
  X("select"); X("hands:12")
  for _, m in ipairs({ 100, 30, 9, 2, -3, 500 }) do
    X(cards(SHAPES.faces3[1])); X("dollars:" .. m); X("live:1.2.3")
    X(cards(SHAPES.goldplay[1])); X("dollars:" .. m); X("live:1.2.3.4.5")
    X(cards(SHAPES.flushenh[1])); X("dollars:" .. m); X("live:1.2.3.4.5")
  end
  X("play:1.2")
  X("cash"); X("endshop")
end)
sc("rich_t_jokers2", nil, "CRRICH06", function()
  X("joker:j_stuntman"); X("joker:j_blue_joker"); X("joker:j_hiker"); X("joker:j_walkie_talkie"); X("joker:j_scholar")
  X("select"); X("hands:12")
  for _, m in ipairs({ 100, 40, 11, 4, 0 }) do
    X(cards(SHAPES.pairT4[1])); X("dollars:" .. m); X("live:1.2")
    X(cards(SHAPES.trips8[1])); X("dollars:" .. m); X("live:1.2.3.4.5")
    X(cards(SHAPES.redseals[1])); X("dollars:" .. m); X("live:1.2.3.4")
  end
  X("play:1.2")
  X("cash"); X("endshop")
end)
-- a rejected hand (The Psychic) scores 0 whatever the money
sc("rich_t_psychic", "bl_psychic", "CRRICH07", function()
  skip_two_blinds()
  X("select"); X("hands:12")
  X(cards(SHAPES.pairK[1])); X("dollars:100"); X("live:1.2")
  X(cards(SHAPES.flushenh[1])); X("dollars:100"); X("live:1.2.3.4.5")
  X(cards(SHAPES.flushenh[1])); X("dollars:15"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
end)
-- negative money (Credit Card) caps at 0
sc("rich_t_credit", nil, "CRRICH08", function()
  X("joker:j_credit_card"); X("select"); X("hands:12")
  for _, m in ipairs({ -10, -2, 0, 3, 100 }) do
    X(cards(SHAPES.straight[1])); X("dollars:" .. m); X("live:1.2.3.4.5")
  end
  X("play:1.2"); X("cash"); X("endshop")
end)

for k = 2, 4 do
  for _, short in ipairs({ "rich", "xray", "luxury", "double_nothing" }) do
    local style = { rounds = 12, buys = 2, packs = (k == 3) and "alt" or "all", rerolls = true, discard = true, lives = 1,
      skip = true, consumables = true, sells = 4 }
    if short == "rich" then style.sells = 3 end
    sc(short .. "_r" .. k, nil, CH_RUN_SEEDS[k], function() CH_RUN(style) end)
  end
end

----------------------------------------------------------------------------
-- X-ray Vision: a second roll for every card drawn deck -> hand
----------------------------------------------------------------------------
local function xray_round()
  X("select"); X("live:1.2"); X("discard:1.2.3"); X("live:1.2"); X("discard:1.2"); X("play:1.2.3")
end
sc("xray_t_plain", nil, "CRXRY001", function() xray_round(); X("cash"); X("endshop"); xray_round(); X("cash"); X("endshop") end)
-- The Wheel rolls first ('wheel': 1/7 per card, scaled by probabilities.normal), X-ray after it
sc("xray_t_wheel", "bl_wheel", "CRXRY002", function()
  skip_two_blinds(); xray_round(); X("cash"); X("endshop")
end)
sc("xray_t_wheel_oops", "bl_wheel", "CRXRY003", function()
  skip_two_blinds(); X("joker:j_oops"); xray_round(); X("cash"); X("endshop")
end)
sc("xray_t_house", "bl_house", "CRXRY004", function() skip_two_blinds(); xray_round(); X("cash"); X("endshop") end)
sc("xray_t_mark", "bl_mark", "CRXRY005", function() skip_two_blinds(); xray_round(); X("cash"); X("endshop") end)
sc("xray_t_fish", "bl_fish", "CRXRY006", function() skip_two_blinds(); xray_round(); X("cash"); X("endshop") end)
-- House disabled mid-round (Luchador): every face-down card turns up, the later draws still roll X-ray
sc("xray_t_luchador", "bl_house", "CRXRY007", function()
  skip_two_blinds(); X("joker:j_luchador"); X("select"); X("live:1.2"); X("sellj:0"); X("live:1.2"); X("discard:1.2.3"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
-- The Manacle: Chicot disables it at the blind start (the explicit draw of one card after the shuffle), Luchador mid-round (two draws)
sc("xray_t_manacle_chicot", "bl_manacle", "CRXRY008", function()
  skip_two_blinds(); X("joker:j_chicot"); X("select"); X("live:1.2"); X("discard:1.2.3"); X("play:1.2.3"); X("cash"); X("endshop")
end)
sc("xray_t_manacle_luchador", "bl_manacle", "CRXRY009", function()
  skip_two_blinds(); X("joker:j_luchador"); X("select"); X("live:1.2"); X("sellj:0"); X("live:1.2"); X("discard:1.2.3"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
-- a hand-size growth draws through `draw_card` (selling Stuntman: +2; Juggle tags)
sc("xray_t_growth", nil, "CRXRY010", function()
  X("joker:j_stuntman"); X("tags:tag_juggle,tag_juggle"); X("skip"); X("skip"); X("select"); X("live:1.2"); X("sellj:0"); X("live:1.2")
  X("discard:1.2.3"); X("play:1.2.3"); X("cash"); X("endshop")
end)
-- cards created straight into the hand roll nothing: Familiar / Incantation, DNA, Certificate
sc("xray_t_created", nil, "CRXRY011", function()
  X("joker:j_dna"); X("joker:j_certificate"); X("cons:c_familiar"); X("cons:c_incantation")
  X("select"); X("use:0"); X("use:0"); X("live:1"); X("live:1.2"); X("discard:1.2.3"); X("play:1.2.3")
  X("cash"); X("endshop")
end)
-- Arcana / Spectral packs deal the hand at the blind select (tags) and in the shop
sc("xray_t_tagpack", nil, "CRXRY012", function()
  X("tags:tag_charm,tag_ethereal"); X("skip"); pack_if_open(); X("skip"); pack_if_open()
  X("select"); X("live:1.2"); X("play:1.2.3"); X("cash"); X("endshop")
end)
for k, seed in ipairs({ "CRXRS001", "CRXRS002", "CRXRS003", "CRXRS004" }) do
  sc("xray_t_shoppack" .. k, nil, seed, function()
    for _ = 1, 3 do
      X("select"); X("play:1.2"); X("cash"); X("dollars:60")
      for pi = 0, 1 do
        local p = G.shop_booster and G.shop_booster.cards[pi + 1]
        if p and (pack_kind(p) == "Arcana" or pack_kind(p) == "Spectral") then X("buypack:" .. pi); pack_if_open() end
      end
      X("endshop")
    end
  end)
end
sc("xray_t_serpent", "bl_serpent", "CRXRY014", function()
  skip_two_blinds(); X("select"); X("live:1.2"); X("discard:1.2.3"); X("live:1.2"); X("play:1.2.3"); X("cash"); X("endshop")
end)
-- the Hanged Man empties a two-card hand: the redraw rolls
sc("xray_t_hanged", nil, "CRXRY015", function()
  X("cons:c_hanged_man"); X("cons:c_hanged_man"); X("select"); X("use:0:1.2"); X("live:1.2"); X("play:1.2.3"); X("cash"); X("endshop")
end)
sc("xray_t_bell", "bl_final_bell", "CRXRY016", function()
  skip_two_blinds(); X("select"); X("live:1.2"); X("discard:1.2.3"); X("play:1.2.3"); X("cash"); X("endshop")
end)

----------------------------------------------------------------------------
-- Double or Nothing: the cards of every scoring hand are debuffed for good
----------------------------------------------------------------------------
local function debuffed_positions(n, want)
  local out = {}
  for i, c in ipairs(G.hand.cards) do
    if (c.debuff and true or false) == want and #out < n then out[#out + 1] = i end
  end
  return out
end
-- marks: three hands, a Stone card that does not score, a discard, then the marked cards come back
sc("double_nothing_t_mark", nil, "CRDON001", function()
  X("select"); X(cards(SHAPES.pairK[1])); X("live:1.2"); X(cards(SHAPES.twopair[1])); X("live:1.2.3.4.5")
  X(cards(SHAPES.mixedenh[1])); X("live:1.2.3.4"); X("discard:1.2.3"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
  X("select"); X("live:1.2"); X("play:1.2.3"); X("cash"); X("endshop")
end)
sc("double_nothing_t_splash", nil, "CRDON002", function()
  X("joker:j_splash"); X("select"); X(cards(SHAPES.pairK[1])); X("live:1.2.3.4.5"); X("play:1.2.3.4"); X("cash"); X("endshop")
  X("select"); X("live:1.2.3"); X("play:1.2.3")
end)
-- a hand rejected by a boss (The Psychic: fewer than five cards) still marks its scoring cards
sc("double_nothing_t_psychic", "bl_psychic", "CRDON003", function()
  skip_two_blinds(); X("select"); X(cards(SHAPES.pairK[1])); X("live:1.2"); X(cards(SHAPES.twopair[1])); X("live:1.2.3.4.5")
  X("play:1.2.3.4.5"); X("cash"); X("endshop")
end)
-- the cure: set_ability (the enhancement Tarots) drops the mark, set_base / change_suit (Strength, the suit Tarots, Sigil,
-- Ouija) keep it, Death copies the right card's state onto the left one
local function round_one_then(consumables, body)
  return function()
    for _, k in ipairs(consumables) do X("cons:" .. k) end
    X("select"); X("live:1.2.3.4.5"); X("live:1.2.3.4.5"); X("live:1.2.3.4.5"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select"); body(); X("play:1.2.3"); X("cash"); X("endshop")
  end
end
sc("double_nothing_t_cure", nil, "CRDON004", round_one_then({ "c_magician", "c_strength" }, function()
  local d = debuffed_positions(2, true)
  if #d >= 1 then X("use:0:" .. d[1]) end                              -- Magician: set_ability(m_lucky): cured
  d = debuffed_positions(2, true)
  if #d >= 1 then X("use:0:" .. d[1]) end                              -- Strength: set_base: still debuffed
  X("live:1.2")
end))
sc("double_nothing_t_cure2", nil, "CRDON005", round_one_then({ "c_empress", "c_star", "c_hermit" }, function()
  local d = debuffed_positions(2, true)
  if #d >= 2 then X("use:0:" .. d[1] .. "." .. d[2]) end               -- Empress: two cards cured
  d = debuffed_positions(2, true)
  if #d >= 1 then X("use:0:" .. d[1]) end                              -- The Star: suit change: still debuffed
  X("live:1.2")
end))
sc("double_nothing_t_death", nil, "CRDON006", round_one_then({ "c_death", "c_death" }, function()
  local bad, good = debuffed_positions(2, true), debuffed_positions(2, false)
  -- Death: the LEFT card becomes the RIGHT one
  if #bad >= 1 and #good >= 1 then
    local g, b = good[1], bad[1]
    X("use:0:" .. math.min(g, b) .. "." .. math.max(g, b))
  end
  bad = debuffed_positions(2, true); good = debuffed_positions(2, false)
  if #bad >= 1 and #good >= 1 then
    local g, b = good[1], bad[1]
    X("use:0:" .. math.min(g, b) .. "." .. math.max(g, b))
  end
  X("live:1.2")
end))
sc("double_nothing_t_sigil", nil, "CRDON007", round_one_then({ "c_sigil", "c_ouija" }, function()
  X("use:0"); X("use:0"); X("live:1.2")
end))
-- copies keep the mark: DNA (the first played card of a round, copied into the hand), Cryptid (two copies of a card)
sc("double_nothing_t_dna", nil, "CRDON008", function()
  X("select"); X("live:1.2.3.4.5"); X("live:1.2.3.4.5"); X("live:1.2.3.4.5"); X("play:1.2.3.4.5"); X("cash")
  X("joker:j_dna"); X("endshop"); X("select")
  local d = debuffed_positions(1, true)
  if #d >= 1 then X("play:" .. d[1]) else X("play:1") end
  X("cash"); X("endshop")
end)
sc("double_nothing_t_cryptid", nil, "CRDON009", round_one_then({ "c_cryptid" }, function()
  local d = debuffed_positions(1, true)
  if #d >= 1 then X("use:0:" .. d[1]) end
  X("live:1.2")
end))
-- a boss that debuffs by suit / face / the cards played this ante, and the mark: Luchador disables the boss, the marked cards
-- stay debuffed (Blind:debuff_card's `set_debuff(false)` is undone by the next frame)
for k, boss in ipairs({ "bl_goad", "bl_head", "bl_pillar", "bl_plant", "bl_window", "bl_club" }) do
  sc("double_nothing_t_boss" .. k, boss, "CRDOB00" .. k, function()
    X("select"); X("live:1.2.3.4.5"); X("live:1.2.3.4.5"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("select"); X("live:1.2.3.4.5"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
    X("joker:j_luchador"); X("select"); X("live:1.2.3.4.5"); X("sellj:0"); X("live:1.2.3.4.5"); X("discard:1.2.3"); X("play:1.2.3.4.5")
    X("cash"); X("endshop")
  end)
end
-- Vampire and Midas Mask skip debuffed cards (they never cure)
sc("double_nothing_t_vampire", nil, "CRDON010", function()
  X("joker:j_vampire"); X("joker:j_midas_mask"); X("select"); X(cards(SHAPES.flushenh[1])); X("live:1.2.3.4.5")
  X(cards(SHAPES.flushenh[1])); X("live:1.2.3.4.5"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
  X("select"); X("live:1.2.3.4.5"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
end)
-- Glass cards shatter marked; the rest come back debuffed
sc("double_nothing_t_glass", nil, "CRDON011", function()
  X("select"); X(cards(SHAPES.glassfaces[1])); X("live:1.2.3.4.5"); X("live:1.2.3.4.5"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
  X("select"); X("live:1.2.3.4.5"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
end)

-- `CH_LIST=1 luajit gen_challenge.lua` prints the scenario ids (challenge_regen.sh uses it)
end
if os.getenv("CH_LIST") then
  local ids = {}
  for k in pairs(CH_SCENARIOS) do ids[#ids + 1] = "x." .. k end
  table.sort(ids)
  io.write(table.concat(ids, "\n"), "\n")
  os.exit(0)
end
