-- ADVERSARIAL REVIEW scenarios for the hand size at zero or below (the development log 29.24, "Review"):
-- CUSTOM table entries spliced into a copy of gen_vectors.lua by handsize_review_regen.sh (seed prefix JBY ->
-- HSR; the observation gains `rhs=` = G.hand.config.real_card_limit). Names sorted: the seed of each entry is
-- its index. The engineer's own 35 scenarios are in handsize_custom.lua (a separate fixture); these aim at
-- breaking the fix: crossings of zero several times, bosses that touch draws or the hand, held-in-hand
-- effects, a hand emptied by a consumable (Immolate, The Hanged Man) at a positive and at a zero limit, a
-- last hand at a negative size with and without Mr. Bones, packs opened from the shop, a joker destroyed in
-- the setting_blind pass (Ceremonial Dagger) just before the first deal, Chicot disabling The Manacle at the
-- blind's start, Crimson Heart switching hand-size jokers on and off.
  -- ===== HAND SIZE REVIEW ADDITIONS =====
  -- several crossings of zero in ONE round: down by Ouija / Ectoplasm, up by selling and buying
  hs_r_cross_round = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman") -- 4
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0"); X("use:0")   -- 2, four cards in hand
    X("live:1")              -- 3 cards, limit 2: no draw
    X("cons:c_ectoplasm"); X("cons:c_ouija")
    X("use:0")               -- ectoplasm: 1
    X("use:0")               -- ouija: 0, three cards in hand
    X("cons:c_ectoplasm")
    X("use:0")               -- ectoplasm costs 2 now: -2 with three cards in hand
    X("live:1")              -- 2 cards, nothing drawn
    X("sellj:0")             -- Stuntman: 0
    X("sellj:0")             -- Stuntman: 2, hand non-empty, real > 1: draws 2
    X("live:1")              -- over the limit: no draw
    X("discard:1.2.3")       -- hand of 1, limit 2: draws 1
    X("cons:c_ouija"); X("cons:c_ouija")
    X("use:0")               -- 1
    X("use:0")               -- 0 with two cards
    X("live:1")              -- 1 card
    X("live:1")              -- empty at 0: GAME_OVER
  end },
  -- a hand size of -1 with cards in hand, then +2 (1: no growth draw), +1 (2: growth draw of 1)
  hs_r_cross_growth = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0"); X("use:0")   -- 0, two cards in hand
    X("cons:c_ouija")
    X("use:0")               -- -1, two cards in hand
    X("sellj:0")             -- Stuntman: 1, real not > 1: no draw
    X("live:1")              -- one card left: limit 1: no draw (space 0)
    X("joker:j_juggler")     -- 2: real > 1, a card in hand: draws 1
    X("live:1")              -- hand 1 card
    X("joker:j_juggler")     -- 3: draws 1
    X("discard:1.2")
    X("live:1.2")
  end },
  -- shop trips: zero in the shop is harmless, the blind is what ends the run
  hs_r_cross_shop = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash")
    X("joker:j_stuntman")    -- 0 in the shop
    X("sellj:0")             -- 2
    X("joker:j_merry_andy")  -- 1
    X("sellj:2")             -- 2
    X("endshop"); X("select"); X("play:1"); X("cash")
    X("joker:j_stuntman"); X("joker:j_stuntman") -- -1
    X("endshop"); X("select") -- GAME_OVER
  end },
  hs_r_cross_shop_back = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash")
    X("joker:j_stuntman")    -- 0
    X("endshop")
    X("sellj:0")             -- 2 at the blind select
    X("select"); X("live:1"); X("play:1.2"); X("cash")
    X("joker:j_stuntman"); X("joker:j_merry_andy") -- -1
    X("sellj:0")             -- 1
    X("endshop"); X("select"); X("play:1"); X("cash")
  end },
  -- The Hook at hand sizes 0 and 3: the hook empties the hand at a limit of 0 (game over after the play)
  hs_r_hook_zero = { "bl_hook", function()
    skip_two_blinds()
    X("joker:j_stuntman"); X("joker:j_stuntman") -- 4
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0"); X("use:0")   -- 2, four cards in hand
    X("cons:c_ouija"); X("cons:c_ouija")
    X("use:0"); X("use:0")   -- 0, four cards in hand
    X("live:1")              -- the Hook discards two of the three left: one card, limit 0
    X("live:1")              -- empty at 0: GAME_OVER
  end },
  hs_r_hook_empties = { "bl_hook", function()
    skip_two_blinds()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 3
    X("select"); X("hands:9"); X("discards:9")
    X("live:1")              -- the Hook discards the two others: an empty hand at limit 3: draws 3
    X("live:1.2")
    X("live:1.2.3")
    X("discard:1")
  end },
  hs_r_serpent_discard = { "bl_serpent", function()
    skip_two_blinds()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 3
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0"); X("use:0")   -- 1, three cards
    X("cons:c_ouija")
    X("use:0")               -- 0, three cards
    X("discard:1")           -- The Serpent draws 3 although the limit is 0: five cards
    X("discard:1.2.3.4.5")   -- an empty hand at 0: GAME_OVER before The Serpent's rule
  end },
  -- face-down and drawn_to_hand bosses with a hand emptied by The Hanged Man at hand size 2 (a redraw)
  hs_r_redraw_wheel = { "bl_wheel", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_hanged_man"); X("cons:c_hanged_man")
    X("select")
    X("use:0:1.2")
    X("live:1"); X("discard:1")
    X("use:0:1.2")
    X("live:1")
  end },
  hs_r_redraw_house = { "bl_house", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_hanged_man")
    X("select")
    X("use:0:1.2")
    X("live:1"); X("live:1")
  end },
  hs_r_redraw_mark = { "bl_mark", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_hanged_man")
    X("select")
    X("use:0:1.2")
    X("live:1"); X("live:1")
  end },
  hs_r_redraw_fish = { "bl_fish", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_hanged_man"); X("cons:c_hanged_man")
    X("select")
    X("live:1")
    X("use:0:1.2")
    X("live:1"); X("live:1")
  end },
  hs_r_redraw_bell = { "bl_final_bell", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_hanged_man"); X("cons:c_hanged_man")
    X("select")
    X("use:0:1.2")
    X("live:1"); X("use:0:1.2")
    X("live:1")
  end },
  hs_r_redraw_crimson = { "bl_final_heart", function()
    skip_two_blinds()
    X("joker:j_juggler"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 8+1-4-1 = 4
    X("cons:c_hanged_man"); X("cons:c_hanged_man")
    X("select")
    X("live:1"); X("use:0:1.2.3.4"); X("live:1"); X("use:0:1.2.3.4"); X("live:1")
  end },
  hs_r_redraw_cert = { nil, function() -- first_hand_drawn runs again on the redraw of a first hand
    X("joker:j_certificate"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman")
    X("cons:c_hanged_man")
    X("select")
    X("use:0:1.2")
    X("live:1")
  end },
  hs_r_redraw_plain = { nil, function() -- the same at the full hand of 8 (nothing to do with the new limit)
    X("cons:c_hanged_man")
    X("select")
    X("use:0:1.2.3.4.5")
    X("live:1")
  end },
  -- Immolate (destroys up to five cards of the hand): the hand empties with cards in the deck
  hs_r_immolate_redraw = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 1
    X("cons:c_immolate")
    X("select")
    X("use:0")               -- the single card is destroyed: the hand is dealt again
    X("live:1")
  end },
  hs_r_immolate_two = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("cons:c_immolate")
    X("select")
    X("use:0")
    X("live:1")
  end },
  hs_r_immolate_zero = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select")
    X("use:0"); X("use:0")   -- 0 with two cards in hand
    X("cons:c_immolate")
    X("use:0")               -- both cards destroyed, cards in the deck, limit 0: GAME_OVER
  end },
  -- a last hand at a negative size, with Mr. Bones saving it and without
  hs_r_lasthand_bones = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_mr_bones") -- 4
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:1")
    X("use:0"); X("use:0")   -- 2, four cards in hand
    X("craft:1=H_K,2=S_K,3=D_5,4=C_2"); X("blind:200"); X("try:1.2") -- saved: Mr. Bones goes
    X("cash"); X("endshop")
    X("select"); X("hands:1") -- limit 2: plays
    X("craft:1=H_K,2=S_K,3=D_5,4=C_2"); X("blind:100000"); X("try:1.2") -- lost
  end },
  hs_r_lasthand_neg = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman")
    X("joker:j_merry_andy") -- -1 -> select would end the run: sell one first
    X("sellj:0")            -- 1
    X("cons:c_ouija")
    X("select"); X("hands:1")
    X("craft:1=H_K"); X("blind:100000"); X("try:1") -- the last hand, a hand of one card, limit 1 / lost
  end },
  hs_r_lasthand_zero_win = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:1")
    X("use:0"); X("use:0")   -- 0, two cards
    X("play:1.2")            -- the last hand wins the round at zero: no GAME_OVER
    X("cash"); X("endshop")
    X("select")              -- 0: GAME_OVER
  end },
  -- held-in-hand effects over the limit (Baron, steel cards)
  hs_r_held_zero = { nil, function()
    X("joker:j_baron"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0"); X("use:0")   -- 0
    X("craft:1=H_K/m_steel,2=S_K/m_steel")
    X("live:1")              -- scores with the held king: nothing is drawn
    X("live:1")              -- empty: GAME_OVER
  end },
  -- Ceremonial Dagger destroys the Stuntman on its right in the setting_blind pass: the limit rises just
  -- before the first deal (an event-order question)
  hs_r_dagger_stuntman = { nil, function()
    X("joker:j_ceremonial")
    for _ = 1, 4 do X("joker:j_stuntman") end -- 0 -> 2 once the dagger has eaten one
    X("select"); X("live:1"); X("live:1")
  end },
  hs_r_dagger_negative = { nil, function()
    X("joker:j_ceremonial")
    for _ = 1, 5 do X("joker:j_stuntman@negative") end -- -2 -> 0 after the dagger: still zero
    X("select")
  end },
  hs_r_dagger_merry = { nil, function() -- the opposite: Merry Andy eaten gives +1
    X("joker:j_ceremonial"); X("joker:j_merry_andy")
    for _ = 1, 3 do X("joker:j_stuntman") end -- 8 - 6 - 1 = 1 ... + 1 = 2
    X("select"); X("live:1"); X("live:1")
  end },
  -- Riff-raff creates Common jokers (Juggler among them) in the same pass
  hs_r_riffraff_zero = { nil, function()
    X("joker:j_riff_raff")
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 0
    X("select")
  end },
  -- The Manacle: disabled while the limit is -1 (cards in hand over it), and Chicot at the blind's start
  hs_r_manacle_disable_neg = { "bl_manacle", function()
    skip_two_blinds()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy"); X("joker:j_luchador") -- 3, Manacle 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0"); X("use:0")   -- 0
    X("cons:c_ouija")
    X("use:0")               -- -1, two cards
    X("sellj:3")             -- disable: the explicit draw only (limit before = 0, hand not empty), -1 -> 0
    X("live:1")
    X("sellj:2")             -- Merry Andy: 1, nothing grows
    X("live:1")
  end },
  hs_r_manacle_chicot_a = { "bl_manacle", function() -- Chicot disables it before the first deal: 2 -> 1 -> 2
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end
    X("joker:j_chicot")
    X("select"); X("live:1"); X("live:1")
  end },
  hs_r_manacle_chicot_b = { "bl_manacle", function() -- 1 -> 0 -> 1: the Lua's order decides what is dealt
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end
    X("joker:j_merry_andy"); X("joker:j_chicot")
    X("select"); X("live:1"); X("live:1")
  end },
  hs_r_manacle_chicot_c = { "bl_manacle", function() -- 0 -> -1 -> 0
    skip_two_blinds()
    for _ = 1, 4 do X("joker:j_stuntman") end
    X("joker:j_chicot")
    X("select")
  end },
  -- Crimson Heart debuffs and re-enables hand-size jokers every hand
  hs_r_crimson_stuntman = { "bl_final_heart", function()
    skip_two_blinds()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("hands:9"); X("discards:9")
    X("live:1"); X("live:1"); X("live:1"); X("live:1")
  end },
  hs_r_crimson_mixed = { "bl_final_heart", function()
    skip_two_blinds()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy"); X("joker:j_juggler") -- 4
    X("select"); X("hands:9"); X("discards:9")
    X("live:1"); X("live:1"); X("live:1"); X("discard:1.2"); X("live:1"); X("live:1")
  end },
  -- Juggle tag with The Manacle, around zero
  hs_r_juggle_manacle = { "bl_manacle", function()
    for _ = 1, 4 do X("joker:j_stuntman") end -- 0
    X("tags:tag_juggle,tag_juggle"); X("skip"); X("skip")
    X("select")  -- +6 -1 = 5
    X("live:1"); X("play:1.2.3.4.5"); X("cash"); X("endshop")
  end },
  hs_r_juggle_manacle_one = { "bl_manacle", function()
    for _ = 1, 4 do X("joker:j_stuntman") end -- 0
    X("tags:tag_juggle,tag_juggle"); X("skip")
    X("select")  -- the first tag only
    X("select")  -- the boss: 0 + 3 - 1 = 2... after the Big blind's play
  end },
  -- packs bought in the shop (the second one: random kinds) at a hand size of zero, -2 and one
  hs_r_shoppack_zero = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("joker:j_stuntman") -- 0
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop"); X("sellj:0"); X("select"); X("live:1")
  end },
  hs_r_shoppack_zero_b = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("joker:j_stuntman") -- 0
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop"); X("sellj:0"); X("select"); X("live:1")
  end },
  hs_r_shoppack_zero_c = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("joker:j_stuntman") -- 0
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop"); X("sellj:0"); X("select"); X("live:1")
  end },
  hs_r_shoppack_zero_d = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("joker:j_stuntman") -- 0
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop"); X("sellj:0"); X("select"); X("live:1")
  end },
  hs_r_shoppack_neg = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("joker:j_stuntman"); X("joker:j_stuntman") -- -2
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop")
  end },
  hs_r_shoppack_neg_b = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("joker:j_stuntman"); X("joker:j_stuntman") -- -2
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop")
  end },
  hs_r_shoppack_neg_c = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("joker:j_stuntman"); X("joker:j_stuntman") -- -2
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop")
  end },
  hs_r_shoppack_one = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("sellj:2"); X("joker:j_merry_andy") -- 1
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop"); X("select"); X("live:1")
  end },
  hs_r_shoppack_one_b = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("sellj:2"); X("joker:j_merry_andy") -- 1
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop"); X("select"); X("live:1")
  end },
  hs_r_shoppack_one_c = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman") -- 2
    X("select"); X("play:1"); X("cash"); X("endshop")
    X("select"); X("play:1"); X("cash"); X("dollars:100") -- the second shop: the first one always sells a Buffoon Pack
    X("sellj:2"); X("joker:j_merry_andy") -- 1
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("buypack:0")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("endshop"); X("select"); X("live:1")
  end },
  -- a pack opened from a tag with a hand of one card; the pick destroys it (The Hanged Man) or not
  hs_r_tagpack_one = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 1
    X("tags:tag_charm,tag_ethereal"); X("skip")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("skip")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("select"); X("live:1")
  end },
  -- the deck runs out: a hand AND a deck that are empty end the round (game.lua:3056), a draw at a hand size of
  -- zero with an empty hand ends the run first
  hs_r_deckout_red = { nil, function()
    X("select"); X("hands:99"); X("discards:99")
    for _ = 1, 18 do X("discard:1.2.3.4.5") end
    X("discard:1.2"); X("discard:1"); X("discard:1")
  end },
  hs_r_deckout_two = { nil, function()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("select"); X("hands:99"); X("discards:99")
    for _ = 1, 30 do X("discard:1.2") end
  end },
  hs_r_deckout_zero = { nil, function()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:99"); X("discards:99")
    for _ = 1, 12 do X("discard:1.2") end
    X("use:0"); X("use:0") -- 0 with two cards in hand and a smaller deck
    X("discard:1"); X("discard:1")
  end },
  -- Painted deck (10 cards), the zero reached by Ouija
  hsdk_b_painted_2 = { nil, function()
    X("joker:j_stuntman@negative"); X("joker:j_stuntman@negative"); X("joker:j_stuntman@negative")
    X("joker:j_stuntman@negative") -- 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0"); X("use:0")   -- 0, two cards
    X("live:1"); X("live:1")
  end },
  hsdk_b_abandoned_1 = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end
    X("select")
  end },
  hsdk_b_abandoned_2 = { nil, function() -- 40 cards: the deck empties after 19 hands of two
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("select"); X("hands:99"); X("discards:99")
    for _ = 1, 24 do X("live:1.2") end
  end },
  hsdk_b_black_1 = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman")
    X("select"); X("hands:9"); X("live:1"); X("live:1")
  end },
