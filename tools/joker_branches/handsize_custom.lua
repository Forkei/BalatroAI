-- HAND SIZE AT ZERO OR BELOW scenarios (the development log 29.24): CUSTOM table entries spliced into a
-- copy of gen_vectors.lua by handsize_regen.sh (seed prefix JBY -> HSZ; the observation gains a last field
-- `rhs=` = G.hand.config.real_card_limit, the signed hand size the game keeps behind card_limit =
-- max(0, real_card_limit), cardarea.lua:98-99). Names sorted: the seed of each entry is its index.
--
-- The hand size is moved by Stuntman (-2), Merry Andy (-1), Ouija (-1), Ectoplasm (-1, -2, ...), Turtle
-- Bean (+5, -1 a round), the Manacle (-1) and the Juggle tag (+3 for one blind); a negative-edition copy
-- buys the joker slots. Red deck: the hand size starts at 8.
  -- ===== HAND SIZE ADDITIONS =====
  -- (a) zero and below before the blind: select ends the run (draw_from_deck_to_hand, state_events.lua:356)
  hs_a_zero = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end
    X("select")
  end },
  hs_a_neg = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman") end
    X("select")
  end },
  hs_a_neg_merry = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end
    X("joker:j_merry_andy")
    X("select")
  end },
  hs_a_one = { nil, function() -- hand size 2, then 1 by selling Juggler mid-round
    for _ = 1, 3 do X("joker:j_stuntman") end
    X("joker:j_merry_andy"); X("joker:j_juggler")
    X("select"); X("hands:9"); X("discards:9")
    X("live:1"); X("discard:1"); X("live:1"); X("sellj:4"); X("live:1"); X("live:1")
  end },
  -- (c) below zero and back above by selling
  hs_c_sell_back = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman") end
    X("sellj:0") -- -2 + 2 = 0: a clamp at 0 would say 2
    X("sellj:0") -- 2
    X("select"); X("live:1"); X("discard:1"); X("live:1"); X("play:1.2"); X("cash"); X("endshop")
    X("select"); X("live:1.2"); X("play:1.2"); X("cash")
  end },
  hs_c_sell_zero_select = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman") end
    X("sellj:0") -- 0 (a clamp at 0 would say 2 and the blind would start)
    X("select")
  end },
  hs_c_deep = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman@negative") end
    X("joker:j_merry_andy@negative") -- 8 - 10 - 1 = -3
    X("sellj:5") -- -2
    X("sellj:0") -- 0
    X("sellj:0") -- 2
    X("select"); X("live:1"); X("live:1"); X("play:1.2"); X("cash")
  end },
  -- (b) reached MID-round with cards in hand: Ouija, then plays and discards until the hand is empty
  -- Ouija needs two cards in hand (card.lua:1565), so the three of them go before the first play
  hs_b_ouija = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman") -- 4
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0")  -- 3, four cards in hand
    X("live:1") -- 3 cards, no draw
    X("live:1") -- 2 cards, draw 1
    X("use:0")  -- 2, three cards in hand
    X("cons:c_ouija")
    X("use:0")  -- 1
    X("cons:c_ouija")
    X("use:0")  -- 0 with three cards in hand
    X("live:1") -- 2 cards, nothing drawn at a hand size of 0
    X("live:1") -- 1 card
    X("live:1") -- hand empty at a hand size of 0: GAME_OVER
  end },
  hs_b_win_at_zero = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 3
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9")
    X("use:0"); X("use:0") -- 1
    X("cons:c_ouija")
    X("use:0")             -- 0 with three cards in hand
    X("play:1.2.3")        -- the round is won: no draw, no game over
    X("cash"); X("endshop")
    X("select")            -- the next blind ends the run
  end },
  hs_b_discard = { nil, function()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 3
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select"); X("hands:9"); X("discards:9")
    X("use:0"); X("use:0")  -- 1, three cards in hand
    X("discard:1.2.3")      -- empty hand, limit 1: draws 1
    X("cons:c_ectoplasm")
    X("use:0")              -- 0 with one card in hand
    X("discard:1")          -- hand empty at a hand size of 0: GAME_OVER
  end },
  hs_b_ecto = { nil, function()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_ectoplasm"); X("cons:c_ectoplasm")
    X("select")
    X("use:0")  -- one joker turns negative, hand size 1
    X("live:1")
    X("use:0")  -- Ectoplasm costs 2 now: -1
    X("sellj:0") -- +2: 1, the hand has one card
    X("live:1")
    X("sellj:0") -- +2: 3 with a card in hand: draws 2
    X("play:1.2.3"); X("cash")
  end },
  hs_b_sell_mid = { nil, function()
    X("joker:j_juggler"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 8+1-6-1 = 2
    X("select")
    X("sellj:0") -- Juggler: 1 with two cards in hand
    X("live:1")
    X("sellj:3") -- Merry Andy: 2 with a card in hand (real > 1: draws 1)
    X("live:1.2"); X("play:1.2")
  end },
  hs_b_hanged_zero = { nil, function()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select")
    X("use:0"); X("use:0") -- 0 with two cards in hand
    X("cons:c_hanged_man")
    X("use:0:1.2") -- the hand is empty with cards in the deck, at a hand size of 0
  end },
  hs_b_hanged_two = { nil, function()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("cons:c_hanged_man")
    X("select")
    X("use:0:1.2") -- the hand is empty with cards in the deck, at a hand size of 2
    X("live:1")
  end },
  -- the Painted deck (+2 hand size, one joker slot fewer): ten cards, nothing special below the line
  hsdk_b_painted_1 = { nil, function()
    X("joker:j_stuntman@negative"); X("joker:j_stuntman@negative"); X("joker:j_stuntman@negative")
    X("joker:j_stuntman@negative"); X("joker:j_stuntman@negative") -- 10 - 10 = 0
    X("sellj:0") -- 2
    X("select"); X("live:1"); X("live:1.2")
  end },
  -- (d) The Manacle and its disabling
  hs_d_manacle_luchador = { "bl_manacle", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end
    X("joker:j_luchador") -- 2, Manacle 1
    X("select")
    X("live:1")
    X("sellj:3") -- disable: +1 -> 2, one explicit draw and one change_size draw
    X("live:1.2"); X("play:1.2"); X("cash")
  end },
  hs_d_manacle_one = { "bl_manacle", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end
    X("joker:j_merry_andy") -- 1, Manacle 0: GAME_OVER
    X("select")
  end },
  hs_d_manacle_disable_low = { "bl_manacle", function()
    skip_two_blinds()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy"); X("joker:j_luchador") -- 3, Manacle 2
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select")
    X("use:0"); X("use:0") -- 0 with two cards in hand
    X("sellj:3")           -- disable: 1: the explicit draw only (change_size draws only above 1)
    X("live:1")
    X("sellj:2")           -- Merry Andy: 2, a card in hand: draws 1
    X("live:1.2"); X("play:1.2")
  end },
  hs_d_manacle_neg = { "bl_manacle", function()
    skip_two_blinds()
    for _ = 1, 4 do X("joker:j_stuntman") end -- 0, the Manacle makes -1: GAME_OVER
    X("select")
  end },
  hs_d_manacle_back = { "bl_manacle", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2, Manacle 1; defeating it gives the slot back
    X("select"); X("live:1"); X("play:1"); X("cash")
    X("endshop"); X("sellj:0")
  end },
  -- (e) Arcana and Spectral packs opened at a hand size of zero or less (free packs from tags)
  hs_e_arcana_two = { nil, function()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("tags:tag_charm,tag_ethereal"); X("skip")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("skip")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("select"); X("live:1")
  end },
  hs_e_arcana_zero = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end -- 0
    X("tags:tag_charm,tag_ethereal"); X("skip")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("skip")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("select")
  end },
  hs_e_arcana_neg = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman") end -- -2
    X("tags:tag_charm,tag_ethereal"); X("skip")
    X("skippack")
    X("skip")
    X("skippack")
    X("sellj:0")
    X("sellj:0") -- 2
    X("select"); X("live:1")
  end },
  hs_e_spectral_zero = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end -- 0
    X("tags:tag_ethereal,tag_charm"); X("skip")
    for i = 0, 4 do X("pick:" .. i .. ":1.2"); X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("skip")
    for i = 0, 4 do X("pick:" .. i .. ":1"); X("pick:" .. i) end
    if in_pack() then X("skippack") end
    X("select")
  end },
  -- (f) Turtle Bean running out (card.lua:2904-2930) and sold around zero
  hs_f_bean_eaten = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end
    X("joker:j_turtle_bean") -- 5, one less every round, eaten at its last point: 0
    for _ = 1, 5 do X("select"); X("play:1"); X("cash"); X("dollars:20"); X("endshop") end
    X("select") -- GAME_OVER
  end },
  hs_f_bean_sold = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end
    X("joker:j_turtle_bean")
    for _ = 1, 4 do X("select"); X("play:1"); X("cash"); X("dollars:20"); X("endshop") end -- bean at 1, real 1
    X("select"); X("sellj:4") -- sold with a card in hand: 0
    X("live:1")               -- hand empty at 0: GAME_OVER
  end },
  hs_f_bean_neg = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman") end
    X("joker:j_turtle_bean@negative") -- -2 + 5 = 3
    for _ = 1, 3 do X("select"); X("play:1"); X("cash"); X("dollars:20"); X("endshop") end -- 0
    X("sellj:5")  -- bean (2 left): -2
    X("sellj:0")  -- 0
    X("sellj:0")  -- 2
    X("select"); X("live:1"); X("play:1.2")
  end },
  -- (g) the Juggle tag's temporary +3 around zero
  hs_g_juggle_zero = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end -- 0
    X("tags:tag_juggle,tag_juggle"); X("skip")
    X("select")  -- 0 + 3: three cards
    X("live:1"); X("play:1.2.3"); X("cash"); X("endshop")
    X("select")  -- 0 again
  end },
  hs_g_juggle_neg = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman") end -- -2
    X("tags:tag_juggle,tag_juggle"); X("skip")
    X("select")  -- -2 + 3 = 1
    X("live:1"); X("play:1"); X("cash"); X("endshop")
    X("sellj:0"); X("sellj:0")
    X("select"); X("live:1"); X("play:1.2")
  end },
  hs_g_juggle_two = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman@negative") end
    X("joker:j_merry_andy@negative") -- -3
    X("tags:tag_juggle,tag_juggle"); X("skip"); X("skip")
    X("select")  -- -3 + 6 = 3 on the boss blind
    X("live:1"); X("play:1.2.3")
  end },
  hs_g_juggle_short = { nil, function()
    for _ = 1, 5 do X("joker:j_stuntman@negative") end
    X("joker:j_merry_andy@negative"); X("joker:j_merry_andy@negative") -- -4
    X("tags:tag_juggle,tag_juggle"); X("skip")
    X("select")  -- -4 + 3 = -1: still zero, GAME_OVER
  end },
  -- (h) The Serpent draws 3 whatever the hand size says, but the empty-hand check comes first
  hs_h_serpent = { "bl_serpent", function()
    skip_two_blinds()
    X("joker:j_stuntman"); X("joker:j_stuntman"); X("joker:j_merry_andy") -- 3
    X("cons:c_ouija"); X("cons:c_ouija")
    X("select")
    X("use:0"); X("use:0")  -- 1
    X("cons:c_ouija")
    X("use:0")              -- 0 with three cards
    X("live:1")             -- hand 2, limit 0: The Serpent still draws 3
    X("live:1.2.3.4.5")     -- hand empty at 0: GAME_OVER before The Serpent's rule
  end },
  hs_h_serpent_first = { "bl_serpent", function()
    skip_two_blinds()
    for _ = 1, 3 do X("joker:j_stuntman") end -- 2
    X("select"); X("live:1"); X("discard:1.2"); X("live:1")
  end },
  -- Other cases of the Lua table: Troubadour / Paint Brush style growth, Mr. Bones never sees the game over
  hs_k_bones = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end
    X("joker:j_mr_bones")
    X("select")
  end },
  hs_k_troubadour = { nil, function()
    for _ = 1, 4 do X("joker:j_stuntman") end
    X("joker:j_troubadour") -- 2, one hand fewer
    X("select"); X("live:1"); X("play:1.2")
  end },
