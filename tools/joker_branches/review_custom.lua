-- REVIEW scenarios (adversarial reviewer of the integrated fidelity branch): CUSTOM table entries,
-- spliced into a copy of gen_vectors.lua by review_regen.sh (seed prefix JBY -> QZY so the
-- shipped matrix seeds stay untouched). Names sorted: the seed of each entry is its index.
  -- ===== REVIEW ADDITIONS =====
  rv_plant_pareidolia = { "bl_plant", function()
    X("joker:j_pareidolia"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); X("sellj:0"); shape("pairK"); shape("flushenh", true); X("cash")
  end },
  rv_club_smeared = { "bl_club", function()
    X("joker:j_smeared"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=S_K,2=C_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2.3.4.5")
    X("sellj:0")
    X("craft:1=S_K,2=C_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2.3.4.5")
    shape("flushenh", true); X("cash")
  end },
  rv_head_smeared = { "bl_head", function()
    X("joker:j_smeared"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=D_K,2=H_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2.3.4.5")
    X("sellj:0")
    X("craft:1=D_K,2=H_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2.3.4.5")
    shape("flushenh", true); X("cash")
  end },
  rv_plant_riff = { "bl_plant", function()
    X("joker:j_riff_raff"); X("joker:j_riff_raff"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("flushenh"); shape("trips8", true); X("cash")
  end },
  rv_bp_matador_psychic = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_blueprint"); X("joker:j_bull"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("flushenh", true); X("cash")
  end },
  rv_matador_bp2 = { "bl_psychic", function()
    X("joker:j_blueprint"); X("joker:j_matador"); X("joker:j_brainstorm"); X("joker:j_bootstraps"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("flushenh", true); X("cash")
  end },
  rv_bull_first_matador = { "bl_flint", function()
    X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_matador"); X("joker:j_business"); X("joker:j_ticket"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("goldplay"); shape("faces3"); shape("flushenh", true); X("cash")
  end },
  rv_chicot_matador = { "bl_psychic", function()
    X("joker:j_chicot"); X("joker:j_matador"); X("joker:j_bull"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("flushenh", true); X("cash")
  end },
  rv_luchador_matador_flint = { "bl_flint", function()
    X("joker:j_luchador"); X("joker:j_matador"); X("joker:j_bull"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); X("sellj:0"); shape("pairK"); shape("flushenh", true); X("cash")
  end },
  rv_matador_ox = { "bl_ox", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_business"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("hiA"); shape("pairK"); shape("faces3"); shape("pairK"); shape("hiA"); shape("flushenh", true); X("cash")
  end },
  rv_matador_arm = { "bl_arm", function()
    X("joker:j_matador"); X("joker:j_bull"); X("cons:c_mercury"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("use:0"); shape("pairK"); shape("pairK"); shape("flushenh", true); X("cash")
  end },
  rv_matador_eye_mouth = { "bl_eye", function()
    X("joker:j_matador"); X("joker:j_bull"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("pairK"); shape("hiA"); shape("hiA"); shape("flushenh", true); X("cash")
  end },
  rv_matador_mouth = { "bl_mouth", function()
    X("joker:j_matador"); X("joker:j_bull"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("pairK"); shape("flushenh", true); X("cash")
  end },
  rv_matador_club = { "bl_club", function()
    X("joker:j_matador"); X("joker:j_bull"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=C_K,2=C_Q,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2")
    X("craft:1=C_K,2=C_Q,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:3.4")
    shape("flushenh", true); X("cash")
  end },
  rv_wheel_oops2 = { "bl_wheel", function()
    X("joker:j_oops"); X("joker:j_oops"); X("joker:j_joker"); X("dollars:60"); X("select"); X("hands:9")
    shape("pairK"); shape("faces3"); X("discard:1.2.3"); shape("hiA"); shape("trips8", true); X("cash")
  end },
  rv_wheel_oops_sold = { "bl_wheel", function()
    X("joker:j_oops"); X("joker:j_joker"); X("dollars:60"); X("select"); X("hands:9")
    shape("pairK"); X("sellj:0"); shape("pairK"); X("discard:1.2.3"); shape("hiA"); shape("trips8", true); X("cash")
  end },
  rv_caino_pareidolia = { nil, function()
    X("joker:j_caino"); X("joker:j_pareidolia"); X("select"); X("hands:9"); X("discards:9")
    local steps = { { "c_hanged_man", "1.2" }, { "c_familiar", "" }, { "c_grim", "" }, { "c_incantation", "" }, { "c_immolate", "" } }
    for _, st in ipairs(steps) do
      X(cards(SHAPES.hiA[1]))
      X("cons:" .. st[1]); X("use:0" .. (st[2] ~= "" and (":" .. st[2]) or ""))
      X(cards(SHAPES.pairK[1])); X("live:1.2")
    end
  end },
  rv_caino_club_debuff = { "bl_club", function()
    X("joker:j_caino"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    X("craft:1=C_J,2=C_Q,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3")
    X("cons:c_hanged_man"); X("use:0:1.2")
    X("craft:1=H_K,2=D_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2")
    X("craft:1=C_K,2=S_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3")
    X("cons:c_hanged_man"); X("use:0:1.2")
    X("craft:1=H_K,2=D_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2")
  end },
  rv_caino_glass_bp = { nil, function()
    X("joker:j_caino"); X("joker:j_blueprint"); X("joker:j_glass"); X("prob:4"); X("select"); X("hands:9"); X("discards:9")
    shape("glassfaces"); shape("glassfaces"); shape("pairK"); shape("pairK", true)
  end },
  rv_mime_two_gold = { nil, function()
    X("joker:j_mime"); X("joker:j_blueprint"); X("joker:j_mime"); X("select"); X("hands:9")
    X("craft:1=H_5,2=D_5,3=S_Q/m_gold,4=C_J/c_base/-/Blue,5=H_2/m_gold/-/Red,6=S_2,7=D_3/m_gold,8=C_4/c_base/-/Red")
    X("live:1.2"); X("play:1.2"); X("cash")
  end },
  rv_mime_gold_debuff = { "bl_club", function()
    X("joker:j_mime"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=H_5,2=D_5,3=C_Q/m_gold,4=C_J/m_gold/-/Red,5=H_2/m_gold/-/Red,6=S_2,7=D_3/m_gold,8=C_4/c_base/-/Blue")
    X("live:1.2"); X("play:1.2"); X("cash")
  end },
  rv_stencil_neg = { nil, function()
    X("joker:j_stencil@negative"); X("joker:j_stencil"); X("joker:j_stencil@negative"); X("select"); X("hands:9")
    shape("pairK"); X("sellj:1"); shape("pairK"); shape("flushenh", true); X("cash")
  end },
  rv_hallu_showman = { nil, function()
    X("joker:j_hallucination"); X("joker:j_hallucination"); X("joker:j_ring_master"); X("prob:1000"); X("select"); X("hands:9"); shape("hiA", true); X("cash")
    X("dollars:100"); X("buypack:0"); X("skippack"); X("endshop")
  end },
  rv_club_lovers = { "bl_club", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=S_K,2=S_Q,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("cons:c_lovers"); X("use:0:1")
    X("cons:c_lovers"); X("use:0:3"); X("live:1.2"); shape("flushenh", true); X("cash")
  end },
  rv_plant_strength = { "bl_plant", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=H_T,2=S_T,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("cons:c_strength"); X("use:0:1.2")
    X("live:3.4"); X("cons:c_death"); X("use:0:1.7"); X("live:1.2"); shape("flushenh", true); X("cash")
  end },
  rv_window_star = { "bl_window", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=H_9,2=S_T,3=C_5,4=D_5,5=C_8,6=H_2,7=S_2,8=D_3"); X("cons:c_star"); X("use:0:1.2.3")
    X("live:1.2"); X("cons:c_world"); X("use:0:4.5"); X("live:3.4"); shape("flushenh", true); X("cash")
  end },
  rv_goad_sigil = { "bl_goad", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); X("cons:c_sigil"); X("use:0"); X("live:1.2"); X("cons:c_ouija"); X("use:0"); X("live:1.2"); shape("flushenh", true); X("cash")
  end },
  rv_plant_familiar = { "bl_plant", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("hiA"); X("cons:c_familiar"); X("use:0"); shape("pairK"); X("cons:c_grim"); X("use:0"); shape("pairK"); X("cons:c_incantation"); X("use:0"); shape("pairK", true); X("cash")
  end },
  rv_club_dna = { "bl_club", function()
    X("joker:j_dna"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=C_K,2=S_Q,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1"); shape("pairK"); X("cons:c_cryptid"); X("use:0:3"); shape("hiA", true); X("cash")
  end },
  rv_plant_hologram = { "bl_plant", function()
    X("joker:j_hologram"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("hiA"); X("cons:c_familiar"); X("use:0"); shape("pairK"); shape("hiA", true); X("cash")
  end },
  rv_club_certificate = { "bl_club", function()
    X("joker:j_certificate"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("hiA"); shape("pairK"); shape("hiA", true); X("cash")
  end },
  rv_dagger_neg_riff = { nil, function()
    X("joker:j_ceremonial"); X("joker:j_joker@negative"); X("joker:j_riff_raff"); X("joker:j_banner"); X("joker:j_egg"); X("joker:j_half")
    X("dollars:60"); X("select"); shape("pairK"); shape("flushenh", true); X("cash"); X("endshop"); X("select"); shape("pairK", true); X("cash")
  end },
  rv_credit_bull = { nil, function()
    X("joker:j_credit_card"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_business"); X("dollars:-12"); X("select")
    X("prob:1000"); shape("faces3"); shape("goldplay"); shape("pairK", true); X("cash")
  end },
  rv_sock_business_bull = { nil, function()
    X("joker:j_sock_and_buskin"); X("joker:j_business"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_hanging_chad"); X("dollars:10"); X("prob:1000"); X("select")
    shape("faces3"); shape("goldplay"); shape("mixedenh"); shape("pairK", true); X("cash")
  end },
  rv_lucky_bull = { nil, function()
    X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_ticket"); X("joker:j_rough_gem"); X("dollars:5"); X("prob:15"); X("select")
    shape("mixedenh"); shape("goldplay"); shape("mixedenh"); shape("flushenh", true); X("cash")
  end },
  rv_caino2 = { nil, function()
    X("joker:j_caino"); X("joker:j_caino"); X("joker:j_pareidolia"); X("select"); X("hands:9"); X("discards:9")
    X(cards(SHAPES.hiA[1])); X("cons:c_hanged_man"); X("use:0:1.2"); X(cards(SHAPES.pairK[1])); X("live:1.2")
    X(cards(SHAPES.pairK[1])); X("cons:c_immolate"); X("use:0"); X(cards(SHAPES.pairK[1])); X("live:1.2")
  end },
  rv_ox_bp_matador = { "bl_ox", function()
    X("joker:j_blueprint"); X("joker:j_matador"); X("joker:j_bull"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("pairK"); shape("hiA"); shape("flushenh", true); X("cash")
  end },
  rv_pillar_sell = { "bl_pillar", function()
    X("joker:j_joker"); X("joker:j_pareidolia"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); X("sellj:1"); shape("pairK"); X("discard:1.2.3"); shape("hiA", true); X("cash")
  end },
  rv_crimson_perish = { "bl_final_heart", function()
    X("joker:j_juggler"); X("joker:j_merry_andy"); X("joker:j_stuntman"); X("joker:j_turtle_bean"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("pairK"); shape("hiA"); shape("pairK"); shape("hiA", true); X("cash")
  end },
  rv_wheel_stuntman = { "bl_wheel", function()
    X("joker:j_stuntman"); X("joker:j_oops"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); X("sellj:0"); shape("pairK"); X("discard:1.2.3"); shape("hiA", true); X("cash")
  end },
  rv_house_merry = { "bl_house", function()
    X("joker:j_merry_andy"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    X("sellj:0"); shape("pairK"); X("discard:1.2.3"); shape("hiA", true); X("cash")
  end },
  rv_bell_stuntman = { "bl_final_bell", function()
    X("joker:j_stuntman"); X("joker:j_juggler"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); X("sellj:0"); shape("pairK"); shape("hiA", true); X("cash")
  end },
  -- ===== FIXES OF THE REVIEW (boss debuff refresh, Pareidolia x The Plant, Pillar mark, decayed Turtle Bean) =====
  -- A joker ADDED mid-blind (Pareidolia under The Plant): add_to_deck queues set_blind(nil, true) -> debuff_card.
  rv_plant_pareidolia_add = { "bl_plant", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); X("joker:j_pareidolia"); shape("pairK"); X("sellj:0"); shape("hiA"); shape("flushenh", true); X("cash")
  end },
  -- Stone cards are faces for a Pareidolia owner (card.lua:964-967), so The Plant debuffs them.
  rv_plant_stone_pareidolia = { "bl_plant", function()
    X("joker:j_pareidolia"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=S_K/m_stone,2=C_Q/m_stone,3=H_5,4=D_5,5=C_5/m_stone,6=H_2,7=S_2,8=D_3"); X("live:1.2")
    X("sellj:0")
    X("craft:1=S_K/m_stone,2=C_Q/m_stone,3=H_5,4=D_5,5=C_5/m_stone,6=H_2,7=S_2,8=D_3"); X("live:3.4")
    shape("flushenh", true); X("cash")
  end },
  -- set_ability rebuilds `ability` (card.lua:276-298): a card played earlier this ante loses The Pillar's
  -- played_this_ante mark when an enhancement Tarot / Midas Mask / Vampire rewrites it (a set_base Tarot keeps it).
  rv_pillar_tarots = { "bl_pillar", function()
    X("dollars:23"); X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("twopair"); shape("straight", true); X("cash"); X("dollars:23"); X("endshop")
    X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("twopair"); shape("straight", true); X("cash"); X("dollars:23"); X("endshop")
    X("select"); X("hands:9")
    -- aim at the cards the boss debuffed (played earlier this ante): an enhancement Tarot frees them, Strength (set_base) does not
    local d = {}
    for i, c in ipairs(G.hand.cards) do if c.debuff then d[#d + 1] = i end end
    X("cons:c_empress"); X("use:0:" .. (d[1] or 1))
    X("cons:c_strength"); X("use:0:" .. (d[2] or 3))
    X("cons:c_devil"); X("use:0:" .. (d[3] or 4))
    X("cons:c_star"); X("use:0:" .. (d[4] or 5))
    shape("flushenh", true); X("cash")
  end },
  rv_pillar_midas = { "bl_pillar", function()
    X("joker:j_midas_mask"); X("dollars:23"); X("select"); X("hands:9")
    shape("faces3"); shape("pairK"); shape("faces3"); shape("pairK", true); X("cash"); X("dollars:23"); X("endshop")
    X("select"); X("hands:9")
    shape("faces3"); shape("pairK"); shape("faces3"); shape("pairK", true); X("cash"); X("dollars:23"); X("endshop")
    X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("faces3"); shape("flushenh", true); X("cash")
  end },
  rv_pillar_vampire = { "bl_pillar", function()
    X("joker:j_vampire"); X("dollars:23"); X("select"); X("hands:9")
    shape("flushenh"); shape("goldplay"); shape("flushenh"); shape("goldplay", true); X("cash"); X("dollars:23"); X("endshop")
    X("select"); X("hands:9")
    shape("flushenh"); shape("goldplay"); shape("flushenh"); shape("goldplay", true); X("cash"); X("dollars:23"); X("endshop")
    X("select"); X("hands:9")
    shape("pairK"); shape("hiA"); shape("faces3"); shape("flushenh", true); X("cash")
  end },
  -- Ankh copies a DECAYED Turtle Bean: add_to_deck adds the remaining extra.h_size (card.lua:606), not 5.
  rv_bean_ankh = { nil, function()
    X("joker:j_turtle_bean"); X("select"); shape("pairK", true); X("cash")
    X("cons:c_ankh"); X("use:0"); X("endshop"); X("select"); shape("pairK"); shape("hiA", true); X("cash")
  end },
  -- A decayed Turtle Bean debuffed by Crimson Heart and sold while debuffed / after the debuff moved on.
  rv_bean_crimson_sell = { "bl_final_heart", function()
    X("joker:j_turtle_bean"); X("joker:j_juggler"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); shape("pairK"); X("sellj:0"); shape("hiA"); shape("pairK"); shape("hiA", true); X("cash")
  end },
  -- Created / copied cards and rank / suit rewrites under a Pareidolia / Smeared owner.
  rv_plant_pareidolia_familiar = { "bl_plant", function()
    X("joker:j_pareidolia"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("hiA"); X("cons:c_familiar"); X("use:0"); shape("pairK"); X("cons:c_grim"); X("use:0"); shape("pairK"); X("sellj:0"); shape("hiA"); X("cons:c_incantation"); X("use:0"); shape("pairK", true); X("cash")
  end },
  rv_club_smeared_add = { "bl_club", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=S_K,2=C_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2.3.4.5")
    X("joker:j_smeared")
    X("craft:1=S_K,2=C_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2.3.4.5")
    shape("flushenh", true); X("cash")
  end },
  rv_club_smeared_perished = { "bl_club", function()
    X("joker:j_smeared+perished"); X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=S_K,2=C_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2.3.4.5")
    X("sellj:0")
    X("craft:1=S_K,2=C_K,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("live:1.2.3.4.5")
    shape("flushenh", true); X("cash")
  end },
  rv_plant_ouija = { "bl_plant", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    shape("pairK"); X("cons:c_ouija"); X("use:0"); X("live:1.2"); shape("flushenh", true); X("cash")
  end },
  rv_head_death = { "bl_head", function()
    X("dollars:23"); skip_two_blinds(); X("select"); X("hands:9")
    X("craft:1=H_K,2=S_Q,3=H_5,4=D_5,5=C_5,6=H_2,7=S_2,8=D_3"); X("cons:c_death"); X("use:0:1.2"); X("live:1.2")
    X("cons:c_death"); X("use:0:2.3"); X("live:1.2"); shape("flushenh", true); X("cash")
  end },
  rvdk_b_plasma_1 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_black_3 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_anaglyph_5 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_painted_2 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_checkered_4 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_abandoned_6 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_erratic_7 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_ghost_8 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_magic_8 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_zodiac_7 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_nebula_5 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_yellow_8 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_green_6 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
  rvdk_b_blue_4 = { "bl_psychic", function()
    X("joker:j_matador"); X("joker:j_bull"); X("joker:j_bootstraps"); X("joker:j_caino"); X("dollars:30"); skip_two_blinds(); X("select"); X("hands:9"); X("discards:9")
    shape("pairK"); shape("hiA"); shape("faces3"); X("discard:1.2.3"); shape("flushenh"); shape("trips8", true); X("cash"); shop_actions(80); X("endshop")
    X("select"); X("hands:9"); shape("pairK", true); X("cash")
  end },
