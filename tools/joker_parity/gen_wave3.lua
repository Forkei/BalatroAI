-- Wave-3 joker scoring fixtures (hand-type / state xmult jokers): adds real
-- jokers in the headless oracle, runs a battery of crafted plays AND
-- discards through the REAL evaluate_play / discard flow, records score
-- deltas and post-action joker state.
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave3.lua > ../../engine/tests/fixtures/joker_vectors_wave3.tsv
--
-- Differences from gen_vectors.lua (wave 1):
-- * The battery contains DISCARD actions (Ramen decays / Yorick counts per
--   discarded card) — rows are tagged P (play) / D (discard).
-- * restore() pins hands_left to the number of PLAY cases (12), so the
--   final play of every combo scores with hands_left == 0 (Acrobat's
--   trigger) and hands_left never goes negative mid-battery.
-- * Crafted cards support an enhancement suffix ("H_8*m_wild") to exercise
--   Flower Pot / Seeing Double wild-card semantics.
-- * Joker state uses %.17g (Ramen's x_mult is non-integral; the Rust test
--   parses and compares numerically) and includes yorick_discards.
-- * Dollars are NOT recorded: no wave-3 joker produces dollars, and the
--   round-end evaluation fired by the final play (hands_left == 0) grants
--   unrelated money during the same pump.
-- * Any pump error is FATAL (exit 1) — partial fixtures must never pass.

local D = dofile("driver.lua")
assert(D.new_run("TESTSEED"))
assert(D.select_blind())
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

local PLAYS_PER_COMBO = 12
local DISCARDS_PER_COMBO = 12 -- budget; battery uses 5 discard actions

local function fatal(...)
  io.stderr:write(...)
  io.stderr:write("\n")
  os.exit(1)
end

local function snapshot()
  local snap = { pseudorandom = {}, chips = G.GAME.chips, dollars = G.GAME.dollars }
  for k, v in pairs(G.GAME.pseudorandom) do snap.pseudorandom[k] = v end
  return snap
end
local function restore(snap)
  for k in pairs(G.GAME.pseudorandom) do G.GAME.pseudorandom[k] = nil end
  for k, v in pairs(snap.pseudorandom) do G.GAME.pseudorandom[k] = v end
  G.GAME.chips = snap.chips
  G.GAME.dollars = snap.dollars
  G.GAME.current_round.hands_left = PLAYS_PER_COMBO
  G.GAME.current_round.discards_left = DISCARDS_PER_COMBO
  G.GAME.current_round.hands_played = 0
end

local function compact_registry()
  for name, list in pairs(G.I) do
    if type(list) == 'table' and #list > 0 then
      local kept = {}
      for _, v in ipairs(list) do
        if not (type(v) == 'table' and v.REMOVED) then kept[#kept + 1] = v end
      end
      G.I[name] = kept
    end
  end
end

local function clear_areas()
  -- Crafted cards are destroyed; the run's REAL cards return to the deck
  -- (destroying them drains the deck into a genuine GAME_OVER mid-battery).
  for _, area in ipairs({ G.hand, G.play, G.discard }) do
    for i = #area.cards, 1, -1 do
      local c = area.cards[i]
      area:remove_card(c)
      if c.crafted_for_fixture then
        c:remove()
      else
        G.deck:emplace(c)
      end
    end
  end
  for i = #G.playing_cards, 1, -1 do
    if G.playing_cards[i].REMOVED then table.remove(G.playing_cards, i) end
  end
  compact_registry()
end

local function clear_jokers()
  for i = #G.jokers.cards, 1, -1 do
    local c = G.jokers.cards[i]
    G.jokers:remove_card(c)
    c:remove()
  end
  compact_registry()
end

-- Keys may carry an enhancement center: "H_8*m_wild".
local function craft_hand(keys)
  clear_areas()
  for _, spec in ipairs(keys) do
    local k, center = spec:match("^([^*]+)%*(.+)$")
    if not k then k, center = spec, 'c_base' end
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[k], G.P_CENTERS[center],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    G.hand:emplace(card)
  end
end

-- Play the first n cards of the crafted hand; return chips delta.
local function play_n(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before = G.GAME.chips
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return G.GAME.chips - before
end

-- Discard the first n cards of the crafted hand; return chips delta (0).
local function discard_n(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before = G.GAME.chips
  G.FUNCS.discard_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return G.GAME.chips - before
end

-- %.17g round-trips doubles exactly; the Rust test parses these and compares
-- f64s (LuaJIT's tostring is %.14g, which would corrupt Ramen's 0.01 steps).
local function joker_state_str()
  local t = {}
  for _, j in ipairs(G.jokers.cards) do
    local a = j.ability
    t[#t + 1] = string.format("%s[m=%.17g,tm=%.17g,tc=%.17g,xm=%.17g,n=%.17g]",
      j.config.center_key, a.mult, a.t_mult, a.t_chips, a.x_mult,
      a.yorick_discards or 0)
  end
  return table.concat(t, ";")
end

-- Test battery: 12 plays (Acrobat fires on the last: hands_left == 0) + 5
-- discard actions totalling 24 discarded cards (Yorick's counter is 23, so
-- it resets exactly once; Ramen ends at x(2 - 0.24)). Cases cover trigger +
-- non-trigger for every ported joker, incl. wild-card suit semantics.
local BATTERY = {
  { name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
  { name = "trips7", cards = { "H_7", "S_7", "C_7", "D_3", "H_2" }, play = 3 },
  { name = "disc_odds", cards = { "H_3", "S_5", "C_7", "D_9", "H_A" }, discard = 5 },
  { name = "quads8", cards = { "H_8", "S_8", "C_8", "D_8", "H_2" }, play = 4 },
  { name = "straight", cards = { "H_5", "S_6", "C_7", "D_8", "H_9" }, play = 5 },
  { name = "disc_evens", cards = { "H_2", "S_4", "C_6", "D_8", "H_T" }, discard = 5 },
  { name = "flushH", cards = { "H_2", "H_5", "H_9", "H_J", "H_K" }, play = 5 },
  { name = "flushC", cards = { "C_2", "C_5", "C_9", "C_J", "C_K" }, play = 5 },
  { name = "disc_mixed", cards = { "D_4", "D_7", "C_9", "S_2", "H_3" }, discard = 5 },
  { name = "full_house", cards = { "H_6", "S_6", "C_6", "D_9", "H_9" }, play = 5 },
  { name = "kq_two_pair", cards = { "H_K", "S_K", "C_Q", "D_Q", "H_2" }, play = 4 },
  { name = "disc_faces", cards = { "H_K", "S_Q", "C_J", "D_3", "H_2" }, discard = 5 },
  { name = "wild_straight", cards = { "H_5", "S_6", "C_7", "H_8*m_wild", "H_9" }, play = 5 },
  { name = "queens", cards = { "H_Q", "S_Q", "C_J", "D_3", "H_2" }, play = 3 },
  { name = "disc_four", cards = { "S_3", "S_8", "H_4", "D_6" }, discard = 4 },
  { name = "high_ace", cards = { "S_A", "H_9", "C_4", "D_3", "H_2" }, play = 1 },
  { name = "evens", cards = { "H_2", "S_4", "C_6", "D_8", "H_T" }, play = 5 },
}

do -- restore() pins hands_left to the play count; keep them in sync.
  local plays = 0
  for _, case in ipairs(BATTERY) do if case.play then plays = plays + 1 end end
  assert(plays == PLAYS_PER_COMBO, "battery play count out of sync")
end

-- Wave-3 jokers: singles + interaction combos (xmult stacking, joint
-- discard scaling, Acrobat/Triboulet, hand-type gate x scaling).
local WAVE3 = {
  { "j_duo" }, { "j_trio" }, { "j_family" }, { "j_order" }, { "j_tribe" },
  { "j_flower_pot" }, { "j_seeing_double" }, { "j_acrobat" },
  { "j_triboulet" }, { "j_ramen" }, { "j_yorick" },
  { "j_duo", "j_trio" },
  { "j_flower_pot", "j_seeing_double" },
  { "j_ramen", "j_yorick" },
  { "j_acrobat", "j_triboulet" },
  { "j_duo", "j_ramen" },
}

local base = snapshot()
local emitted = 0
for _, combo in ipairs(WAVE3) do
  clear_jokers()
  restore(base)
  for _, key in ipairs(combo) do
    if not G.P_CENTERS[key] then fatal("UNKNOWN JOKER KEY: ", key) end
    add_joker(key)
  end
  local ok, err = D.pump()
  if not ok then fatal("pump error after add_joker: ", tostring(err)) end
  -- Run the battery in sequence WITHOUT restoring between actions, so
  -- scaling state (Ramen, Yorick) accumulates and hands_left counts down
  -- to 0 on the final play.
  for _, case in ipairs(BATTERY) do
    craft_hand(case.cards)
    if case.play then
      local delta, perr = play_n(case.play)
      if not delta then
        fatal("play error [", table.concat(combo, "+"), " ", case.name, "]: ", tostring(perr))
      end
      io.write("W3\t", table.concat(combo, "+"), "\t", case.name, "\tP\t",
        G.GAME.last_hand_played, "\t", string.format("%.0f", delta), "\t",
        joker_state_str(), "\n")
    else
      local delta, derr = discard_n(case.discard)
      if not delta then
        fatal("discard error [", table.concat(combo, "+"), " ", case.name, "]: ", tostring(derr))
      end
      if delta ~= 0 then
        fatal("discard changed chips [", table.concat(combo, "+"), " ", case.name, "]")
      end
      io.write("W3\t", table.concat(combo, "+"), "\t", case.name, "\tD\t-\t0\t",
        joker_state_str(), "\n")
    end
    emitted = emitted + 1
  end
end
io.flush()
io.stderr:write("emitted ", emitted, " wave-3 joker fixtures\n")
