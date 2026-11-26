-- Wave-4 joker scoring fixtures (docs/JOKER_WAVES.md): retrigger + copy
-- jokers (Dusk, Hack, Seltzer, Sock and Buskin, Mime, Baseball Card,
-- Blueprint, Brainstorm) played through the REAL evaluate_play in the
-- headless oracle. Records hand, score delta and post-action joker state
-- (including Seltzer's countdown and its mid-battery self-destruct).
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave4.lua > ../../engine/tests/fixtures/joker_vectors_wave4.tsv
--
-- Row format (TSV):
--   W4 <combo> <case> <P|D> <hand|-> <score_delta> <joker_state>
--
-- Pattern notes (inherited from gen_wave2/gen_wave3 — pitfalls documented
-- there): pre-generated battery, crafted_for_fixture cards, real cards
-- return to the deck, pump errors are FATAL. hands_left is pinned to the
-- battery's play count at each restore, so the LAST play of every combo
-- scores with hands_left == 0 (Dusk's trigger), exactly like gen_wave3
-- does for Acrobat. Dollars are NOT recorded (the round-end evaluation on
-- the final play pays unrelated money; no wave-4 joker pays dollars).
-- Card specs support enhancement and seal suffixes: "H_K*m_steel*Red".

local D = dofile("driver.lua")
assert(D.new_run("TESTSEED"))
assert(D.select_blind())
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

local PLAYS_PER_COMBO = 12
local DISCARDS_PER_COMBO = 12 -- budget; battery uses 2 discard actions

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

-- Spec "H_9" (base), "C_5*m_steel" (enhanced) or "H_K*m_steel*Red"
-- (enhanced + sealed; use c_base for a seal without enhancement).
local function craft_hand(specs)
  clear_areas()
  for _, spec in ipairs(specs) do
    local parts = {}
    for p in spec:gmatch("[^*]+") do parts[#parts + 1] = p end
    local key, center, seal = parts[1], parts[2] or 'c_base', parts[3]
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[key], G.P_CENTERS[center],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    if seal then card:set_seal(seal, true, true) end
    card.crafted_for_fixture = true
    G.hand:emplace(card)
  end
end

-- Play the first n crafted cards; return chips delta.
local function play_n(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before = G.GAME.chips
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return G.GAME.chips - before
end

-- Discard the first n crafted cards.
local function discard_n(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  G.FUNCS.discard_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return true
end

-- m = ability.mult (Green Joker in the copy combos), xm = ability.x_mult,
-- ex = Seltzer's scalar ability.extra countdown (0 for everything else —
-- the other extras are static config). A destroyed Seltzer simply drops
-- out of the string. %.17g round-trips doubles exactly.
local function joker_state_str()
  local t = {}
  for _, jk in ipairs(G.jokers.cards) do
    local a = jk.ability
    local ex = 0
    if jk.config.center_key == 'j_selzer' then ex = a.extra end
    t[#t + 1] = string.format("%s[m=%.17g,xm=%.17g,ex=%.17g]",
      jk.config.center_key, a.mult, a.x_mult, ex)
  end
  return table.concat(t, ";")
end

-- Test battery: 12 plays + 2 discards. The 12th play scores with
-- hands_left == 0 (Dusk). Seltzer (extra = 10) self-destructs after the
-- 10th play, so plays 11-12 run without it. Red-seal cases stack with
-- Hack (play area) and Mime (hand area, on a steel card).
local BATTERY = {
  { name = "pair2", cards = { "H_2", "S_2", "C_9", "D_8", "H_7" }, play = 2 },
  { name = "redseal3", cards = { "C_3*c_base*Red", "H_3", "S_9", "D_8", "H_6" }, play = 2 },
  { name = "faces", cards = { "H_K", "S_Q", "C_J", "D_9", "H_2" }, play = 3 },
  { name = "steel_held", cards = { "H_9", "S_9", "C_5*m_steel", "D_8", "H_A" }, play = 2 },
  { name = "steel_red_held", cards = { "H_8", "S_8", "H_K*m_steel*Red", "D_3", "C_2" }, play = 2 },
  { name = "discard_a", cards = { "H_4", "S_5", "C_6", "D_7", "H_8" }, discard = 3 },
  { name = "trips5", cards = { "H_5", "S_5", "C_5", "D_2", "H_3" }, play = 5 },
  { name = "flush_faces", cards = { "H_K", "H_J", "H_9", "H_5", "H_2" }, play = 5 },
  { name = "pair9_plain", cards = { "H_9", "S_9", "C_K", "D_Q", "H_J" }, play = 2 },
  { name = "discard_b", cards = { "H_2", "S_3", "C_4", "D_5", "H_6" }, discard = 2 },
  { name = "quad2", cards = { "H_2", "S_2", "C_2", "D_2", "H_9" }, play = 4 },
  { name = "ace_high", cards = { "S_A", "H_7", "C_4", "D_3", "H_2" }, play = 1 },
  { name = "straight25", cards = { "H_2", "S_3", "C_4", "D_5", "H_6" }, play = 5 },
  { name = "pairK_final", cards = { "H_K", "S_K", "C_9", "D_8", "H_2" }, play = 2 },
}

do -- restore() pins hands_left to the play count; keep them in sync.
  local plays = 0
  for _, case in ipairs(BATTERY) do if case.play then plays = plays + 1 end end
  assert(plays == PLAYS_PER_COMBO, "battery play count out of sync")
end

-- Singles, retrigger stacking, Baseball 0/1/2 uncommons, Blueprint copies
-- (flat / scaling / retrigger / RNG / self-destruct), Brainstorm
-- positions, chains, and the mutual-copy loop guard.
local WAVE4 = {
  { "j_dusk" },
  { "j_hack" },
  { "j_selzer" },
  { "j_sock_and_buskin" },
  { "j_mime" },
  { "j_baseball" },
  { "j_baseball", "j_hack" },
  { "j_baseball", "j_hack", "j_dusk" },
  { "j_blueprint", "j_joker" },
  { "j_blueprint", "j_green_joker" },
  { "j_blueprint", "j_hack" },
  { "j_blueprint", "j_sock_and_buskin" },
  { "j_blueprint", "j_selzer" },
  { "j_blueprint", "j_misprint" },
  { "j_blueprint", "j_blueprint", "j_hack" },
  { "j_blueprint", "j_brainstorm" },
  { "j_joker", "j_brainstorm" },
  { "j_brainstorm", "j_joker" },
  { "j_green_joker", "j_brainstorm" },
  { "j_mime", "j_brainstorm" },
  { "j_mime", "j_baron" },
  { "j_selzer", "j_selzer" },
  { "j_hack", "j_dusk", "j_sock_and_buskin" },
  { "j_blueprint", "j_baseball", "j_hack" },
}

local base = snapshot()
local emitted = 0
for _, combo in ipairs(WAVE4) do
  clear_jokers()
  restore(base)
  for _, key in ipairs(combo) do
    if not G.P_CENTERS[key] then fatal("UNKNOWN JOKER KEY: ", key) end
    add_joker(key)
  end
  local ok, err = D.pump()
  if not ok then fatal("pump error after add_joker: ", tostring(err)) end
  -- Battery runs in sequence WITHOUT restoring between actions, so Green
  -- Joker's counter and Seltzer's countdown accumulate, and hands_left
  -- counts down to 0 on the final play (Dusk).
  for _, case in ipairs(BATTERY) do
    craft_hand(case.cards)
    if case.play then
      local delta, perr = play_n(case.play)
      if not delta then
        fatal("play error [", table.concat(combo, "+"), " ", case.name, "]: ", tostring(perr))
      end
      io.write("W4\t", table.concat(combo, "+"), "\t", case.name, "\tP\t",
        G.GAME.last_hand_played, "\t", string.format("%.0f", delta), "\t",
        joker_state_str(), "\n")
    else
      local dok, derr = discard_n(case.discard)
      if not dok then
        fatal("discard error [", table.concat(combo, "+"), " ", case.name, "]: ", tostring(derr))
      end
      io.write("W4\t", table.concat(combo, "+"), "\t", case.name, "\tD\t-\t0\t",
        joker_state_str(), "\n")
    end
    emitted = emitted + 1
  end
end
io.flush()
io.stderr:write("emitted ", emitted, " wave-4 joker fixtures\n")
