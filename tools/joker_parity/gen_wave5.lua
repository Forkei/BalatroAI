-- Wave-5 joker fixtures (economy / round hooks): plays, discards and FULL
-- round completions in the headless oracle, recording score AND dollar
-- deltas plus round-end money flows (docs/JOKER_WAVES.md wave 5).
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave5.lua > ../../engine/tests/fixtures/joker_vectors_wave5.tsv
--
-- Row shapes (TSV):
--   PLAY     combo act hand score_delta dollars_delta dollars_before
--   DISCARD  combo act dollars_delta
--   ROUNDEND scenario round jokers blind_key boss blind_dollars hands_left
--            discards_left discards_used dollars_at_eval interest_amount
--            nine_tally planets_used eval_total state
--   MRBONES  scenario chips blind_chips saved jokers_after hands_left
--            dollars_at_eval interest_amount eval_total
--   MATADOR  scenario play dollars_delta triggered      (wave-6 ground truth)
--
-- Section A (PLAY/DISCARD) replays through the Rust evaluate_play /
-- on_discard_collect. Section B (ROUNDEND) is ground truth for the
-- round-end hooks: eval_total is G.GAME.current_round.dollars as computed
-- by the REAL G.FUNCS.evaluate_round (state_events.lua:1135-1208) after a
-- genuine round win; `state` captures Rocket payout / extra_value AFTER the
-- end_round joker pass (state_events.lua:99-110). Pump errors are FATAL —
-- partial state must never become ground truth.

local D = dofile("driver.lua")

local function fatal(...)
  io.stderr:write("FATAL: ", table.concat({ ... }, " "), "\n")
  os.exit(1)
end

local emitted = 0
local function emit(...)
  local parts = { ... }
  for i, v in ipairs(parts) do parts[i] = tostring(v) end
  io.write(table.concat(parts, "\t"), "\n")
  emitted = emitted + 1
end

local function fmt(n) return string.format("%.0f", n) end

----------------------------------------------------------------------------
-- Shared helpers (same conventions as gen_vectors.lua)
----------------------------------------------------------------------------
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
  -- Crafted cards are destroyed; the run's REAL cards return to the deck.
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

local function craft_hand(keys)
  clear_areas()
  for _, k in ipairs(keys) do
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[k], G.P_CENTERS['c_base'],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    G.hand:emplace(card)
  end
end

local function highlight_first(n)
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
end

----------------------------------------------------------------------------
-- Section A: PLAY/DISCARD battery (single run, giant disabled blind)
----------------------------------------------------------------------------
local SEED = "W5SEED"
assert(D.new_run(SEED))
assert(D.select_blind())
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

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
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
  G.GAME.current_round.hands_played = 0
end

-- The battery. Per act: hands/discards are topped back up to 4 so the round
-- never ends mid-combo (end_round would fire spurious end_of_round joker
-- passes); joker state + RNG streams stay continuous within a combo.
-- `dollars` (Bootstraps) pins G.GAME.dollars before the act and is recorded
-- as dollars_before — the Rust replay loads it into the snapshot slot.
local COMBOS = {
  { name = "faceless", jokers = { "j_faceless" }, acts = {
    { t = "discard", name = "d3faces", cards = { "C_K", "D_Q", "H_J", "S_2", "H_3" }, n = 3 },
    { t = "discard", name = "d2faces", cards = { "C_K", "D_Q", "H_5", "S_2", "H_3" }, n = 3 },
    { t = "discard", name = "d5with3", cards = { "C_K", "D_Q", "H_J", "S_2", "H_3" }, n = 5 },
    { t = "play", name = "playfaces", cards = { "C_K", "D_Q", "H_J", "S_2", "H_3" }, n = 3 },
    { t = "discard", name = "d4faces", cards = { "C_K", "D_Q", "H_J", "S_K", "H_3" }, n = 4 },
    { t = "discard", name = "d1face", cards = { "C_K", "D_4", "H_5", "S_2", "H_3" }, n = 1 },
  } },
  { name = "parking", jokers = { "j_reserved_parking" }, acts = {
    { t = "play", name = "hold3faces", cards = { "H_2", "S_3", "C_K", "D_Q", "H_J" }, n = 2 },
    { t = "play", name = "hold1face", cards = { "H_5", "S_5", "C_A", "D_K", "H_T" }, n = 2 },
    { t = "play", name = "hold0faces", cards = { "H_7", "S_7", "C_9", "D_8", "H_2" }, n = 2 },
    { t = "play", name = "hold2faces", cards = { "H_9", "S_9", "C_J", "D_J", "H_4" }, n = 2 },
    { t = "play", name = "allplayed", cards = { "C_K", "D_Q", "H_J", "S_J", "H_K" }, n = 5 },
    { t = "play", name = "hold3again", cards = { "H_2", "S_3", "C_K", "D_Q", "H_J" }, n = 2 },
  } },
  { name = "bootstraps", jokers = { "j_bootstraps" }, acts = {
    { t = "play", name = "d0", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, n = 2, dollars = 0 },
    { t = "play", name = "d4", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, n = 2, dollars = 4 },
    { t = "play", name = "d5", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, n = 2, dollars = 5 },
    { t = "play", name = "d13", cards = { "H_7", "S_7", "C_7", "D_3", "H_2" }, n = 3, dollars = 13 },
    { t = "play", name = "d22", cards = { "H_2", "H_5", "H_9", "H_J", "H_K" }, n = 5, dollars = 22 },
    { t = "play", name = "dneg7", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, n = 2, dollars = -7 },
  } },
  { name = "parking_faceless", jokers = { "j_reserved_parking", "j_faceless" }, acts = {
    { t = "discard", name = "d3faces", cards = { "C_K", "D_Q", "H_J", "S_2", "H_3" }, n = 3 },
    { t = "play", name = "hold2faces", cards = { "H_9", "S_9", "C_J", "D_J", "H_4" }, n = 2 },
    { t = "discard", name = "d5with3", cards = { "C_K", "D_Q", "H_J", "S_2", "H_3" }, n = 5 },
    { t = "play", name = "hold3faces", cards = { "H_2", "S_3", "C_K", "D_Q", "H_J" }, n = 2 },
  } },
  -- The remaining wave-5 jokers must be play/discard no-ops: these rows pin
  -- score parity AND zero dollar deltas with them in play.
  { name = "noop_econ", jokers = { "j_golden", "j_egg", "j_credit_card" }, acts = {
    { t = "play", name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, n = 2 },
    { t = "discard", name = "d3faces", cards = { "C_K", "D_Q", "H_J", "S_2", "H_3" }, n = 3 },
  } },
  { name = "noop_econ2", jokers = { "j_matador", "j_satellite", "j_cloud_9", "j_delayed_grat" }, acts = {
    { t = "play", name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, n = 2 },
    { t = "play", name = "faces", cards = { "H_K", "S_Q", "C_J", "D_3", "H_2" }, n = 3 },
  } },
  { name = "noop_econ3", jokers = { "j_to_the_moon", "j_mr_bones", "j_rocket", "j_gift" }, acts = {
    { t = "play", name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, n = 2 },
  } },
}

local base = snapshot()
for _, combo in ipairs(COMBOS) do
  clear_jokers()
  restore(base)
  for _, key in ipairs(combo.jokers) do
    if not G.P_CENTERS[key] then fatal("unknown joker key", key) end
    add_joker(key)
  end
  local ok, err = D.pump()
  if not ok then fatal(combo.name, "add_joker pump:", tostring(err)) end
  for _, act in ipairs(combo.acts) do
    -- Top up so the round can never end mid-combo (see note above).
    G.GAME.current_round.hands_left = 4
    G.GAME.current_round.discards_left = 4
    if act.dollars then G.GAME.dollars = act.dollars end
    local dollars_before = G.GAME.dollars
    craft_hand(act.cards)
    highlight_first(act.n)
    local chips_before = G.GAME.chips
    if act.t == "play" then
      G.FUNCS.play_cards_from_highlighted()
      local pok, perr = D.pump()
      if not pok then fatal(combo.name, act.name, "play pump:", tostring(perr)) end
      emit("PLAY", combo.name, act.name, G.GAME.last_hand_played,
        fmt(G.GAME.chips - chips_before), fmt(G.GAME.dollars - dollars_before),
        fmt(dollars_before))
    else
      G.FUNCS.discard_cards_from_highlighted()
      local pok, perr = D.pump()
      if not pok then fatal(combo.name, act.name, "discard pump:", tostring(perr)) end
      emit("DISCARD", combo.name, act.name, fmt(G.GAME.dollars - dollars_before))
    end
  end
end

----------------------------------------------------------------------------
-- Section B: full round completions (round-end money ground truth)
----------------------------------------------------------------------------
local function count_nines()
  local n = 0
  for _, c in ipairs(G.playing_cards) do
    if c:get_id() == 9 then n = n + 1 end
  end
  return n
end

local function count_planets()
  local n = 0
  for _, v in pairs(G.GAME.consumeable_usage or {}) do
    if v.set == 'Planet' then n = n + 1 end
  end
  return n
end

-- Rocket payout / extra_value AFTER the round's end_of_round joker pass.
local function econ_state_str()
  local t = {}
  for _, j in ipairs(G.jokers.cards) do
    local v
    if j.config.center_key == 'j_rocket' then
      v = j.ability.extra.dollars
    else
      v = j.ability.extra_value or 0
    end
    t[#t + 1] = string.format("%s[%s]", j.config.center_key, fmt(v))
  end
  return table.concat(t, ";")
end

-- Win the current blind with a single 1-card play and emit a ROUNDEND row.
local function run_round(scenario, jokers_joined, round_idx, r)
  if r.boss then G.GAME.round_resets.blind_choices.Boss = r.boss end
  local ok, err = D.select_blind()
  if not ok then fatal(scenario, "select_blind:", tostring(err)) end
  if r.pre then r.pre() end
  G.GAME.blind.chips = 1 -- any scored play wins
  if r.discard_first then
    local dok, derr = D.discard({ 1 })
    if not dok then fatal(scenario, "discard:", tostring(derr)) end
  end
  local blind_key = G.GAME.blind.config.blind.key
  local boss = G.GAME.blind.boss and 1 or 0
  local blind_dollars = G.GAME.blind.dollars
  local pok, perr = D.play({ 1 })
  if not pok then fatal(scenario, "play:", tostring(perr)) end
  if G.STATE ~= G.STATES.ROUND_EVAL then fatal(scenario, "round did not reach ROUND_EVAL") end
  local nine = count_nines()
  for _, j in ipairs(G.jokers.cards) do
    if j.config.center_key == 'j_cloud_9' and (j.ability.nine_tally or -1) ~= nine then
      fatal(scenario, "cloud_9 nine_tally desync:", tostring(j.ability.nine_tally), "vs", nine)
    end
  end
  local total = G.GAME.current_round.dollars
  emit("ROUNDEND", scenario, round_idx, jokers_joined, blind_key, boss,
    fmt(blind_dollars), G.GAME.current_round.hands_left,
    G.GAME.current_round.discards_left, G.GAME.current_round.discards_used,
    fmt(G.GAME.dollars), fmt(G.GAME.interest_amount), nine, count_planets(),
    fmt(total), econ_state_str())
  local before = G.GAME.dollars
  local cok, cerr = D.cash_out()
  if not cok then fatal(scenario, "cash_out:", tostring(cerr)) end
  if math.abs(G.GAME.dollars - before - total) > 1e-9 then
    fatal(scenario, "cash_out delta mismatch:", tostring(G.GAME.dollars - before), "vs", tostring(total))
  end
  local eok, eerr = D.end_shop()
  if not eok then fatal(scenario, "end_shop:", tostring(eerr)) end
end

local SCENARIOS = {
  -- interest coverage: $10 at eval -> floor(10/5)*1 = $2
  { name = "golden", jokers = { "j_golden" },
    rounds = { { pre = function() G.GAME.dollars = 10 end } } },
  -- 3 rounds ending on a boss: payout 1,1 then UPGRADED 3 on the boss round
  -- (end_round runs before evaluate_round — state_events.lua:99 vs :1176).
  { name = "rocket", jokers = { "j_rocket" },
    rounds = { {}, {}, { boss = 'bl_hook' } } },
  { name = "delayed_full", jokers = { "j_delayed_grat" }, rounds = { {} } },
  { name = "delayed_used", jokers = { "j_delayed_grat" },
    rounds = { { discard_first = true } } },
  { name = "cloud9", jokers = { "j_cloud_9" }, rounds = { {} } },
  { name = "satellite0", jokers = { "j_satellite" }, rounds = { {} } },
  { name = "satellite3", jokers = { "j_satellite" },
    rounds = { { pre = function()
      G.GAME.consumeable_usage = {
        c_mercury = { set = 'Planet' }, c_venus = { set = 'Planet' },
        c_mars = { set = 'Planet' }, c_fool = { set = 'Tarot' },
      }
    end } } },
  -- interest_amount 2 (To the Moon), $33 -> 2*min(6, 25/5) = $10
  { name = "to_the_moon", jokers = { "j_to_the_moon" },
    rounds = { { pre = function() G.GAME.dollars = 33 end } } },
  { name = "egg", jokers = { "j_egg" }, rounds = { {}, {} } },
  { name = "combo", jokers = { "j_golden", "j_rocket", "j_delayed_grat" },
    rounds = { {}, {} } },
  -- DEFERRED (wave 6): Gift Card mutates every joker's extra_value
  -- (card.lua:2993-3010) — state column is ground truth, not replayed yet.
  { name = "gift_egg", jokers = { "j_gift", "j_egg" }, rounds = { {} } },
}

for si, sc in ipairs(SCENARIOS) do
  local ok, err = D.new_run("W5RE" .. si)
  if not ok then fatal(sc.name, "new_run:", tostring(err)) end
  local joined = table.concat(sc.jokers, "+")
  for _, key in ipairs(sc.jokers) do
    if not G.P_CENTERS[key] then fatal("unknown joker key", key) end
    add_joker(key)
  end
  local aok, aerr = D.pump()
  if not aok then fatal(sc.name, "add_joker pump:", tostring(aerr)) end
  for ri, r in ipairs(sc.rounds) do
    run_round(sc.name, joined, ri, r)
  end
end

----------------------------------------------------------------------------
-- Mr. Bones: lose with >= 25% of the blind -> saved, joker self-destructs
-- (card.lua:3047-3063). Ground truth for the wave-6 game-over hook.
----------------------------------------------------------------------------
do
  local ok, err = D.new_run("W5BONES")
  if not ok then fatal("mrbones new_run:", tostring(err)) end
  add_joker("j_mr_bones")
  local aok, aerr = D.pump()
  if not aok then fatal("mrbones add pump:", tostring(aerr)) end
  local sok, serr = D.select_blind()
  if not sok then fatal("mrbones select_blind:", tostring(serr)) end
  G.GAME.blind.chips = 1e9
  local p1, e1 = D.play({ 1 })
  if not p1 then fatal("mrbones play1:", tostring(e1)) end
  local c1 = G.GAME.chips
  -- Make the NEXT play the last, with the blind sized so the final score
  -- lands in [25%, 100%) of it: chips2 = c1 + d, blind = 4*c1 -> ratio in
  -- [0.25, 1) for any 0 <= d < 3*c1.
  G.GAME.current_round.hands_left = 1
  G.GAME.blind.chips = 4 * c1
  local blind_chips = G.GAME.blind.chips
  local p2, e2 = D.play({ 1 })
  if not p2 then fatal("mrbones play2:", tostring(e2)) end
  local saved = (G.STATE == G.STATES.ROUND_EVAL) and 1 or 0
  emit("MRBONES", "mrbones", fmt(G.GAME.chips), fmt(blind_chips), saved,
    #G.jokers.cards, G.GAME.current_round.hands_left, fmt(G.GAME.dollars),
    fmt(G.GAME.interest_amount), fmt(G.GAME.current_round.dollars or 0))
end

----------------------------------------------------------------------------
-- Matador: $8 per boss-ability trigger (card.lua:3719-3730), on The Flint
-- (Blind:modify_hand sets `triggered` during scoring, blind.lua:512-517).
-- NOTE: The Hook does NOT pay Matador — Blind:debuff_hand (blind.lua:519-522)
-- runs on every scored hand and resets `triggered = false` for any boss with
-- a `debuff` table before the joker loop sees it (verified in the oracle).
-- Rust cannot replay these (no boss effects) — wave-6 ground truth rows.
----------------------------------------------------------------------------
do
  local ok, err = D.new_run("W5MATADOR")
  if not ok then fatal("matador new_run:", tostring(err)) end
  add_joker("j_matador")
  local aok, aerr = D.pump()
  if not aok then fatal("matador add pump:", tostring(aerr)) end
  -- clear small + big (also emits two plain ROUNDEND rows)
  run_round("matador", "j_matador", 1, {})
  run_round("matador", "j_matador", 2, {})
  G.GAME.round_resets.blind_choices.Boss = 'bl_flint'
  local sok, serr = D.select_blind()
  if not sok then fatal("matador boss select:", tostring(serr)) end
  G.GAME.blind.chips = 1e300
  for p = 1, 2 do
    local before = G.GAME.dollars
    local pok, perr = D.play({ 1 })
    if not pok then fatal("matador boss play" .. p .. ":", tostring(perr)) end
    emit("MATADOR", "matador", p, fmt(G.GAME.dollars - before),
      G.GAME.blind.triggered and 1 or 0)
  end
end

io.flush()
io.stderr:write("emitted ", emitted, " wave-5 fixture rows\n")
