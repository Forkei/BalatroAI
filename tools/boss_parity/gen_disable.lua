-- Boss disable parity traces: same format as gen_vectors.lua, but each
-- scenario skips straight to the boss (forced tag_skip tags) and calls
-- Blind:disable mid-round — ground truth for the engine's disable_boss()
-- (Chicot / Director's Cut later). Append the output to boss_vectors.tsv.
--
-- Run from tools/headless_oracle:
--   luajit ../boss_parity/gen_disable.lua >> ../../engine/tests/fixtures/boss_vectors.tsv

local D = dofile("driver.lua")

local function fatal(...)
  io.stderr:write(...)
  io.stderr:write("\n")
  os.exit(1)
end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local HAND_ORDER = { "Flush Five", "Flush House", "Five of a Kind",
  "Straight Flush", "Four of a Kind", "Full House", "Flush", "Straight",
  "Three of a Kind", "Two Pair", "Pair", "High Card" }

local function hand_str()
  local t = {}
  for _, c in ipairs(G.hand.cards) do
    local s = c.config.card_key
    if c.facing == 'back' then s = s .. "v" end
    if c.debuff then s = s .. "!" end
    if c.ability and c.ability.forced_selection then s = s .. "*" end
    t[#t + 1] = s
  end
  return table.concat(t, ",")
end

local function levels_str()
  local t = {}
  for _, name in ipairs(HAND_ORDER) do
    local h = G.GAME.hands[name]
    t[#t + 1] = string.format("%d.%d", h.level, h.played)
  end
  return table.concat(t, ",")
end

local function tags_str()
  local t = {}
  for _, tag in ipairs(G.GAME.tags) do t[#t + 1] = tag.key end
  return #t > 0 and table.concat(t, ",") or "-"
end

local function jokers_str()
  local t = {}
  for _, j in ipairs(G.jokers.cards) do
    t[#t + 1] = j.config.center_key .. (j.debuff and "!" or "")
  end
  return #t > 0 and table.concat(t, ",") or "-"
end

local function emit(seed, boss, action)
  local cr = G.GAME.current_round
  local in_round = G.STATE == G.STATES.SELECTING_HAND
  io.write(table.concat({
    "T", seed, boss, action, state_name(),
    string.format("%.0f", G.GAME.chips),
    string.format("%.2f", G.GAME.dollars),
    cr.hands_left, cr.discards_left,
    G.GAME.round_resets.ante, G.GAME.round or 0,
    in_round and G.GAME.blind.name or "-",
    in_round and string.format("%.0f", G.GAME.blind.chips) or "0",
    in_round and tostring(G.GAME.blind.disabled or false) or "-",
    in_round and tostring(G.GAME.blind.triggered or false) or "-",
    hand_str(), #G.deck.cards, G.hand.config.card_limit,
    cr.most_played_poker_hand, levels_str(), tags_str(), jokers_str(),
    G.GAME.skips or 0,
  }, "\t") .. "\n")
end

local function do_play(positions)
  G.hand:unhighlight_all()
  for _, i in ipairs(positions) do
    local c = G.hand.cards[i]
    if not (c.ability and c.ability.forced_selection) then
      G.hand:add_to_highlighted(c)
    end
  end
  G.FUNCS.play_cards_from_highlighted()
  return D.pump()
end

local function do_skip()
  local kind = G.GAME.blind_on_deck
  local key = G.GAME.round_resets.blind_tags[kind]
  local t = Tag(key, nil, kind)
  local e = { UIBox = { get_UIE_by_ID = function()
    return { config = { ref_table = t } }
  end } }
  G.FUNCS.skip_blind(e)
  return D.pump()
end

local function positions_for_play(count)
  local n = #G.hand.cards
  if count > n then count = n end
  local forced = nil
  for i, c in ipairs(G.hand.cards) do
    if c.ability and c.ability.forced_selection then forced = i end
  end
  local groups = {}
  for i, c in ipairs(G.hand.cards) do
    local r = c.base.id
    groups[r] = groups[r] or {}
    table.insert(groups[r], i)
  end
  local ranks = {}
  for r, list in pairs(groups) do ranks[#ranks + 1] = { r = r, n = #list } end
  table.sort(ranks, function(a, b)
    if a.n ~= b.n then return a.n > b.n end
    return a.r > b.r
  end)
  local pos, used = {}, {}
  if forced then
    pos[#pos + 1] = forced
    used[forced] = true
  end
  for _, rk in ipairs(ranks) do
    for _, i in ipairs(groups[rk.r]) do
      if #pos < count and not used[i] then
        pos[#pos + 1] = i
        used[i] = true
      end
    end
  end
  table.sort(pos)
  return pos
end

-- Skip small+big, enter the boss, play `disable_after` hands, disable,
-- then play on until round end / game over.
local function run_disable_scenario(sc)
  G.FORCE_BOSS = sc.boss
  local ok, err = D.new_run(sc.seed)
  if not ok then fatal("new_run: ", tostring(err)) end
  emit(sc.seed, sc.boss, "start")
  G.GAME.round_resets.blind_tags.Small = "tag_skip"
  G.GAME.round_resets.blind_tags.Big = "tag_skip"
  emit(sc.seed, sc.boss, "force_tags:tag_skip,tag_skip")
  if sc.most_played then
    G.GAME.current_round.most_played_poker_hand = sc.most_played
    emit(sc.seed, sc.boss, "set_most_played:" .. sc.most_played)
  end
  for _ = 1, 2 do
    local sok, serr = do_skip()
    if not sok then fatal("skip: ", tostring(serr)) end
    emit(sc.seed, sc.boss, "skip")
  end
  local sok, serr = D.select_blind()
  if not sok then fatal("select_blind: ", tostring(serr)) end
  emit(sc.seed, sc.boss, "select_blind")
  local target = sc.boss_chips or 150
  G.GAME.blind.chips = target
  emit(sc.seed, sc.boss, "set_chips:" .. target)

  local plays = 0
  local safety = 0
  while safety < 20 do
    safety = safety + 1
    if G.STATE == G.STATES.SELECTING_HAND then
      if plays == (sc.disable_after or 1) and not G.GAME.blind.disabled then
        G.GAME.blind:disable()
        local dok, derr = D.pump()
        if not dok then fatal("disable pump: ", tostring(derr)) end
        emit(sc.seed, sc.boss, "disable")
      else
        local pos = positions_for_play(5)
        local pok, perr = do_play(pos)
        if not pok then fatal("play: ", tostring(perr)) end
        plays = plays + 1
        emit(sc.seed, sc.boss, "play:" .. table.concat(pos, ","))
      end
    elseif G.STATE == G.STATES.ROUND_EVAL then
      local cok, cerr = D.cash_out()
      if not cok then fatal("cash_out: ", tostring(cerr)) end
      emit(sc.seed, sc.boss, "cash_out")
      emit(sc.seed, sc.boss, "end")
      break
    elseif G.STATE == G.STATES.GAME_OVER then
      emit(sc.seed, sc.boss, "game_over")
      break
    else
      fatal("unexpected state ", state_name())
    end
  end
  G.FORCE_BOSS = nil
end

local SCENARIOS = {
  { seed = "TESTSEED", boss = "bl_wall", boss_chips = 400 },
  { seed = "TESTSEED", boss = "bl_water" },
  -- disable BEFORE the only play, or the round is already lost.
  { seed = "TESTSEED", boss = "bl_needle", boss_chips = 120, disable_after = 0 },
  { seed = "TESTSEED", boss = "bl_manacle" },
  { seed = "TESTSEED", boss = "bl_wheel" },
  { seed = "TESTSEED", boss = "bl_serpent" },
  { seed = "TESTSEED", boss = "bl_ox", most_played = "Pair" },
  { seed = "TESTSEED", boss = "bl_final_bell" },
  { seed = "TESTSEED", boss = "bl_final_leaf", boss_chips = 100 },
  { seed = "TESTSEED", boss = "bl_final_vessel", boss_chips = 450 },
}

for _, sc in ipairs(SCENARIOS) do
  run_disable_scenario(sc)
end
io.flush()
io.stderr:write("boss disable traces complete\n")
