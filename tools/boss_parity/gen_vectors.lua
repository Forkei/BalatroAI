-- Boss-blind parity traces: drives the REAL game (headless oracle) through
-- small+big+BOSS rounds with the ante-1 boss FORCED via G.FORCE_BOSS
-- (common_events.lua:2347), plus skip-blind scenarios with forced tags.
-- Every action line carries the exact positions used, so the Rust test
-- replays the file verbatim (no policy logic on the Rust side).
--
-- Run from tools/headless_oracle:
--   luajit ../boss_parity/gen_vectors.lua > ../../engine/tests/fixtures/boss_vectors.tsv
--
-- Line format (TSV):
--   T seed boss action state chips dollars hands_left discards_left ante
--     round blind_name blind_chips disabled triggered hand deck_count
--     hand_size most_played levels tags jokers skips
-- hand: card keys in hand order, each with flag suffixes v=face-down,
-- !=debuffed, *=forced-selection. levels: "level.played" per hand type in
-- the fixed HAND_TYPES order. tags/jokers: "-" when empty.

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

-- Play/discard with explicit 1-based positions. A forced-selection card
-- (Cerulean Bell) is already highlighted and survives unhighlight_all
-- (cardarea.lua:201-208); adding it again would duplicate it, so skip it.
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

local function do_discard(positions)
  G.hand:unhighlight_all()
  for _, i in ipairs(positions) do
    G.hand:add_to_highlighted(G.hand.cards[i])
  end
  G.FUNCS.discard_cards_from_highlighted()
  return D.pump()
end

-- The verbatim most_played scan (state_events.lua:129-137) iterates
-- pairs(G.GAME.hands) — standalone LuaJIT's hash order, which differs from
-- the SHIPPED binary's (captured live via harness certdiag 2026-07-17).
-- Re-run the scan with the shipped order (later-wins on ties, exactly the
-- vanilla `_order` bug semantics) so fixtures encode shipped behavior.
-- Keep in sync with engine/src/scoring.rs HANDS_PAIRS_ORDER.
local function fix_most_played_shipped()
  local best, bp = 'High Card', -1
  for _, k in ipairs(SHIPPED_HANDS_PAIRS_ORDER) do
    local v = G.GAME.hands[k]
    if v.played >= bp then
      bp = v.played
      best = k
    end
  end
  G.GAME.current_round.most_played_poker_hand = best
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

local function add_joker(key)
  if not G.P_CENTERS[key] then fatal("unknown joker key ", key) end
  local card = Card(G.jokers.T.x, G.jokers.T.y, G.CARD_W, G.CARD_H,
    nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.jokers:emplace(card)
end

-- Deterministic policy, all decisions recorded as explicit actions (the
-- Rust test replays positions verbatim, so only the generator needs it):
-- * one discard of positions 6,7,8 before the first play (when allowed and
--   no forced card is present);
-- * plays group cards by rank (largest groups first, higher rank breaking
--   ties) so pairs/trips/full houses actually score; a forced-selection
--   card (Cerulean Bell) is always included; the second play of a boss
--   round takes 3 cards (exercises The Psychic and repetition bosses).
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

-- One scenario: forced boss + optional pre-actions + optional skips.
-- Runs small/big/boss (skipping as configured) and stops after the shop
-- that follows the boss, or at game over.
local function run_scenario(sc)
  G.FORCE_BOSS = sc.boss
  local ok, err = D.new_run(sc.seed)
  if not ok then fatal("new_run: ", tostring(err)) end
  emit(sc.seed, sc.boss, "start")
  if sc.tags then
    G.GAME.round_resets.blind_tags.Small = sc.tags[1]
    G.GAME.round_resets.blind_tags.Big = sc.tags[2]
    emit(sc.seed, sc.boss, "force_tags:" .. sc.tags[1] .. "," .. sc.tags[2])
  end
  if sc.jokers then
    for _, k in ipairs(sc.jokers) do add_joker(k) end
    local jok, jerr = D.pump()
    if not jok then fatal("add_jokers pump: ", tostring(jerr)) end
    emit(sc.seed, sc.boss, "add_jokers:" .. table.concat(sc.jokers, ","))
  end
  for _, lv in ipairs(sc.levelups or {}) do
    level_up_hand(G.deck.cards[1], lv[1], true, lv[2])
    local lok, lerr = D.pump()
    if not lok then fatal("levelup pump: ", tostring(lerr)) end
    emit(sc.seed, sc.boss, "levelup:" .. lv[1] .. ":" .. lv[2])
  end
  if sc.most_played then
    G.GAME.current_round.most_played_poker_hand = sc.most_played
    emit(sc.seed, sc.boss, "set_most_played:" .. sc.most_played)
  end

  local safety = 0
  while safety < 60 do
    safety = safety + 1
    if G.STATE == G.STATES.BLIND_SELECT then
      local on_deck = G.GAME.blind_on_deck
      local skip = (on_deck == 'Small' and sc.skip_small)
        or (on_deck == 'Big' and sc.skip_big)
      if skip then
        local sok, serr = do_skip()
        if not sok then fatal("skip: ", tostring(serr)) end
        emit(sc.seed, sc.boss, "skip")
      else
        local sok, serr = D.select_blind()
        if not sok then fatal("select_blind: ", tostring(serr)) end
        emit(sc.seed, sc.boss, "select_blind")
        -- Shrink the blind so scripted rounds stay winnable in a few
        -- plays (recorded as an explicit action; the natural chip amount
        -- was already recorded on the select_blind line).
        local target
        if on_deck == 'Small' then
          target = 100
        elseif on_deck == 'Big' then
          target = 130
        else
          target = sc.boss_chips or 150
        end
        G.GAME.blind.chips = target
        emit(sc.seed, sc.boss, "set_chips:" .. target)
      end
    elseif G.STATE == G.STATES.SELECTING_HAND then
      local cr = G.GAME.current_round
      local forced = nil
      for _, c in ipairs(G.hand.cards) do
        if c.ability and c.ability.forced_selection then forced = true end
      end
      if cr.hands_played == 0 and cr.discards_left > 0
        and #G.hand.cards >= 8 and not forced then
        local dok, derr = do_discard({ 6, 7, 8 })
        if not dok then fatal("discard: ", tostring(derr)) end
        emit(sc.seed, sc.boss, "discard:6,7,8")
      else
        local count = 5
        if G.GAME.blind.boss and cr.hands_played == 1 then count = 3 end
        local was_boss_round = G.GAME.blind and G.GAME.blind.boss and true or false
        local pos = positions_for_play(count)
        local pok, perr = do_play(pos)
        if not pok then fatal("play: ", tostring(perr)) end
        -- Boss round just won -> the oracle ran the most_played scan in
        -- ITS pairs order; redo it in the shipped order before recording.
        if was_boss_round and G.STATE ~= G.STATES.SELECTING_HAND
          and G.STATE ~= G.STATES.GAME_OVER then
          fix_most_played_shipped()
        end
        emit(sc.seed, sc.boss, "play:" .. table.concat(pos, ","))
      end
    elseif G.STATE == G.STATES.ROUND_EVAL then
      local cok, cerr = D.cash_out()
      if not cok then fatal("cash_out: ", tostring(cerr)) end
      emit(sc.seed, sc.boss, "cash_out")
    elseif G.STATE == G.STATES.SHOP then
      local eok, eerr = D.end_shop()
      if not eok then fatal("end_shop: ", tostring(eerr)) end
      emit(sc.seed, sc.boss, "end_shop")
      if G.GAME.round_resets.ante >= 2 then
        emit(sc.seed, sc.boss, "end")
        break
      end
    elseif G.STATE == G.STATES.GAME_OVER then
      emit(sc.seed, sc.boss, "game_over")
      break
    else
      fatal("unexpected state ", state_name())
    end
  end
  if safety >= 60 then fatal("scenario did not terminate: ", sc.boss) end
  G.FORCE_BOSS = nil
end

local REGULAR = {
  'bl_hook', 'bl_ox', 'bl_house', 'bl_wall', 'bl_wheel', 'bl_arm', 'bl_club',
  'bl_fish', 'bl_psychic', 'bl_goad', 'bl_water', 'bl_window', 'bl_manacle',
  'bl_eye', 'bl_mouth', 'bl_plant', 'bl_serpent', 'bl_pillar', 'bl_needle',
  'bl_head', 'bl_tooth', 'bl_flint', 'bl_mark',
}
local TWO_SEED = { bl_hook = true, bl_wheel = true, bl_fish = true }

-- Per-boss chip targets where the default (150) is unreachable under the
-- boss's own restriction — or must stretch over several plays so the
-- restriction actually fires (Eye/Mouth need a repeated hand type).
local BOSS_CHIPS = {
  bl_eye = 200, bl_mouth = 200, bl_needle = 40, bl_final_leaf = 12,
}

local SCENARIOS = {}
for _, boss in ipairs(REGULAR) do
  SCENARIOS[#SCENARIOS + 1] =
    { seed = "TESTSEED", boss = boss, boss_chips = BOSS_CHIPS[boss] }
  if TWO_SEED[boss] then
    SCENARIOS[#SCENARIOS + 1] =
      { seed = "AAAAAAAA", boss = boss, boss_chips = BOSS_CHIPS[boss] }
  end
end
-- The Arm needs leveled hands; The Ox needs a most-played hand that the
-- policy actually plays.
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_arm",
  levelups = { { "High Card", 2 }, { "Pair", 2 }, { "Two Pair", 2 },
    { "Three of a Kind", 2 }, { "Flush", 2 }, { "Straight", 2 },
    { "Full House", 2 } } }
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_ox",
  most_played = "Pair" }
SCENARIOS[#SCENARIOS + 1] = { seed = "AAAAAAAA", boss = "bl_ox",
  most_played = "High Card" }
-- Showdown bosses, forced at ante 1 (FORCE_BOSS skips eligibility).
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_final_bell" }
SCENARIOS[#SCENARIOS + 1] = { seed = "AAAAAAAA", boss = "bl_final_bell" }
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_final_leaf",
  boss_chips = BOSS_CHIPS.bl_final_leaf }
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_final_vessel" }
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_final_heart",
  jokers = { "j_joker", "j_jolly", "j_zany" } }
SCENARIOS[#SCENARIOS + 1] = { seed = "AAAAAAAA", boss = "bl_final_heart",
  jokers = { "j_joker", "j_jolly", "j_zany" } }
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_final_acorn",
  jokers = { "j_joker", "j_jolly", "j_zany", "j_mad" } }
SCENARIOS[#SCENARIOS + 1] = { seed = "AAAAAAAA", boss = "bl_final_acorn",
  jokers = { "j_joker", "j_jolly", "j_zany", "j_mad", "j_half" } }
SCENARIOS[#SCENARIOS + 1] = { seed = "BALATRO1", boss = "bl_final_acorn",
  jokers = { "j_joker", "j_jolly", "j_zany", "j_mad", "j_half" } }
-- Skip-blind + tag scenarios (implemented, self-contained tags only).
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_club",
  tags = { "tag_skip", "tag_skip" }, skip_small = true, skip_big = true }
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_head",
  tags = { "tag_investment", "tag_juggle" }, skip_small = true, skip_big = true }
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_goad",
  tags = { "tag_double", "tag_skip" }, skip_small = true, skip_big = true }
SCENARIOS[#SCENARIOS + 1] = { seed = "TESTSEED", boss = "bl_window",
  tags = { "tag_orbital", "tag_economy" }, skip_small = true, skip_big = true }
SCENARIOS[#SCENARIOS + 1] = { seed = "AAAAAAAA", boss = "bl_club",
  tags = { "tag_skip", "tag_handy" }, skip_big = true }
SCENARIOS[#SCENARIOS + 1] = { seed = "AAAAAAAA", boss = "bl_head",
  tags = { "tag_skip", "tag_garbage" }, skip_big = true }

-- Optional CLI filter: `luajit gen_vectors.lua bl_eye bl_mouth` regenerates
-- only those bosses' scenarios (for splicing into an existing fixture).
local filter = nil
if arg and arg[1] then
  filter = {}
  for _, a in ipairs(arg) do filter[a] = true end
end

for _, sc in ipairs(SCENARIOS) do
  if not filter or filter[sc.boss] then
    run_scenario(sc)
  end
end
io.flush()
io.stderr:write("boss parity traces complete\n")
