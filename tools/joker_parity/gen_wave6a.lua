-- Wave-6a joker scoring fixtures (docs/JOKER_WAVES.md): the "data-ready"
-- jokers that read run/round game state (dollars, deck counts, tallies,
-- joker slots, skips, and the reset_ancient/castle/idol/mail round cards),
-- played through the REAL evaluate_play / discard flow in the headless
-- oracle.
--
-- Run from tools/headless_oracle:
--   luajit ../joker_parity/gen_wave6a.lua > ../../engine/tests/fixtures/joker_vectors_wave6a.tsv
--
-- Row format (TSV):
--   W6A <combo_id> <jokers> <case> <action> <specs> <globals> <hand|->
--       <score_delta> <dollars_delta> <joker_state>
--
--   jokers  = '+'-joined keys, each optionally "key!<edition>"
--   action  = P<n> (play first n crafted cards) or D<n> (discard them)
--   specs   = ','-joined crafted cards, "H_9" or "H_9*m_stone"
--   globals = ';'-joined k=v snapshot taken right before the action —
--             the Rust test injects these into RoundState.globals.
--
-- Key differences from gen_wave2.lua:
-- * Specs are EMITTED per row (not a battery shared with the Rust test):
--   the ancient/castle/idol/mail batteries are built dynamically from the
--   round's REAL reset_*_card values (common_events.lua:2271-2325), which
--   this script re-rolls once per combo through the real reset functions
--   (their 'anc1'/'cas1'/'idol1'/'mail1' streams are deliberately NOT
--   restored between combos, so every combo gets fresh values). Batteries
--   are fully pre-generated before the first action of a combo.
-- * The globals snapshot is captured AFTER crafting (crafted cards are
--   registered in G.playing_cards, so they count for erosion and the
--   stone/steel tallies) and after a settling pump (Card:update maintains
--   ability tallies / Stencil x_mult / Throwback x_mult each frame).
-- * Combos can set G.GAME.dollars / G.GAME.skips and destroy real deck
--   cards (Bull / Throwback / Erosion / Blue Joker coverage); restore()
--   resets both between combos.
-- * hands_left/discards_left re-pinned before EVERY action (end_round must
--   never run — same rationale as gen_wave2.lua).
-- * Any pump error is FATAL — partial fixtures must never pass.

local D = dofile("driver.lua")
assert(D.new_run("TESTSEED"))
assert(D.select_blind())
G.GAME.blind.chips = 1e300
G.GAME.blind.disabled = true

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

-- The reset_*_card streams are excluded from restore so each combo's
-- re-roll advances them (fresh ancient/castle/idol/mail values per combo).
local function is_reset_stream(k)
  return type(k) == 'string' and
    (k:match('^anc%d') or k:match('^cas%d') or k:match('^idol%d') or k:match('^mail%d'))
end

local function restore(snap)
  for k in pairs(G.GAME.pseudorandom) do
    if not is_reset_stream(k) then G.GAME.pseudorandom[k] = nil end
  end
  for k, v in pairs(snap.pseudorandom) do
    if not is_reset_stream(k) then G.GAME.pseudorandom[k] = v end
  end
  G.GAME.chips = snap.chips
  G.GAME.dollars = snap.dollars
  G.GAME.skips = 0
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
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

local function sweep_playing_cards()
  for i = #G.playing_cards, 1, -1 do
    if G.playing_cards[i].REMOVED then table.remove(G.playing_cards, i) end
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
  sweep_playing_cards()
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

-- Permanently destroy n ("all") REAL cards from the deck (Erosion / Blue
-- Joker coverage: shrinks G.playing_cards below starting_deck_size).
local function destroy_real(n)
  local count = (n == "all") and #G.deck.cards or n
  for _ = 1, count do
    local c = G.deck.cards[#G.deck.cards]
    if not c then break end
    G.deck:remove_card(c)
    c:remove()
  end
  sweep_playing_cards()
  compact_registry()
end

-- Spec "H_9" (base) or "H_9*m_stone" (enhanced).
local function craft_hand(specs)
  clear_areas()
  for _, spec in ipairs(specs) do
    local k, center = spec:match("^([^*]+)%*(.+)$")
    if not k then k, center = spec, 'c_base' end
    if not G.P_CARDS[k] or not G.P_CENTERS[center] then
      fatal("BAD CARD SPEC: ", spec)
    end
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[k], G.P_CENTERS[center],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    -- Register like create_playing_card (common_events.lua:1935): crafted
    -- cards must count in G.playing_cards (Erosion, stone/steel tallies).
    -- clear_areas' REMOVED sweep drops them again when destroyed.
    table.insert(G.playing_cards, card)
    G.hand:emplace(card)
  end
end

local function pin_round()
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
end

local SUIT_LETTER = { Spades = 'S', Hearts = 'H', Clubs = 'C', Diamonds = 'D' }
-- Opposite-color partner: a guaranteed non-matching suit.
local OTHER = { S = 'H', H = 'S', C = 'D', D = 'C' }
local function rank_letter(id)
  if id == 10 then return 'T' end
  if id == 11 then return 'J' end
  if id == 12 then return 'Q' end
  if id == 13 then return 'K' end
  if id == 14 then return 'A' end
  return tostring(id)
end

-- Snapshot of every JokerGlobals field the wave-6a jokers read, taken right
-- before an action (after crafting + settling pump). Tallies mirror the
-- Card:update loops (card.lua:4185-4207) over G.playing_cards.
local function capture_globals()
  local stone, steel = 0, 0
  for _, v in ipairs(G.playing_cards) do
    if v.config.center == G.P_CENTERS.m_stone then stone = stone + 1 end
    if v.config.center == G.P_CENTERS.m_steel then steel = steel + 1 end
  end
  local cr = G.GAME.current_round
  return string.format(
    "dollars=%.17g;deck=%d;sds=%d;pcc=%d;stone=%d;steel=%d;slots=%d;skips=%d;anc=%s;cas=%s;idol=%d%s;mail=%d",
    G.GAME.dollars + (G.GAME.dollar_buffer or 0), #G.deck.cards,
    G.GAME.starting_deck_size, #G.playing_cards, stone, steel,
    G.jokers.config.card_limit, G.GAME.skips or 0,
    SUIT_LETTER[cr.ancient_card.suit], SUIT_LETTER[cr.castle_card.suit],
    cr.idol_card.id or 0, SUIT_LETTER[cr.idol_card.suit], cr.mail_card.id or 0)
end

-- Play the first n crafted cards; return chips delta + dollars delta.
local function play_n(n)
  pin_round()
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before_c, before_d = G.GAME.chips, G.GAME.dollars
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, nil, err end
  return G.GAME.chips - before_c, G.GAME.dollars - before_d
end

-- Discard the first n crafted cards; return dollars delta (Mail-In Rebate
-- pays during the discard flow).
local function discard_n(n)
  pin_round()
  G.hand:unhighlight_all()
  for i = 1, n do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before_d = G.GAME.dollars
  G.FUNCS.discard_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then return nil, err end
  return G.GAME.dollars - before_d
end

-- m = ability.mult, xm = ability.x_mult (Throwback / Stencil update state),
-- ch = ability.extra.chips when extra is a table (Castle's scaling) else 0.
-- %.17g round-trips doubles; the Rust test parses and compares numerically.
local function joker_state_str()
  local t = {}
  for _, jk in ipairs(G.jokers.cards) do
    local a = jk.ability
    local ch = (type(a.extra) == 'table' and a.extra.chips) or 0
    t[#t + 1] = string.format("%s[m=%.17g,xm=%.17g,ch=%.17g]",
      jk.config.center_key, a.mult, a.x_mult, ch)
  end
  return table.concat(t, ";")
end

-- ---------------------------------------------------------------- batteries

-- Static battery: trigger + non-trigger coverage for the globals-only
-- jokers (Bull / Blue / Erosion / Stone / Steel / Blackboard / Stencil /
-- Throwback / Raised Fist), incl. held-card shapes (all-black, wild, stone,
-- duplicate-lowest, empty) and a discard no-op.
local function static_battery()
  return {
    { name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
    { name = "black_held", cards = { "H_T", "S_4", "C_4", "S_8", "C_2" }, play = 1 },
    { name = "flushS", cards = { "S_2", "S_6", "S_9", "S_J", "S_A" }, play = 5 },
    { name = "flushH", cards = { "H_2", "H_5", "H_9", "H_J", "H_K" }, play = 5 },
    { name = "flushC", cards = { "C_3", "C_6", "C_9", "C_Q", "C_K" }, play = 5 },
    { name = "flushD", cards = { "D_2", "D_4", "D_7", "D_9", "D_J" }, play = 5 },
    { name = "stone_steel", cards = { "H_9*m_stone", "S_9", "C_2*m_steel", "D_3", "H_2" }, play = 2 },
    { name = "dup2_held", cards = { "H_5", "S_5", "C_2", "D_2", "H_K" }, play = 2 },
    { name = "wild_held", cards = { "H_9", "S_9", "D_3*m_wild", "S_6", "C_7" }, play = 2 },
    { name = "disc_mixed", cards = { "H_2", "S_5", "C_8", "D_K", "H_A" }, discard = 3 },
    { name = "ace_solo", cards = { "S_A", "H_9", "C_4", "D_3", "H_2" }, play = 1 },
  }
end

-- Built from the ROUND's ancient suit: matching flush, matching pair, wild
-- counts, non-matching flush.
local function ancient_battery()
  local a = SUIT_LETTER[G.GAME.current_round.ancient_card.suit]
  local o = OTHER[a]
  return {
    { name = "anc_flush", cards = { a .. "_2", a .. "_5", a .. "_9", a .. "_J", a .. "_K" }, play = 5 },
    { name = "anc_pair", cards = { a .. "_9", o .. "_9", o .. "_4", o .. "_3", a .. "_2" }, play = 2 },
    { name = "anc_wild", cards = { o .. "_3*m_wild", a .. "_6", a .. "_9", a .. "_J", a .. "_Q" }, play = 5 },
    { name = "anc_none", cards = { o .. "_2", o .. "_6", o .. "_9", o .. "_J", o .. "_K" }, play = 5 },
    { name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
  }
end

-- Built from the ROUND's castle suit: discards grow extra.chips per
-- matching card (wilds match, stone / off-suit don't), plays cash it in.
local function castle_battery()
  local c = SUIT_LETTER[G.GAME.current_round.castle_card.suit]
  local o = OTHER[c]
  return {
    { name = "cas_disc3", cards = { c .. "_2", c .. "_7", c .. "_J", o .. "_5", o .. "_9" }, discard = 3 },
    { name = "cas_play", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
    { name = "cas_wild_stone", cards = { o .. "_4*m_wild", c .. "_8*m_stone", c .. "_6", o .. "_2", o .. "_3" }, discard = 3 },
    { name = "cas_play2", cards = { "H_T", "S_T", "C_4", "D_3", "H_2" }, play = 2 },
    { name = "cas_disc_none", cards = { o .. "_2", o .. "_6", o .. "_9", o .. "_J", c .. "_K" }, discard = 3 },
    { name = "cas_play3", cards = { "H_5", "S_5", "C_4", "D_3", "H_2" }, play = 2 },
  }
end

-- Built from the ROUND's idol card (rank id + suit): exact card (x2),
-- two copies (x2 twice), wild of the idol rank (matches any suit), stone
-- of the idol rank (get_id never matches), same suit + other rank.
local function idol_battery()
  local cr = G.GAME.current_round
  local s = SUIT_LETTER[cr.idol_card.suit]
  local id = cr.idol_card.id
  local r = rank_letter(id)
  local o = OTHER[s]
  local ro = (id ~= 9) and '9' or '8'
  local f1 = (id ~= 3) and '3' or '4'
  local f2 = (id ~= 6) and '6' or '7'
  return {
    { name = "idol_pair", cards = { s .. "_" .. r, o .. "_" .. r, "C_" .. f1, "D_" .. f2, "H_" .. f1 }, play = 2 },
    { name = "idol_two", cards = { s .. "_" .. r, s .. "_" .. r, "C_" .. f1, "D_" .. f2, "H_" .. f1 }, play = 2 },
    { name = "idol_wild", cards = { o .. "_" .. r .. "*m_wild", "C_" .. f1, "D_" .. f2 }, play = 1 },
    { name = "idol_stone", cards = { s .. "_" .. r .. "*m_stone", "D_" .. f2, "H_" .. f1 }, play = 2 },
    { name = "idol_off", cards = { s .. "_" .. ro, "C_" .. f1, "D_" .. f2 }, play = 1 },
    { name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
  }
end

-- Built from the ROUND's mail rank id: $5 per discarded card of the rank
-- (stone of the rank never matches), plus a played (non-paying) case.
local function mail_battery()
  local m = G.GAME.current_round.mail_card.id
  local r = rank_letter(m)
  local f1 = (m ~= 5) and '5' or '6'
  local f2 = (m ~= 9) and '9' or '8'
  return {
    { name = "mail_disc2", cards = { "H_" .. r, "S_" .. r, "C_" .. f1, "D_" .. f2, "H_" .. f1 }, discard = 3 },
    { name = "mail_stone", cards = { "D_" .. r .. "*m_stone", "C_" .. r, "H_" .. f2, "S_" .. f1 }, discard = 2 },
    { name = "mail_none", cards = { "C_" .. f1, "D_" .. f2, "H_" .. f1, "S_" .. f2, "C_" .. f2 }, discard = 3 },
    { name = "mail_play", cards = { "H_" .. r, "S_" .. r, "C_" .. f1, "D_" .. f2, "H_" .. f2 }, play = 2 },
  }
end

local function concat_batteries(...)
  local out = {}
  for _, b in ipairs({ ... }) do
    for _, case in ipairs(b) do out[#out + 1] = case end
  end
  return out
end

-- ------------------------------------------------------------------ combos

-- jokers: { {key=..., edition=...}, ... }; setup: dollars / skips / destroy;
-- battery: builder name (resolved AFTER the per-combo reset_* re-roll).
local COMBOS = {
  { id = "bull_broke", jokers = { { key = "j_bull" } }, dollars = 0, battery = "static" },
  { id = "bull_rich", jokers = { { key = "j_bull" } }, dollars = 13, battery = "static" },
  { id = "blue", jokers = { { key = "j_blue_joker" } }, battery = "static" },
  { id = "erosion_full", jokers = { { key = "j_erosion" } }, battery = "static" },
  { id = "stone", jokers = { { key = "j_stone" } }, battery = "static_stones" },
  { id = "steel", jokers = { { key = "j_steel_joker" } }, battery = "static_steels" },
  { id = "stone_steel", jokers = { { key = "j_stone" }, { key = "j_steel_joker" } }, battery = "static" },
  { id = "blackboard", jokers = { { key = "j_blackboard" } }, battery = "static" },
  { id = "stencil_solo", jokers = { { key = "j_stencil" } }, battery = "static" },
  -- Helper jokers deliberately have no table `extra.chips` (the state
  -- string's ch slot must stay 0 — wave-1 Rust jokers hardcode configs).
  { id = "stencil_full", jokers = { { key = "j_stencil" }, { key = "j_joker" }, { key = "j_odd_todd" },
    { key = "j_even_steven" }, { key = "j_greedy_joker" } }, battery = "static" },
  { id = "stencil_neg", jokers = { { key = "j_stencil" }, { key = "j_joker", edition = "negative" } },
    battery = "static" },
  { id = "throwback2", jokers = { { key = "j_throwback" } }, skips = 2, battery = "static" },
  { id = "throwback0", jokers = { { key = "j_throwback" } }, skips = 0, battery = "static" },
  { id = "raised_fist", jokers = { { key = "j_raised_fist" } }, battery = "static_fist" },
  { id = "ancient", jokers = { { key = "j_ancient" } }, battery = "ancient" },
  { id = "castle", jokers = { { key = "j_castle" } }, battery = "castle" },
  { id = "idol", jokers = { { key = "j_idol" } }, battery = "idol" },
  { id = "mail", jokers = { { key = "j_mail" } }, battery = "mail" },
  { id = "mail_bull", jokers = { { key = "j_mail" }, { key = "j_bull" } }, dollars = 0, battery = "mail_plays" },
  { id = "castle_board", jokers = { { key = "j_castle" }, { key = "j_blackboard" } }, battery = "castle_board" },
  { id = "thrw_stencil", jokers = { { key = "j_throwback" }, { key = "j_stencil" } }, skips = 1,
    battery = "static" },
  { id = "ancient_idol", jokers = { { key = "j_ancient" }, { key = "j_idol" } }, battery = "ancient_idol" },
  { id = "fist_board", jokers = { { key = "j_raised_fist" }, { key = "j_blackboard" } }, battery = "static_fist" },
  -- DESTRUCTIVE COMBOS LAST: destroyed real cards never come back, so
  -- everything after erosion_10 runs on a shrunken pool.
  { id = "erosion_10", jokers = { { key = "j_erosion" } }, destroy = 10, battery = "static" },
  -- Deck fully destroyed: Blue Joker's `#G.deck.cards > 0` gate goes silent
  -- while Erosion fires big. Its battery must never leave the hand empty
  -- (the oracle's update loop never quiesces with hand AND deck empty).
  { id = "blue_erosion_empty", jokers = { { key = "j_blue_joker" }, { key = "j_erosion" } },
    destroy = "all", battery = "static_short" },
}

local function build_battery(name)
  if name == "static" then return static_battery() end
  if name == "static_short" then
    -- Never plays/discards the whole crafted hand (see blue_erosion_empty).
    return {
      { name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
      { name = "black_held", cards = { "H_T", "S_4", "C_4", "S_8", "C_2" }, play = 1 },
      { name = "spades4", cards = { "S_2", "S_6", "S_9", "S_J", "S_A" }, play = 4 },
      { name = "hearts4", cards = { "H_2", "H_5", "H_9", "H_J", "H_K" }, play = 4 },
      { name = "clubs3", cards = { "C_3", "C_6", "C_9", "C_Q", "C_K" }, play = 3 },
      { name = "diamonds3", cards = { "D_2", "D_4", "D_7", "D_9", "D_J" }, play = 3 },
      { name = "disc_mixed", cards = { "H_2", "S_5", "C_8", "D_K", "H_A" }, discard = 3 },
      { name = "ace_solo", cards = { "S_A", "H_9", "C_4", "D_3", "H_2" }, play = 1 },
    }
  end
  if name == "static_stones" then
    return concat_batteries(static_battery(), {
      { name = "stones3", cards = { "H_5*m_stone", "S_5*m_stone", "D_3", "C_9*m_stone", "H_2" }, play = 3 },
    })
  end
  if name == "static_steels" then
    return concat_batteries(static_battery(), {
      { name = "steels2", cards = { "H_9", "S_9", "C_5*m_steel", "D_5*m_steel", "H_2" }, play = 2 },
    })
  end
  if name == "static_fist" then
    return concat_batteries(static_battery(), {
      { name = "stone_lowest", cards = { "H_9", "S_9", "C_2*m_stone", "D_5", "H_K" }, play = 2 },
    })
  end
  if name == "ancient" then return ancient_battery() end
  if name == "castle" then return castle_battery() end
  if name == "idol" then return idol_battery() end
  if name == "mail" then return mail_battery() end
  if name == "mail_plays" then
    return concat_batteries(mail_battery(), {
      { name = "pair9", cards = { "H_9", "S_9", "C_4", "D_3", "H_2" }, play = 2 },
      { name = "flushH", cards = { "H_2", "H_5", "H_9", "H_J", "H_K" }, play = 5 },
    })
  end
  if name == "castle_board" then
    return concat_batteries(castle_battery(), {
      { name = "black_held", cards = { "H_T", "S_4", "C_4", "S_8", "C_2" }, play = 1 },
      { name = "flushS", cards = { "S_2", "S_6", "S_9", "S_J", "S_A" }, play = 5 },
    })
  end
  if name == "ancient_idol" then
    return concat_batteries(ancient_battery(), idol_battery())
  end
  fatal("UNKNOWN BATTERY: ", name)
end

-- -------------------------------------------------------------------- main

local base = snapshot()
local emitted = 0
for _, combo in ipairs(COMBOS) do
  clear_jokers()
  restore(base)
  -- Re-roll the round cards through the REAL reset functions; their streams
  -- are not restored, so every combo reads fresh values.
  reset_ancient_card()
  reset_castle_card()
  reset_idol_card()
  reset_mail_rank()
  if combo.dollars then G.GAME.dollars = combo.dollars end
  if combo.skips then G.GAME.skips = combo.skips end
  local joker_tokens = {}
  for _, spec in ipairs(combo.jokers) do
    if not G.P_CENTERS[spec.key] then fatal("UNKNOWN JOKER KEY: ", spec.key) end
    add_joker(spec.key, spec.edition)
    joker_tokens[#joker_tokens + 1] = spec.key .. (spec.edition and ("!" .. spec.edition) or "")
  end
  -- Pump BEFORE any destruction: the hand still holds the previous combo's
  -- leftovers, and the update loop never quiesces with hand + deck both
  -- empty. The destroy step then runs unpumped; the next pump happens after
  -- the first craft (hand non-empty again).
  local ok, err = D.pump()
  if not ok then fatal("pump error after add_joker [", combo.id, "]: ", tostring(err)) end
  if combo.destroy then
    clear_areas() -- real hand cards go back to the deck first
    destroy_real(combo.destroy)
  end
  local jokers_field = table.concat(joker_tokens, "+")
  -- Battery fully pre-generated before the first action (specs must never
  -- depend on mid-battery state).
  local battery = build_battery(combo.battery)
  for _, case in ipairs(battery) do
    craft_hand(case.cards)
    -- Settle Card:update (tallies, Stencil/Throwback x_mult) before the
    -- globals snapshot and the action.
    local pok, perr = D.pump()
    if not pok then fatal("pump error after craft [", combo.id, " ", case.name, "]: ", tostring(perr)) end
    local globals = capture_globals()
    local specs = table.concat(case.cards, ",")
    if case.play then
      local cdelta, ddelta, aerr = play_n(case.play)
      if not cdelta then
        fatal("FATAL play [", combo.id, " ", case.name, "]: ", tostring(aerr))
      end
      io.write("W6A\t", combo.id, "\t", jokers_field, "\t", case.name, "\tP", case.play,
        "\t", specs, "\t", globals, "\t", G.GAME.last_hand_played, "\t",
        string.format("%.0f", cdelta), "\t", string.format("%.17g", ddelta), "\t",
        joker_state_str(), "\n")
    else
      local ddelta, aerr = discard_n(case.discard)
      if not ddelta then
        fatal("FATAL discard [", combo.id, " ", case.name, "]: ", tostring(aerr))
      end
      io.write("W6A\t", combo.id, "\t", jokers_field, "\t", case.name, "\tD", case.discard,
        "\t", specs, "\t", globals, "\t-\t0\t", string.format("%.17g", ddelta), "\t",
        joker_state_str(), "\n")
    end
    emitted = emitted + 1
  end
end
io.flush()
io.stderr:write("emitted ", emitted, " wave-6a joker fixtures\n")
