-- Review finding (section 24.9, training F1): when the hand AND the deck are empty while selecting,
-- the real game calls end_round() at once (game.lua:3056-3058), with hands left. Chips below the
-- blind = game over (Mr. Bones may save it), chips >= blind = round won.
-- Scenarios (the deck is emptied and the hand trimmed after the blind is selected):
--   play      hand 7, plays of 3, 3, 1 cards, hands_left 4 -> game over after the last play
--   discard   hand 7, discards of 5 and 2
--   bones     as play, Mr. Bones owned, chips 300 of 1000 (>= 25%) -> saved
--   hanged    hand 2, a Hanged Man destroys both cards
-- Usage (cwd tools/headless_oracle): BALATRO_SRC=<.../vendor/balatro_src/> luajit ../review24/gen_emptyhand.lua
-- Row: EH \t scenario \t step \t state \t hands_left \t discards_left \t hand \t deck \t dollars \t jokers
local D = dofile("driver.lua")
local function full()
  for k, v in pairs(G.P_CENTERS) do
    if not v.demo and not v.wip then v.alerted = true; v.discovered = true; v.unlocked = true end
  end
end
local function sname()
  for k, v in pairs(G.STATES) do if v == G.STATE then return k end end
  return tostring(G.STATE)
end
local function drop(area, n)   -- remove n cards (from the end) from an area
  for _ = 1, n do
    local c = area.cards[#area.cards]
    area:remove_card(c); c:remove()
  end
end
local function jokers()
  local t = {}
  for _, j in ipairs(G.jokers.cards) do t[#t+1] = j.config.center.key end
  return #t > 0 and table.concat(t, ",") or "-"
end
local function row(sc, step)
  local cr = G.GAME.current_round
  print(table.concat({"EH", sc, step, sname(), cr.hands_left, cr.discards_left, #G.hand.cards, #G.deck.cards, G.GAME.dollars, jokers()}, "\t"))
end
local SEED = "EMPTYH01"
local function start(sc, hand_n)
  full()
  assert(D.new_run(SEED, {}))
  G.blind_select_opts = D.H.permissive()
  assert(D.select_blind())
  drop(G.deck, #G.deck.cards)
  drop(G.hand, #G.hand.cards - hand_n)
  G.GAME.blind.chips = 1000
  assert(D.pump())
  row(sc, "start")
end
-- A game over keeps the update loop busy (no quiescence): accept the frame cap there.
local function ok(r) return r or G.STATE == G.STATES.GAME_OVER end
local function add_joker(key)
  local card = create_card('Joker', G.jokers, nil, nil, nil, nil, key)
  card:add_to_deck(); G.jokers:emplace(card)
end

start("play", 7)
assert(ok(D.play({1,2,3}))); row("play", "play3")
assert(ok(D.play({1,2,3}))); row("play", "play3b")
assert(ok(D.play({1}))); row("play", "play1")

start("discard", 7)
assert(ok(D.discard({1,2,3,4,5}))); row("discard", "discard5")
assert(ok(D.discard({1,2}))); row("discard", "discard2")

start("bones", 7)
add_joker("j_mr_bones")
G.GAME.chips = 300
assert(D.pump()); row("bones", "with_bones")
assert(ok(D.play({1,2,3}))); row("bones", "play3")
assert(ok(D.play({1,2,3}))); row("bones", "play3b")
assert(ok(D.play({1}))); row("bones", "play1")
if G.STATE == G.STATES.ROUND_EVAL then assert(D.cash_out()); row("bones", "cash_out") end

start("hanged", 2)
local used = create_card('Tarot', G.consumeables, nil, nil, nil, nil, 'c_hanged_man')
used:add_to_deck(); G.consumeables:emplace(used)
G.hand:unhighlight_all()
for _, c in ipairs(G.hand.cards) do G.hand:add_to_highlighted(c) end
used:update(1 / 60)
G.FUNCS.use_card({ config = { ref_table = used } })
assert(ok(D.pump())); row("hanged", "use_hanged_man")
