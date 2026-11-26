-- 29.26 package 4: the deck is EMPTY when the blind is selected (Fragile's glass cards shatter until none
-- is left). The deal draws nothing and `update_selecting_hand` calls `end_round()` at once
-- (game.lua:3056-3058), hands left or not: a loss (chips 0 < the blind; Mr. Bones saves only from 25%).
-- Each scenario runs in a fresh LuaJIT process (a game over keeps the event queue busy and leaks into
-- the next scenario), the scenario name is the first argument.
--   deal        plain run, the deck emptied at the blind select
--   deal_bones  the same with Mr. Bones owned (a score of 0 is no save)
--   deal_big    the Small blind first beaten normally, the deck emptied at the Big blind
-- Usage (cwd tools/headless_oracle): BALATRO_SRC=<.../vendor/balatro_src/> luajit ../review24/gen_emptydeal.lua <scenario>
-- Row: ED \t scenario \t step \t state \t hands_left \t discards_left \t hand \t deck \t dollars \t jokers \t round
local D = dofile("driver.lua")
local sc = arg and arg[1] or "deal"
for k, v in pairs(G.P_CENTERS) do
  if not v.demo and not v.wip then v.alerted = true; v.discovered = true; v.unlocked = true end
end
local function sname()
  for k, v in pairs(G.STATES) do if v == G.STATE then return k end end
  return tostring(G.STATE)
end
local function drop(area, n)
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
local function row(step)
  local cr = G.GAME.current_round
  print(table.concat({"ED", sc, step, sname(), cr.hands_left, cr.discards_left, #G.hand.cards, #G.deck.cards,
    G.GAME.dollars, jokers(), G.GAME.round}, "\t"))
end
local function ok(r) return r or G.STATE == G.STATES.GAME_OVER end
local function add_joker(key)
  local card = create_card('Joker', G.jokers, nil, nil, nil, nil, key)
  card:add_to_deck(); G.jokers:emplace(card)
end
assert(D.new_run("EMPTYD01", {}))
G.blind_select_opts = D.H.permissive()
if sc == "deal_bones" then add_joker("j_mr_bones") end
if sc == "deal_big" then
  assert(D.select_blind())
  G.GAME.chips = G.GAME.blind.chips
  assert(D.play({1}))
  if G.STATE == G.STATES.ROUND_EVAL then assert(D.cash_out()) end
  assert(D.end_shop())
  assert(G.STATE == G.STATES.BLIND_SELECT)
end
drop(G.deck, #G.deck.cards)
row("before")
assert(ok(D.select_blind()))
row("select_blind")
