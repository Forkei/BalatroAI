-- What the REAL game does at the numeric edge (probe, no fixture):
--   1. number_format of inf / nan / 1e308 (the "naneinf" string);
--   2. an infinite round score against a finite blind (ante 38) and against the
--      first NaN blind (ante 39): is the round cleared? does the run end?
--   3. the Lua comparison used by the game, chips - blind >= 0, for the corner
--      cases (inf - inf, inf - nan, finite - nan).
--
-- Run from tools/headless_oracle:
--   BALATRO_SRC=/path/to/balatro_src/ luajit ../frontier/edge_probe.lua

local D = dofile("driver.lua")

print("number_format(math.huge) =", number_format(math.huge))
print("number_format(-math.huge) =", number_format(-math.huge))
print("number_format(0/0) =", number_format(0 / 0))
print("number_format(1.7e308) =", number_format(1.7e308))
print("inf - inf >= 0:", (math.huge - math.huge) >= 0, " inf - nan >= 0:", (math.huge - 0 / 0) >= 0,
  " 1e300 - nan >= 0:", (1e300 - 0 / 0) >= 0, " inf - 1e289 >= 0:", (math.huge - 1e289) >= 0)

local function probe(ante)
  assert(D.new_run("EDGE" .. ante))
  assert(D.select_blind())
  -- impose the ante's requirement exactly as Blind:set_blind does (blind.lua:107)
  G.GAME.round_resets.ante = ante
  G.GAME.blind.chips = get_blind_amount(ante) * G.GAME.blind.mult * G.GAME.starting_params.ante_scaling
  G.GAME.chips = 0
  io.write(string.format("ante %d: blind.chips = %s (%s)\n", ante, tostring(G.GAME.blind.chips),
    number_format(G.GAME.blind.chips)))
  -- the best one-card hand, then pretend the engine scored math.huge on it
  G.hand:unhighlight_all()
  G.hand:add_to_highlighted(G.hand.cards[1])
  G.FUNCS.play_cards_from_highlighted()
  assert(D.pump())
  local before = G.GAME.chips
  G.GAME.chips = math.huge   -- an overflowed round score, as after a naneinf hand
  G.GAME.current_round.hands_left = 1
  G.hand:unhighlight_all()
  if G.hand.cards[1] then G.hand:add_to_highlighted(G.hand.cards[1]) end
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  print(string.format("  after the hand: chips=%s state=%s ok=%s",
    tostring(G.GAME.chips), tostring(G.STATE), tostring(ok)))
  for k, v in pairs(G.STATES) do if v == G.STATE then print("  state name:", k) end end
end

probe(38)
probe(39)
