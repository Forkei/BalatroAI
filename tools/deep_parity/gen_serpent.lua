-- The Serpent + Burglar route to a big held hand (docs/NANEINF_FRONTIER.md "Real runs"):
-- ante-1 Boss forced to The Serpent, a deck of steel red-seal Kings, Burglar copied by
-- Blueprint x3 and Brainstorm (5 triggers = +15 hands, discards 0) beside Baron + Mime.
-- Every hand plays ONE card; The Serpent then draws exactly 3 cards after each play
-- (state_events.lua:363-368), so the held pile grows by 2 per hand until the deck is empty.
-- Records the state after the boss select and after every play.
--
-- Row (TSV): SB variant step state hands_left discards_left hand_n deck_n chips dollars
--   chips / dollars as f64 bits.
-- variants: full (Burglar route, 52-card deck), big (Burglar route, 30 extra Kings in the deck),
--   plain (Serpent only, no Burglar, 52 cards)
-- Run from tools/headless_oracle:
--   BALATRO_SRC=.../vendor/balatro_src/ luajit ../deep_parity/gen_serpent.lua [nojit] <variant>   (a fresh process per variant)
local ai = 1
if arg and arg[ai] == "nojit" then jit.off(); ai = ai + 1 end
local ffi = require("ffi")

local function bits(x)
  local d = ffi.new("double[1]", x)
  local u = ffi.cast("uint32_t*", d)
  return string.format("%08x%08x", u[1], u[0])
end

local D = dofile("driver.lua")

local function state_name()
  for k, v in pairs(G.STATES) do if v == G.STATE then return k end end
  return tostring(G.STATE)
end

local function add_joker(key)
  local card = Card(G.jokers.T.x, G.jokers.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.jokers:emplace(card)
end

local SUITS = { "H", "S", "D", "C" }
local function kingify(card, i)
  card:set_base(G.P_CARDS[SUITS[i % 4 + 1] .. "_K"])
  card:set_ability(G.P_CENTERS.m_steel, nil, true)
  card:set_seal("Red", true, true)
end

local function run(variant)
  assert(D.new_run("SERPENT", { stake = 1, deck = "b_red" }))
  local function emit(step)
    io.write(table.concat({
      "SB", variant, step, state_name(), G.GAME.current_round.hands_left, G.GAME.current_round.discards_left,
      #G.hand.cards, #G.deck.cards, bits(G.GAME.chips), bits(G.GAME.dollars),
    }, "\t") .. "\n")
  end
  -- ante 1: clear the Small and Big blinds trivially, up to the Boss
  for _ = 1, 2 do
    assert(D.select_blind())
    G.GAME.blind.chips = 1
    assert(D.play({ 1 }))
    assert(D.cash_out())
    assert(D.end_shop())
  end
  assert(G.GAME.blind_on_deck == "Boss")
  G.GAME.round_resets.blind_choices.Boss = "bl_serpent"
  if variant ~= "plain" then
    for _, k in ipairs({ "j_blueprint", "j_blueprint", "j_blueprint", "j_burglar", "j_baron", "j_mime", "j_brainstorm" }) do
      add_joker(k)
    end
  else
    for _, k in ipairs({ "j_baron", "j_mime" }) do add_joker(k) end
  end
  for i, c in ipairs(G.playing_cards) do kingify(c, i) end
  if variant == "big" then
    for i = 1, 30 do
      G.playing_card = (G.playing_card or 0) + 1
      local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS["H_K"], G.P_CENTERS.m_steel,
        { playing_card = G.playing_card })
      kingify(card, i)
      card:add_to_deck()
      G.deck:emplace(card)
      table.insert(G.playing_cards, card)
    end
  end
  assert(D.pump())
  assert(D.select_blind())
  G.GAME.blind.chips = 1e300
  assert(G.GAME.blind.name == "The Serpent", G.GAME.blind.name)
  emit("boss")
  local n = 0
  while G.STATE == G.STATES.SELECTING_HAND and G.GAME.current_round.hands_left > 0 and n < 40 do
    n = n + 1
    assert(D.play({ 1 }))
    emit("play1")
  end
end

run(arg[ai])
