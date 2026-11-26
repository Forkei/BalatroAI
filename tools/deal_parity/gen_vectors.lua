-- Deal parity vectors: replicates run-start deck build (game.lua:2338-2375),
-- CardArea:shuffle('nr1') via the VERBATIM pseudoshuffle/pseudoseed from the
-- extracted source, and the initial 8-card deal with hand auto-sort.
-- Run from this directory:
--   luajit gen_vectors.lua > ../../engine/tests/fixtures/deal_vectors.tsv

local GAME_ROOT = (os.getenv("BALATRO_SRC") or "../../vendor/balatro_src/"):gsub("\\", "/")
if GAME_ROOT:sub(-1) ~= "/" then GAME_ROOT = GAME_ROOT .. "/" end
-- Source text of one top-level game function (from its header to the first `end` at column 0), read at run time
-- from the user's own copy of the game; nothing of it is stored in this repository.
local function game_function(file, header)
  local f = assert(io.open(GAME_ROOT .. file, "r"), "game source not found: set BALATRO_SRC")
  local src = f:read("*a")
  f:close()
  local s = assert(src:find(header, 1, true), "anchor not found: " .. header)
  local e = assert(src:find("\nend", s, true), "no end for " .. header)
  return src:sub(s, e + 3)
end
local SRC = GAME_ROOT .. "functions/misc_functions.lua"
local f = assert(io.open(SRC, "r"))
local src = f:read("*a")
f:close()

-- Load pseudoshuffle .. pseudorandom (misc_functions.lua:206-320) verbatim.
local start_pos = src:find("function pseudoshuffle", 1, true)
local end_pos = src:find("function tprint", 1, true)
assert(start_pos and end_pos and start_pos < end_pos, "source anchors not found")
assert(loadstring(src:sub(start_pos, end_pos - 1)))()

-- G.GAME.pseudorandom setup, as in start_run.
G = { GAME = {} }
local function init_run(seed)
  G.GAME.pseudorandom = { seed = seed, hashed_seed = pseudohash(seed) }
end

-- Card stub whose get_nominal is the game's own (card.lua), loaded at run time.
CardStub = {}
CardStub.__index = CardStub
assert(loadstring((game_function("card.lua", "function Card:get_nominal(mod)"):gsub("Card:", "CardStub:", 1))))()

local SUIT_NOMINAL = { Diamonds = 0.01, Clubs = 0.02, Hearts = 0.03, Spades = 0.04 }
local SUIT_NOMINAL_ORIG = { Diamonds = 0.001, Clubs = 0.002, Hearts = 0.003, Spades = 0.004 }
local SUIT_BY_LETTER = { S = "Spades", H = "Hearts", C = "Clubs", D = "Diamonds" }
local RANK_ID = { ["2"]=2,["3"]=3,["4"]=4,["5"]=5,["6"]=6,["7"]=7,["8"]=8,["9"]=9,
  T=10, J=11, Q=12, K=13, A=14 }

local function make_card(sort_id, s, r)
  local id = RANK_ID[r]
  local suit = SUIT_BY_LETTER[s]
  local nominal, face_nominal = id, 0
  if id == 11 then nominal = 10; face_nominal = 0.1
  elseif id == 12 then nominal = 10; face_nominal = 0.2
  elseif id == 13 then nominal = 10; face_nominal = 0.3
  elseif id == 14 then nominal = 11; face_nominal = 0.4 end
  return setmetatable({
    sort_id = sort_id,
    unique_val = 1 - sort_id / 1603301,
    key = s .. "_" .. r,
    base = { id = id, suit = suit, nominal = nominal, face_nominal = face_nominal,
      suit_nominal = SUIT_NOMINAL[suit], suit_nominal_original = SUIT_NOMINAL_ORIG[suit] },
    ability = { effect = "" },
  }, CardStub)
end

-- Build card_protos exactly like game.lua:2338-2369 (pairs order then the
-- deterministic sort makes pairs order irrelevant).
local function build_deck()
  local protos = {}
  for _, s in ipairs({ "S", "H", "C", "D" }) do
    for _, r in ipairs({ "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A" }) do
      protos[#protos + 1] = { s = s, r = r }
    end
  end
  table.sort(protos, function(a, b)
    return ((a.s or '') .. (a.r or '') .. (a.e or '') .. (a.d or '') .. (a.g or '')) <
      ((b.s or '') .. (b.r or '') .. (b.e or '') .. (b.d or '') .. (b.g or ''))
  end)
  -- card_from_control: create in order, deck emplaces at front (cardarea.lua:33).
  local deck = {}
  for i, p in ipairs(protos) do
    table.insert(deck, 1, make_card(i, p.s, p.r))
  end
  return deck
end

local function deal(deck, n, hand)
  for _ = 1, n do
    -- remove_card: deck takes from the end (cardarea.lua:76-77); hand appends
    -- then sorts 'desc' after each draw (draw_card sort=true).
    local card = table.remove(deck, #deck)
    hand[#hand + 1] = card
    table.sort(hand, function(a, b) return a:get_nominal() > b:get_nominal() end)
  end
end

local function keys_of(list)
  local t = {}
  for i, c in ipairs(list) do t[i] = c.key end
  return table.concat(t, ",")
end

local seeds = { "TESTSEED", "AAAAAAAA", "7NPU2LVS", "ALEEB7HB", "IGOTNOTH",
  "OOOOO155", "XEQH7CP9", "BALATRO1", "ZZZZZZZZ", "QWERTYUI" }
for _, seed in ipairs(seeds) do
  init_run(seed)
  local deck = build_deck()
  -- Round 1: G.deck:shuffle('nr'..ante) → pseudoshuffle(cards, pseudoseed('nr1')).
  pseudoshuffle(deck, pseudoseed('nr' .. 1))
  io.write("DECK\t", seed, "\t", keys_of(deck), "\n")

  local hand = {}
  deal(deck, 8, hand)
  io.write("HAND\t", seed, "\t", keys_of(hand), "\n")

  -- Simulate a discard of the first 3 hand cards and redraw, to exercise
  -- repeated draws from the same shuffled deck.
  table.remove(hand, 1); table.remove(hand, 1); table.remove(hand, 1)
  deal(deck, 3, hand)
  io.write("HAND2\t", seed, "\t", keys_of(hand), "\n")

  -- Second round shuffle from the same run RNG ('nr2'), full deck again.
  local deck2 = build_deck()
  pseudoshuffle(deck2, pseudoseed('nr' .. 2))
  io.write("DECK2\t", seed, "\t", keys_of(deck2), "\n")
end
