-- Hand-evaluation parity vectors: runs the REAL evaluate_poker_hand /
-- get_flush / get_straight / get_X_same / get_highest from the extracted
-- game source against randomized hands, prints expected classifications.
-- Run from this directory:
--   luajit gen_vectors.lua > ../../engine/tests/fixtures/hand_eval_vectors.tsv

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

-- Extract the eval functions from the game source (misc_functions.lua
-- 376-621) and load them into this environment.
local f = assert(io.open(SRC, "r"))
local src = f:read("*a")
f:close()
local start_pos = src:find("function evaluate_poker_hand", 1, true)
local end_pos = src:find("function reset_drawhash", 1, true)
assert(start_pos and end_pos and start_pos < end_pos, "source anchors not found")
assert(loadstring(src:sub(start_pos, end_pos - 1)))()

-- Joker-context stub used by the real functions.
local ACTIVE_JOKERS = {}
function find_joker(name)
  if ACTIVE_JOKERS[name] then return { true } end
  return {}
end

-- Minimal Card stub: the three Card methods the evaluator reads (get_id, get_nominal, is_suit) are the game's own,
-- loaded from card.lua at run time and attached to the stub class.
CardStub = {}
CardStub.__index = CardStub
for _, header in ipairs({ "function Card:get_id()", "function Card:get_nominal(mod)",
    "function Card:is_suit(suit, bypass_debuff, flush_calc)" }) do
  assert(loadstring((game_function("card.lua", header):gsub("Card:", "CardStub:", 1))))()
end

local SUITS = { "Spades", "Hearts", "Clubs", "Diamonds" }
local SUIT_NOMINAL = { Diamonds = 0.01, Clubs = 0.02, Hearts = 0.03, Spades = 0.04 }
local SUIT_NOMINAL_ORIG = { Diamonds = 0.001, Clubs = 0.002, Hearts = 0.003, Spades = 0.004 }

local function make_card(idx, id, suit, enh, debuff)
  local nominal = id
  local face_nominal = 0
  if id == 11 then nominal = 10; face_nominal = 0.1
  elseif id == 12 then nominal = 10; face_nominal = 0.2
  elseif id == 13 then nominal = 10; face_nominal = 0.3
  elseif id == 14 then nominal = 11; face_nominal = 0.4 end
  return setmetatable({
    idx = idx,
    unique_val = idx,
    debuff = debuff or false,
    vampired = false,
    base = {
      id = id, suit = suit, nominal = nominal, face_nominal = face_nominal,
      suit_nominal = SUIT_NOMINAL[suit], suit_nominal_original = SUIT_NOMINAL_ORIG[suit],
    },
    ability = { effect = enh or "", name = enh or "" },
  }, CardStub)
end

local HAND_NAMES = {
  "Flush Five", "Flush House", "Five of a Kind", "Straight Flush",
  "Four of a Kind", "Full House", "Flush", "Straight", "Three of a Kind",
  "Two Pair", "Pair", "High Card",
}

local ENH_CODE = { [""] = "N", ["Wild Card"] = "W", ["Stone Card"] = "S",
  ["Bonus"] = "B", ["Mult"] = "M", ["Glass"] = "G", ["Steel"] = "T",
  ["Gold"] = "O", ["Lucky"] = "L" }
local SUIT_CODE = { Spades = "S", Hearts = "H", Clubs = "C", Diamonds = "D" }

local function emit_case(hand, ff, sc, sm)
  ACTIVE_JOKERS = {}
  if ff then ACTIVE_JOKERS['Four Fingers'] = true end
  if sc then ACTIVE_JOKERS['Shortcut'] = true end
  if sm then ACTIVE_JOKERS['Smeared Joker'] = true end

  local results = evaluate_poker_hand(hand)

  local card_strs = {}
  for i, c in ipairs(hand) do
    card_strs[i] = c.base.id .. ":" .. SUIT_CODE[c.base.suit] .. ":"
      .. ENH_CODE[c.ability.effect] .. ":" .. (c.debuff and 1 or 0)
  end

  local top = "-"
  local groups_strs = {}
  for _, name in ipairs(HAND_NAMES) do
    local groups = results[name]
    if groups and next(groups) then
      if results.top == groups and top == "-" then top = name end
      local gs = {}
      for gi, group in ipairs(groups) do
        local idxs = {}
        for ci, card in ipairs(group) do idxs[ci] = card.idx end
        gs[gi] = table.concat(idxs, ".")
      end
      groups_strs[#groups_strs + 1] = name .. "=" .. table.concat(gs, ";")
    end
  end

  io.write("H\t", (ff and 1 or 0), (sc and 1 or 0), (sm and 1 or 0), "\t",
    table.concat(card_strs, ","), "\t", top, "\t",
    table.concat(groups_strs, "|"), "\n")
end

math.randomseed(987654321)

local ENH_POOL = { "", "", "", "", "", "", "", "", "Wild Card", "Stone Card",
  "Bonus", "Mult", "Glass", "Steel", "Gold", "Lucky" }

local function random_hand(size, style)
  local hand = {}
  for i = 1, size do
    local id
    if style == "straightish" then
      local base = math.random(2, 10)
      id = math.min(14, base + math.random(0, 5))
    elseif style == "dupes" then
      id = ({ 2, 7, 7, 11, 14 })[math.random(5)] + (math.random() < 0.3 and math.random(0, 2) or 0)
      if id > 14 then id = 14 end
    else
      id = math.random(2, 14)
    end
    local suit
    if style == "flushish" and math.random() < 0.75 then
      suit = "Hearts"
    else
      suit = SUITS[math.random(4)]
    end
    local enh = ENH_POOL[math.random(#ENH_POOL)]
    local debuff = math.random() < 0.05
    hand[i] = make_card(i, id, suit, enh, debuff)
  end
  return hand
end

-- Random sweep.
local styles = { "random", "straightish", "flushish", "dupes" }
for case = 1, 3000 do
  local size = ({ 1, 2, 3, 4, 5, 5, 5, 5 })[math.random(8)]
  local hand = random_hand(size, styles[math.random(#styles)])
  local ff = math.random() < 0.18
  local sc = math.random() < 0.18
  local sm = math.random() < 0.18
  emit_case(hand, ff, sc, sm)
end

-- Directed cases.
local function H(spec, ff, sc, sm)
  local hand = {}
  for i, c in ipairs(spec) do
    hand[i] = make_card(i, c[1], c[2], c[3], c[4])
  end
  emit_case(hand, ff or false, sc or false, sm or false)
end

-- Ace-low and ace-high straights.
H({ { 14, "Spades" }, { 2, "Hearts" }, { 3, "Clubs" }, { 4, "Diamonds" }, { 5, "Spades" } })
H({ { 10, "Spades" }, { 11, "Hearts" }, { 12, "Clubs" }, { 13, "Diamonds" }, { 14, "Spades" } })
-- Straight flush, flush five, flush house.
H({ { 5, "Hearts" }, { 6, "Hearts" }, { 7, "Hearts" }, { 8, "Hearts" }, { 9, "Hearts" } })
H({ { 7, "Hearts" }, { 7, "Hearts" }, { 7, "Hearts" }, { 7, "Hearts" }, { 7, "Hearts" } })
H({ { 7, "Hearts" }, { 7, "Hearts" }, { 7, "Hearts" }, { 4, "Hearts" }, { 4, "Hearts" } })
-- Four Fingers: 4-card flush and 4-card straight.
H({ { 2, "Hearts" }, { 9, "Hearts" }, { 12, "Hearts" }, { 6, "Hearts" }, { 3, "Spades" } }, true)
H({ { 5, "Spades" }, { 6, "Hearts" }, { 7, "Clubs" }, { 8, "Diamonds" }, { 13, "Spades" } }, true)
-- Shortcut: gapped straights.
H({ { 2, "Spades" }, { 4, "Hearts" }, { 6, "Clubs" }, { 8, "Diamonds" }, { 10, "Spades" } }, false, true)
H({ { 3, "Spades" }, { 4, "Hearts" }, { 6, "Clubs" }, { 7, "Diamonds" }, { 8, "Spades" } }, false, true)
-- Four Fingers + Shortcut interaction.
H({ { 2, "Spades" }, { 4, "Hearts" }, { 5, "Clubs" }, { 7, "Diamonds" }, { 13, "Spades" } }, true, true)
-- Smeared flushes.
H({ { 2, "Hearts" }, { 9, "Diamonds" }, { 12, "Hearts" }, { 6, "Diamonds" }, { 3, "Hearts" } }, false, false, true)
-- Wild cards completing flushes; debuffed wild.
H({ { 2, "Hearts" }, { 9, "Spades", "Wild Card" }, { 12, "Hearts" }, { 6, "Hearts" }, { 3, "Hearts" } })
H({ { 2, "Hearts" }, { 9, "Spades", "Wild Card", true }, { 12, "Hearts" }, { 6, "Hearts" }, { 3, "Hearts" } })
-- Stone cards: all stone, stone in pairs/straights.
H({ { 7, "Spades", "Stone Card" }, { 7, "Hearts", "Stone Card" }, { 7, "Clubs", "Stone Card" }, { 7, "Diamonds", "Stone Card" }, { 7, "Spades", "Stone Card" } })
H({ { 7, "Spades" }, { 7, "Hearts" }, { 5, "Clubs", "Stone Card" }, { 5, "Diamonds" }, { 2, "Spades" } })
-- Duplicate ranks inside a straight (extra cards join t).
H({ { 5, "Spades" }, { 5, "Hearts" }, { 6, "Clubs" }, { 7, "Diamonds" }, { 8, "Spades" } }, true)
-- Single cards and pairs.
H({ { 14, "Spades" } })
H({ { 2, "Clubs" } })
H({ { 9, "Spades" }, { 9, "Hearts" } })
