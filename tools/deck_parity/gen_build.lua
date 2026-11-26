-- Deck-CONSTRUCTION parity: dumps the starting deck composition (creation
-- order = sort_id) and the first dealt hand for the deck-build decks, so the
-- Rust engine's Deck builder can be certified bit-exact (composition AND the
-- downstream shuffle/deal RNG that the composition feeds).
--
-- Rows:
--   DB  deck seed  card...   -- deck in sort_id (creation) order; card = "Ar"
--                               where A=suit letter (S/H/C/D), r=rank letter
--   DH  deck seed  card...   -- first hand dealt after select_blind, in the
--                               engine's post-deal hand order (already sorted)
--
-- Run from tools/headless_oracle:
--   luajit ../deck_parity/gen_build.lua > ../../engine/tests/fixtures/deck_build_vectors.tsv

local D = dofile("driver.lua")

local function suit_letter(s)
  return ({ Spades = 'S', Hearts = 'H', Clubs = 'C', Diamonds = 'D' })[s]
end

-- rank letter matching P_CARDS keys: 2..9, T, J, Q, K, A
local function rank_letter(id)
  local m = { [10] = 'T', [11] = 'J', [12] = 'Q', [13] = 'K', [14] = 'A' }
  return m[id] or tostring(id)
end

local function card_tok(c)
  return suit_letter(c.base.suit) .. rank_letter(c.base.id)
end

local function dump_deck_by_sortid(deck, seed)
  local cards = {}
  for _, c in ipairs(G.deck.cards) do cards[#cards + 1] = c end
  table.sort(cards, function(a, b) return a.sort_id < b.sort_id end)
  local t = { 'DB', deck, seed }
  for _, c in ipairs(cards) do t[#t + 1] = card_tok(c) end
  io.write(table.concat(t, '\t') .. '\n')
end

local function dump_hand(deck, seed)
  local t = { 'DH', deck, seed }
  for _, c in ipairs(G.hand.cards) do t[#t + 1] = card_tok(c) end
  io.write(table.concat(t, '\t') .. '\n')
end

-- b_erratic randomizes rank+suit of all 52 cards at deck build via the
-- dedicated 'erratic' pseudorandom stream (with replacement) — the highest
-- fidelity risk. Certifying the full built deck (DB) AND the first dealt hand
-- (DH) proves the RNG draw order and the downstream shuffle/deal are exact.
local decks = { 'b_red', 'b_abandoned', 'b_checkered', 'b_erratic' }
local seeds = { 'TESTSEED', 'BALATRO1', 'AAAAAAAA' }

for _, seed in ipairs(seeds) do
  for _, deck in ipairs(decks) do
    assert(D.new_run(seed, { deck = deck, stake = 1 }))
    dump_deck_by_sortid(deck, seed)
    assert(D.select_blind())
    dump_hand(deck, seed)
  end
end
