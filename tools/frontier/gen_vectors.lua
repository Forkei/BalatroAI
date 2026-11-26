-- Frontier-board scoring oracle: builds each board spec (jokers with editions
-- and scaling state, played + held cards with enhancements / editions / seals,
-- a full deck for deck-derived jokers, hand levels, held Planets + Observatory)
-- in the REAL game code and plays the designated hand through the real
-- evaluate_play. Output rows are the Rust-side input of
-- engine/tests/frontier_parity.rs.
--
-- Board spec = one `|`-separated line (see engine/src/frontier.rs Board::to_spec):
--   name|jokers|played|held|deck|levels|planets|misc
--
-- Run from tools/headless_oracle:
--   cargo run --release --example frontier -- specs > ../frontier/boards.txt   (in engine/)
--   BALATRO_SRC=/path/to/balatro_src/ \
--   luajit ../frontier/gen_vectors.lua ../frontier/boards.txt > ../../engine/tests/fixtures/frontier_vectors.tsv
--
-- Row (TSV): FR <spec> <hand name> <score %.17g | inf | nan>
--
-- A fresh run is booted per board so one board's state can never leak into
-- the next. Deterministic jokers/cards only (no Lucky, Bloodstone, Misprint...):
-- the Rust side compares with the luck-free preview.

local D = dofile("driver.lua")

local function fatal(...)
  io.stderr:write(...); io.stderr:write("\n"); os.exit(1)
end

local path = arg and arg[1] or fatal("usage: gen_vectors.lua boards.txt")

local ED_KEY = { e_foil = 'foil', e_holo = 'holo', e_polychrome = 'polychrome',
  e_negative = 'negative' }
local RANK_NAME = { ['2'] = '2', ['3'] = '3', ['4'] = '4', ['5'] = '5', ['6'] = '6', ['7'] = '7',
  ['8'] = '8', ['9'] = '9', T = '10', J = 'Jack', Q = 'Queen', K = 'King', A = 'Ace' }
local RANK_ID = { ['2'] = 2, ['3'] = 3, ['4'] = 4, ['5'] = 5, ['6'] = 6, ['7'] = 7, ['8'] = 8,
  ['9'] = 9, T = 10, J = 11, Q = 12, K = 13, A = 14 }
local SUIT_NAME = { S = 'Spades', H = 'Hearts', C = 'Clubs', D = 'Diamonds' }

-- planet center per hand type, read from the game's own prototypes
local PLANET = {}
for k, c in pairs(G.P_CENTERS) do
  if c.set == 'Planet' and c.config and c.config.hand_type then PLANET[c.config.hand_type] = k end
end

local function split(s, sep)
  local out = {}
  for field in (s .. sep):gmatch("(.-)" .. sep:gsub("%p", "%%%0")) do out[#out + 1] = field end
  return out
end

-- "5xH_K:m_steel:e_polychrome:Red,S_A" -> list of card specs (strings)
local function expand_cards(list)
  local out = {}
  if list == '' or list == '-' then return out end
  for _, item in ipairs(split(list, ',')) do
    local n, rest = item:match("^(%d+)x(.+)$")
    if n then
      for _ = 1, tonumber(n) do out[#out + 1] = rest end
    else
      out[#out + 1] = item
    end
  end
  return out
end

local function wipe_playing_areas()
  for _, area in ipairs({ G.hand, G.play, G.discard, G.deck }) do
    for i = #area.cards, 1, -1 do
      local c = area.cards[i]
      area:remove_card(c)
      c:remove()
    end
  end
  G.playing_cards = {}
end

local function craft_card(spec, area)
  local p = split(spec, ':')
  local key = p[1]
  local enh = (p[2] and p[2] ~= '' and p[2] ~= '-') and p[2] or 'c_base'
  local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[key], G.P_CENTERS[enh],
    { playing_card = (G.playing_card or 0) + 1 })
  G.playing_card = (G.playing_card or 0) + 1
  card.crafted_for_fixture = true
  area:emplace(card)
  G.playing_cards[#G.playing_cards + 1] = card
  if p[3] and p[3] ~= '' and p[3] ~= '-' then card:set_edition({ [ED_KEY[p[3]]] = true }, true, true) end
  if p[4] and p[4] ~= '' and p[4] ~= '-' then card:set_seal(p[4], true, true) end
  return card
end

local function add_joker(spec)
  local head, rest = spec:match("^([^#]*)(.*)$")
  local key, ed = head:match("^([^@]+)@?(.*)$")
  if not G.P_CENTERS[key] then fatal("unknown joker key ", key) end
  local card = Card(G.jokers.T.x, G.jokers.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.jokers:emplace(card)
  if ed and ed ~= '' then card:set_edition({ [ed] = true }, true, true) end
  for field in rest:gmatch("#([^#]+)") do
    local k, v = field:match("^(%w+)=(.+)$")
    if k == 'x' then card.ability.x_mult = tonumber(v)
    elseif k == 'm' then card.ability.mult = tonumber(v)
    else fatal("bad joker field ", field) end
  end
  return card
end

local function add_planet(center_key)
  local card = Card(G.consumeables.T.x, G.consumeables.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[center_key])
  card:add_to_deck()
  G.consumeables:emplace(card)
end

local function f17(x)
  if x ~= x then return "nan" end
  if x == math.huge then return "inf" end
  if x == -math.huge then return "-inf" end
  return string.format("%.17g", x)
end

local function run_board(line)
  local f = split(line, '|')
  if #f ~= 8 then fatal("bad board line: ", line) end
  local name, jokers, played, held, deck, levels, planets, misc =
    f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8]

  local m = {}
  for kv in misc:gmatch("[^,]+") do local k, v = kv:match("^(%w+)=(.+)$"); m[k] = v end
  assert(D.new_run("FRONTIER", { deck = (m.deck == 'plasma') and 'b_plasma' or 'b_red' }))
  assert(D.select_blind())
  G.GAME.blind.chips = 1e300
  G.GAME.blind.disabled = false

  -- jokers
  for i = #G.jokers.cards, 1, -1 do
    local c = G.jokers.cards[i]; G.jokers:remove_card(c); c:remove()
  end
  local slots = tonumber(m.slots) or 0
  G.jokers.config.card_limit = (slots > 0) and slots or 5
  if jokers ~= '-' then
    for _, js in ipairs(split(jokers, '+')) do add_joker(js) end
  end
  local ok, err = D.pump()
  if not ok then fatal("pump after jokers: ", tostring(err)) end

  -- cards
  wipe_playing_areas()
  local played_specs = expand_cards(played)
  local held_specs = expand_cards(held)
  for _, s in ipairs(played_specs) do craft_card(s, G.hand) end
  for _, s in ipairs(held_specs) do craft_card(s, G.hand) end
  for _, s in ipairs(expand_cards(deck)) do craft_card(s, G.deck) end
  G.GAME.starting_deck_size = 52

  -- levels
  if levels ~= '-' then
    for _, it in ipairs(split(levels, ';')) do
      local h, lv = it:match("^(.+)=(%d+)$")
      local cur = G.GAME.hands[h].level
      level_up_hand(nil, h, true, tonumber(lv) - cur)
    end
  end
  for _, h in ipairs({ "Flush Five", "Flush House", "Five of a Kind", "Straight Flush",
    "Four of a Kind", "Full House", "Flush", "Straight", "Three of a Kind", "Two Pair",
    "Pair", "High Card" }) do
    G.GAME.hands[h].played = 0
    G.GAME.hands[h].played_this_round = 0
  end

  -- held planets + Observatory
  if planets ~= '-' then
    local n_total = 0
    for _, it in ipairs(split(planets, ';')) do
      local h, cnt = it:match("^(.+)%*(%d+)$")
      n_total = n_total + tonumber(cnt)
    end
    if n_total > G.consumeables.config.card_limit then G.consumeables.config.card_limit = n_total end
    for _, it in ipairs(split(planets, ';')) do
      local h, cnt = it:match("^(.+)%*(%d+)$")
      for _ = 1, tonumber(cnt) do add_planet(PLANET[h]) end
    end
  end
  G.GAME.used_vouchers.v_observatory = (m.obs == '1') or nil

  if m.idol and m.idol ~= '-' then
    local s, r = m.idol:match("^(%a)_(%w)$")
    G.GAME.current_round.idol_card = { suit = SUIT_NAME[s], rank = RANK_NAME[r], id = RANK_ID[r] }
  end
  G.GAME.current_round.hands_left = tonumber(m.hl) or 4
  G.GAME.current_round.discards_left = tonumber(m.dl) or 4
  G.GAME.current_round.hands_played = 0
  G.GAME.current_round.most_played_poker_hand = "High Card"
  G.GAME.chips = 0

  local ok2, err2 = D.pump(6000)
  if not ok2 then fatal("pump after crafting: ", tostring(err2)) end

  G.hand:unhighlight_all()
  for i = 1, #played_specs do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before = G.GAME.chips
  G.FUNCS.play_cards_from_highlighted()
  local pok, perr = D.pump()
  if not pok then fatal("play [", name, "]: ", tostring(perr)) end
  local score = G.GAME.chips - before

  io.write(table.concat({ "FR", line, G.GAME.last_hand_played, f17(score) }, "\t") .. "\n")
  io.flush()
end

local n = 0
for line in io.lines(path) do
  if line ~= '' and line:sub(1, 1) ~= '#' then
    run_board(line)
    n = n + 1
  end
end
io.stderr:write("frontier oracle: ", n, " boards\n")
