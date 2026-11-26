-- Joker-ORDER scoring parity fixtures. Drives the REAL evaluate_play in the
-- headless oracle with a crafted joker stack placed in every slot order (all
-- n! permutations for n <= 5, a fixed pseudo-random sample for n = 6) and a
-- crafted hand, then records the exact scored chips (floor(chips*mult)) plus
-- the hand type. The Rust test (engine/tests/joker_order_parity.rs) replays
-- each row through the engine scorer in the SAME order, so joker order
-- semantics (additive before multiplicative, Blueprint's right neighbour,
-- Brainstorm's leftmost, Baseball Card's per-uncommon timing, joker-edition
-- slots, per-card/held-card interleaving, retriggers, `before` card mutation
-- by Midas Mask / Vampire) are certified against the original Lua.
--
-- Run from tools/headless_oracle (point BALATRO_SRC at the game source when
-- vendor/ is not next to the repo root, e.g. in a worktree):
--   BALATRO_SRC=/path/to/balatro_src/ \
--   luajit ../joker_order/gen_vectors.lua > ../../engine/tests/fixtures/joker_order_vectors.tsv
--
-- Row format (TSV):
--   JO <id> <scenario> <jokers> <cards> <play_n> <hand> <score>
-- jokers: '+'-joined "key[@edition]" in SLOT ORDER (left to right).
-- cards: comma-joined "H_A" / "H_6:m_steel[:edition[:seal]]" specs.
--
-- Deterministic: no RNG-consuming joker/enhancement is used, and the
-- pseudorandom snapshot is restored before every scenario.

local D = dofile("driver.lua")

local function fatal(...)
  io.stderr:write(...); io.stderr:write("\n"); os.exit(1)
end

assert(D.new_run("TESTSEED"))
assert(D.select_blind())

local BASE = { pr = {}, chips = G.GAME.chips, dollars = G.GAME.dollars }
for k, v in pairs(G.GAME.pseudorandom) do BASE.pr[k] = v end

local function restore_base()
  for k in pairs(G.GAME.pseudorandom) do G.GAME.pseudorandom[k] = nil end
  for k, v in pairs(BASE.pr) do G.GAME.pseudorandom[k] = v end
  G.GAME.chips = BASE.chips
  G.GAME.dollars = BASE.dollars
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

local function clear_areas()
  for _, area in ipairs({ G.hand, G.play, G.discard }) do
    for i = #area.cards, 1, -1 do
      local c = area.cards[i]
      area:remove_card(c)
      if c.crafted_for_fixture then c:remove() else G.deck:emplace(c) end
    end
  end
  for i = #G.playing_cards, 1, -1 do
    if G.playing_cards[i].REMOVED then table.remove(G.playing_cards, i) end
  end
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

local ED_KEY = { e_foil = 'foil', e_holo = 'holo', e_polychrome = 'polychrome',
  e_negative = 'negative' }
local function craft_hand(specs)
  clear_areas()
  for _, spec in ipairs(specs) do
    local p = {}
    for field in (spec .. ":"):gmatch("([^:]*):") do p[#p + 1] = field end
    local key = p[1]
    local enh = (p[2] and p[2] ~= '' and p[2] ~= '-') and p[2] or 'c_base'
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[key], G.P_CENTERS[enh],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    G.hand:emplace(card)
    if p[3] and p[3] ~= '' and p[3] ~= '-' then
      card:set_edition({ [ED_KEY[p[3]]] = true }, true, true)
    end
    if p[4] and p[4] ~= '' and p[4] ~= '-' then
      card:set_seal(p[4], true, true)
    end
  end
end

local function add_joker(spec)
  local key, ed = spec:match("^([^@]+)@?(.*)$")
  if not G.P_CENTERS[key] then fatal("unknown joker key ", key) end
  local card = Card(G.jokers.T.x, G.jokers.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.jokers:emplace(card)
  if ed and ed ~= '' then card:set_edition({ [ed] = true }, true, true) end
end

local HAND_ORDER = { "Flush Five", "Flush House", "Five of a Kind",
  "Straight Flush", "Four of a Kind", "Full House", "Flush", "Straight",
  "Three of a Kind", "Two Pair", "Pair", "High Card" }

local function run_scenario(sc)
  restore_base()
  clear_jokers()
  G.GAME.blind.chips = 1e12                 -- never win mid-scenario
  G.GAME.blind.disabled = false

  for _, k in ipairs(sc.jokers) do add_joker(k) end
  local jok, jerr = D.pump()
  if not jok then fatal("add_jokers pump: ", tostring(jerr)) end

  craft_hand(sc.cards)

  for _, name in ipairs(HAND_ORDER) do
    local h = G.GAME.hands[name]
    if h.level > 1 then level_up_hand(G.deck.cards[1], name, true, 1 - h.level) end
    h.played = 0
    h.played_this_round = 0
  end
  G.GAME.current_round.most_played_poker_hand = "High Card"
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 4
  G.GAME.current_round.hands_played = 0

  G.hand:unhighlight_all()
  for i = 1, sc.play do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local before = G.GAME.chips
  G.FUNCS.play_cards_from_highlighted()
  local pok, perr = D.pump()
  if not pok then fatal("play [", sc.id, "]: ", tostring(perr)) end
  local score = G.GAME.chips - before

  io.write(table.concat({
    "JO", sc.id, sc.name, table.concat(sc.jokers, "+"), table.concat(sc.cards, ","),
    sc.play, G.GAME.last_hand_played, string.format("%.0f", score),
  }, "\t") .. "\n")
end

----------------------------------------------------------------------------
-- Permutation generation (lexicographic over indices) + fixed sampling.
----------------------------------------------------------------------------
local function perms(n)
  local out, a = {}, {}
  for i = 1, n do a[i] = i end
  while true do
    local p = {}
    for i = 1, n do p[i] = a[i] end
    out[#out + 1] = p
    local i = n - 1
    while i >= 1 and a[i] >= a[i + 1] do i = i - 1 end
    if i < 1 then break end
    local j = n
    while a[j] <= a[i] do j = j - 1 end
    a[i], a[j] = a[j], a[i]
    local l, r = i + 1, n
    while l < r do a[l], a[r] = a[r], a[l]; l = l + 1; r = r - 1 end
  end
  return out
end

-- Tiny LCG so the n=6 sample is identical on every run / platform.
local lcg = 123456789
local function rnd(n)
  lcg = (lcg * 1103515245 + 12345) % 2147483648
  return lcg % n + 1
end

local SCENARIOS = {}
local id = 0
local function family(name, jokers, cards, play, sample)
  local ps = perms(#jokers)
  if sample and #ps > sample then
    local chosen, keep = {}, {}
    -- always keep the identity and the reverse, then a fixed random sample
    keep[1] = true; keep[#ps] = true
    local count = 2
    while count < sample do
      local k = rnd(#ps)
      if not keep[k] then keep[k] = true; count = count + 1 end
    end
    for k = 1, #ps do if keep[k] then chosen[#chosen + 1] = ps[k] end end
    ps = chosen
  end
  for _, p in ipairs(ps) do
    local order = {}
    for i = 1, #jokers do order[i] = jokers[p[i]] end
    id = id + 1
    SCENARIOS[#SCENARIOS + 1] = { id = id, name = name, jokers = order, cards = cards, play = play }
  end
end

-- A: additive vs multiplicative (Joker +4, Cavendish x3, Jolly +8 on a Pair)
family("addmul", { "j_joker", "j_cavendish", "j_jolly" },
  { "H_9", "S_9", "H_5", "S_2", "C_7" }, 2)

-- B: copy jokers + per-card jokers on a face pair (Photograph x2 on the first
-- scoring face, Greedy +3 per Diamond card)
family("copy_photo", { "j_blueprint", "j_brainstorm", "j_photograph", "j_greedy_joker", "j_joker" },
  { "D_K", "H_K", "D_5", "C_9", "S_3" }, 2)

-- C: Baseball Card x uncommon jokers (Flower Pot x3 four suits, Fibonacci +8
-- per Ace) on a four-suit two pair
family("baseball", { "j_baseball", "j_flower_pot", "j_fibonacci", "j_joker", "j_cavendish" },
  { "H_A", "S_A", "C_K", "D_K", "H_2" }, 5)

-- D: held-card jokers (Baron x1.5 per held King, Shoot the Moon +13 per held
-- Queen, Raised Fist, Blackboard x3 when all held are spades/clubs) with a
-- held Steel King (x1.5 before the jokers)
family("held", { "j_baron", "j_shoot_the_moon", "j_raised_fist", "j_joker", "j_blackboard" },
  { "H_8", "S_8", "C_K:m_steel", "S_Q", "C_3" }, 2)

-- D2: two held Kings (one Steel): Baron x1.5 and Raised Fist +2*rank hit the
-- SAME held card, so their slot order matters inside each card; Mime
-- retriggers the held cards.
family("held2", { "j_baron", "j_raised_fist", "j_mime", "j_joker", "j_cavendish" },
  { "H_8", "S_8", "D_8", "C_K:m_steel", "S_K" }, 3)

-- E: retriggers x per-card jokers (Hack on 2-5, Sock and Buskin on faces,
-- Hanging Chad on the first card, Photograph, Greedy)
family("retrigger", { "j_hack", "j_sock_and_buskin", "j_photograph", "j_greedy_joker", "j_hanging_chad" },
  { "D_K", "H_K", "D_4", "S_4", "C_9" }, 5)

-- F: joker editions (Foil +50 chips, Holo +10 mult before the joker;
-- Polychrome x1.5 after it)
family("editions", { "j_joker@foil", "j_jolly@holo", "j_cavendish@polychrome", "j_zany", "j_baseball" },
  { "H_7", "S_7", "C_7", "D_2", "H_4" }, 3)

-- G: Blueprint chains + Brainstorm
family("chains", { "j_blueprint", "j_blueprint", "j_cavendish", "j_joker", "j_brainstorm" },
  { "H_9", "S_9", "H_5", "S_2", "C_7" }, 2)

-- H: `before`-phase card mutation: Midas Mask turns scored faces to Gold,
-- Vampire eats enhancements (+x0.1 each); a Mult-enhanced king scores +4 mult
-- only if Vampire has not eaten it first.
family("mutate", { "j_midas_mask", "j_vampire", "j_joker", "j_photograph", "j_cavendish" },
  { "H_K:m_mult", "D_K", "S_2", "C_5", "H_9" }, 2)

-- I: Baseball + copiers + an uncommon target
family("baseball_copy", { "j_baseball", "j_blueprint", "j_flower_pot", "j_brainstorm", "j_joker" },
  { "H_A", "S_A", "C_K", "D_K", "H_2" }, 5)

-- J: six jokers (720 orders, fixed 120-order sample)
family("six", { "j_joker", "j_cavendish", "j_jolly", "j_blueprint", "j_brainstorm", "j_photograph" },
  { "D_K", "H_K", "D_5", "C_9", "S_3" }, 2, 120)

for _, sc in ipairs(SCENARIOS) do run_scenario(sc) end
io.flush()
io.stderr:write("joker order parity: ", #SCENARIOS, " scenarios\n")
