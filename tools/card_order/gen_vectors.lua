-- Card-ORDER parity fixtures: what the real game does when the player drags
-- hand cards. Drives the REAL evaluate_play / Card:use_consumeable in the
-- headless oracle with a crafted hand that is first ARRANGED by real drags
-- (driver.lua D.drag / D.rearrange: dragged card keeps the cursor x, align_cards
-- lays the others out by index and table.sorts by T.x), then played (highlighted
-- cards are sorted by T.x, scoring_hand is sorted by T.x) or used (Death copies
-- the rightmost highlighted card).
--
-- Run from tools/headless_oracle (point BALATRO_SRC at the game source when
-- vendor/ is not next to the repo root, e.g. in a worktree):
--   BALATRO_SRC=/path/to/balatro_src/ \
--   luajit ../card_order/gen_vectors.lua > ../../engine/tests/fixtures/card_order_vectors.tsv
--
-- Row formats (TSV):
--   PL id name jokers cards perm play hands_left dollars0 prob hand score chips mult dollars destroyed perma rng
--   DE id name cards perm targets after
-- jokers: '+'-joined "key[@edition]" in slot order ('-' = none).
-- cards: ','-joined "H_A" / "H_6:m_steel[:edition[:seal]]" in CRAFT order.
-- perm: ','-joined 1-based CRAFT indices, perm[k] = the card that sits at
--   arranged index k after the drags ('-' = no drag).
-- play / targets: ','-joined 1-based ARRANGED indices (highlight order is
--   deliberately the order given; the game ignores it, T.x decides).
-- hands_left: hands_left BEFORE the play (Dusk reads it AFTER the decrement).
-- dollars0 / prob: dollars before the play, G.GAME.probabilities.normal.
-- destroyed: arranged indices of played cards destroyed ('~' = none).
-- perma: perma_bonus of every PLAYED card in play order (Hiker).
-- rng: every pseudorandom stream after the play, `key=value` (%.17g), ';'-joined.
-- chips / mult: the last chips / mult the real evaluate_play showed before the
--   final multiplication (captured from update_hand_text); '?' when the capture
--   disagrees with the score.
-- after (DE): every hand card in ARRANGED order, `card_key:center:edition:seal`.
--
-- Deterministic: streams are wiped before every scenario (so the Rust replay
-- starts from BalatroRng::new("TESTSEED")), the round's Idol card is pinned to
-- the King of Spades and the Ancient Joker suit to Hearts, every joker is
-- RNG-free except where a family is about RNG on purpose (Lucky, Glass,
-- Bloodstone, Business Card, 8 Ball).

local D = dofile("driver.lua")

local function fatal(...)
  io.stderr:write("FATAL: ", table.concat({ ... }, " "), "\n"); os.exit(1)
end

assert(D.new_run("TESTSEED"))
assert(D.select_blind())

local BASE = { chips = G.GAME.chips, dollars = G.GAME.dollars }
local BASE_HAND_LIMIT = G.hand.config.card_limit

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

local function clear_area(area)
  for i = #area.cards, 1, -1 do
    local c = area.cards[i]
    area:remove_card(c)
    c:remove()
  end
  compact_registry()
end

local function wipe_streams()
  local keep = { seed = G.GAME.pseudorandom.seed, hashed_seed = G.GAME.pseudorandom.hashed_seed }
  for k in pairs(G.GAME.pseudorandom) do G.GAME.pseudorandom[k] = nil end
  G.GAME.pseudorandom.seed = keep.seed
  G.GAME.pseudorandom.hashed_seed = keep.hashed_seed
end

local ED_KEY = { e_foil = 'foil', e_holo = 'holo', e_polychrome = 'polychrome', e_negative = 'negative' }

local function craft_hand(specs)
  clear_areas()
  for _, spec in ipairs(specs) do
    local p = {}
    for field in (spec .. ":"):gmatch("([^:]*):") do p[#p + 1] = field end
    local key = p[1]
    if not G.P_CARDS[key] then fatal("unknown card ", key) end
    local enh = (p[2] and p[2] ~= '' and p[2] ~= '-') and p[2] or 'c_base'
    if not G.P_CENTERS[enh] then fatal("unknown enhancement ", enh) end
    local card = Card(0, 0, G.CARD_W, G.CARD_H, G.P_CARDS[key], G.P_CENTERS[enh],
      { playing_card = (G.playing_card or 0) + 1 })
    G.playing_card = (G.playing_card or 0) + 1
    card.crafted_for_fixture = true
    G.hand:emplace(card)
    if p[3] and p[3] ~= '' and p[3] ~= '-' then card:set_edition({ [ED_KEY[p[3]]] = true }, true, true) end
    if p[4] and p[4] ~= '' and p[4] ~= '-' then card:set_seal(p[4], true, true) end
  end
end

local function add_joker_spec(spec)
  local key, ed = spec:match("^([^@]+)@?(.*)$")
  if not G.P_CENTERS[key] then fatal("unknown joker key ", key) end
  local card = Card(G.jokers.T.x, G.jokers.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.jokers:emplace(card)
  if ed and ed ~= '' then card:set_edition({ [ed] = true }, true, true) end
end

local function clear_jokers() clear_area(G.jokers) end

local HAND_ORDER = { "Flush Five", "Flush House", "Five of a Kind", "Straight Flush", "Four of a Kind",
  "Full House", "Flush", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card" }

local function reset_levels()
  for _, name in ipairs(HAND_ORDER) do
    local h = G.GAME.hands[name]
    if h.level > 1 then level_up_hand(G.deck.cards[1], name, true, 1 - h.level) end
    h.played = 0
    h.played_this_round = 0
  end
end

local function hand_cell(c)
  return string.format("%s:%s:%s:%s", c.config.card_key, c.config.center_key or 'c_base',
    (c.edition and c.edition.type) or '-', c.seal or '-')
end

local function csv(t) return #t > 0 and table.concat(t, ",") or "~" end

-- Capture the chips / mult shown right before the final multiplication.
local cap = {}
_G.update_hand_text = function(config, vals)
  if type(vals) == 'table' then
    if vals.chip_total ~= nil then
      cap.final_chips, cap.final_mult = cap.chips, cap.mult
    else
      if type(vals.chips) == 'number' then cap.chips = vals.chips end
      if type(vals.mult) == 'number' then cap.mult = vals.mult end
    end
  end
end

local function rng_string()
  local keys = {}
  for k in pairs(G.GAME.pseudorandom) do
    if k ~= 'seed' and k ~= 'hashed_seed' then keys[#keys + 1] = k end
  end
  table.sort(keys)
  local out = {}
  for _, k in ipairs(keys) do out[#out + 1] = string.format("%s=%.17g", k, G.GAME.pseudorandom[k]) end
  return #out > 0 and table.concat(out, ";") or "~"
end

local function scene(sc)
  G.GAME.chips = BASE.chips
  G.GAME.dollars = sc.dollars or BASE.dollars
  wipe_streams()
  clear_area(G.jokers)
  clear_area(G.consumeables)
  G.GAME.blind.chips = 1e12
  G.GAME.blind.disabled = false
  G.GAME.probabilities.normal = sc.prob or 1
  G.hand.config.card_limit = BASE_HAND_LIMIT
  G.hand.config.real_card_limit = nil
  -- Fixed round cards (reset_idol_card / reset_ancient_card draw them at round start).
  G.GAME.current_round.idol_card = { rank = 'King', suit = 'Spades', id = 13 }
  G.GAME.current_round.ancient_card = { suit = 'Hearts' }
  for _, k in ipairs(sc.jokers or {}) do add_joker_spec(k) end
  local ok, err = D.pump()
  if not ok then fatal("pump after jokers [", sc.name, "]: ", tostring(err)) end
  craft_hand(sc.cards)
  reset_levels()
  G.GAME.current_round.most_played_poker_hand = "High Card"
  G.GAME.current_round.hands_left = sc.hands_left or 4
  G.GAME.current_round.discards_left = 4
  G.GAME.current_round.hands_played = 0
  if sc.perm then D.rearrange(sc.perm) end
end

local function perm_str(p) return p and table.concat(p, ",") or "-" end

local function play_row(sc)
  scene(sc)
  G.hand:unhighlight_all()
  local played = {}
  for _, i in ipairs(sc.play) do
    if not G.hand.cards[i] then fatal("bad play position [", sc.name, "]") end
    G.hand:add_to_highlighted(G.hand.cards[i])
    played[#played + 1] = G.hand.cards[i]
  end
  -- What the game will do: highlighted sorted by T.x == arranged index order.
  local arranged_index = {}
  for k, c in ipairs(G.hand.cards) do arranged_index[c] = k end
  table.sort(played, function(a, b) return arranged_index[a] < arranged_index[b] end)
  local before_chips, before_dollars = G.GAME.chips, G.GAME.dollars
  cap = {}
  G.FUNCS.play_cards_from_highlighted()
  local ok, err = D.pump()
  if not ok then fatal("play [", sc.name, " ", tostring(sc.id), "]: ", tostring(err)) end
  local score = G.GAME.chips - before_chips
  local destroyed, perma = {}, {}
  for _, c in ipairs(played) do
    if c.shattered or c.destroyed then destroyed[#destroyed + 1] = arranged_index[c] end
    perma[#perma + 1] = tostring(c.ability.perma_bonus or 0)
  end
  local chips_s, mult_s = "?", "?"
  if cap.final_chips and cap.final_mult and math.floor(cap.final_chips * cap.final_mult) == score then
    chips_s = string.format("%.17g", cap.final_chips)
    mult_s = string.format("%.17g", cap.final_mult)
  end
  local jk = {}
  for _, k in ipairs(sc.jokers or {}) do jk[#jk + 1] = k end
  io.write(table.concat({
    "PL", sc.id, sc.name, #jk > 0 and table.concat(jk, "+") or "-", table.concat(sc.cards, ","),
    perm_str(sc.perm), table.concat(sc.play, ","), tostring(sc.hands_left or 4),
    string.format("%.17g", before_dollars), tostring(sc.prob or 1),
    G.GAME.last_hand_played, string.format("%.17g", score), chips_s, mult_s,
    string.format("%.17g", G.GAME.dollars - before_dollars), csv(destroyed), csv(perma), rng_string(),
  }, "\t") .. "\n")
end

local function death_row(sc)
  scene(sc)
  local used = add_joker('c_death', nil, true)
  if not used then fatal("could not craft c_death") end
  local ok, err = D.pump()
  if not ok then fatal("pump after craft [", sc.name, "]: ", tostring(err)) end
  used:update(1 / 60)
  G.hand:unhighlight_all()
  for _, t in ipairs(sc.targets) do G.hand:add_to_highlighted(G.hand.cards[t]) end
  if not used:can_use_consumeable(nil, true) then fatal("death not usable [", sc.name, "]") end
  local order_before = {}
  for k, c in ipairs(G.hand.cards) do order_before[k] = c end
  G.FUNCS.use_card({ config = { ref_table = used } })
  ok, err = D.pump()
  if not ok then fatal("pump after use [", sc.name, "]: ", tostring(err)) end
  for k, c in ipairs(order_before) do
    if G.hand.cards[k] ~= c then fatal("Death re-sorted the hand [", sc.name, "]") end
  end
  local after = {}
  for _, c in ipairs(G.hand.cards) do after[#after + 1] = hand_cell(c) end
  io.write(table.concat({
    "DE", sc.id, sc.name, table.concat(sc.cards, ","), perm_str(sc.perm), table.concat(sc.targets, ","),
    table.concat(after, ";"),
  }, "\t") .. "\n")
end

----------------------------------------------------------------------------
-- Scenario generation
----------------------------------------------------------------------------
local lcg = 987654321
local function rnd(n)
  lcg = (lcg * 1103515245 + 12345) % 2147483648
  return math.floor(lcg / 65536) % n + 1
end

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

local function shuffled(n)
  local a = {}
  for i = 1, n do a[i] = i end
  for i = n, 2, -1 do
    local j = rnd(i)
    a[i], a[j] = a[j], a[i]
  end
  return a
end

local function range(n) local t = {} for i = 1, n do t[i] = i end return t end

local SCEN = {}
local sid = 0
local function add(sc) sid = sid + 1; sc.id = sid; SCEN[#SCEN + 1] = sc end

-- A family: every permutation of the first `k` craft indices (or a fixed
-- sample of `sample` of them) while the rest of the hand stays; the play is
-- always the first `play_n` arranged cards.
local function family(name, jokers, cards, k, play_n, sample, extra)
  local ps = perms(k)
  local chosen = ps
  if sample and #ps > sample then
    chosen = { ps[1], ps[#ps] }
    local seen = { [1] = true, [#ps] = true }
    while #chosen < sample do
      local q = rnd(#ps)
      if not seen[q] then seen[q] = true; chosen[#chosen + 1] = ps[q] end
    end
  end
  for _, p in ipairs(chosen) do
    local perm = {}
    for i = 1, #cards do perm[i] = p[i] or i end
    local sc = { name = name, jokers = jokers, cards = cards, perm = perm, play = range(play_n) }
    if extra then for kk, v in pairs(extra) do sc[kk] = v end end
    add(sc)
  end
end

-- A held family: the played cards sit first (both orders of the played pair
-- are drawn), the held cards (indices play_n+1..#cards) take a sample of
-- their permutations.
local function family_held(name, jokers, cards, play_n, sample, extra)
  local held_n = #cards - play_n
  local ps = perms(held_n)
  local chosen = ps
  if #ps > sample then
    chosen = { ps[1], ps[#ps] }
    local seen = { [1] = true, [#ps] = true }
    while #chosen < sample do
      local q = rnd(#ps)
      if not seen[q] then seen[q] = true; chosen[#chosen + 1] = ps[q] end
    end
  end
  for qi, p in ipairs(chosen) do
    local perm = {}
    for i = 1, play_n do perm[i] = i end
    if play_n == 2 and qi % 2 == 0 then perm[1], perm[2] = 2, 1 end
    for i = 1, held_n do perm[play_n + i] = play_n + p[i] end
    local sc = { name = name, jokers = jokers, cards = cards, perm = perm, play = range(play_n) }
    if extra then for kk, v in pairs(extra) do sc[kk] = v end end
    add(sc)
  end
end

-- 1. Hanging Chad: the retrigger lands on the leftmost scoring card, so the
-- special card that sits there is scored twice (Straight: all five score).
family("hc_straight", { "j_hanging_chad" },
  { "H_5", "S_6:m_glass", "D_7:c_base:e_polychrome", "C_8:m_mult:-:Red", "H_9:m_bonus:e_foil" }, 5, 5)
family("hc_gold_lucky", { "j_hanging_chad", "j_bull" },
  { "H_5:c_base:-:Gold", "S_6:m_lucky", "D_7:m_steel", "C_8:m_glass", "H_9" }, 5, 5, 60, { dollars = 40 })
-- Hanging Chad with a Pair: the kickers never score, the first SCORING card is the target.
family("hc_pair", { "j_hanging_chad", "j_joker" },
  { "H_K:m_mult", "S_K:m_glass", "D_4:m_bonus", "C_9", "H_2:c_base:e_polychrome" }, 5, 5)

-- 2. Photograph: x2 on the first FACE card in scoring order (T J Q K A straight).
family("photo_faces", { "j_photograph" },
  { "H_T", "S_J:m_glass", "D_Q:c_base:e_polychrome", "C_K:m_mult:-:Red", "H_A:m_bonus" }, 5, 5)
family("photo_hc", { "j_photograph", "j_hanging_chad", "j_smiley" },
  { "H_T:m_mult", "S_J:m_bonus", "D_Q", "C_K:c_base:e_holo", "H_A" }, 5, 5)
family("photo_pareidolia", { "j_pareidolia", "j_photograph", "j_triboulet" },
  { "H_2:m_mult", "S_3", "D_4:c_base:e_polychrome", "C_5", "H_6:m_glass" }, 5, 5, 60)

-- 3. Per-card xMult sources against per-card +mult sources.
family("x_vs_plus_a", { "j_triboulet", "j_smiley", "j_scholar" },
  { "H_K:m_glass", "S_Q:m_mult", "D_J:c_base:e_polychrome", "C_A", "H_T:m_lucky" }, 5, 5)
family("x_vs_plus_b", { "j_greedy_joker", "j_fibonacci", "j_even_steven", "j_odd_todd" },
  { "D_8:m_glass", "D_A:m_mult", "D_3:c_base:e_polychrome", "D_2:m_bonus", "D_5" }, 5, 5, 60)
family("idol_ancient", { "j_idol", "j_ancient", "j_walkie_talkie" },
  { "S_K:m_mult", "H_K:c_base:e_polychrome", "C_K", "S_4:m_glass", "H_4:m_bonus" }, 5, 5, 60)
family("bloodstone_lucky", { "j_bloodstone", "j_lucky_cat", "j_odd_todd" },
  { "H_7:m_lucky", "H_9:m_glass", "H_3:m_mult", "H_5:m_lucky", "H_A:c_base:e_polychrome" }, 5, 5, 60, { prob = 2 })

-- 4. Retriggers.
family("retrig_hack", { "j_hack", "j_hanging_chad", "j_greedy_joker", "j_triboulet" },
  { "D_3:m_mult", "H_4:m_glass", "D_5:c_base:e_polychrome", "S_6:m_bonus", "D_7:c_base:-:Red" }, 5, 5, 60)
family("retrig_sock", { "j_sock_and_buskin", "j_smiley", "j_triboulet" },
  { "H_T:c_base:-:Red", "S_J:m_glass", "D_Q:c_base:e_polychrome", "C_K:m_mult", "H_A" }, 5, 5, 60)
family("retrig_dusk_seltzer", { "j_dusk", "j_selzer", "j_triboulet", "j_smiley" },
  { "H_9:c_base:-:Red", "C_T:c_base:e_polychrome", "D_J", "S_Q:m_mult", "H_K:m_glass" }, 5, 5, 60, { hands_left = 1 })

-- 5. Held cards: Baron / Shoot the Moon / Steel / Mime / Raised Fist / red seals.
family_held("held_baron_stm", { "j_baron", "j_shoot_the_moon", "j_joker" },
  { "H_8", "S_8", "C_K:m_steel", "S_Q", "D_K", "H_Q:m_steel", "C_3", "D_J" }, 2, 120)
family_held("held_order_rf", { "j_baron", "j_shoot_the_moon", "j_raised_fist" },
  { "H_8", "S_8", "C_K:m_steel", "S_Q", "D_K:c_base:-:Red", "H_Q:m_steel", "C_3", "D_J" }, 2, 80)
family_held("held_mime_rf", { "j_mime", "j_raised_fist", "j_baron", "j_joker" },
  { "H_8", "S_8", "C_K:m_steel", "S_2:c_base:-:Red", "D_2:m_steel", "H_5", "C_2", "D_J" }, 2, 120)
family_held("held_rf_ties", { "j_raised_fist", "j_mime", "j_shoot_the_moon" },
  { "H_9", "S_9", "C_3:c_base:-:Red", "D_3", "S_3:m_steel", "H_Q", "C_Q:c_base:-:Red", "D_7" }, 2, 120)
family_held("held_blackboard", { "j_blackboard", "j_baron", "j_raised_fist" },
  { "H_9", "S_9", "C_K:m_steel", "S_K", "C_5", "S_Q", "C_4", "S_2" }, 2, 40)

-- 6. Stone cards in the scoring hand (they are appended to scoring_hand, then sorted by x).
family("stone_first", { "j_hanging_chad", "j_photograph", "j_pareidolia" },
  { "H_K", "S_K", "D_5:m_stone", "C_9:m_bonus", "H_2" }, 5, 5)

-- 7. Death, both directions, with different arrangements; the highlight order
-- is given both ways (the game ignores it).
do
  local base = { "H_9", "S_5:m_glass:e_foil:Red", "C_K", "D_3:m_steel", "H_A:m_bonus:e_polychrome" }
  local k = 0
  for _, p in ipairs({ perms(3)[1], perms(3)[2], perms(3)[3], perms(3)[4], perms(3)[5], perms(3)[6] }) do
    local perm = { p[1], p[2], p[3], 4, 5 }
    for _, tg in ipairs({ { 1, 3 }, { 3, 1 }, { 1, 2 }, { 2, 1 }, { 2, 5 }, { 5, 2 }, { 4, 5 }, { 5, 4 } }) do
      add({ name = "death", cards = base, perm = perm, targets = tg, death = true })
    end
  end
  add({ name = "death_stone", cards = { "H_9:m_stone", "S_5", "C_K", "D_3", "H_A" }, perm = { 3, 1, 2, 4, 5 },
    targets = { 1, 3 }, death = true })
  add({ name = "death_stone", cards = { "H_9:m_stone", "S_5", "C_K", "D_3", "H_A" }, perm = { 3, 1, 2, 4, 5 },
    targets = { 3, 1 }, death = true })
end

-- 8. Randomized group.
local POOL = {
  "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_scholar", "j_fibonacci",
  "j_even_steven", "j_odd_todd", "j_smiley", "j_scary_face", "j_walkie_talkie", "j_onyx_agate", "j_arrowhead",
  "j_bloodstone", "j_triboulet", "j_idol", "j_ancient", "j_photograph", "j_rough_gem", "j_business", "j_ticket",
  "j_hiker", "j_wee", "j_lucky_cat", "j_8_ball", "j_hack", "j_sock_and_buskin", "j_hanging_chad", "j_dusk",
  "j_selzer", "j_mime", "j_baron", "j_shoot_the_moon", "j_raised_fist", "j_reserved_parking", "j_blackboard",
  "j_joker", "j_cavendish", "j_blueprint", "j_brainstorm", "j_midas_mask", "j_vampire", "j_splash",
  "j_four_fingers", "j_pareidolia", "j_shortcut", "j_smeared", "j_baseball", "j_bull", "j_flower_pot",
  "j_misprint", "j_jolly", "j_zany",
}
local ENHS = { "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_gold", "m_lucky", "m_stone" }
local EDS = { "e_foil", "e_holo", "e_polychrome" }
local SEALS = { "Red", "Gold", "Blue", "Purple" }
local RANKS = { "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A" }
local SUITS = { "H", "D", "C", "S" }
local function rand_cards(n)
  local cards, seen = {}, {}
  while #cards < n do
    local key = SUITS[rnd(4)] .. "_" .. RANKS[rnd(13)]
    if not seen[key] then
      seen[key] = true
      local enh = (rnd(100) <= 35) and ENHS[rnd(#ENHS)] or "-"
      if enh == "m_stone" and rnd(100) > 25 then enh = "-" end
      local ed = (rnd(100) <= 20) and EDS[rnd(#EDS)] or "-"
      local seal = (rnd(100) <= 15) and SEALS[rnd(#SEALS)] or "-"
      local spec = key
      if enh ~= "-" or ed ~= "-" or seal ~= "-" then spec = key .. ":" .. enh .. ":" .. ed .. ":" .. seal end
      cards[#cards + 1] = spec
    end
  end
  return cards
end
for q = 1, 420 do
  local nj = rnd(5)
  local jokers, used = {}, {}
  while #jokers < nj do
    local k = POOL[rnd(#POOL)]
    if not used[k] or k == "j_joker" then used[k] = true; jokers[#jokers + 1] = k end
  end
  local n = 5 + rnd(4) - 1               -- 5..8 hand cards
  local cards = rand_cards(n)
  local perm = shuffled(n)
  local k = math.min(5, n)
  local play_n = rnd(k)
  -- a random subset of play_n arranged positions, ascending
  local pool, pos = shuffled(n), {}
  for i = 1, play_n do pos[i] = pool[i] end
  table.sort(pos)
  add({ name = "random", jokers = jokers, cards = cards, perm = perm, play = pos,
    hands_left = (rnd(5) == 1) and 1 or 4, dollars = (rnd(3) == 1) and 25 or 4 })
end

for _, sc in ipairs(SCEN) do
  if sc.death then death_row(sc) else play_row(sc) end
end
io.flush()
io.stderr:write("card order fixtures: ", #SCEN, " scenarios\n")
