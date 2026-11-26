-- Env revision 5 reach parity: the real game with a LONG hand (11 to 32 cards).
-- A human highlights any five of the held cards, whichever positions they sit at, and plays,
-- discards or aims a consumable at them. The env reaches those cards through the `Reach` action
-- (the 10-slot play window of the policy interface); engine-py/tests/reach_parity.rs replays
-- the same actions through `EnvCore` at obs_version 5 (reach to bring the named cards into the
-- window, then the window-slot action) and requires every column of every row to match.
--
-- Row (TSV):
--   RCH scenario seed action state chips hands_left discards_left dollars hand_size hand
--       deck_n discard_n consumables
--   hand = the hand cards IN HAND ORDER (the order the game plays highlighted cards in):
--          card_key:enhancement:edition:seal, comma separated ('-' empty)
--   hand_size = G.hand.config.card_limit
--   consumables = center keys of G.consumeables.cards ('-' none)
--
-- Actions:
--   start:<seed>:<hand_size>   a fresh run whose hand size is changed to <hand_size> before the blind is picked
--   select_blind               pick the blind (the hand is dealt)
--   play_live:<p.q.r>          blind chips 1e300, then play the cards at these 1-based hand positions
--   discard:<p.q.r>            discard the cards at these positions
--   craft_consumable:<key>     add a consumable
--   use:<slot>:<p.q>           highlight the hand cards at these positions and use consumable <slot>
--
-- Run from tools/headless_oracle (BALATRO_SRC when the checkout has no vendor/):
--   cd tools/headless_oracle
--   luajit ../reach_parity/gen_vectors.lua > ../../engine/tests/fixtures/reach_vectors.tsv
-- env: RCH_N = seeds per hand size (default 3)

local D = dofile("driver.lua")

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local SC, SEED

local function card_cell(c)
  local enh = (c.config.center_key and c.config.center_key:match('^m_')) and c.config.center_key or '-'
  return (c.config.card_key or '?') .. ':' .. enh .. ':' .. (c.edition and c.edition.type or '-') ..
    ':' .. (c.seal or '-')
end

local function hand_str()
  local t = {}
  for _, c in ipairs(G.hand.cards) do t[#t + 1] = card_cell(c) end
  return #t > 0 and table.concat(t, ",") or "-"
end

local function cons_str()
  local t = {}
  for _, c in ipairs(G.consumeables.cards) do t[#t + 1] = c.config.center_key end
  return #t > 0 and table.concat(t, ",") or "-"
end

local function emit(action)
  local cr = G.GAME.current_round
  io.write(table.concat({
    "RCH", SC, SEED, action, state_name(),
    string.format("%.17g", G.GAME.chips), tostring(cr.hands_left), tostring(cr.discards_left),
    string.format("%.17g", G.GAME.dollars), tostring(G.hand.config.card_limit),
    hand_str(), tostring(#G.deck.cards), tostring(#G.discard.cards), cons_str(),
  }, "\t"))
  io.write("\n")
end

local function clear_areas()
  for _, name in ipairs({ 'shop_jokers', 'shop_vouchers', 'shop_booster', 'pack_cards' }) do
    local a = G[name]
    if a and a.cards then
      for i = #a.cards, 1, -1 do
        local c = a.cards[i]
        a:remove_card(c)
        c:remove()
      end
    end
    G[name] = nil
  end
end

local function act_start(seed, hand_size)
  SEED = seed
  clear_areas()
  assert(D.new_run(seed))
  G.blind_select_opts = D.H.permissive()
  local delta = hand_size - G.hand.config.card_limit
  if delta ~= 0 then
    G.hand:change_size(delta)
    assert(D.pump())
  end
  emit("start:" .. seed .. ":" .. hand_size)
end

local function act_select_blind()
  assert(D.select_blind())
  emit("select_blind")
end

local function ptxt(pos) return table.concat(pos, ".") end

local function act_play_live(pos)
  G.GAME.blind.chips = 1e300
  assert(D.play(pos))
  emit("play_live:" .. ptxt(pos))
end

local function act_discard(pos)
  assert(D.discard(pos))
  emit("discard:" .. ptxt(pos))
end

local function act_craft(key)
  local card = Card(G.consumeables.T.x, G.consumeables.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  G.consumeables:emplace(card)
  assert(D.pump())
  emit("craft_consumable:" .. key)
end

local function act_use(slot, pos)
  G.hand:unhighlight_all()
  for _, i in ipairs(pos) do G.hand:add_to_highlighted(G.hand.cards[i]) end
  local c = G.consumeables.cards[slot]
  local can = c:can_use_consumeable(nil, true) and not c:check_use()
  if can then
    G.FUNCS.use_card({ config = { ref_table = c } })
    assert(D.pump())
  end
  G.hand:unhighlight_all()
  emit("use:" .. slot .. ":" .. ptxt(pos) .. ":" .. (can and "1" or "0"))
end

-- seeds and hand sizes: every size from 11 to 32 is covered, the positions are drawn by a fixed
-- generator so that the cards outside the first 10 (and past 16) are played, discarded and aimed at
local NSEEDS = tonumber(os.getenv("RCH_N") or "") or 3
local SIZES = { 11, 12, 13, 14, 16, 17, 20, 24, 28, 32 }

local lcg = 12345
local function rnd(n)
  lcg = (lcg * 1103515245 + 12345) % 2147483648
  return math.floor(lcg / 65536) % n + 1
end

-- k distinct positions in 1..n, ascending
local function pick(n, k, must_far)
  local used, out = {}, {}
  if must_far then
    local far = n - rnd(math.max(1, math.min(3, n - 10))) + 1   -- one of the last three cards
    used[far] = true; out[#out + 1] = far
  end
  while #out < k do
    local p = rnd(n)
    if not used[p] then used[p] = true; out[#out + 1] = p end
  end
  table.sort(out)
  return out
end

for si = 1, #SIZES do
  for k = 1, NSEEDS do
    SC = "bighand" .. SIZES[si]
    local n = SIZES[si]
    act_start(string.format("RCH%02dV%03d", si * 7 + k, (si * 131 + k * 17) % 1000), n)
    act_select_blind()
    local held = #G.hand.cards
    act_play_live(pick(held, 5, true))
    held = #G.hand.cards
    act_discard(pick(held, 5, true))
    held = #G.hand.cards
    act_play_live(pick(held, 3 + (k % 3), true))
    held = #G.hand.cards
    act_discard(pick(held, 4, true))
    -- consumables aimed at far cards: Strength (rank up, 1-2 cards), Hanged Man (destroy 1-2 cards),
    -- The Death (the left card becomes the right one; click order matters)
    act_craft('c_strength'); act_craft('c_hanged_man'); act_craft('c_death')
    held = #G.hand.cards
    act_use(1, { held - 2, held })
    held = #G.hand.cards
    act_use(1 + 0, { held - 1 })              -- the Strength slot is gone: this is Hanged Man now
    held = #G.hand.cards
    if #G.consumeables.cards > 0 then
      local far = pick(held, 2, true)
      act_use(1, far)
    end
    held = #G.hand.cards
    act_play_live(pick(held, 5, true))
  end
end

io.stderr:write('reach fixtures done @ ', string.format('%.1fs', os.clock()), '\n')
