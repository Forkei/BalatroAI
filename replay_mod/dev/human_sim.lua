-- A stand-in for a person at the keyboard, for the headless tests: it calls the functions the game's buttons call
-- (G.FUNCS.*), never the mod's own move code, after highlighting cards the way a click does. Random but valid, with its
-- own random generator so the game's randomness is untouched.
local Sim = {}

local seed_state = 12345
local function rnd(n)
  seed_state = (seed_state * 1103515245 + 12345) % 2147483648
  return (math.floor(seed_state / 65536) % n) + 1
end

function Sim.seed(s)
  seed_state = s
end
Sim.rnd = rnd

local function in_pack()
  local s = G.STATE
  return s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK or s == G.STATES.SPECTRAL_PACK
    or s == G.STATES.STANDARD_PACK or s == G.STATES.BUFFOON_PACK
end

local function highlight_some(n)
  G.hand:unhighlight_all()
  local idx = {}
  for i = 1, #G.hand.cards do
    idx[i] = i
  end
  local k = math.min(n, #idx)
  for _ = 1, k do
    local j = rnd(#idx)
    local c = G.hand.cards[idx[j]]
    table.remove(idx, j)
    if not c.highlighted then
      G.hand:add_to_highlighted(c, true)
    end
  end
end

local function drag_a_card(D)
  local n = #G.hand.cards
  if n >= 2 then
    D.drag(rnd(n), rnd(n))
  end
end

local function swap_jokers()
  local n = #G.jokers.cards
  if n >= 2 then
    local a, b = rnd(n), rnd(n)
    G.jokers.cards[a], G.jokers.cards[b] = G.jokers.cards[b], G.jokers.cards[a]
    G.jokers:set_ranks()
  end
end

local function swap_consumables()
  local n = #G.consumeables.cards
  if n >= 2 then
    local a, b = rnd(n), rnd(n)
    G.consumeables.cards[a], G.consumeables.cards[b] = G.consumeables.cards[b], G.consumeables.cards[a]
    G.consumeables:set_ranks()
  end
end

local function skip_element()
  local kind = G.GAME.blind_on_deck
  local key = G.GAME.round_resets.blind_tags[kind]
  local t = Tag(key, nil, kind)
  return { UIBox = { get_UIE_by_ID = function() return { config = { ref_table = t } } end } }
end
Sim.skip_element = skip_element

-- the best hand to play now by (chips + the scoring cards' chips) x mult of the poker hand, from the game's own evaluator
local function best_play(maxn)
  local cards = G.hand.cards
  local n = #cards
  local best, best_est, best_scoring = nil, -1, nil
  local function consider(idx)
    local sel = {}
    for _, i in ipairs(idx) do
      sel[#sel + 1] = cards[i]
    end
    local text, _, _, scoring = G.FUNCS.get_poker_hand_info(sel)
    local h = G.GAME.hands[text]
    if not h then
      return
    end
    local chips = h.chips
    for _, c in ipairs(scoring or {}) do
      chips = chips + (c.base and c.base.nominal or 0)
    end
    local est = chips * h.mult
    if est > best_est then
      best, best_est, best_scoring = { unpack(idx) }, est, scoring
    end
  end
  local function rec(start, idx)
    if #idx > 0 then
      consider(idx)
    end
    if #idx >= maxn then
      return
    end
    for i = start, n do
      idx[#idx + 1] = i
      rec(i + 1, idx)
      idx[#idx] = nil
    end
  end
  rec(1, {})
  return best or {}, best_est, best_scoring
end

local function highlight_best(maxn)
  G.hand:unhighlight_all()
  for _, i in ipairs((best_play(maxn))) do
    local c = G.hand.cards[i]
    if not c.highlighted then
      G.hand:add_to_highlighted(c, true)
    end
  end
end

-- discard the cards that do not score in the best hand
local function highlight_discards()
  local best = best_play(5)
  local keep = {}
  for _, i in ipairs(best) do
    keep[i] = true
  end
  G.hand:unhighlight_all()
  local n = 0
  for i, c in ipairs(G.hand.cards) do
    if not keep[i] and n < 5 then
      G.hand:add_to_highlighted(c, true)
      n = n + 1
    end
  end
  return n
end

-- One decision of the person. Returns a short string of what it did (for the log), or nil when it did nothing.
function Sim.act(D)
  local st = G.STATE
  local S = G.STATES
  if st == S.BLIND_SELECT then
    if G.GAME.blind_on_deck ~= "Boss" and rnd(10) == 1 then
      G.FUNCS.skip_blind(skip_element())
      return "skip"
    end
    -- the person sometimes rearranges the jokers before a blind
    if rnd(4) == 1 then
      swap_jokers()
    end
    local key = G.GAME.round_resets.blind_choices[G.GAME.blind_on_deck]
    G.FUNCS.select_blind({ config = { ref_table = G.P_BLINDS[key] } })
    return "select"
  elseif st == S.SELECTING_HAND then
    local r = rnd(12)
    if r == 1 then
      drag_a_card(D)
      return "drag"
    elseif r == 2 then
      G.FUNCS.sort_hand_suit({})
      return "sort"
    elseif r == 3 and #G.consumeables.cards > 0 then
      local c = G.consumeables.cards[1]
      local need = c.ability.consumeable and c.ability.consumeable.max_highlighted
      G.hand:unhighlight_all()
      if need then
        highlight_some(math.max(c.ability.consumeable.min_highlighted or 1, 1))
      end
      if c.update then
        c:update(1 / 60)
      end
      if c:can_use_consumeable() then
        G.FUNCS.use_card({ config = { ref_table = c } }, true, true)
        return "use"
      end
      G.hand:unhighlight_all()
      return nil
    elseif r == 4 and #G.jokers.cards > 0 and rnd(3) == 1 then
      local c = G.jokers.cards[rnd(#G.jokers.cards)]
      if not (c.ability and c.ability.eternal) then
        G.FUNCS.sell_card({ config = { ref_table = c } })
        return "sell"
      end
      return nil
    elseif r <= 5 and G.GAME.current_round.discards_left > 0 then
      if highlight_discards() > 0 then
        G.FUNCS.discard_cards_from_highlighted()
        return "discard"
      end
    end
    -- sometimes the person selects cards, then changes their mind and clicks the sort button (a no-op for the replay)
    highlight_best(5)
    G.FUNCS.play_cards_from_highlighted()
    return "play"
  elseif st == S.ROUND_EVAL then
    G.FUNCS.cash_out({ config = {} })
    return "cash_out"
  elseif st == S.SHOP then
    local r = rnd(10)
    local money = G.GAME.dollars - G.GAME.bankrupt_at
    if r <= 4 and G.shop_jokers and #G.shop_jokers.cards > 0 then
      local c = G.shop_jokers.cards[rnd(#G.shop_jokers.cards)]
      if c.cost <= money or c.cost == 0 then
        local use = c.ability.consumeable and rnd(3) == 1
        G.FUNCS.buy_from_shop({ config = { ref_table = c, id = use and "buy_and_use" or nil } })
        return use and "buy_use" or "buy"
      end
      -- the person clicks Buy on a card with the joker slots full: the game refuses
      return nil
    elseif r == 5 and G.shop_vouchers and #G.shop_vouchers.cards > 0 then
      local c = G.shop_vouchers.cards[1]
      if c.cost <= money then
        G.FUNCS.use_card({ config = { ref_table = c } })
        return "voucher"
      end
    elseif r == 6 and G.shop_booster and #G.shop_booster.cards > 0 then
      local c = G.shop_booster.cards[rnd(#G.shop_booster.cards)]
      if c.cost <= money then
        G.FUNCS.use_card({ config = { ref_table = c } })
        return "pack"
      end
    elseif r == 7 and G.GAME.current_round.reroll_cost <= money then
      G.FUNCS.reroll_shop()
      return "reroll"
    elseif r == 8 and (#G.jokers.cards > 1 or #G.consumeables.cards > 1) then
      swap_jokers()
      swap_consumables()
      return "swap"
    elseif r == 9 and #G.consumeables.cards > 0 then
      local c = G.consumeables.cards[1]
      G.hand:unhighlight_all()
      if c.update then
        c:update(1 / 60)
      end
      if not (c.ability.consumeable and c.ability.consumeable.max_highlighted) and c:can_use_consumeable() then
        G.FUNCS.use_card({ config = { ref_table = c } }, true, true)
        return "use"
      end
      G.FUNCS.sell_card({ config = { ref_table = c } })
      return "sell_c"
    elseif r == 10 then
      G.FUNCS.toggle_shop({})
      return "end_shop"
    end
    return nil
  elseif in_pack() then
    if G.pack_cards and #G.pack_cards.cards > 0 then
      local c = G.pack_cards.cards[rnd(#G.pack_cards.cards)]
      local need = c.ability.consumeable and c.ability.consumeable.max_highlighted
      G.hand:unhighlight_all()
      if need and G.hand and #G.hand.cards > 0 then
        highlight_some(math.max(c.ability.consumeable.min_highlighted or 1, 1))
      end
      if rnd(8) == 1 then
        G.FUNCS.skip_booster({})
        return "skip_pack"
      end
      G.FUNCS.use_card({ config = { ref_table = c } })
      return "pick"
    end
    G.FUNCS.skip_booster({})
    return "skip_pack"
  end
  return nil
end

return Sim
