-- Full-round smoke test: greedy bot beats the small blind, cashes out,
-- inspects the shop. Run: luajit test_full_round.lua [SEED]

local D = dofile("driver.lua")
local seed = arg[1] or "TESTSEED"

-- Best-subset chooser: brute-force all 1..5-card subsets, estimate score
-- with the REAL evaluate_poker_hand + current hand levels.
local function best_play()
  local n = #G.hand.cards
  local best, best_score = nil, -1
  local idx = {}
  local function rec(start, depth)
    if depth > 0 then
      local cards = {}
      for _, i in ipairs(idx) do cards[#cards + 1] = G.hand.cards[i] end
      local results = evaluate_poker_hand(cards)
      if results.top then
        for name, groups in pairs(results) do
          if name ~= 'top' and next(groups) and results.top == groups then
            local info = G.GAME.hands[name]
            local scoring = groups[1]
            local chip_sum = info.chips
            for _, c in ipairs(scoring) do chip_sum = chip_sum + c:get_chip_bonus() end
            local est = chip_sum * info.mult
            if est > best_score then
              best_score = est
              best = { unpack(idx) }
            end
          end
        end
      end
    end
    if depth == 5 then return end
    for i = start, n do
      idx[#idx + 1] = i
      rec(i + 1, depth + 1)
      idx[#idx] = nil
    end
  end
  rec(1, 0)
  return best, best_score
end

local t0 = os.clock()
assert(D.new_run(seed))
assert(D.select_blind())
print('blind:', G.GAME.blind.name, 'need:', G.GAME.blind.chips)

local plays = 0
while true do
  local s = D.state()
  if s.chips >= (s.blind and s.blind.chips or 0) then print('BLIND BEATEN'); break end
  if s.hands_left == 0 or s.game_over then print('FAILED'); break end
  local pick, est = best_play()
  local remaining = (s.blind and s.blind.chips or 0) - s.chips
  if est < remaining and est < 150 and s.discards_left > 0 and s.hands_left > 1 then
    -- discard the 5 cards not in the best subset (lowest value first)
    local in_pick = {}
    for _, i in ipairs(pick) do in_pick[i] = true end
    local to_discard = {}
    for i = #G.hand.cards, 1, -1 do
      if not in_pick[i] and #to_discard < 5 then to_discard[#to_discard + 1] = i end
    end
    local ok, err = D.discard(to_discard)
    if not ok then print('discard error:', err); break end
    print(string.format('discard %d cards -> hand refreshed', #to_discard))
  else
    local ok, err = D.play(pick)
    if not ok then print('play error:', err); break end
    plays = plays + 1
    print(string.format('play %d: est %d -> chips %d (%s)', plays, est, G.GAME.chips,
      G.GAME.last_hand_played or '?'))
    if plays > 5 then break end
  end
end

-- Cash out into the shop
local s = D.state()
print('state:', s.state, 'ROUND_EVAL:', G.STATES.ROUND_EVAL)
if G.STATE == G.STATES.ROUND_EVAL then
  local ok, err = D.cash_out()
  print('cash_out:', ok, err, 'dollars:', G.GAME.dollars, 'state:', G.STATE, 'SHOP:', G.STATES.SHOP)
  -- dump the shop
  local function dump_area(name, area)
    if not area or not area.cards then print(name, '(none)') return end
    local t = {}
    for _, c in ipairs(area.cards) do
      t[#t + 1] = (c.config.center_key or c.config.card_key or '?') .. '($' .. (c.cost or 0) .. ')'
    end
    print(name, table.concat(t, ', '))
  end
  dump_area('shop_jokers:', G.shop_jokers)
  dump_area('shop_vouchers:', G.shop_vouchers)
  dump_area('shop_booster:', G.shop_booster)
end
print('elapsed:', os.clock() - t0)
