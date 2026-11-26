-- Driver: programmatic API over the headless harness.
-- Wraps blind select/skip, play, discard, cash-out, shop actions, and state
-- extraction. Pumps the real event queue between actions until quiescent.
--
--   local D = dofile('driver.lua')
--   D.new_run('TESTSEED')
--   D.select_blind()
--   D.play({4, 5})           -- 1-based hand positions
--   local s = D.state()

local H = dofile("harness.lua")
H.boot()
H.new_game()

local D = { H = H }

-- Pump the real update loop until the event queues are empty and the state
-- machine is stable (or a hard cap). dt is large so timed events fire fast;
-- G.SETTINGS.GAMESPEED also multiplies inside the game's own update.
function D.pump(max_frames)
  -- start_run leaves permanent cosmetic events (no_delete/background) in the
  -- queues, so "queues empty" never happens. Quiescent = no BLOCKING events
  -- pending and the state handler ran (STATE_COMPLETE), stable for a few
  -- consecutive frames.
  -- Quiescent = no blocking events AND G.GAME.chips stable for several
  -- consecutive frames (the chips ease is non-blocking; reading mid-ease
  -- would record wrong ground truth). STATE_COMPLETE is deliberately not
  -- required: some state flags flap when scenarios are driven
  -- back-to-back, while the actual event chain settles quickly.
  -- Hitting the frame cap is an ERROR: partial state must never be
  -- recorded as ground truth.
  local stable = 0
  local last_chips = nil
  for i = 1, max_frames or 600 do
    local ok, err = pcall(function() G:update(1 / 10) end)
    if not ok then return false, err end
    local blocking = 0
    for _, q in pairs(G.E_MANAGER.queues or {}) do
      for _, ev in ipairs(q) do
        if ev.blocking then blocking = blocking + 1 end
      end
    end
    local chips = G.GAME and G.GAME.chips or 0
    -- NaN ~= NaN: a NaN round score (inf * 0) must still count as stable.
    if blocking == 0 and (chips == last_chips or (chips ~= chips and last_chips ~= last_chips)) then
      stable = stable + 1
      if stable >= 6 then return true end
    else
      stable = 0
    end
    last_chips = chips
  end
  return false, "pump frame cap reached without quiescence"
end

function D.new_run(seed, opts)
  opts = opts or {}
  if opts.deck then
    -- Mirror the deck-select screen: the real Game:start_run reads
    -- G.GAME.viewed_back.name (game.lua:2037) BEFORE it replaces G.GAME
    -- (game.lua:2039), then applies that Back's apply_to_run (:2061).
    -- Setting viewed_back here drives a specific deck through the REAL
    -- start_run path (stake ladder + apply_to_run), same fidelity as the
    -- stake traces. opts.deck is a Back key, e.g. 'b_blue'.
    G.GAME.viewed_back = Back(G.P_CENTERS[opts.deck])
  end
  G:start_run({ seed = seed, stake = opts.stake, challenge = opts.challenge })
  return D.pump()
end

function D.select_blind()
  local key = ({ Small = 'bl_small', Big = 'bl_big' })[G.GAME.blind_on_deck]
  local blind = key and G.P_BLINDS[key] or G.P_BLINDS[G.GAME.round_resets.blind_choices.Boss]
  G.FUNCS.select_blind({ config = { ref_table = blind } })
  return D.pump()
end

-- positions: array of 1-based indices into G.hand.cards
local function highlight(positions)
  G.hand:unhighlight_all()
  for _, i in ipairs(positions) do
    -- A Cerulean Bell forced card stays highlighted through unhighlight_all;
    -- a click on a highlighted card deselects it in the real UI, so never add
    -- the same card twice (the duplicate was played twice and ended up in the
    -- deck area twice).
    if not G.hand.cards[i].highlighted then
      G.hand:add_to_highlighted(G.hand.cards[i])
    end
  end
end

-- Drag one hand card: the card at 1-based index `from` is dropped so that it
-- ends at index `to` of the hand. This is the real mechanism, not an array
-- shuffle: the dragged card keeps the x the cursor gives it
-- (`states.drag.is`), CardArea:align_cards lays every OTHER card out by array
-- index and then `table.sort`s the array by `T.x + T.w/2`
-- (cardarea.lua:448-464 hand branch), so the new order falls out of the sort.
-- A second align_cards after the drop (drag.is = false) re-seats the dragged
-- card on its slot, like the game's next frame. The caller must be in a state
-- where the hand is on the table (SELECTING_HAND, or an Arcana/Spectral pack).
function D.drag(from, to)
  local cards = G.hand.cards
  assert(cards[from] and to >= 1 and to <= #cards, "drag: bad indices")
  if from == to then return true end
  local card = cards[from]
  local others = {}
  for _, c in ipairs(cards) do if c ~= card then others[#others + 1] = c end end
  local function centre(c) return c.T.x + c.T.w / 2 end
  local lo = others[to - 1] and centre(others[to - 1]) or nil
  local hi = others[to] and centre(others[to]) or nil
  local x
  if lo and hi then x = (lo + hi) / 2
  elseif lo then x = lo + 1
  else x = hi - 1 end
  card.states.drag.is = true
  card.T.x = x - card.T.w / 2
  G.hand:align_cards()
  card.states.drag.is = false
  G.hand:align_cards()
  G.hand:set_ranks()
  assert(G.hand.cards[to] == card, "drag: card did not land at the requested index")
  return true
end

-- Arrange the whole hand: `order[k]` = the CURRENT 1-based index of the card
-- that should end up at index k. Implemented as a sequence of real drags
-- (selection by insertion), then verified against the request.
function D.rearrange(order)
  local want = {}
  for k, i in ipairs(order) do want[k] = G.hand.cards[i] end
  assert(#want == #G.hand.cards, "rearrange: permutation length")
  for k = 1, #want do
    local at
    for i, c in ipairs(G.hand.cards) do if c == want[k] then at = i end end
    assert(at, "rearrange: not a permutation")
    D.drag(at, k)
  end
  for k = 1, #want do
    assert(G.hand.cards[k] == want[k], "rearrange: order mismatch at " .. k)
  end
  return true
end

function D.play(positions)
  highlight(positions)
  G.FUNCS.play_cards_from_highlighted()
  return D.pump()
end

function D.discard(positions)
  highlight(positions)
  G.FUNCS.discard_cards_from_highlighted()
  return D.pump()
end

function D.cash_out()
  G.FUNCS.cash_out({ config = {} })
  return D.pump()
end

function D.end_shop()
  G.FUNCS.toggle_shop()
  return D.pump()
end

function D.reroll_shop()
  G.FUNCS.reroll_shop()
  return D.pump()
end

local function card_info(c)
  if not c then return nil end
  local info = {
    key = c.config.card_key,
    center = c.config.center_key,
    debuff = c.debuff or false,
  }
  if c.edition then info.edition = c.edition.type end
  if c.seal then info.seal = c.seal end
  if c.ability then
    info.set = c.ability.set
    info.name = c.ability.name
    if c.ability.set ~= 'Default' and c.ability.set ~= 'Enhanced' then
      info.effect = nil
    end
    if c.config.center_key and c.config.center_key ~= 'c_base' then
      info.enhancement = c.config.center_key:match('^m_') and c.config.center_key or nil
    end
  end
  return info
end

local function area_info(area)
  local t = {}
  for _, c in ipairs(area and area.cards or {}) do
    t[#t + 1] = card_info(c)
  end
  return t
end

function D.state()
  local cr = G.GAME.current_round
  return {
    state = G.STATE,
    chips = G.GAME.chips,
    dollars = G.GAME.dollars,
    ante = G.GAME.round_resets.ante,
    round = G.GAME.round,
    hands_left = cr.hands_left,
    discards_left = cr.discards_left,
    blind_on_deck = G.GAME.blind_on_deck,
    blind = G.GAME.blind and {
      name = G.GAME.blind.name,
      chips = G.GAME.blind.chips,
      disabled = G.GAME.blind.disabled,
    } or nil,
    hand = area_info(G.hand),
    jokers = area_info(G.jokers),
    consumeables = area_info(G.consumeables),
    deck_count = #G.deck.cards,
    last_hand_played = G.GAME.last_hand_played,
    game_over = G.STATE == G.STATES.GAME_OVER,
    won = G.GAME.won,
  }
end

return D
