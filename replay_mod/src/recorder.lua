-- The recorder: writes the run a person plays as a replay (the same files the player reads).
--
-- It only OBSERVES. Every game function it touches is wrapped with a function that looks at what is about to happen,
-- calls the original with the same arguments and returns what it returned; nothing the game computes is changed.
-- What is recorded for a move: what the person did (the call the player will make again), the move in words, the
-- fingerprint of the position after it settled, a snapshot (the game's own save data) at every blind start, every
-- shop and every few moves. A move that changes nothing (a refused click) is dropped. Moves that the game makes by
-- itself (functions called from inside the game's event queue, like The Hook's discards) are not the person's moves
-- and are not recorded.
local RM = ...
local R = {}

R.enabled = true -- the setting; the host sets it from the mod's config
R.cur = nil -- the recording in progress
R.in_event = 0
R.errors = 0
R.installed = false
R.SNAP_EVERY = 12 -- moves between snapshots in a long stretch without a blind start or a shop

local SUITS = { Spades = "\226\153\160", Hearts = "\226\153\165", Diamonds = "\226\153\166", Clubs = "\226\153\163" }
local RANKS = { Ace = "A", King = "K", Queen = "Q", Jack = "J" }

local function now()
  return RM.host.now()
end

local function log(msg)
  RM.host.log("recorder: " .. msg)
end

local SAVABLE = {
  SELECTING_HAND = true, HAND_PLAYED = true, DRAW_TO_HAND = true, SHOP = true, PLAY_TAROT = true, BLIND_SELECT = true,
  ROUND_EVAL = true, TAROT_PACK = true, PLANET_PACK = true, SPECTRAL_PACK = true, STANDARD_PACK = true,
  BUFFOON_PACK = true, NEW_ROUND = true, SMODS_BOOSTER_OPENED = true,
}

-- ---------------------------------------------------------------- names
local function item_name(center)
  if not center then
    return "?"
  end
  if localize then
    local ok, n = pcall(localize, { type = "name_text", key = center.key, set = center.set })
    if ok and type(n) == "string" and n ~= "" and n ~= "ERROR" and n ~= "loc" then
      return n
    end
  end
  return center.name or center.key or "?"
end

local function card_str(c)
  local b = c.base
  if not b or not b.value then
    return item_name(c.config and c.config.center)
  end
  if c.config and c.config.center and c.config.center.key == "m_stone" then
    return "Stone"
  end
  return (RANKS[b.value] or tostring(b.value)) .. (SUITS[b.suit] or "?")
end

local function stickers_of(c)
  local ab = c.ability or {}
  local s = {}
  if ab.eternal then
    s[#s + 1] = "eternal"
  end
  if ab.perishable then
    s[#s + 1] = "perishable"
  end
  if ab.rental then
    s[#s + 1] = "rental"
  end
  return #s > 0 and (" [" .. table.concat(s, "/") .. "]") or ""
end

local function edition_of(c)
  return c.edition and c.edition.type or nil
end

local function cards_words(cards)
  local t = {}
  for _, c in ipairs(cards) do
    t[#t + 1] = card_str(c)
  end
  return table.concat(t, " ")
end

-- the cards of the hand marked for the move, by hand position (0-based), in hand order
local function highlighted_positions()
  local pos, cards = {}, {}
  if G.hand and G.hand.cards then
    for i, c in ipairs(G.hand.cards) do
      if c.highlighted then
        pos[#pos + 1] = i - 1
        cards[#cards + 1] = c
      end
    end
  end
  return pos, cards
end

local function index_in(area, card)
  for i, c in ipairs((area and area.cards) or {}) do
    if c == card then
      return i - 1
    end
  end
  return nil
end

local function obj(t)
  return RM.json.obj(t or {})
end

-- ---------------------------------------------------------------- order bookkeeping
local function order_ids(area)
  local ids = {}
  if area and area.cards and not area.REMOVED then
    for i, c in ipairs(area.cards) do
      ids[i] = c.sort_id or c
    end
  end
  return ids
end

local function snapshot_orders()
  return { hand = order_ids(G.hand), jokers = order_ids(G.jokers), consumables = order_ids(G.consumeables) }
end

-- a permutation (0-based old positions) taking the old order to the current one, or nil when they hold different cards
local function permutation(old_ids, area)
  local cards = (area and area.cards) or {}
  if #old_ids ~= #cards or #cards < 2 then
    return nil
  end
  local where = {}
  for i, id in ipairs(old_ids) do
    where[id] = i - 1
  end
  local perm, same = {}, true
  for k, c in ipairs(cards) do
    local o = where[c.sort_id or c]
    if o == nil then
      return nil
    end
    perm[k] = o
    if o ~= k - 1 then
      same = false
    end
  end
  if same then
    return nil
  end
  return perm
end

-- ---------------------------------------------------------------- a recording
local function mods_list()
  local out = {}
  if SMODS and SMODS.Mods then
    for id, m in pairs(SMODS.Mods) do
      if m and (m.can_load ~= false) and not m.is_lovely_base then
        out[#out + 1] = tostring(id) .. " " .. tostring(m.version or "")
      end
    end
  end
  table.sort(out)
  return out
end

R.mods_list = mods_list

local function stake_name(n)
  return RM.moves.STAKE_NAMES[n] or ("STAKE" .. tostring(n))
end

local function deck_names()
  local key = G.GAME.selected_back_key and G.GAME.selected_back_key.key
  if not key and G.GAME.selected_back and G.GAME.selected_back.effect and G.GAME.selected_back.effect.center then
    key = G.GAME.selected_back.effect.center.key
  end
  key = key or "b_red"
  return key, (key:gsub("^b_", "")):upper()
end

local function folder_name(seed)
  local stamp = os.date("%Y%m%d-%H%M%S")
  return string.format("%s_%s", stamp, tostring(seed):gsub("[^%w_%-]", "_"))
end

local function new_recording(args)
  local g = G.GAME
  local deck_key, deck = deck_names()
  local seed = g.pseudorandom and g.pseudorandom.seed or "?"
  local fresh = not (args and (args.savetext or args.challenge)) and not g.challenge
  local prof = RM.profile.capture()
  local rec = {
    r = {
      schema = RM.store.SCHEMA,
      header = {
        seed = seed, deck = deck, deck_key = deck_key, stake = stake_name(g.stake or 1), stake_n = g.stake or 1,
        seeded = g.seeded and true or false,
        challenge = g.challenge,
        profile = { slot = G.SETTINGS and G.SETTINGS.profile, unlocked_off = prof.unlocked_off,
          tag_discovered = prof.tag_discovered, note = "the unlock state of the player's profile when the run started" },
        fingerprint = { version = 4, covers = "state, ante, round, money, score, hands / discards, blind, jokers (order, edition, stickers, sell value, counters), consumables (order), hand cards (ORDER), deck size, used vouchers, shop / pack contents (order); card selections are not part of it" },
        game = { balatro = tostring(G.VERSION), steamodded = SMODS and tostring(SMODS.version or "?") or nil, mods = mods_list(),
          replay_mod = RM.VERSION },
        player = { kind = "human", description = "a person's own run, recorded by the Replay mod while playing" },
        result = { outcome = "abandoned", moves = 0, ante = 0 },
        recorded = os.date("%Y-%m-%dT%H:%M:%S"), snapshot_mode = "blind starts, shops and every " .. R.SNAP_EVERY .. " moves",
      },
      start = { from = fresh and "new_run" or "snapshot" },
      moves = {},
      snapshots = obj({}),
    },
    pending = nil,
    n = 0,
    last_snap = -1,
    want_start = true,
    started = now(),
    dirty = false,
  }
  rec.r._dir = RM.store.join(RM.store.ROOT, folder_name(seed))
  rec.r._name = rec.r._dir:match("[^/]+$")
  return rec
end

local function take_snapshot(rec, k)
  local ok, text = pcall(RM.moves.snapshot_text)
  if not ok or not text then
    return nil
  end
  local rel = RM.store.write_snapshot(rec.r, k, text)
  if rel then
    rec.r.snapshots[tostring(k)] = rel
    rec.last_snap = k
  end
  return rel
end

local function flush(rec, final)
  local r = rec.r
  local res = r.header.result
  res.moves = #r.moves
  res.play_seconds = math.floor(now() - rec.started)
  res.final_money = G.GAME.dollars
  res.final_jokers = {}
  for _, card in ipairs(G.jokers and G.jokers.cards or {}) do
    local center = card.config and card.config.center
    res.final_jokers[#res.final_jokers + 1] = {
      key = center and center.key, name = item_name(center), edition = edition_of(card),
    }
  end
  res.blinds_beaten = 0
  for _, move in ipairs(r.moves) do
    if move.cleared then res.blinds_beaten = res.blinds_beaten + 1 end
    if move.play and (not res.best_hand or move.play.score > res.best_hand) then
      res.best_hand, res.best_hand_type = move.play.score, move.play.hand
    end
  end
  local last = r.moves[#r.moves]
  res.ante = last and last.ante_after or (G.GAME and G.GAME.round_resets and G.GAME.round_resets.ante) or 0
  r.moments = RM.moments.compute(r.moves, r.header)
  r.ante_bands = RM.moments.ante_bands(r.moves)
  local ok, err = RM.store.save(r)
  if not ok then
    log("could not write the replay: " .. tostring(err))
  end
  rec.dirty = false
  return ok
end

-- ---------------------------------------------------------------- finishing
function R.finish(outcome)
  local rec = R.cur
  if not rec then
    return
  end
  if rec.pending then
    R.commit_pending(true) -- (may finish the recording itself when the run is over)
  end
  if R.cur ~= rec then
    return
  end
  R.cur = nil
  if #rec.r.moves == 0 then
    -- nothing was played: no replay
    if rec.r.snapshots["0"] then
      RM.host.fs.remove(RM.store.join(rec.r._dir, rec.r.snapshots["0"]))
    end
    RM.host.fs.remove(RM.store.join(rec.r._dir, "snaps"))
    RM.host.fs.remove(rec.r._dir)
    return
  end
  local res = rec.r.header.result
  if outcome then
    res.outcome = outcome
  end
  if G.GAME and G.GAME.won and res.outcome ~= "lost" then
    res.outcome = "WON"
  end
  flush(rec, true)
  log(string.format("saved %s: %d moves, %s", rec.r._name, #rec.r.moves, res.outcome))
  R.last_saved = rec.r._name
end

-- ---------------------------------------------------------------- pending move
local function emit(rec, mv)
  rec.n = rec.n + 1
  mv.i = rec.n
  rec.r.moves[rec.n] = mv
  rec.dirty = true
  return mv
end

local function round_context(rec_mv)
  local g = G.GAME
  rec_mv.state = RM.fp.state_name()
  rec_mv.ante = g.round_resets and g.round_resets.ante or 0
  rec_mv.money = g.dollars
end

-- A move that is already finished at the moment it is seen (a rearrangement): the position is what it is now
local function emit_instant(rec, kind, words, rpc)
  local mv = { kind = kind, words = words, rpc = rpc, fallback = false }
  round_context(mv)
  local f = RM.fp.compute(4)
  mv.state_after = f.state
  mv.ante_after = f.ante
  mv.money_after = f.money
  mv.fp, mv.fp_main, mv.fp_state = f.fp, f.main, f.state
  if not (f.ok and f.pending == 0 and f.state_complete and not f.locked) then
    mv.unsettled = true
  end
  emit(rec, mv)
  return mv
end

-- Emit a rearrangement move for every area whose card order the person changed since the last move.
local function note_rearrangements(rec)
  local known = rec.known
  if not known then
    return
  end
  local kinds = {
    { "hand", G.hand, "rearrange_hand", "rearranges the hand" },
    { "jokers", G.jokers, "move_joker", "moves the jokers around" },
    { "consumables", G.consumeables, "move_consumable", "moves the consumables around" },
  }
  for _, k in ipairs(kinds) do
    local perm = permutation(known[k[1]], k[2])
    if perm then
      emit_instant(rec, k[3], k[4], { { "rearrange", obj({ [k[1]] = perm }) } })
      known[k[1]] = order_ids(k[2])
    end
  end
end

local function settled_now(f)
  return f.ok and f.pending == 0 and f.state_complete and not f.locked
end

-- Finish the pending move once the game has settled (or at once when forced).
function R.commit_pending(force)
  local rec = R.cur
  local p = rec and rec.pending
  if not p then
    return
  end
  local f = RM.fp.compute(4)
  local over = f.state == "GAME_OVER"
  local ok = settled_now(f)
  if not force then
    if over then
      if now() - p.t0 < 0.4 then
        return
      end
    elseif ok and f.fp == p.last_fp then
      if now() - (p.stable_since or now()) < 0.15 then
        p.stable_since = p.stable_since or now()
        return
      end
    else
      p.last_fp = ok and f.fp or nil
      p.stable_since = nil
      if now() - p.t0 < 15.0 then
        return
      end
    end
  end
  rec.pending = nil
  local unsettled = not (ok or over)
  local mv = p.mv
  if f.fp == p.fp_before and (not unsettled or f.pending == 0) then
    -- nothing changed and nothing is on its way: the game refused the click
    return
  end
  mv.state_after = f.state
  mv.ante_after = f.ante
  mv.money_after = f.money
  mv.fp, mv.fp_main, mv.fp_state = f.fp, f.main, f.state
  if unsettled then
    mv.unsettled = true
    mv.fp = nil
    mv.fp_note = "the game was still busy when the next action started: this position is not checked"
  end
  if p.finish then
    local okf, err = pcall(p.finish, mv, f)
    if not okf then
      log("finish: " .. tostring(err))
    end
  end
  emit(rec, mv)
  rec.known = snapshot_orders()
  -- a snapshot where the player can start again: blind starts, shops, every few moves
  local want = mv.kind == "select" or mv.kind == "cash_out" or mv.kind == "end_shop" or (rec.n - rec.last_snap) >= R.SNAP_EVERY
  if want and SAVABLE[f.state] and not unsettled and not over then
    if take_snapshot(rec, rec.n) then
      mv.snap = rec.r.snapshots[tostring(rec.n)]
      flush(rec)
    end
  end
  if over then
    R.finish(G.GAME.won and "WON" or "lost")
  end
end

-- Start a move. info = { kind, words (string or function), rpc, ev, finish }
local function begin_action(info)
  local rec = R.cur
  if not rec then
    return
  end
  if rec.pending then
    -- a second click on a button that is already doing its job (the game ignores it) is not a second move
    local once = { select = true, skip = true, cash_out = true, end_shop = true }
    if once[info.kind] and rec.pending.mv.kind == info.kind then
      return
    end
    R.commit_pending(true) -- the person was faster than the game: the earlier move is kept, unchecked
  end
  note_rearrangements(rec)
  local mv = { kind = info.kind, fallback = false }
  mv.words = type(info.words) == "function" and info.words() or info.words
  mv.rpc = info.rpc
  round_context(mv)
  local g = G.GAME
  local in_round = RM.fp.state_name() == "SELECTING_HAND"
  mv.blind = in_round and g.blind and g.blind.name or nil
  mv.boss = in_round and g.blind and g.blind.boss and true or false
  mv.req = in_round and g.blind and g.blind.chips or nil
  mv.score_before = in_round and g.chips or nil
  mv.hands_left = in_round and g.current_round.hands_left or nil
  mv.discards_left = in_round and g.current_round.discards_left or nil
  mv.hands_total = in_round and rec.hands_total or nil
  if info.ev then
    mv.ev = info.ev
  end
  local f0 = RM.fp.compute(4)
  rec.pending = { mv = mv, finish = info.finish, t0 = now(), fp_before = f0.fp, last_fp = nil }
end

-- ---------------------------------------------------------------- the wrappers
local function should_record()
  local rec = R.cur
  if not (R.enabled and rec) or R.in_event > 0 or R.errors > 8 then
    return false
  end
  if RM.player and RM.player.active then
    return false
  end
  return G and G.STAGE == G.STAGES.RUN
end

local function guarded(fn, ...)
  local ok, err = pcall(fn, ...)
  if not ok then
    R.errors = R.errors + 1
    log("error (the game is not affected): " .. tostring(err))
  end
end

local DESCRIBE = {}

function DESCRIBE.select_blind(e)
  local proto = e and e.config and e.config.ref_table
  return {
    kind = "select", rpc = { { "select", obj() } },
    words = "plays the blind",
    finish = function(mv)
      local b = G.GAME.blind
      local name = (b and b.name) or (proto and proto.name) or "the blind"
      local shown = name:find("^The ") and name or ("the " .. name)
      mv.words = string.format("plays %s (needs %s)", shown, RM.moments.money(b and b.chips or 0))
      mv.ev = { t = "blind_start", name = name, req = b and b.chips or 0, boss = (proto and proto.boss) and true or false }
      R.cur.hands_total = G.GAME.current_round.hands_left
    end,
  }
end

function DESCRIBE.skip_blind(e)
  local on_deck = G.GAME.blind_on_deck or "Small"
  local tag_name = "?"
  pcall(function()
    local t = e.UIBox:get_UIE_by_ID("tag_container").config.ref_table
    tag_name = t.name or t.key or "?"
  end)
  local name = on_deck .. " Blind"
  return {
    kind = "skip", rpc = { { "skip", obj() } },
    words = string.format("skips the %s for the %s", name, tag_name),
    ev = { t = "skip", name = name, tag = tag_name },
  }
end

local function hand_move(kind, call, verb)
  return function(e, hook)
    if hook then
      return nil -- The Hook and friends discarding on their own
    end
    local pos, cards = highlighted_positions()
    if #pos == 0 then
      return nil
    end
    local info = {
      kind = kind, rpc = { { call, obj({ cards = pos }) } },
      words = verb .. " " .. cards_words(cards),
    }
    if call == "play" then
      local seen = { chips = nil, mult = nil }
      R.play_seen = seen
      local chips0 = G.GAME.chips
      info.finish = function(mv, f)
        local hand = G.GAME.last_hand_played
        local score = G.GAME.chips - chips0
        mv.score_after = G.GAME.chips
        mv.cleared = (f.state == "ROUND_EVAL") and true or false
        if hand then
          mv.play = { hand = hand, chips = seen.chips or 0, mult = seen.mult or 0, score = score }
          if seen.chips and seen.mult then
            mv.result = string.format("%s: %s x %s = %s", hand, RM.moments.money(seen.chips), string.format("%g", seen.mult),
              RM.moments.money(score))
          else
            mv.result = string.format("%s: %s", hand, RM.moments.money(score))
          end
        end
        R.play_seen = nil
      end
    end
    return info
  end
end
DESCRIBE.play_cards_from_highlighted = hand_move("play", "play", "plays")
DESCRIBE.discard_cards_from_highlighted = hand_move("discard", "discard", "discards")

function DESCRIBE.cash_out()
  local dollars = G.GAME.current_round and G.GAME.current_round.dollars
  return {
    kind = "cash_out", rpc = { { "cash_out", obj() } }, words = "cashes out",
    finish = function(mv)
      mv.payout = dollars
    end,
  }
end

function DESCRIBE.toggle_shop()
  return { kind = "end_shop", rpc = { { "next_round", obj() } }, words = "leaves the shop" }
end

function DESCRIBE.reroll_shop()
  local cost = G.GAME.current_round and G.GAME.current_round.reroll_cost or 0
  return { kind = "reroll", rpc = { { "reroll", obj() } }, words = string.format("rerolls the shop ($%d)", cost) }
end

function DESCRIBE.reroll_boss()
  return { kind = "reroll_boss", rpc = { { "reroll_boss", obj() } }, words = "rerolls the boss blind" }
end

function DESCRIBE.skip_booster()
  return { kind = "skip_pack", rpc = { { "pack", obj({ skip = true }) } }, words = "skips the rest of the pack" }
end

function DESCRIBE.sort_hand_value()
  return { kind = "sort_hand", rpc = { { "sort", obj({ by = "value" }) } }, words = "sorts the hand by rank" }
end

function DESCRIBE.sort_hand_suit()
  return { kind = "sort_hand", rpc = { { "sort", obj({ by = "suit" }) } }, words = "sorts the hand by suit" }
end

function DESCRIBE.buy_from_shop(e)
  local c = e and e.config and e.config.ref_table
  if not (c and c.area == G.shop_jokers) then
    return nil
  end
  local idx = index_in(G.shop_jokers, c)
  local center = c.config and c.config.center
  local cost = c.cost or 0
  local name = (c.ability and (c.ability.set == "Default" or c.ability.set == "Enhanced")) and card_str(c) or item_name(center)
  if e.config.id == "buy_and_use" then
    return { kind = "buy_use", rpc = { { "buy_and_use", obj({ card = idx }) } },
      words = string.format("buys and uses %s ($%d)", name, cost) }
  end
  local set = c.ability and c.ability.set
  local kind = (set == "Joker") and "buy_joker" or ((c.ability and c.ability.consumeable) and "buy_consumable" or "buy_card")
  local ed = edition_of(c)
  local info = {
    kind = kind, rpc = { { "buy", obj({ card = idx }) } },
    words = string.format("buys%s %s%s ($%d)", ed and (" " .. ed) or "", name, stickers_of(c), cost),
  }
  if set == "Joker" then
    info.ev = { t = "joker_buy", src = "shop", name = name, cost = cost, edition = ed }
  end
  return info
end

function DESCRIBE.use_card(e)
  local c = e and e.config and e.config.ref_table
  if not c then
    return nil
  end
  local center = c.config and c.config.center
  local area = c.area
  if area == G.shop_vouchers then
    local cost = c.cost or 0
    local name = item_name(center)
    return { kind = "buy_voucher", rpc = { { "buy", obj({ voucher = index_in(area, c) }) } },
      words = string.format("buys the voucher %s ($%d)", name, cost),
      ev = { t = "voucher", name = name, cost = cost } }
  elseif area == G.shop_booster then
    return { kind = "open_pack", rpc = { { "buy", obj({ pack = index_in(area, c) }) } },
      words = string.format("buys and opens %s ($%d)", item_name(center), c.cost or 0) }
  elseif area == G.consumeables then
    -- the cards marked in the hand are part of the move (a Tarot or Spectral card acts on them; Aura has no
    -- max_highlighted but needs one); cards marked for a Planet or The Hermit do nothing and the replay ignores them
    local pos, cards = highlighted_positions()
    local params = { consumable = index_in(area, c) }
    if #pos > 0 then
      params.cards = pos
    end
    local acts = center and (center.set == "Tarot" or center.set == "Spectral")
    return { kind = "use", rpc = { { "use", obj(params) } },
      words = "uses " .. item_name(center) .. ((acts and #cards > 0) and (" on " .. cards_words(cards)) or "") }
  elseif area == G.pack_cards then
    local pos, cards = highlighted_positions()
    local params = { card = index_in(area, c) }
    local set = c.ability and c.ability.set
    if set ~= "Tarot" and set ~= "Spectral" then
      pos, cards = {}, {}
    end
    if #pos > 0 then
      params.targets = pos
    end
    local name = (set == "Default" or set == "Enhanced") and card_str(c) or item_name(center)
    local info = { kind = "pick", rpc = { { "pack", obj(params) } },
      words = "takes " .. name .. stickers_of(c) .. " from the pack" .. (#cards > 0 and (" on " .. cards_words(cards)) or "") }
    if set == "Joker" then
      info.ev = { t = "joker_buy", src = "pack", name = name, cost = 0, edition = edition_of(c) }
    end
    return info
  end
  return nil
end

function DESCRIBE.sell_card(e)
  local c = e and e.config and e.config.ref_table
  if not c then
    return nil
  end
  local gain = c.sell_cost or 0
  local name = item_name(c.config and c.config.center)
  if c.area == G.jokers then
    return { kind = "sell_joker", rpc = { { "sell", obj({ joker = index_in(G.jokers, c) }) } },
      words = string.format("sells %s (+$%d)", name, gain), ev = { t = "joker_sell", name = name, gain = gain } }
  elseif c.area == G.consumeables then
    return { kind = "sell_consumable", rpc = { { "sell", obj({ consumable = index_in(G.consumeables, c) }) } },
      words = string.format("sells %s (+$%d)", name, gain) }
  end
  return nil
end

local function wrap(name)
  local describe = DESCRIBE[name]
  local fn = G.FUNCS[name]
  if not fn or not describe then
    return false
  end
  if R.wrapped[name] then
    return true
  end
  R.wrapped[name] = fn
  G.FUNCS[name] = function(e, ...)
    if should_record() then
      local args = { ... }
      guarded(function()
        local info = describe(e, args[1], args[2])
        if info then
          begin_action(info)
        end
      end)
    end
    return fn(e, ...)
  end
  return true
end

-- ---------------------------------------------------------------- runs
function R.on_run_start(args)
  guarded(function()
    if R.cur then
      R.finish("abandoned")
    end
    if not R.enabled or (RM.player and RM.player.active) then
      return
    end
    if not (G.STAGE == G.STAGES.RUN) then
      return
    end
    R.cur = new_recording(args)
    log("recording " .. R.cur.r._name)
  end)
end

-- Per frame: finish the pending move when the game settled; take the first snapshot of a run.
function R.tick(dt)
  local rec = R.cur
  if not rec then
    return
  end
  guarded(function()
    if rec.pending then
      R.commit_pending(false)
    elseif rec.want_start then
      -- the first position of the run: once the game has been still for a moment
      local f = RM.fp.compute(4)
      if f.ok and f.pending == 0 and f.state_complete and not f.locked and SAVABLE[f.state] then
        if rec.start_probe ~= f.fp then
          rec.start_probe, rec.start_since = f.fp, now()
        elseif now() - rec.start_since >= 0.3 then
          rec.want_start = false
          rec.r.start.fp, rec.r.start.state = f.fp, f.state
          rec.known = snapshot_orders()
          take_snapshot(rec, 0)
        end
      else
        rec.start_probe = nil
      end
    elseif G.STATE == G.STATES.GAME_OVER and not rec.pending then
      R.finish(G.GAME.won and "WON" or "lost")
    end
  end)
end

function R.install()
  if R.installed then
    return true
  end
  if not (G and G.FUNCS and G.FUNCS.select_blind and Game and Game.start_run and Event and Event.handle) then
    return false
  end
  R.installed = true
  R.wrapped = {}
  -- actions of the person
  for name in pairs(DESCRIBE) do
    wrap(name)
  end
  -- everything the game itself does from its event queue is not the person's move
  local o_handle = Event.handle
  function Event:handle(results)
    R.in_event = R.in_event + 1
    local a = o_handle(self, results)
    R.in_event = R.in_event - 1
    return a
  end
  -- the hand text (chips x mult) of a played hand
  local o_uht = _G.update_hand_text
  if o_uht then
    _G.update_hand_text = function(config, vals)
      local s = R.play_seen
      if s and type(vals) == "table" then
        if type(vals.chips) == "number" and vals.chips ~= 0 then
          s.chips = vals.chips
        end
        if type(vals.mult) == "number" and vals.mult ~= 0 then
          s.mult = vals.mult
        end
      end
      return o_uht(config, vals)
    end
  end
  -- a new run starts / the run is left
  local o_start = Game.start_run
  function Game:start_run(args)
    if R.cur then
      guarded(R.finish, "abandoned")
    end
    local a = o_start(self, args)
    R.on_run_start(args)
    return a
  end
  local o_menu = G.FUNCS.go_to_menu
  if o_menu then
    G.FUNCS.go_to_menu = function(e)
      if R.cur then
        guarded(R.finish, G.STATE == G.STATES.GAME_OVER and (G.GAME.won and "WON" or "lost") or "abandoned")
      end
      return o_menu(e)
    end
  end
  return true
end

return R
