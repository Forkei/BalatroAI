-- Position fingerprint: a short hash of everything that makes two game positions "the same" for a replay (state, ante,
-- round, money, score, hands / discards, blind, jokers in order with edition / stickers / sell value / counters,
-- consumables, hand cards in ORDER, deck size, used vouchers, shop and pack contents, the pseudorandom table).
--
-- version 2: highlighted (selected) cards are part of the fingerprint (this project's AI replays).
-- version 3: highlights are NOT part of it (a person may have cards selected between two moves; the replay does not
--            record selections, only the move that uses them).
-- version 4: what the mod records now. It hashes exactly what version 3 does; the number is the only difference in
--            the code: integers are written with "%.0f" (the shipped game's "%d" wrapped at 32 bits, so a score or a
--            blind requirement above 2^31 was written wrong there). Versions 2 and 3 are read with the same correct
--            formatting, which is what this project's headless recordings contain.
-- Version 2 is what this project's replays were recorded with: do not change what it hashes.
local M = {}

local function numstr(v)
  if type(v) == "number" then
    if v ~= v then
      return "nan"
    end
    if v == math.huge then
      return "inf"
    end
    if v == -math.huge then
      return "-inf"
    end
    if v == 0 then
      return "0"
    end
    if math.floor(v) == v and math.abs(v) < 1e15 then
      -- (not "%d": the shipped game's string.format("%d") wraps numbers at 32 bits, 2398120058 -> -1896847238)
      return string.format("%.0f", v)
    end
    return string.format("%.5g", v)
  end
  return tostring(v)
end
M.numstr = numstr

local function hash2(s)
  local h1, h2 = 5381, 52711
  for i = 1, #s do
    local b = s:byte(i)
    h1 = (h1 * 33 + b) % 4294967296
    h2 = (h2 * 65599 + b) % 4294967296
  end
  return string.format("%08x%08x", h1, h2)
end

local function card_token(c)
  local b = c.base or {}
  local key = c.config and c.config.center and c.config.center.key or "?"
  local ed = c.edition and c.edition.type or ""
  local seal = c.seal or ""
  local deb = c.debuff and "D" or ""
  local hid = (c.facing == "back") and "B" or ""
  return table.concat({ tostring(b.suit or ""), tostring(b.value or ""), key, ed, seal, deb, hid }, ".")
end

local function ability_nums(ab)
  if type(ab) ~= "table" then
    return ""
  end
  local parts = {}
  for _, k in ipairs({ "mult", "x_mult", "t_mult", "t_chips", "chips", "h_size", "d_size" }) do
    local v = ab[k]
    if type(v) == "number" and v ~= 0 then
      parts[#parts + 1] = k .. "=" .. numstr(v)
    end
  end
  local ex = ab.extra
  if type(ex) == "number" then
    parts[#parts + 1] = "ex=" .. numstr(ex)
  elseif type(ex) == "table" then
    local keys = {}
    for k, v in pairs(ex) do
      if type(v) == "number" then
        keys[#keys + 1] = k
      end
    end
    table.sort(keys, function(a, b)
      return tostring(a) < tostring(b)
    end)
    for _, k in ipairs(keys) do
      parts[#parts + 1] = tostring(k) .. "=" .. numstr(ex[k])
    end
  end
  return table.concat(parts, ",")
end

-- The tokens of an area IN ORDER (the position of a card in its row is part of the position: a dragged hand card, a
-- reordered joker is a different position), each with a "*" when the card is highlighted (selected) -- version 2 only.
local function area_tokens(area, fn, marks)
  local out = {}
  if area and area.cards and not area.REMOVED then
    for _, c in ipairs(area.cards) do
      out[#out + 1] = fn(c) .. ((marks and c.highlighted) and "*" or "")
    end
  end
  return out
end

-- Groups of hand slots whose cards are the same rank and suit but not the same card (another seal, enhancement or
-- edition): "twins". The shipped game may deal / sort such twins in the other order than the game the replay was
-- recorded on (a tie-break), and the order is part of the position. Returns a list of lists of 1-based slots.
function M.hand_twin_groups()
  local cards = G.hand and G.hand.cards or {}
  local by, keys = {}, {}
  for i, c in ipairs(cards) do
    local b = c.base or {}
    local key = tostring(b.suit or "") .. "." .. tostring(b.value or "")
    if not by[key] then
      by[key] = {}
      keys[#keys + 1] = key
    end
    table.insert(by[key], i)
  end
  local out = {}
  for _, key in ipairs(keys) do
    local g = by[key]
    if #g >= 2 then
      local seen, n = {}, 0
      for _, i in ipairs(g) do
        local t = card_token(cards[i])
        if not seen[t] then
          seen[t] = true
          n = n + 1
        end
      end
      if n >= 2 then
        out[#out + 1] = g
      end
    end
  end
  return out
end

function M.pending_events()
  local n = 0
  if G and G.E_MANAGER and G.E_MANAGER.queues then
    for _, q in pairs(G.E_MANAGER.queues) do
      for _, e in ipairs(q) do
        if e.blocking ~= false and not e.no_delete then
          n = n + 1
        end
      end
    end
  end
  return n
end

function M.state_name()
  local names = {}
  for k, v in pairs(G.STATES) do
    if v == G.STATE then
      names[#names + 1] = k
    end
  end
  table.sort(names)
  local name = names[1] or tostring(G.STATE)
  return (M.state_alias and M.state_alias[name]) or name -- (test hook: the vanilla headless game has other pack state names)
end

-- Two "main" strings that differ only in the round score (ch=) by a few units in the last place. The shipped game
-- (Steamodded's scoring) rounds a few very big hands one chip differently from vanilla (move 410 of a run: 578259 vs
-- 578258): the position is the same position. Returns the recorded ch text when that is the only difference.
function M.near_main(game_main, rec_main)
  if type(game_main) ~= "string" or type(rec_main) ~= "string" or game_main == rec_main then
    return nil
  end
  local function split(m)
    local t = {}
    for tok in (m .. "|"):gmatch("([^|]*)|") do
      t[#t + 1] = tok
    end
    return t
  end
  local a, b = split(game_main), split(rec_main)
  if #a ~= #b then
    return nil
  end
  local chtxt
  for i = 1, #a do
    if a[i] ~= b[i] then
      local x, y = a[i]:match("^ch=(%-?%d+)$"), b[i]:match("^ch=(%-?%d+)$")
      if not (x and y) or chtxt then
        return nil
      end
      local nx, ny = tonumber(x), tonumber(y)
      if math.abs(nx - ny) > math.max(2, 1e-9 * math.max(math.abs(nx), math.abs(ny))) then
        return nil
      end
      chtxt = y
    end
  end
  return chtxt
end

function M.compute(version, detail, ch_override)
  version = version or 2
  local marks = version < 3
  local out = { ok = false }
  if not (G and G.GAME and G.STAGE == G.STAGES.RUN) then
    out.state = "NO_RUN"
    return out
  end
  local state = M.state_name()
  local gm = G.GAME
  local cr = gm.current_round or {}
  local jok = area_tokens(G.jokers, function(c)
    local ab = c.ability or {}
    return table.concat({
      c.config.center.key, c.edition and c.edition.type or "", ab.eternal and "E" or "", ab.perishable and "P" or "",
      ab.rental and "R" or "", numstr(c.sell_cost or 0), ability_nums(ab),
    }, ":")
  end, marks)
  local cons = area_tokens(G.consumeables, function(c)
    return c.config.center.key
  end, marks)
  local hand = area_tokens(G.hand, card_token, marks)
  local shop = area_tokens(G.shop_jokers, function(c)
    return c.config.center.key
  end, marks)
  local vouch = area_tokens(G.shop_vouchers, function(c)
    return c.config.center.key
  end, marks)
  local packs = area_tokens(G.shop_booster, function(c)
    return (c.config.center.key:gsub("_%d+$", ""))
  end, marks)
  local pack = area_tokens(G.pack_cards, card_token, marks)
  local used = {}
  for k, _ in pairs(gm.used_vouchers or {}) do
    used[#used + 1] = k
  end
  table.sort(used)
  local rng = {}
  if gm.pseudorandom then
    local keys = {}
    for k, v in pairs(gm.pseudorandom) do
      if type(v) == "number" then
        keys[#keys + 1] = tostring(k)
      end
    end
    table.sort(keys)
    for _, k in ipairs(keys) do
      rng[#rng + 1] = k .. "=" .. string.format("%.12g", gm.pseudorandom[k])
    end
  end
  local blind = gm.blind and gm.blind.name or ""
  local main = table.concat({
    "st=" .. state, "a=" .. numstr(gm.round_resets and gm.round_resets.ante or 0), "r=" .. numstr(gm.round or 0),
    "$=" .. numstr(gm.dollars or 0), "ch=" .. (ch_override or numstr(gm.chips or 0)), "h=" .. numstr(cr.hands_left or 0),
    "d=" .. numstr(cr.discards_left or 0), "b=" .. blind, "bc=" .. numstr(gm.blind and gm.blind.chips or 0),
    "won=" .. tostring(gm.won and true or false),
  }, "|")
  local parts = {
    main, "J=" .. table.concat(jok, ";"), "C=" .. table.concat(cons, ";"), "H=" .. table.concat(hand, ";"),
    "D=" .. tostring(G.deck and G.deck.cards and #G.deck.cards or 0), "V=" .. table.concat(used, ";"),
    "S=" .. table.concat(shop, ";"), "Vo=" .. table.concat(vouch, ";"), "Pk=" .. table.concat(packs, ";"),
    "Pc=" .. table.concat(pack, ";"),
  }
  local full = table.concat(parts, "\n")
  out.ok = true
  out.state = state
  out.fp = hash2(full)
  out.rng = hash2(table.concat(rng, ";"))
  out.main = main
  if detail then
    out.full = full
    out.rng_list = table.concat(rng, ";")
  end
  out.jokers = jok
  out.n_hand = #hand
  out.n_deck = G.deck and G.deck.cards and #G.deck.cards or 0
  out.money = gm.dollars
  out.ante = gm.round_resets and gm.round_resets.ante or 0
  out.chips = gm.chips
  out.pending = M.pending_events()
  out.state_complete = G.STATE_COMPLETE and true or false
  out.locked = (G.CONTROLLER and G.CONTROLLER.locked) and true or false
  if M.locked_override ~= nil then
    out.locked = M.locked_override
  end
  out.overlay_open = (G.OVERLAY_MENU ~= nil)
  local hl = 0
  if G.hand and G.hand.highlighted then
    hl = #G.hand.highlighted
  end
  out.highlighted = hl
  out.fp_version = version
  return out
end

return M
