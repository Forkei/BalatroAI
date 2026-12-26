-- Key moments of a run, computed from its move records only (a port of replay_lib.compute_moments of this project's
-- controller; same rules, same labels). Positions: m = number of moves played when the moment is on screen.
local M = {}

-- Lua's table.sort is not stable and Python's sorted() is: sort with the original index as the tie-break
local function stable_sort(list, less)
  local idx = {}
  for i, v in ipairs(list) do
    idx[v] = i
  end
  table.sort(list, function(a, b)
    if less(a, b) then
      return true
    end
    if less(b, a) then
      return false
    end
    return idx[a] < idx[b]
  end)
  return list
end
M.stable_sort = stable_sort

-- 12345678 -> "12,345,678" (like Python's f"{int(x):,}")
function M.money(x)
  if x ~= x then
    return "nan"
  end
  if x == math.huge then
    return "inf"
  elseif x == -math.huge then
    return "-inf"
  end
  local neg = x < 0
  if neg then
    x = -x
  end
  local s = string.format("%.0f", math.floor(x))
  local out = s:reverse():gsub("(%d%d%d)", "%1,"):reverse()
  if out:sub(1, 1) == "," then
    out = out:sub(2)
  end
  return (neg and "-" or "") .. out
end
local money = M.money

local function lbl_blind(ev, mv)
  return ev.name, mv.ante, money(ev.req)
end

function M.compute(moves, header)
  local out = {}
  local N = #moves
  local res = (header and header.result) or {}
  local win
  local plays = {}
  for _, mv in ipairs(moves) do
    local i = mv.i
    local ev = mv.ev or {}
    local t = ev.t
    if t == "blind_start" then
      local name, ante, req = lbl_blind(ev, mv)
      if ev.boss then
        out[#out + 1] = { m = i, k = "boss", major = true, l = string.format("Boss blind: %s (ante %d, needs %s)", name, ante, req) }
      else
        out[#out + 1] = { m = i, k = "blind_start", major = false, l = string.format("%s starts (ante %d, needs %s)", name, ante, req) }
      end
    elseif t == "skip" then
      out[#out + 1] = { m = i, k = "skip", major = false, l = string.format("Skips the %s for the %s", ev.name, ev.tag or "?") }
    elseif t == "joker_buy" then
      local how = (ev.src == "shop") and "Buys" or "Takes"
      local tail = (ev.src == "shop") and string.format(" ($%d)", ev.cost or 0) or " from a pack"
      out[#out + 1] = { m = i, k = "joker_buy", major = false, l = how .. " " .. ev.name .. tail }
    elseif t == "joker_sell" then
      out[#out + 1] = { m = i, k = "joker_sell", major = false, l = string.format("Sells %s (+$%d)", ev.name, ev.gain or 0) }
    elseif t == "voucher" then
      out[#out + 1] = { m = i, k = "voucher", major = true, l = string.format("Voucher: %s ($%d)", ev.name, ev.cost or 0) }
    end
    if mv.kind == "play" and mv.play then
      local p = mv.play
      plays[#plays + 1] = { score = p.score, i = i, hand = p.hand, mv = mv }
      -- Old recordings carried the run's win flag into the final failed blind.
      if mv.cleared and mv.state_after ~= "GAME_OVER" then
        if not win and res.outcome == "WON" and mv.boss and mv.ante == 8 then
          win = i
        end
        local blind = mv.blind or "blind"
        local tail = string.format("(%s / %s)", money(mv.score_after), money(mv.req))
        if mv.boss then
          out[#out + 1] = { m = i, k = "blind_clear", major = true, l = string.format("Boss cleared: %s %s", blind, tail) }
        else
          out[#out + 1] = { m = i, k = "blind_clear", major = false, l = string.format("%s cleared %s", blind, tail) }
        end
        if (mv.hands_left or 9) == 1 and (mv.hands_total or 2) > 1 then
          out[#out + 1] = { m = i, k = "close_call", major = true,
            l = string.format("Close call: %s cleared on the last hand %s", blind, tail) }
        end
      end
    end
  end
  -- biggest hands (best six, at least 4 moves apart)
  local chosen = {}
  stable_sort(plays, function(a, b)
    return a.score > b.score
  end)
  for _, p in ipairs(plays) do
    if #chosen >= 6 or p.score <= 0 then
      break
    end
    local near = false
    for _, c in ipairs(chosen) do
      if math.abs(p.i - c) < 4 then
        near = true
      end
    end
    if not near then
      chosen[#chosen + 1] = p.i
      out[#out + 1] = { m = p.i, k = "big_hand", major = #chosen <= 3,
        l = string.format("Big hand: %s for %s (rank %d of the run)", p.hand, money(p.score), #chosen) }
    end
  end
  -- value estimate (AI replays only): biggest jumps and drops between consecutive decisions
  local vals = {}
  for i, mv in ipairs(moves) do
    vals[i] = mv.value
  end
  local deltas = {}
  for j = 1, N - 1 do
    if vals[j + 1] ~= nil and vals[j] ~= nil then
      deltas[#deltas + 1] = { d = vals[j + 1] - vals[j], j = j }
    end
  end
  local taken = {}
  for _, spec in ipairs({ { 1, "value_up", "jumps" }, { -1, "value_down", "drops" } }) do
    local sign, kind, word = spec[1], spec[2], spec[3]
    local n = 0
    local ds = {}
    for i, d in ipairs(deltas) do
      ds[i] = d
    end
    stable_sort(ds, function(a, b)
      return (-sign * a.d) < (-sign * b.d)
    end)
    for _, d in ipairs(ds) do
      if sign * d.d < 0.25 or n >= 4 then
        break
      end
      local near = false
      for _, c in ipairs(taken) do
        if math.abs(d.j - c) < 6 then
          near = true
        end
      end
      if not near then
        taken[#taken + 1] = d.j
        n = n + 1
        out[#out + 1] = { m = d.j, k = kind, major = false,
          l = string.format("AI value estimate %s %.2f -> %.2f after: %s", word, vals[d.j], vals[d.j + 1], moves[d.j].words) }
      end
    end
  end
  -- the end
  if N > 0 then
    local last = moves[N]
    if win then
      out[#out + 1] = { m = win, k = "win", major = true, l = string.format("WIN: the ante 8 boss is cleared after %d moves", win) }
    end
    if res.outcome == "lost" or last.state_after == "GAME_OVER" then
      out[#out + 1] = { m = N, k = "loss", major = true,
        l = string.format("Run lost at ante %d to %s after %d moves", last.ante, last.blind or "the blind", N) }
    elseif win ~= N then
      out[#out + 1] = { m = N, k = "end", major = true, l = string.format("The recording ends after %d moves", N) }
    end
  end
  local order = { boss = 0, blind_start = 1 }
  stable_sort(out, function(a, b)
    if a.m ~= b.m then
      return a.m < b.m
    end
    return (order[a.k] or 2) < (order[b.k] or 2)
  end)
  return out
end

function M.ante_bands(moves, start_ante)
  local bands = {}
  local cur_a, s = start_ante or 1, 0
  for _, mv in ipairs(moves) do
    local a = mv.ante_after or cur_a
    if a ~= cur_a then
      bands[#bands + 1] = { a = cur_a, s = s, e = mv.i }
      cur_a, s = a, mv.i
    end
  end
  if #moves > s then
    bands[#bands + 1] = { a = cur_a, s = s, e = #moves }
  end
  return bands
end

function M.timeline_payload(r)
  local vals = {}
  for i, mv in ipairs(r.moves) do
    vals[i] = mv.value and (math.floor(mv.value * 1000 + 0.5) / 1000) or 0.0
  end
  local ante, marks = {}, {}
  for _, b in ipairs(r.ante_bands) do
    ante[#ante + 1] = { a = b.a, s = b.s, e = b.e, label = "ANTE " .. b.a }
  end
  for _, x in ipairs(r.moments) do
    marks[#marks + 1] = { m = x.m, k = x.k, l = x.l }
  end
  return { ante = ante, marks = marks, vals = vals }
end

return M
