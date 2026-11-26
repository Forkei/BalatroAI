-- BalatroAI replay viewer (prototype): overlay drawn on top of the real game, keyboard / mouse hooks that
-- queue commands for the controller (harness/replay_view.py), exact position fingerprint, game-speed control.
--
-- Everything here is self-contained so that it can later live in a standalone mod:
--   * BB_REPLAY.S      the overlay state (pushed by the controller through the `replay` endpoint, op "set")
--   * BB_REPLAY.q      the command queue the hooks fill and the controller drains (op "poll")
--   * BB_REPLAY.draw   called at the end of every frame (hooked love.draw)
--   * BB_REPLAY.on_*   the keyboard / mouse handlers (hooked love.keypressed / mousepressed / ...)
--   * BB_REPLAY.fingerprint   a short hash of the game position, to detect drift after a move
-- The hooks are installed ONCE (guard BB_REPLAY_HOOKED) and only dispatch into the BB_REPLAY table, so this file
-- can be re-executed at run time (endpoint op "reload") without restarting the game.

local prev = rawget(_G, "BB_REPLAY")
local R = {}
BB_REPLAY = R

R.S = (prev and prev.S) or {
  active = false, visible = true, help = true, mode = "paused", speed = "x1",
  total = 0, pos = 0, cur = {}, tl = { ante = {}, marks = {}, vals = {} },
}
R.q = (prev and prev.q) or {}
R.stat = (prev and prev.stat) or { keys = 0, mouse = 0, draws = 0, seq = 0 }
R.fonts = {}
R.drag = prev and prev.drag or nil
R.mouse = prev and prev.mouse or nil
R.toast = prev and prev.toast or nil
R.version = "replay-view-6"
R.FP_VERSION = 2   -- 2: card ORDER of every area and the highlighted cards are part of the fingerprint

local function now()
  return love.timer.getTime()
end
R.now = now

-- ===========================================================================
-- Palette (the game's own colours, dark strip)
-- ===========================================================================
local C = {
  bg0 = { 0.043, 0.059, 0.067, 1 },
  bg = { 0.055, 0.075, 0.085, 0.86 },
  bg2 = { 0.10, 0.13, 0.145, 0.92 },
  line = { 0.92, 0.75, 0.35, 0.9 },
  text = { 0.96, 0.96, 0.94, 1 },
  dim = { 0.62, 0.68, 0.70, 1 },
  gold = { 0.92, 0.75, 0.35, 1 },
  red = { 1.0, 0.37, 0.33, 1 },
  blue = { 0.0, 0.62, 1.0, 1 },
  green = { 0.29, 0.76, 0.57, 1 },
  orange = { 1.0, 0.60, 0.0, 1 },
  purple = { 0.66, 0.45, 0.95, 1 },
  white = { 1, 1, 1, 1 },
  band1 = { 0.16, 0.22, 0.25, 1 },
  band2 = { 0.12, 0.17, 0.20, 1 },
}

local function col(c, a)
  love.graphics.setColor(c[1], c[2], c[3], (c[4] or 1) * (a or 1))
end

-- ===========================================================================
-- Commands (hooks -> controller)
-- ===========================================================================
function R.push(cmd)
  R.stat.seq = R.stat.seq + 1
  cmd.seq = R.stat.seq
  cmd.t = now()
  R.q[#R.q + 1] = cmd
  while #R.q > 64 do
    table.remove(R.q, 1)
  end
end

function R.say(text, ttl, kind)
  R.toast = { text = text, t1 = now() + (ttl or 2.5), kind = kind or "info" }
end

local KEYMAP = {
  space = { cmd = "toggle_pause" },
  right = { cmd = "step", dir = 1 },
  left = { cmd = "step", dir = -1 },
  up = { cmd = "speed", dir = 1 },
  down = { cmd = "speed", dir = -1 },
  ["."] = { cmd = "moment", dir = 1 },
  ["]"] = { cmd = "moment", dir = 1 },
  [","] = { cmd = "moment", dir = -1 },
  ["["] = { cmd = "moment", dir = -1 },
  home = { cmd = "seek", move = 0 },
  ["end"] = { cmd = "seek_end" },
  escape = { cmd = "quit" },
}

function R.on_key(key, isrepeat)
  local S = R.S
  if not S.active then
    return false
  end
  if key == "h" then
    if not isrepeat then
      S.visible = not S.visible
      R.stat.keys = R.stat.keys + 1
      R.stat.last_key = key
      if not S.visible then
        R.say("Overlay hidden - H shows it again", 2.2)
      end
    end
    return true
  end
  if key == "k" then
    if not isrepeat then
      S.help = not S.help
      R.stat.keys = R.stat.keys + 1
      R.stat.last_key = key
    end
    return true
  end
  local c = KEYMAP[key]
  if not c then
    return false
  end
  R.stat.keys = R.stat.keys + 1
  R.stat.last_key = key
  if isrepeat and (key == "space" or key == "escape" or key == "home" or key == "end") then
    return true
  end
  local cmd = {}
  for k, v in pairs(c) do
    cmd[k] = v
  end
  cmd.key = key
  if isrepeat then
    -- a held key: at most one pending command of that key (the controller is busy playing the first)
    for _, q in ipairs(R.q) do
      if q.key == key then
        return true
      end
    end
  end
  R.push(cmd)
  return true
end

-- ===========================================================================
-- Geometry
-- ===========================================================================
function R.layout(W, H)
  local u = math.max(0.55, H / 1080)
  local S = R.S
  local L = { u = u, W = W, H = H }
  L.top_h = math.floor(50 * u)
  L.label_h = math.floor(26 * u)
  L.band_h = math.floor(18 * u)
  L.mark_h = math.floor(66 * u)
  L.help_h = S.help and math.floor(20 * u) or 0
  L.pad = math.floor(6 * u)
  L.bot_h = L.pad + L.label_h + L.band_h + L.mark_h + L.help_h + math.floor(4 * u)
  L.bot_y = H - L.bot_h
  L.x0 = math.floor(30 * u)
  L.x1 = W - math.floor(30 * u)
  L.band_y = L.bot_y + L.pad + L.label_h
  L.mark_y = L.band_y + L.band_h
  L.tl_y0 = L.band_y
  L.tl_y1 = L.mark_y + L.mark_h
  L.help_y = L.tl_y1 + math.floor(2 * u)
  return L
end

-- The game is drawn SMALLER, between the two strips, so the overlay covers nothing of it (hand, jokers, score panel,
-- buttons). Window coordinates <-> the game's own coordinates: game = (window - o) / s.
function R.view()
  local S = R.S
  if not (S.active and S.visible) then
    return nil
  end
  local W, H = love.graphics.getDimensions()
  local L = R.layout(W, H)
  local s = (L.bot_y - L.top_h) / H
  s = math.max(0.5, math.min(1, s))
  return { s = s, ox = (W - W * s) / 2, oy = L.top_h, W = W, H = H }
end

function R.unmap(x, y)
  local v = R.view()
  if not v then
    return x, y
  end
  return (x - v.ox) / v.s, (y - v.oy) / v.s
end

local function move_x(L, m, total)
  if total <= 0 then
    return L.x0
  end
  return L.x0 + (L.x1 - L.x0) * (m / total)
end

local function x_move(L, x, total)
  local f = (x - L.x0) / math.max(1, (L.x1 - L.x0))
  f = math.max(0, math.min(1, f))
  return math.floor(f * total + 0.5)
end

function R.in_top(x, y)
  local S = R.S
  if not (S.active and S.visible) then
    return false
  end
  local W, H = love.graphics.getDimensions()
  local L = R.layout(W, H)
  return y >= 0 and y <= L.top_h
end

function R.in_bottom(x, y)
  local S = R.S
  if not (S.active and S.visible) then
    return false
  end
  local W, H = love.graphics.getDimensions()
  local L = R.layout(W, H)
  return y >= L.bot_y
end

function R.in_timeline(x, y)
  local W, H = love.graphics.getDimensions()
  local L = R.layout(W, H)
  return y >= L.tl_y0 - 2 and y <= L.tl_y1 + 2 and x >= L.x0 - 12 and x <= L.x1 + 12
end

-- ===========================================================================
-- Mouse
-- ===========================================================================
function R.scrub_to(x)
  local W, H = love.graphics.getDimensions()
  local L = R.layout(W, H)
  local S = R.S
  R.drag.target = x_move(L, x, S.total or 0)
end

function R.target_of(x)
  local W, H = love.graphics.getDimensions()
  return x_move(R.layout(W, H), x, R.S.total or 0)
end

function R.on_mousepressed(x, y, button)
  local S = R.S
  if not (S.active and S.visible) then
    return false
  end
  R.mouse = { x = x, y = y, t = now() }
  if R.in_bottom(x, y) or R.in_top(x, y) then
    R.stat.mouse = R.stat.mouse + 1
    if button == 1 and R.in_bottom(x, y) and R.in_timeline(x, y) then
      -- LOVE / SDL deliver a press and a release that fall into the same frame release-FIRST (the game's main loop
      -- handles mousepressed after the other events): that is a click, not the start of a drag
      local rel = R.last_rel
      if rel and now() - rel.t < 0.08 and math.abs(rel.x - x) < 5 then
        R.last_rel = nil
        R.push({ cmd = "seek", move = R.target_of(x), via = "timeline" })
        return true
      end
      R.drag = { x = x, target = 0 }
      R.scrub_to(x)
    end
    return true
  end
  return false
end

function R.on_mousemoved(x, y)
  R.mouse = { x = x, y = y, t = now() }
  if R.drag then
    R.drag.x = x
    R.scrub_to(x)
  end
  return false
end

function R.on_mousereleased(x, y, button)
  local S = R.S
  if R.drag then
    R.drag.x = x
    R.scrub_to(x)
    local target = R.drag.target
    R.drag = nil
    R.stat.mouse = R.stat.mouse + 1
    R.push({ cmd = "seek", move = target, via = "timeline" })
    return true
  end
  if button == 1 then
    R.last_rel = { x = x, y = y, t = now() }
  end
  if S.active and S.visible and (R.in_bottom(x, y) or R.in_top(x, y)) then
    return true
  end
  return false
end

-- ===========================================================================
-- Fonts and text (suit symbols are drawn as shapes: the game's font has no glyphs for them)
-- ===========================================================================
function R.font(px)
  px = math.max(9, math.floor(px + 0.5))
  local f = R.fonts[px]
  if not f then
    local file = (G and G.LANG and G.LANG.font and G.LANG.font.file) or "resources/fonts/m6x11plus.ttf"
    local ok, ff = pcall(love.graphics.newFont, file, px)
    if not ok then
      ff = love.graphics.newFont(px)
    end
    pcall(function()
      ff:setFilter("nearest", "nearest")
    end)
    f = ff
    R.fonts[px] = f
  end
  return f
end

local SUIT = { ["\226\153\160"] = "S", ["\226\153\165"] = "H", ["\226\153\166"] = "D", ["\226\153\163"] = "C" }

local function chars_of(str)
  local out = {}
  for ch in tostring(str):gmatch("[%z\1-\127\194-\244][\128-\191]*") do
    out[#out + 1] = ch
  end
  return out
end

local function suit_shape(k, cx, cy, r)
  local g = love.graphics
  if k == "H" then
    local rr = r * 0.52
    g.circle("fill", cx - rr, cy - r * 0.25, rr)
    g.circle("fill", cx + rr, cy - r * 0.25, rr)
    g.polygon("fill", cx - r * 1.02, cy - r * 0.05, cx + r * 1.02, cy - r * 0.05, cx, cy + r)
  elseif k == "D" then
    g.polygon("fill", cx, cy - r, cx + r * 0.75, cy, cx, cy + r, cx - r * 0.75, cy)
  elseif k == "S" then
    local rr = r * 0.52
    g.circle("fill", cx - rr, cy + r * 0.22, rr)
    g.circle("fill", cx + rr, cy + r * 0.22, rr)
    g.polygon("fill", cx - r * 1.02, cy + r * 0.02, cx + r * 1.02, cy + r * 0.02, cx, cy - r)
    g.polygon("fill", cx, cy + r * 0.1, cx - r * 0.4, cy + r, cx + r * 0.4, cy + r)
  else
    local rr = r * 0.46
    g.circle("fill", cx, cy - r * 0.45, rr)
    g.circle("fill", cx - r * 0.55, cy + r * 0.2, rr)
    g.circle("fill", cx + r * 0.55, cy + r * 0.2, rr)
    g.polygon("fill", cx, cy, cx - r * 0.4, cy + r, cx + r * 0.4, cy + r)
  end
end

local function char_w(font, ch)
  if SUIT[ch] then
    return math.floor(font:getHeight() * 0.62)
  end
  return font:getWidth(ch)
end

function R.text_w(font, str)
  local w = 0
  for _, ch in ipairs(chars_of(str)) do
    w = w + char_w(font, ch)
  end
  return w
end

-- Cut str so that it fits maxw (with "..." at the end)
function R.fit(font, str, maxw)
  local cs = chars_of(str)
  local w = 0
  for _, ch in ipairs(cs) do
    w = w + char_w(font, ch)
  end
  if w <= maxw then
    return str
  end
  local ell = font:getWidth("...")
  local out, acc = {}, 0
  for _, ch in ipairs(cs) do
    local cw = char_w(font, ch)
    if acc + cw + ell > maxw then
      break
    end
    out[#out + 1] = ch
    acc = acc + cw
  end
  return table.concat(out) .. "..."
end

-- Draw text with a one-pixel shadow; returns the width drawn.
function R.text(font, str, x, y, color, alpha, shadow)
  local g = love.graphics
  g.setFont(font)
  local cs = chars_of(str)
  local lh = font:getHeight()
  local function pass(ox, oy, c, a)
    col(c, a)
    local cx = x + ox
    local buf = {}
    local function flush()
      if #buf > 0 then
        g.print(table.concat(buf), cx, y + oy)
        cx = cx + font:getWidth(table.concat(buf))
        buf = {}
      end
    end
    for _, ch in ipairs(cs) do
      local sk = SUIT[ch]
      if sk then
        flush()
        local sw = char_w(font, ch)
        if sk == "H" or sk == "D" then
          col(C.red, a)
        else
          col({ 0.86, 0.9, 0.92, 1 }, a)
        end
        if oy ~= 0 or ox ~= 0 then
          col({ 0, 0, 0, 0.6 }, a)
        end
        suit_shape(sk, cx + sw / 2, y + oy + lh * 0.52, lh * 0.34)
        cx = cx + sw
        col(c, a)
      else
        buf[#buf + 1] = ch
      end
    end
    flush()
  end
  if shadow ~= false then
    pass(1, 1, { 0, 0, 0, 0.7 }, alpha)
  end
  pass(0, 0, color or C.text, alpha)
  return R.text_w(font, str)
end

local function rrect(mode, x, y, w, h, r)
  love.graphics.rectangle(mode, x, y, w, h, r, r)
end

-- ===========================================================================
-- Marker shapes
-- ===========================================================================
local KIND = {
  boss = { lane = 1, color = C.red, label = "Boss blind" },
  big_hand = { lane = 1, color = C.gold, label = "Big hand" },
  close_call = { lane = 1, color = C.red, label = "Close call" },
  value_up = { lane = 1, color = C.green, label = "Value jump" },
  value_down = { lane = 1, color = C.orange, label = "Value drop" },
  win = { lane = 1, color = C.gold, label = "Win" },
  loss = { lane = 1, color = C.red, label = "Loss" },
  joker_buy = { lane = 2, color = C.blue, label = "Joker bought" },
  joker_sell = { lane = 2, color = C.orange, label = "Joker sold" },
  voucher = { lane = 2, color = C.purple, label = "Voucher" },
  skip = { lane = 2, color = C.dim, label = "Skip" },
  blind_start = { lane = 0, color = C.dim, label = "Blind start" },
  blind_clear = { lane = 0, color = C.green, label = "Blind cleared" },
}
R.KIND = KIND

local function marker_shape(kind, cx, cy, s)
  local g = love.graphics
  if kind == "joker_buy" then
    col(C.blue)
    g.polygon("fill", cx, cy - s, cx + s, cy + s * 0.8, cx - s, cy + s * 0.8)
  elseif kind == "joker_sell" then
    col(C.orange)
    g.polygon("fill", cx, cy + s, cx + s, cy - s * 0.8, cx - s, cy - s * 0.8)
  elseif kind == "voucher" then
    col(C.purple)
    g.rectangle("fill", cx - s * 0.8, cy - s * 0.8, s * 1.6, s * 1.6)
  elseif kind == "skip" then
    col(C.dim)
    g.rectangle("fill", cx - s * 0.7, cy - s * 0.25, s * 1.4, s * 0.5)
  elseif kind == "boss" then
    col(C.red)
    g.polygon("fill", cx, cy - s * 1.15, cx + s * 0.95, cy, cx, cy + s * 1.15, cx - s * 0.95, cy)
    col({ 0.1, 0.02, 0.02, 1 })
    g.polygon("fill", cx, cy - s * 0.5, cx + s * 0.4, cy, cx, cy + s * 0.5, cx - s * 0.4, cy)
  elseif kind == "big_hand" then
    col(C.gold)
    local t = s * 1.25
    g.polygon("fill", cx, cy - t, cx + t * 0.32, cy - t * 0.32, cx + t, cy, cx + t * 0.32, cy + t * 0.32, cx, cy + t,
      cx - t * 0.32, cy + t * 0.32, cx - t, cy, cx - t * 0.32, cy - t * 0.32)
  elseif kind == "close_call" then
    col(C.red)
    g.circle("fill", cx, cy, s * 1.0)
    col({ 1, 1, 1, 1 })
    g.rectangle("fill", cx - s * 0.12, cy - s * 0.6, s * 0.24, s * 0.7)
    g.rectangle("fill", cx - s * 0.12, cy + s * 0.32, s * 0.24, s * 0.26)
  elseif kind == "value_up" then
    col(C.green)
    g.polygon("fill", cx, cy - s, cx + s, cy + s * 0.1, cx + s * 0.4, cy + s * 0.1, cx + s * 0.4, cy + s, cx - s * 0.4,
      cy + s, cx - s * 0.4, cy + s * 0.1, cx - s, cy + s * 0.1)
  elseif kind == "value_down" then
    col(C.orange)
    g.polygon("fill", cx, cy + s, cx + s, cy - s * 0.1, cx + s * 0.4, cy - s * 0.1, cx + s * 0.4, cy - s, cx - s * 0.4,
      cy - s, cx - s * 0.4, cy - s * 0.1, cx - s, cy - s * 0.1)
  elseif kind == "win" then
    col(C.gold)
    g.circle("fill", cx, cy, s * 1.3)
    col({ 0.35, 0.22, 0.02, 1 })
    g.polygon("fill", cx, cy - s * 0.8, cx + s * 0.25, cy - s * 0.2, cx + s * 0.85, cy - s * 0.2, cx + s * 0.38,
      cy + s * 0.18, cx + s * 0.55, cy + s * 0.8, cx, cy + s * 0.42, cx - s * 0.55, cy + s * 0.8, cx - s * 0.38,
      cy + s * 0.18, cx - s * 0.85, cy - s * 0.2, cx - s * 0.25, cy - s * 0.2)
  elseif kind == "loss" then
    col(C.red)
    g.circle("fill", cx, cy, s * 1.3)
    g.setColor(0.1, 0.02, 0.02, 1)
    g.setLineWidth(math.max(2, s * 0.3))
    g.line(cx - s * 0.55, cy - s * 0.55, cx + s * 0.55, cy + s * 0.55)
    g.line(cx + s * 0.55, cy - s * 0.55, cx - s * 0.55, cy + s * 0.55)
    g.setLineWidth(1)
  end
end

-- ===========================================================================
-- Drawing
-- ===========================================================================
local function mode_style(S)
  if S.mode == "playing" then
    return C.green, "PLAYING"
  elseif S.mode == "seeking" then
    return C.blue, "SEEKING"
  elseif S.mode == "ended" then
    return C.gold, "END OF RUN"
  end
  return C.orange, "PAUSED"
end

local function pill(L, S, x, y, h, t)
  local c, label = mode_style(S)
  local fb = R.font(22 * L.u)
  local speed = S.speed or "x1"
  local text = label .. "  " .. speed
  local tw = fb:getWidth(text)
  local iw = h * 0.9
  local w = iw + tw + 22 * L.u
  col(c, 0.20)
  rrect("fill", x, y, w, h, 6 * L.u)
  col(c, 1)
  love.graphics.setLineWidth(2)
  rrect("line", x, y, w, h, 6 * L.u)
  love.graphics.setLineWidth(1)
  local cx, cy = x + 10 * L.u + iw * 0.4, y + h / 2
  col(c, 1)
  local s = h * 0.27
  if S.mode == "playing" then
    love.graphics.polygon("fill", cx - s * 0.7, cy - s, cx - s * 0.7, cy + s, cx + s, cy)
  elseif S.mode == "seeking" then
    local a = t * 8
    for i = 0, 7 do
      love.graphics.setColor(c[1], c[2], c[3], 0.15 + 0.85 * (((i - a) % 8) / 8))
      local ang = i / 8 * math.pi * 2
      love.graphics.circle("fill", cx + math.cos(ang) * s, cy + math.sin(ang) * s, s * 0.22)
    end
  elseif S.mode == "ended" then
    love.graphics.rectangle("fill", cx - s * 0.8, cy - s * 0.8, s * 1.6, s * 1.6)
  else
    love.graphics.rectangle("fill", cx - s * 0.8, cy - s, s * 0.55, s * 2)
    love.graphics.rectangle("fill", cx + s * 0.25, cy - s, s * 0.55, s * 2)
  end
  R.text(fb, text, x + 10 * L.u + iw, y + (h - fb:getHeight()) / 2, c, 1)
  return w
end

local function value_color(v)
  if v == nil then
    return C.dim
  end
  if v >= 0.75 then
    return C.green
  elseif v >= 0.35 then
    return C.gold
  end
  return C.red
end

function R.draw_top(L, now_t)
  local S = R.S
  local cur = S.cur or {}
  local u = L.u
  local g = love.graphics
  col(C.bg)
  g.rectangle("fill", 0, 0, L.W, L.top_h)
  col(C.line, 0.8)
  g.rectangle("fill", 0, L.top_h - 2, L.W, 2)
  local pad = 12 * u
  local ph = L.top_h - 16 * u
  local x = pad
  x = x + pill(L, S, x, 8 * u, ph, now_t) + 16 * u
  local fb = R.font(24 * u)
  local fs = R.font(16 * u)
  local fm = R.font(22 * u)
  -- value block (right)
  local vtext = (cur.value ~= nil) and string.format("%.2f", cur.value) or "--"
  local fl = R.font(30 * u)
  local vw = fl:getWidth(vtext)
  local bw = math.max(vw, fs:getWidth("AI value estimate"))
  local bx = L.W - pad - bw - 70 * u
  -- tiny bar: 0..1.5 scale, 1.0 tick
  local barw = 56 * u
  local bxx = L.W - pad - barw
  col({ 1, 1, 1, 0.12 })
  g.rectangle("fill", bxx, 12 * u, barw, L.top_h - 24 * u)
  if cur.value ~= nil then
    local f = math.max(0, math.min(1, cur.value / 1.5))
    col(value_color(cur.value), 0.95)
    g.rectangle("fill", bxx, 12 * u + (L.top_h - 24 * u) * (1 - f), barw, (L.top_h - 24 * u) * f)
  end
  col(C.white, 0.7)
  local ty = 12 * u + (L.top_h - 24 * u) * (1 - 1 / 1.5)
  g.rectangle("fill", bxx - 3 * u, ty, barw + 6 * u, math.max(1, 2 * u / 2))
  R.text(fs, "AI value estimate", bx, 6 * u, C.dim, 1)
  R.text(fl, vtext, bx, 6 * u + fs:getHeight() - 4 * u, value_color(cur.value), 1)
  -- move number
  local n, total = cur.n or S.pos or 0, S.total or 0
  local mtxt = (n == 0) and "START" or string.format("MOVE %d / %d", n, total)
  local mw = R.text(fb, mtxt, x, (L.top_h - fb:getHeight()) / 2 - 2 * u, C.gold, 1)
  x = x + mw + 18 * u
  -- words
  local words = cur.words or ""
  if (S.pos or 0) == 0 and (cur.n or 0) == 0 then
    words = cur.words or "the run starts"
  end
  local maxw = bx - x - 18 * u
  words = R.fit(fm, words, maxw)
  R.text(fm, words, x, (L.top_h - fm:getHeight()) / 2 - 2 * u, C.text, 1)
end

local function nearest_mark(marks, pos)
  local best, bd
  for _, mk in ipairs(marks) do
    local d = math.abs(mk.m - pos)
    if not bd or d < bd or (d == bd and mk.m <= pos) then
      best, bd = mk, d
    end
  end
  return best, bd
end

function R.draw_bottom(L, now_t)
  local S = R.S
  local tl = S.tl or {}
  local total = S.total or 0
  local u = L.u
  local g = love.graphics
  col(C.bg)
  g.rectangle("fill", 0, L.bot_y, L.W, L.bot_h)
  col(C.line, 0.8)
  g.rectangle("fill", 0, L.bot_y, L.W, 2)

  local pos = S.pos or 0
  local target = (R.drag and R.drag.target) or (((S.ghost or -1) >= 0) and S.ghost or nil)
  local hover
  if R.mouse and (now_t - R.mouse.t) < 30 and R.in_timeline(R.mouse.x, R.mouse.y) and not R.drag then
    hover = x_move(L, R.mouse.x, total)
  end
  local focus = target or hover or pos

  -- label row
  local fm = R.font(22 * u)
  local fs = R.font(16 * u)
  local mk, d = nearest_mark(tl.marks or {}, focus)
  local ly = L.bot_y + L.pad + (L.label_h - fm:getHeight()) / 2 - 2 * u
  local lx = L.x0
  if mk then
    local kind = KIND[mk.k] or KIND.blind_start
    marker_shape(mk.k, lx + 10 * u, ly + fm:getHeight() / 2, 8 * u)
    lx = lx + 30 * u
    local rel
    if d == 0 then
      rel = "here"
    elseif mk.m < focus then
      rel = string.format("%d moves earlier", d)
    else
      rel = string.format("%d moves ahead", d)
    end
    if d == 1 then
      rel = rel:gsub("moves", "move")
    end
    local lbl = R.fit(fm, mk.l or kind.label, L.W * 0.62)
    local w = R.text(fm, lbl, lx, ly, C.text, 1)
    R.text(fs, string.format("move %d - %s", mk.m, rel), lx + w + 12 * u, ly + 4 * u, C.dim, 1)
  else
    R.text(fm, "no key moments", lx, ly, C.dim, 1)
  end
  local ptxt
  if target then
    ptxt = string.format("jump to move %d / %d", target, total)
  elseif hover then
    ptxt = string.format("click: jump to move %d / %d", hover, total)
  else
    ptxt = string.format("move %d / %d", pos, total)
  end
  local pw = fm:getWidth(ptxt)
  R.text(fm, ptxt, L.x1 - pw, ly, target and C.gold or C.text, 1)

  -- ante bands
  local by, bh = L.band_y, L.band_h
  for i, a in ipairs(tl.ante or {}) do
    local xa, xb = move_x(L, a.s, total), move_x(L, a.e, total)
    col(i % 2 == 1 and C.band1 or C.band2)
    g.rectangle("fill", xa, by, math.max(1, xb - xa), bh)
    if xb - xa > 46 * u then
      local t = (a.label or ("ANTE " .. tostring(a.a)))
      R.text(fs, R.fit(fs, t, xb - xa - 6 * u), xa + 4 * u, by + (bh - fs:getHeight()) / 2 - 1, C.dim, 1, false)
    end
  end
  -- marker area background
  col(C.bg2)
  g.rectangle("fill", L.x0, L.mark_y, L.x1 - L.x0, L.mark_h)
  -- value curve
  local vals = tl.vals or {}
  if #vals > 1 and total > 0 then
    local vmax = 1.2
    for _, v in ipairs(vals) do
      if v > vmax then
        vmax = v
      end
    end
    local pts = {}
    for i, v in ipairs(vals) do
      local f = math.max(0, math.min(1, v / vmax))
      pts[#pts + 1] = move_x(L, i - 1, total) -- vals[i] = estimate at position i-1 (before move i)
      pts[#pts + 1] = L.mark_y + L.mark_h - 3 * u - f * (L.mark_h - 8 * u)
    end
    if #pts >= 4 then
      love.graphics.setLineWidth(math.max(1, 2 * u))
      col(C.blue, 0.6)
      g.line(pts)
      love.graphics.setLineWidth(1)
    end
    -- the value-1 line ("expects to win")
    local y1 = L.mark_y + L.mark_h - 3 * u - math.min(1, 1 / vmax) * (L.mark_h - 8 * u)
    col(C.white, 0.18)
    g.rectangle("fill", L.x0, y1, L.x1 - L.x0, 1)
  end
  -- blind ticks on the band row
  for _, m in ipairs(tl.marks or {}) do
    if m.k == "blind_start" or m.k == "blind_clear" then
      local x = move_x(L, m.m, total)
      col(KIND[m.k].color, m.k == "blind_clear" and 0.95 or 0.6)
      g.rectangle("fill", x - 1.5 * u, by + bh - 9 * u, 3 * u, 9 * u)
    end
  end
  -- icon markers
  local ys = { L.mark_y + 19 * u, L.mark_y + L.mark_h - 19 * u }
  for _, m in ipairs(tl.marks or {}) do
    local kd = KIND[m.k]
    if kd and kd.lane > 0 then
      local x = move_x(L, m.m, total)
      marker_shape(m.k, x, ys[kd.lane], 8.5 * u)
    end
  end
  -- playhead
  local px = move_x(L, pos, total)
  col(C.white, 0.95)
  g.rectangle("fill", px - 1, L.tl_y0 - 2 * u, 2 * u + 1, L.tl_y1 - L.tl_y0 + 4 * u)
  g.polygon("fill", px - 6 * u, L.tl_y0 - 6 * u, px + 6 * u, L.tl_y0 - 6 * u, px, L.tl_y0 + 2 * u)
  -- hover / scrub ghost
  local gx = target and move_x(L, target, total) or (hover and move_x(L, hover, total))
  if gx then
    col(target and C.gold or C.white, target and 0.95 or 0.5)
    g.rectangle("fill", gx - 1, L.tl_y0 - 2 * u, 2 * u, L.tl_y1 - L.tl_y0 + 4 * u)
  end
  -- help line
  if S.help then
    local fh = R.font(16 * u)
    local help = "Space pause/play    Left / Right step one move    Up / Down speed    , / . previous / next key moment    click or drag the timeline to jump    Home / End    H hide overlay    K hide this line    Esc leave"
    R.text(fh, R.fit(fh, help, L.W - 2 * L.x0), L.x0, L.help_y + (L.help_h - fh:getHeight()) / 2 - 2 * u, C.dim, 1, false)
  end
end

function R.draw_toast(L, now_t)
  local T = R.toast
  if R.S.quiet or not T or now_t > T.t1 then
    return
  end
  local u = L.u
  local fm = R.font(22 * u)
  local w = fm:getWidth(T.text) + 30 * u
  local h = fm:getHeight() + 14 * u
  local x = (L.W - w) / 2
  local y = (R.S.visible and (L.top_h + 12 * u)) or 14 * u
  local c = (T.kind == "warn") and C.orange or ((T.kind == "bad") and C.red or C.blue)
  col({ 0.04, 0.05, 0.06, 0.92 })
  rrect("fill", x, y, w, h, 8 * u)
  col(c, 1)
  love.graphics.setLineWidth(2)
  rrect("line", x, y, w, h, 8 * u)
  love.graphics.setLineWidth(1)
  R.text(fm, T.text, x + 15 * u, y + 7 * u - 2, C.text, 1)
end

function R.draw()
  local S = R.S
  if not S.active then
    return
  end
  R.stat.draws = R.stat.draws + 1
  local g = love.graphics
  local W, H = g.getDimensions()
  local L = R.layout(W, H)
  local t = now()
  g.push("all")
  g.origin()
  g.setShader()
  g.setCanvas()
  g.setScissor()
  g.setBlendMode("alpha")
  g.setLineWidth(1)
  if R.flash_t1 and t < R.flash_t1 then
    g.setColor(1, 1, 1, 1)
    g.rectangle("fill", 0, 0, W, H)
  end
  if S.visible then
    local v = R.view()
    if v then
      col(C.bg0)
      g.rectangle("fill", 0, L.top_h, v.ox, L.bot_y - L.top_h)
      g.rectangle("fill", W - v.ox, L.top_h, v.ox + 1, L.bot_y - L.top_h)
    end
    R.draw_top(L, t)
    R.draw_bottom(L, t)
  end
  R.draw_toast(L, t)
  g.pop()
end

-- ===========================================================================
-- Fingerprint of the game position (short hash + readable parts)
-- ===========================================================================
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
    if math.floor(v) == v and math.abs(v) < 1e15 then
      return string.format("%d", v)
    end
    return string.format("%.5g", v)
  end
  return tostring(v)
end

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
-- reordered joker is a different position), each with a "*" when the card is highlighted (selected).
local function area_tokens(area, fn)
  local out = {}
  if area and area.cards and not area.REMOVED then
    for _, c in ipairs(area.cards) do
      out[#out + 1] = fn(c) .. (c.highlighted and "*" or "")
    end
  end
  return out
end

local function pending_events()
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

function R.fingerprint(detail)
  local out = { ok = false }
  if not (G and G.GAME and G.STAGE == G.STAGES.RUN) then
    out.state = "NO_RUN"
    return out
  end
  local names = {}
  for k, v in pairs(G.STATES) do
    if v == G.STATE then
      names[#names + 1] = k
    end
  end
  local state = names[1] or tostring(G.STATE)
  local gm = G.GAME
  local cr = gm.current_round or {}
  local jok = area_tokens(G.jokers, function(c)
    local ab = c.ability or {}
    return table.concat({
      c.config.center.key, c.edition and c.edition.type or "", ab.eternal and "E" or "", ab.perishable and "P" or "",
      ab.rental and "R" or "", numstr(c.sell_cost or 0), ability_nums(ab),
    }, ":")
  end)
  local cons = area_tokens(G.consumeables, function(c)
    return c.config.center.key
  end)
  local hand = area_tokens(G.hand, card_token)   -- in hand order, highlights marked
  local shop = area_tokens(G.shop_jokers, function(c)
    return c.config.center.key
  end)
  local vouch = area_tokens(G.shop_vouchers, function(c)
    return c.config.center.key
  end)
  local packs = area_tokens(G.shop_booster, function(c)
    return (c.config.center.key:gsub("_%d+$", ""))
  end)
  local pack = area_tokens(G.pack_cards, function(c)
    return card_token(c)
  end)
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
    "$=" .. numstr(gm.dollars or 0), "ch=" .. numstr(gm.chips or 0), "h=" .. numstr(cr.hands_left or 0),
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
  out.pending = pending_events()
  out.state_complete = G.STATE_COMPLETE and true or false
  out.locked = (G.CONTROLLER and G.CONTROLLER.locked) and true or false
  out.overlay_open = (G.OVERLAY_MENU ~= nil)
  local hl = 0
  if G.hand and G.hand.highlighted then
    hl = #G.hand.highlighted
  end
  out.highlighted = hl
  out.fp_version = R.FP_VERSION
  out.gamespeed = G.SETTINGS and G.SETTINGS.GAMESPEED
  return out
end


-- ===========================================================================
-- VIEW ONLY: while a replay is active (playing, paused, seeking) the person cannot change the game
-- ===========================================================================
-- Everything the game does with a click or a drag starts in Controller:L_cursor_press, which picks the node the
-- press belongs to (cursor_down.target): a Card it can click / drag, or a UIElement button. The wrapper installed below
-- (see the hooks) lets the press through only for what a viewer may use: the deck (opens the game's own deck view), the
-- Run Info and Options buttons, and everything inside an open overlay menu (deck view, Run Info, options) except the
-- buttons that leave the run. Anything else gets G.ROOM as its target, i.e. "nothing was pressed": no card can be
-- picked up, dragged, highlighted, played, sold, bought, used. Hovering (tooltips) is not touched. A right click
-- (which un-highlights the hand) is dropped too.
local HUD_ALLOW = { options = true, run_info = true, deck_info = true }
local OVERLAY_BLOCK = {
  setup_run = true, go_to_menu = true, notify_then_setup_run = true, start_setup_run = true, start_run = true,
  quit = true, quit_func = true, restart_run = true, wipe_profile = true, delete_profile = true, unlock_all = true,
  profile_select = true, load_profile = true,
}

function R.view_only_on()
  local S = R.S
  return S.active and S.view_only ~= false
end

function R.press_allowed(node)
  if node == nil then
    return true
  end
  if Card and node.is and node:is(Card) then
    return node.area ~= nil and node.area == G.deck
  end
  local cfg = node.config or {}
  local btn = cfg.button
  if not btn and cfg.button_UIE and cfg.button_UIE.config then
    btn = cfg.button_UIE.config.button
  end
  if G.OVERLAY_MENU and node.UIBox and node.UIBox == G.OVERLAY_MENU then
    return not (btn and OVERLAY_BLOCK[btn])
  end
  if btn then
    return HUD_ALLOW[btn] == true
  end
  return false
end

function R.blocked_note()
  local t = now()
  if not R.last_block or t - R.last_block > 1.0 then
    R.say("View only: Esc leaves the replay", 2.2, "warn")
  end
  R.last_block = t
  R.stat.blocked = (R.stat.blocked or 0) + 1
end

-- ===========================================================================
-- Test helpers: a scripted mouse for the game's own input code path, and where things are on the window
-- ===========================================================================
local function window_xy(T)
  local px = (T.x + T.w / 2) * G.TILESCALE * G.TILESIZE
  local py = (T.y + T.h / 2) * G.TILESCALE * G.TILESIZE
  local v = R.view()
  if v then
    return v.ox + px * v.s, v.oy + py * v.s
  end
  return px, py
end

local function find_buttons(name, root)
  local out = {}
  local seen = {}
  local function dfs(n, depth)
    if type(n) ~= "table" or seen[n] or depth > 40 then
      return
    end
    seen[n] = true
    if n.config and n.config.button == name and n.states and n.states.visible and n.T then
      out[#out + 1] = n
    end
    if n.children then
      for _, c in pairs(n.children) do
        dfs(c, depth + 1)
      end
    end
  end
  if root then
    dfs(root, 0)
  else
    for _, b in ipairs(G.I.UIBOX or {}) do
      dfs(b.UIRoot or b, 0)
    end
  end
  return out
end

function R.locate(args)
  local what, i = args.target, args.index or 1
  local node
  local count = 0
  local function area_card(area)
    local c = area and area.cards or {}
    count = #c
    return c[i]
  end
  if what == "hand" then
    node = area_card(G.hand)
  elseif what == "joker" then
    node = area_card(G.jokers)
  elseif what == "consumable" then
    node = area_card(G.consumeables)
  elseif what == "shop_card" then
    node = area_card(G.shop_jokers)
  elseif what == "voucher" then
    node = area_card(G.shop_vouchers)
  elseif what == "booster" then
    node = area_card(G.shop_booster)
  elseif what == "pack_card" then
    node = area_card(G.pack_cards)
  elseif what == "deck" then
    node = G.deck
  elseif what == "button" then
    local l = find_buttons(args.name or "")
    count = #l
    node = l[i]
  elseif what == "buy_button" then
    -- the Buy button of a shop card (it lives in a UIBox that is a child of the card)
    local c = G.shop_jokers and G.shop_jokers.cards and G.shop_jokers.cards[i]
    count = G.shop_jokers and #G.shop_jokers.cards or 0
    local box = c and c.children and c.children.buy_button
    if box then
      local l = find_buttons("buy_from_shop", box.UIRoot or box)
      node = l[1]
    end
  end
  if not node then
    return { found = false, count = count }
  end
  local T = node.VT or node.T
  local ox, oy = 0, 0
  -- every node's T is relative to the room
  ox, oy = G.ROOM.T.x, G.ROOM.T.y
  local x, y = window_xy({ x = T.x + ox, y = T.y + oy, w = T.w, h = T.h })
  return { found = true, x = x, y = y, count = count }
end

-- ===========================================================================
-- Endpoint operations
-- ===========================================================================
local function merge_state(st)
  local S = R.S
  if st.active ~= nil and love.keyboard and love.keyboard.setKeyRepeat then
    -- held Left / Right / Up / Down repeat while the viewer is on
    love.keyboard.setKeyRepeat(st.active and true or false)
  end
  for k, v in pairs(st) do
    if k == "toast" then
      if type(v) == "table" and v.text then
        R.say(v.text, v.ttl or 2.5, v.kind)
      end
    elseif k == "flash" then
      R.flash_t1 = now() + (tonumber(v) or 0.4)
    elseif k == "cur" and type(v) == "table" then
      S.cur = v
    else
      S[k] = v
    end
  end
end

function R.endpoint(args)
  local op = args.op
  local S = R.S
  if op == "set" then
    merge_state(args.state or {})
    return { ok = true }
  elseif op == "poll" then
    local out = {}
    for i, c in ipairs(R.q) do
      out[i] = c
    end
    R.q = {}
    return {
      cmds = out, n = #out, keys = R.stat.keys, mouse = R.stat.mouse, last_key = R.stat.last_key,
      visible = S.visible, help = S.help, active = S.active, draws = R.stat.draws,
    }
  elseif op == "fp" then
    return R.fingerprint(args.detail)
  elseif op == "inject" then
    if args.key then
      love.event.push("keypressed", args.key, args.key, false)
      love.event.push("keyreleased", args.key, args.key)
    end
    local m = args.mouse
    if m then
      local t = m.type or "click"
      local b = m.button or 1
      if t == "press" or t == "click" then
        love.event.push("mousepressed", m.x, m.y, b, false, 1)
      end
      if t == "move" then
        love.event.push("mousemoved", m.x, m.y, 0, 0, false)
      end
      if t == "release" or t == "click" then
        love.event.push("mousereleased", m.x, m.y, b, false, 1)
      end
    end
    return { ok = true }
  elseif op == "speed" then
    if args.gamespeed then
      G.SETTINGS.GAMESPEED = args.gamespeed
    end
    if args.fps_cap ~= nil then
      if args.fps_cap <= 0 then
        G.FPS_CAP = nil
      else
        G.FPS_CAP = args.fps_cap
      end
    end
    if args.animation_fps then
      G.ANIMATION_FPS = args.animation_fps
    end
    return { gamespeed = G.SETTINGS.GAMESPEED, fps_cap = G.FPS_CAP }
  elseif op == "close_overlays" then
    local was = G.OVERLAY_MENU ~= nil
    if was and G.FUNCS and G.FUNCS.exit_overlay_menu then
      G.FUNCS.exit_overlay_menu()
    end
    if G.hand and G.hand.highlighted and #G.hand.highlighted > 0 then
      G.hand:unhighlight_all()
    end
    return { closed = was }
  elseif op == "dbg_button" then
    local l = find_buttons(args.name or "")
    local n = l[1]
    if not n then
      return { found = false }
    end
    return {
      T = { n.T.x, n.T.y, n.T.w, n.T.h }, VT = n.VT and { n.VT.x, n.VT.y, n.VT.w, n.VT.h },
      boxT = n.UIBox and n.UIBox.T and { n.UIBox.T.x, n.UIBox.T.y, n.UIBox.T.w, n.UIBox.T.h },
      boxVT = n.UIBox and n.UIBox.VT and { n.UIBox.VT.x, n.UIBox.VT.y }, tile = { G.TILESCALE, G.TILESIZE },
      room = { G.ROOM.T.x, G.ROOM.T.y }, offs = n.role and n.role.offset and { n.role.offset.x, n.role.offset.y },
    }
  elseif op == "locate" then
    return R.locate(args)
  elseif op == "fake_mouse" then
    -- the game reads the cursor from love.mouse.getPosition: while this is set it sees the scripted position (window
    -- coordinates), so hover / press / drag run through the game's own input code
    local m = args.mouse
    if m and m.x then
      R.fake = { x = m.x, y = m.y }
    else
      R.fake = nil
    end
    return { ok = true }
  elseif op == "open_menu" then
    -- test path: what a click on the game's own "Run Info" / deck button does (the overlay menus a viewer may open
    -- while paused)
    local name = args.name or "run_info"
    local ok, err = pcall(function()
      if name == "deck_info" then
        G.FUNCS.deck_info({})
      else
        G.FUNCS.run_info({})
      end
    end)
    return { ok = ok, err = (not ok) and tostring(err) or nil, overlay_open = (G.OVERLAY_MENU ~= nil) }
  elseif op == "info" then
    local W, H = love.graphics.getDimensions()
    return {
      w = W, h = H, version = R.version, state = S, stat = R.stat, queue = #R.q, fps = love.timer.getFPS(),
      gamespeed = G.SETTINGS.GAMESPEED, fps_cap = G.FPS_CAP, err = R.err, aa = tostring(G.AA_CANVAS),
      cv = tostring(G.CANVAS), cs = G.CANV_SCALE, view = R.view(), toast = R.toast and R.toast.text,
      toast_live = (R.toast and R.toast.t1 > now()) or false, view_only = R.view_only_on() and true or false,
      hovering = (G.CONTROLLER and G.CONTROLLER.hovering.target and G.CONTROLLER.hovering.target.config and
        (G.CONTROLLER.hovering.target.config.center and G.CONTROLLER.hovering.target.config.center.key or
          G.CONTROLLER.hovering.target.config.button)) or nil, blocked = R.stat.blocked,
      dragging = (G.CONTROLLER.dragging.target and tostring(G.CONTROLLER.dragging.target.config and G.CONTROLLER.dragging.target.config.center and G.CONTROLLER.dragging.target.config.center.key)) or nil,
      down = (G.CONTROLLER.cursor_down.target and (G.CONTROLLER.cursor_down.target == G.ROOM and 'ROOM' or 'node')) or nil,
      hov_area = (G.CONTROLLER.hovering.target and G.CONTROLLER.hovering.target.area and (G.CONTROLLER.hovering.target.area == G.deck and 'deck' or 'other')) or 'none',
      hov_is_card = (G.CONTROLLER.hovering.target and Card and G.CONTROLLER.hovering.target.is and G.CONTROLLER.hovering.target:is(Card)) and true or false,
      locked = G.CONTROLLER.locked and true or false, hid_mouse = G.CONTROLLER.HID.mouse and true or false,
    }
  elseif op == "reload" then
    local nativefs = require("nativefs")
    local path = SMODS.Mods.balatrobot.path .. "src/lua/replay_view.lua"
    local src = nativefs.read(path)
    local f, err = loadstring(src, "@replay_view.lua")
    if not f then
      return { ok = false, err = tostring(err) }
    end
    f()
    return { ok = true, version = BB_REPLAY.version }
  end
  return { ok = false, err = "unknown op " .. tostring(op) }
end

-- ===========================================================================
-- Hooks (installed once; they only dispatch into the current BB_REPLAY table)
-- ===========================================================================
do
  -- the ORIGINAL handlers are remembered once, so a reload re-installs the wrappers without stacking them
  local O = rawget(_G, "BB_REPLAY_ORIG")
  if not O then
    O = {
      draw = love.draw, kp = love.keypressed, ms = love.mousepressed, mr = love.mousereleased,
      mm = love.mousemoved, getpos = love.mouse.getPosition,
      lpress = Controller and Controller.L_cursor_press, rpress = Controller and Controller.queue_R_cursor_press,
    }
    BB_REPLAY_ORIG = O
  end
  local o_draw = O.draw
  love.draw = function(...)
    local R = BB_REPLAY
    local v
    pcall(function()
      v = R.view()
    end)
    if v then
      -- the game's final blit (G.AA_CANVAS -> screen) is drawn scaled and offset; the rest of the window is cleared
      love.graphics.clear(0.043, 0.059, 0.067, 1)
      local g_draw = love.graphics.draw
      local cs = (G and G.CANV_SCALE) or 1
      love.graphics.draw = function(drawable, ...)
        -- the final blit of the game's canvas (G.CANVAS or one of the Steamodded screen-shader canvases) to the screen
        if type(drawable) == "userdata" and love.graphics.getCanvas() == nil then
          local okc, isc = pcall(function()
            return drawable:typeOf("Canvas") and drawable:getWidth() >= v.W * 0.9
          end)
          if okc and isc then
            return g_draw(drawable, v.ox, v.oy, 0, v.s / cs, v.s / cs)
          end
        end
        return g_draw(drawable, ...)
      end
      local ok, err = pcall(o_draw, ...)
      love.graphics.draw = g_draw
      if not ok then
        error(err, 0)
      end
    else
      o_draw(...)
    end
    local ok, err = pcall(function()
      BB_REPLAY.draw()
    end)
    if not ok then
      BB_REPLAY.err = tostring(err)
    end
  end
  -- the game reads the mouse from love.mouse.getPosition: give it the position in ITS coordinates
  local o_getpos = O.getpos
  love.mouse.getPosition = function()
    local x, y = o_getpos()
    if BB_REPLAY.fake then
      x, y = BB_REPLAY.fake.x, BB_REPLAY.fake.y
    end
    local ok, ux, uy = pcall(function()
      return BB_REPLAY.unmap(x, y)
    end)
    if ok then
      return ux, uy
    end
    return x, y
  end
  -- view only: the game's own press handling is wrapped (see "VIEW ONLY" above)
  if Controller and O.lpress then
    Controller.L_cursor_press = function(self, x, y)
      O.lpress(self, x, y)
      local ok, err = pcall(function()
        local R = BB_REPLAY
        if R.view_only_on() then
          local t = self.cursor_down and self.cursor_down.target
          if t and t ~= G.ROOM and not R.press_allowed(t) then
            self.cursor_down.target = G.ROOM
            R.blocked_note()
          end
        end
      end)
      if not ok then
        BB_REPLAY.err = tostring(err)
      end
    end
    Controller.queue_R_cursor_press = function(self, x, y)
      if BB_REPLAY.view_only_on() then
        BB_REPLAY.blocked_note()
        return
      end
      return O.rpress(self, x, y)
    end
  end
  local o_kp = O.kp
  love.keypressed = function(key, sc, rep)
    local ok, used = pcall(function()
      return BB_REPLAY.on_key(key, rep)
    end)
    if ok and used then
      return
    end
    return o_kp(key, sc, rep)
  end
  local o_ms = O.ms
  love.mousepressed = function(x, y, button, touch)
    local ok, used = pcall(function()
      return BB_REPLAY.on_mousepressed(x, y, button)
    end)
    if ok and used then
      return
    end
    local ux, uy = BB_REPLAY.unmap(x, y)
    return o_ms(ux, uy, button, touch)
  end
  local o_mr = O.mr
  love.mousereleased = function(x, y, button)
    local ok, used = pcall(function()
      return BB_REPLAY.on_mousereleased(x, y, button)
    end)
    if ok and used then
      return
    end
    local ux, uy = BB_REPLAY.unmap(x, y)
    return o_mr(ux, uy, button)
  end
  local o_mm = O.mm
  love.mousemoved = function(x, y, dx, dy, istouch)
    pcall(function()
      BB_REPLAY.on_mousemoved(x, y)
    end)
    return o_mm(x, y, dx, dy, istouch)
  end
end

return R
