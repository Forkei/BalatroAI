-- The replay list: a plain screen drawn over the main menu (F8, or the button in the mod's settings). Up / Down choose,
-- Enter plays, O opens the folder, Delete removes a replay (asked twice), Esc closes. Own drawing and input only.
local RM = ...
local B = {}

B.is_open = false
B.entries = {}
B.sel = 1
B.scroll = 0
B.message = nil
B.confirm_delete = nil
B.hint_until = nil

local C = {
  dim = { 0.02, 0.03, 0.04, 0.78 },
  panel = { 0.055, 0.075, 0.085, 0.97 },
  line = { 0.92, 0.75, 0.35, 1 },
  text = { 0.96, 0.96, 0.94, 1 },
  mute = { 0.62, 0.68, 0.70, 1 },
  sel = { 0.16, 0.22, 0.25, 1 },
  gold = { 0.92, 0.75, 0.35, 1 },
  green = { 0.29, 0.76, 0.57, 1 },
  red = { 1.0, 0.37, 0.33, 1 },
  blue = { 0.0, 0.62, 1.0, 1 },
}

local function col(c, a)
  love.graphics.setColor(c[1], c[2], c[3], (c[4] or 1) * (a or 1))
end

local function now()
  return RM.host.now()
end

-- ---------------------------------------------------------------- the list
local function describe(e)
  if e.error then
    return "unreadable: " .. tostring(e.error)
  end
  local who = (e.who == "net") and "AI" or ((e.who == "human") and "You" or tostring(e.who))
  local deck = tostring(e.deck or "?"):lower():gsub("^%l", string.upper)
  local stake = tostring(e.stake or "?"):lower():gsub("^%l", string.upper)
  local out = e.outcome == "WON" and "won" or (e.outcome == "lost" and "lost" or (e.outcome or "?"))
  return string.format("%s   %s deck, %s stake, seed %s   %s, ante %s, %d moves", who, deck, stake, tostring(e.seed), out,
    tostring(e.ante or "?"), e.moves or 0)
end

function B.refresh()
  local names = RM.store.list()
  -- newest first: the folder names of the recorder start with a time stamp, the others sort after them by name
  table.sort(names, function(a, b)
    return a > b
  end)
  B.entries = {}
  for _, n in ipairs(names) do
    B.entries[#B.entries + 1] = { name = n, loading = true }
  end
  B.sel = math.max(1, math.min(B.sel, #B.entries))
end

local function load_some(budget)
  for _, e in ipairs(B.entries) do
    if e.loading then
      local s = RM.store.summary(e.name)
      for k, v in pairs(s) do
        e[k] = v
      end
      e.loading = nil
      budget = budget - 1
      if budget <= 0 then
        return
      end
    end
  end
end

function B.open()
  if RM.player.active then
    return
  end
  B.is_open = true
  B.message = nil
  B.confirm_delete = nil
  B.refresh()
  load_some(6)
end

function B.close()
  B.is_open = false
end

function B.toggle()
  if B.is_open then
    B.close()
  else
    B.open()
  end
end

local function say(text, kind)
  B.message = { text = text, kind = kind or "info", t1 = now() + 5 }
end
B.say = say

local function remove_tree(dir)
  local fs = RM.host.fs
  for _, name in ipairs(fs.list(dir) or {}) do
    local p = dir .. "/" .. name
    local sub = fs.list(p)
    if sub and #sub > 0 then
      remove_tree(p)
    end
    fs.remove(p)
  end
  fs.remove(dir)
end

function B.play_selected()
  local e = B.entries[B.sel]
  if not e then
    return
  end
  local r, why = RM.store.load(e.name)
  if not r then
    say("Cannot play it: " .. tostring(why), "bad")
    return
  end
  local warn = RM.start_replay(r)
  if warn == true then
    B.close()
  else
    say(tostring(warn), "bad")
  end
end

function B.on_key(key)
  if not B.is_open then
    return false
  end
  local n = #B.entries
  if key == "escape" or key == "f8" then
    B.close()
  elseif key == "up" then
    B.sel = math.max(1, B.sel - 1)
  elseif key == "down" then
    B.sel = math.min(math.max(1, n), B.sel + 1)
  elseif key == "pageup" then
    B.sel = math.max(1, B.sel - 8)
  elseif key == "pagedown" then
    B.sel = math.min(math.max(1, n), B.sel + 8)
  elseif key == "home" then
    B.sel = 1
  elseif key == "end" then
    B.sel = math.max(1, n)
  elseif key == "return" or key == "kpenter" or key == "space" then
    B.play_selected()
  elseif key == "o" then
    local dir = love.filesystem.getSaveDirectory() .. "/" .. RM.store.ROOT
    if love.system and love.system.openURL then
      pcall(love.system.openURL, "file://" .. dir)
    end
  elseif key == "delete" then
    local e = B.entries[B.sel]
    if e then
      if B.confirm_delete == e.name and now() < (B.confirm_t or 0) then
        remove_tree(RM.store.join(RM.store.ROOT, e.name))
        say("Deleted " .. e.name)
        B.confirm_delete = nil
        B.refresh()
      else
        B.confirm_delete = e.name
        B.confirm_t = now() + 4
        say("Press Delete again to remove " .. e.name .. " for good", "warn")
      end
    end
  end
  return true -- while the list is open it takes every key
end

-- ---------------------------------------------------------------- mouse
local function layout()
  local W, H = love.graphics.getDimensions()
  local u = math.max(0.6, H / 1080)
  local pw = math.min(W - 40, math.floor(1280 * u))
  local ph = math.min(H - 40, math.floor(820 * u))
  local x, y = math.floor((W - pw) / 2), math.floor((H - ph) / 2)
  local head = math.floor(86 * u)
  local foot = math.floor(70 * u)
  local row = math.floor(44 * u)
  local rows = math.max(1, math.floor((ph - head - foot) / row))
  return { W = W, H = H, u = u, x = x, y = y, w = pw, h = ph, head = head, foot = foot, row = row, rows = rows }
end

function B.on_mousepressed(x, y, button)
  if not B.is_open then
    return false
  end
  local L = layout()
  if button == 1 and x >= L.x and x <= L.x + L.w and y >= L.y + L.head and y < L.y + L.head + L.rows * L.row then
    local i = B.scroll + math.floor((y - L.y - L.head) / L.row) + 1
    if B.entries[i] then
      if B.sel == i and B.last_click and now() - B.last_click < 0.5 then
        B.play_selected()
      end
      B.sel = i
      B.last_click = now()
    end
  elseif button == 1 and (x < L.x or x > L.x + L.w or y < L.y or y > L.y + L.h) then
    B.close()
  end
  return true
end

function B.on_wheel(dx, dy)
  if not B.is_open then
    return false
  end
  B.sel = math.max(1, math.min(math.max(1, #B.entries), B.sel - (dy > 0 and 1 or -1)))
  return true
end

-- ---------------------------------------------------------------- drawing
function B.draw()
  if B.is_open then
    local g = love.graphics
    g.push("all")
    g.origin()
    g.setShader()
    g.setCanvas()
    g.setScissor()
    local L = layout()
    local O = RM.overlay
    load_some(2)
    -- keep the selection on screen
    if B.sel - 1 < B.scroll then
      B.scroll = B.sel - 1
    elseif B.sel > B.scroll + L.rows then
      B.scroll = B.sel - L.rows
    end
    col(C.dim)
    g.rectangle("fill", 0, 0, L.W, L.H)
    col(C.panel)
    g.rectangle("fill", L.x, L.y, L.w, L.h, 10, 10)
    col(C.line)
    g.setLineWidth(2)
    g.rectangle("line", L.x, L.y, L.w, L.h, 10, 10)
    g.setLineWidth(1)
    local u = L.u
    local ft, fm, fs = O.font(34 * u), O.font(22 * u), O.font(16 * u)
    O.text(ft, "REPLAYS", L.x + 24 * u, L.y + 14 * u, C.gold, 1)
    O.text(fs, string.format("%d in %s", #B.entries, love.filesystem.getSaveDirectory() .. "/" .. RM.store.ROOT), L.x + 24 * u,
      L.y + 56 * u, C.mute, 1, false)
    if #B.entries == 0 then
      local lines = {
        "No replays yet.",
        "",
        "Your own runs are recorded while you play (switch it off in Mods > Replay Viewer > Config).",
        "Shared replays: put the replay folder into the folder named above, then open this list again.",
      }
      for i, t in ipairs(lines) do
        O.text(fm, t, L.x + 24 * u, L.y + L.head + (10 + (i - 1) * 32) * u, C.text, 1, false)
      end
    end
    g.setScissor(L.x, L.y + L.head, L.w, L.rows * L.row)
    for k = 1, L.rows do
      local i = B.scroll + k
      local e = B.entries[i]
      if not e then
        break
      end
      local ry = L.y + L.head + (k - 1) * L.row
      if i == B.sel then
        col(C.sel)
        g.rectangle("fill", L.x + 8 * u, ry, L.w - 16 * u, L.row - 2 * u, 6, 6)
        col(C.gold)
        g.rectangle("fill", L.x + 8 * u, ry, 4 * u, L.row - 2 * u)
      end
      local nm = e.name
      local w1 = O.text(fs, O.fit(fs, nm, 300 * u), L.x + 22 * u, ry + (L.row - fs:getHeight()) / 2 - 2 * u, C.mute, 1, false)
      local text = e.loading and "..." or describe(e)
      local c = e.error and C.red or (e.who == "net" and C.blue or C.text)
      O.text(fm, O.fit(fm, text, L.w - 360 * u), L.x + 340 * u, ry + (L.row - fm:getHeight()) / 2 - 2 * u, c, 1, false)
    end
    g.setScissor()
    col(C.mute, 0.5)
    g.rectangle("fill", L.x + 16 * u, L.y + L.h - L.foot, L.w - 32 * u, 1)
    O.text(fs, "Up / Down choose    Enter or double click: play    O open the folder    Delete remove    Esc close",
      L.x + 24 * u, L.y + L.h - L.foot + 12 * u, C.mute, 1, false)
    local m = B.message
    if m and now() < m.t1 then
      local c = (m.kind == "bad") and C.red or ((m.kind == "warn") and C.gold or C.green)
      O.text(fm, O.fit(fm, m.text, L.w - 48 * u), L.x + 24 * u, L.y + L.h - L.foot + 34 * u, c, 1)
    end
    g.pop()
  end
end

-- a small reminder on the main menu while the list is closed
function B.draw_hint()
  if B.is_open or RM.player.active or not G or G.STATE ~= G.STATES.MENU then
    return
  end
  local g = love.graphics
  g.push("all")
  g.origin()
  g.setShader()
  g.setCanvas()
  g.setScissor()
  local W, H = g.getDimensions()
  local u = math.max(0.6, H / 1080)
  local f = RM.overlay.font(16 * u)
  RM.overlay.text(f, "Replays: F8", 14 * u, H - 28 * u, C.mute, 0.8, true)
  g.pop()
end

return B
