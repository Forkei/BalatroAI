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
local sorts = { "Date", "Ante", "Best hand" }
B.sort = 1

local function sort_entries(selected)
  local function value(e)
    if B.sort == 2 then return tonumber(e.ante) or -1 end
    if B.sort == 3 then return tonumber(e.best) or -1 end
    return tostring(e.recorded or "")
  end
  table.sort(B.entries, function(a,b)
    if value(a) ~= value(b) then return value(a) > value(b) end
    return a.name > b.name
  end)
  for i,e in ipairs(B.entries) do
    if e == selected then B.sel = i end
  end
end

function B.refresh(selected)
  local previous=B.entries[B.sel]
  selected=selected or (previous and not previous.source and previous.name)
  B.entries,B.ids,B.scan={}, {}, RM.exchange.scan()
  B.pending,B.next_detail={},1
  for _,e in ipairs(RM.share.library()) do
    if e.pending then
      B.pending[#B.pending+1]=e
    elseif e.id then
      B.ids[e.id]=math.max(B.ids[e.id] or 0,e.count)
    end
    B.entries[#B.entries+1]=e
  end
  sort_entries()
  B.sel=math.max(1,math.min(B.sel,#B.entries))
  for i,e in ipairs(B.entries) do
    if e.name==selected then B.sel=i end
  end
end

local function scan_next()
  local pending=B.pending and B.pending[B.next_detail]
  if pending then
    B.next_detail=B.next_detail+1
    local e=RM.share.repair(pending.name)
    pending.pending=nil
    for k,v in pairs(e) do pending[k]=v end
    if e.id then B.ids[e.id]=math.max(B.ids[e.id] or 0,e.count) end
    if not B.pending[B.next_detail] or B.next_detail%64==0 then RM.share.flush() end
    sort_entries(B.entries[B.sel])
    return
  end
  if not B.scan then return end
  local ok,e=pcall(B.scan)
  if not ok or e==nil then
    B.scan=nil
  elseif e and (not B.ids[e.id] or e.count>B.ids[e.id]) then
    B.ids[e.id]=e.count
    B.entries[#B.entries+1]=e
    sort_entries(B.entries[B.sel])
  end
end

function B.open(selected)
  if RM.player.active then return end
  B.is_open = true
  B.message, B.confirm_delete, B.last_click = nil, nil, nil
  B.refresh(selected)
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
  if RM.exchange.job then return end
  if e.source then
    RM.exchange.begin(e.source)
    return
  end
  if e.error then return say("Invalid replay", "bad") end
  local ok,r,why = pcall(RM.store.load,e.name)
  if not ok then return say("Invalid replay","bad") end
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
  if RM.exchange.job then
    if key=="escape" then RM.exchange.cancel() end
    return true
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
  elseif key == "s" then
    B.sort = B.sort % #sorts + 1
    sort_entries(B.entries[B.sel])
  elseif key == "e" then
    local e = B.entries[B.sel]
    if e and not e.source and not e.error then
      RM.exchange.begin({export=e.name})
    end
  elseif key == "o" then
    local dir = love.filesystem.getSaveDirectory() .. "/" .. RM.store.ROOT
    if love.system and love.system.openURL then
      pcall(love.system.openURL, "file://" .. dir)
    end
  elseif key == "delete" then
    local e = B.entries[B.sel]
    if e and not e.source then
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
  if RM.exchange.job then return true end
  local L = layout()
  local right = L.x + L.w - 24 * L.u
  if button == 1 and y >= L.y + 16 * L.u and y <= L.y + 66 * L.u and x <= right and x >= right - 160 * L.u then
    local e = B.entries[B.sel]
    B.on_key(e and e.source and "return" or "e")
  elseif button == 1 and x >= L.x and x <= L.x + L.w and y >= L.y + L.head and y < L.y + L.head + L.rows * L.row then
    local i = B.scroll + math.floor((y - L.y - L.head) / L.row) + 1
    if B.entries[i] then
      if B.sel == i and B.last_click and now() - B.last_click < 0.5 then
        B.last_click = nil
        B.play_selected()
        return true -- Import refreshes and re-sorts the list.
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
local function protected_draw(draw)
  love.graphics.push("all")
  local ok,err=pcall(draw)
  love.graphics.pop()
  if not ok then error(err,0) end
end

function B.draw()
  if B.is_open then
    local g = love.graphics
    protected_draw(function()
      g.origin()
      g.setShader()
      g.setCanvas()
      g.setScissor()
      local L = layout()
      local O = RM.overlay
      if not RM.exchange.job then scan_next() end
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
      O.text(fs, "S   Sort by " .. sorts[B.sort], L.x + 24*u, L.y + 56*u, C.mute, 1)
      local current = B.entries[B.sel]
      if current and not current.error then
        local bx = L.x + L.w - 184*u
        col(C.sel)
        g.rectangle("fill", bx, L.y + 16*u, 160*u, 50*u, 7*u, 7*u)
        O.text(fm, current.source and "Import" or "E  Export", bx + 24*u, L.y + 26*u, C.gold, 1)
      end
      if #B.entries == 0 then
        local lines = { "Drop a replay here" }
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
        local function cell(start, width, text, color)
          O.text(fs, O.fit(fs, text, width*L.w - 10*u), L.x + start*L.w,
            ry + (L.row - fs:getHeight())/2, color or C.text, 1, false)
        end
        if e.pending then
          cell(.02,.94,RM.store.clean_text(e.name),C.mute)
        elseif e.error then
          cell(.02,.94,"Unreadable replay",C.red)
        else
          local function title(s) return (tostring(s or ""):lower():gsub("^%l",string.upper)) end
          local result = title(e.outcome) .. (e.ante and "  A"..e.ante or "")
          if e.outcome == "WON" and tonumber(e.ante) and tonumber(e.ante) > 8 then
            result = "Won, reached ante " .. e.ante
          end
          local score = tonumber(e.best)
          local best = score and (score >= 1e9 and string.format("%.3g",score) or RM.moments.money(score)) or ""
          cell(.02,.13,title(e.deck).." deck")
          cell(.15,.12,title(e.stake).." stake")
          cell(.27,.10,tostring(e.seed or ""),C.gold)
          cell(.37,.19,result,e.outcome=="WON" and C.green or e.outcome=="lost" and C.red or C.mute)
          cell(.56,.23,(e.hand and e.hand.."  " or "")..best)
          cell(.79,.12,RM.store.clean_text(tostring(e.recorded or ""),10),C.mute)
          if e.source then cell(.91,.09,"Import",C.blue) end
        end
      end
      g.setScissor()
      col(C.mute, 0.5)
      g.rectangle("fill", L.x + 16 * u, L.y + L.h - L.foot, L.w - 32 * u, 1)
      O.text(fs, "Enter  Play / import      O  Folder      Delete  Remove      Esc  Close",
        L.x + 24 * u, L.y + L.h - L.foot + 12 * u, C.mute, 1, false)
      local m = B.message
      if m and now() < m.t1 then
        local results=RM.exchange.results
        local last=#results-(RM.exchange.job and 0 or 1)
        if #results>1 or RM.exchange.job then
          for i=last,math.max(1,last-5),-1 do
            local y=L.y+L.h-L.foot-(last-i+1)*28*u
            col(C.panel)
            g.rectangle("fill",L.x+16*u,y,L.w-32*u,28*u)
            local line=i..". "..results[i].text
            O.text(fm,O.fit(fm,line,L.w-48*u),L.x+24*u,y,C.text,1)
          end
        end
        local c = (m.kind == "bad") and C.red or ((m.kind == "warn") and C.gold or C.green)
        O.text(fm, O.fit(fm, m.text, L.w - 48 * u), L.x + 24 * u, L.y + L.h - L.foot + 34 * u, c, 1)
      end
    end)
  end
end

-- a small reminder on the main menu while the list is closed
function B.draw_hint()
  local notice=RM.exchange.notice
  if not (notice and now()<notice.t1) and (B.is_open or RM.player.active or not G or G.STATE ~= G.STATES.MENU) then
    return
  end
  local g = love.graphics
  protected_draw(function()
    g.origin()
    g.setShader()
    g.setCanvas()
    g.setScissor()
    local W, H = g.getDimensions()
    local u = math.max(0.6, H / 1080)
    local f = RM.overlay.font(16 * u)
    local err = B.message and B.message.kind == "bad" and now() < B.message.t1
    RM.overlay.text(f, notice and now()<notice.t1 and notice.text or err and B.message.text or "Replays: F8", 14 * u, RM.player.active and 64 * u or H - 28 * u,
      notice and C.gold or C.mute, notice and 1 or 0.8, true)
  end)
end

return B
