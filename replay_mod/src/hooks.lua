-- Installs the mod into the running game: the per-frame work (player, recorder), drawing, keys and mouse, and the
-- "view only" protection while a replay plays. Installed once; the wrappers only dispatch into RM, so nothing here
-- changes how the game plays when no replay is on screen.
local RM = ...
local H = {}

function H.install()
  if rawget(_G, "BALATRO_REPLAY_HOOKED") then
    return false
  end
  BALATRO_REPLAY_HOOKED = true
  local O = {
    draw = love.draw, update = love.update, kp = love.keypressed, ms = love.mousepressed, mr = love.mousereleased,
    mm = love.mousemoved, wheel = love.wheelmoved, quit = love.quit, getpos = love.mouse.getPosition,
    lpress = Controller and Controller.L_cursor_press, rpress = Controller and Controller.queue_R_cursor_press,
    bpress = Controller and Controller.button_press_update,
  }
  H.orig = O
  local previous_drop = love.filedropped
  love.filedropped = function(file)
    local filename = file:getFilename():lower()
    if filename:match("%.zip$") or filename:match("%.json$") then
      RM.exchange.drop(file, filename:match("%.zip$") ~= nil)
    elseif previous_drop then
      return previous_drop(file)
    end
  end

  local function guard(what, fn)
    local ok, err = pcall(fn)
    if not ok then
      RM.err = what .. ": " .. tostring(err)
      RM.host.log("ERROR " .. RM.err)
    end
  end

  -- ---------------------------------------------------------------- frame
  local o_update = O.update
  love.update = function(dt)
    o_update(dt)
    guard("frame", function()
      RM.frame(dt)
    end)
  end

  -- ---------------------------------------------------------------- drawing
  local o_draw = O.draw
  love.draw = function(...)
    local R = RM.overlay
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
    guard("draw", function()
      R.draw()
      RM.browser.draw()
      RM.browser.draw_hint()
      RM.debug.after_draw()
    end)
  end

  -- the game reads the mouse from love.mouse.getPosition: give it the position in ITS coordinates
  local o_getpos = O.getpos
  love.mouse.getPosition = function()
    local x, y = o_getpos()
    local ok, ux, uy = pcall(function()
      return RM.overlay.unmap(x, y)
    end)
    if ok then
      return ux, uy
    end
    return x, y
  end

  -- ---------------------------------------------------------------- view only
  if Controller and O.lpress then
    Controller.L_cursor_press = function(self, x, y)
      O.lpress(self, x, y)
      guard("press", function()
        local R = RM.overlay
        if R.view_only_on() then
          local t = self.cursor_down and self.cursor_down.target
          if t and t ~= G.ROOM and not R.press_allowed(t) then
            self.cursor_down.target = G.ROOM
            R.blocked_note()
          end
        end
      end)
    end
    Controller.queue_R_cursor_press = function(self, x, y)
      if RM.overlay.view_only_on() then
        RM.overlay.blocked_note()
        return
      end
      return O.rpress(self, x, y)
    end
  end
  -- a game pad's action buttons click the registered buttons (Play, Discard ...) without a cursor
  if Controller and O.bpress then
    Controller.button_press_update = function(self, button, dt)
      local R = RM.overlay
      if R.view_only_on() and not G.OVERLAY_MENU and self.button_registry and self.button_registry[button]
        and self.button_registry[button][1] then
        R.blocked_note()
        return
      end
      return O.bpress(self, button, dt)
    end
  end

  -- ---------------------------------------------------------------- keys and mouse
  local o_kp = O.kp
  love.keypressed = function(key, sc, rep)
    local used = false
    guard("key", function()
      if RM.browser.is_open then
        used = RM.browser.on_key(key)
      elseif key == "f8" and not RM.player.active and G and G.STATE == G.STATES.MENU then
        RM.browser.open()
        used = true
      else
        used = RM.overlay.on_key(key, rep)
      end
    end)
    if used then
      return
    end
    return o_kp(key, sc, rep)
  end

  local o_ms = O.ms
  love.mousepressed = function(x, y, button, touch)
    local used = false
    guard("mouse", function()
      used = RM.browser.on_mousepressed(x, y, button) or RM.overlay.on_mousepressed(x, y, button)
    end)
    if used then
      return
    end
    local ux, uy = RM.overlay.unmap(x, y)
    return o_ms(ux, uy, button, touch)
  end

  local o_mr = O.mr
  love.mousereleased = function(x, y, button)
    local used = false
    guard("mouse", function()
      used = RM.browser.is_open or RM.overlay.on_mousereleased(x, y, button)
    end)
    if used then
      return
    end
    local ux, uy = RM.overlay.unmap(x, y)
    return o_mr(ux, uy, button)
  end

  local o_mm = O.mm
  love.mousemoved = function(x, y, dx, dy, istouch)
    guard("mouse", function()
      RM.overlay.on_mousemoved(x, y)
    end)
    if RM.browser.is_open then
      return
    end
    return o_mm(x, y, dx, dy, istouch)
  end

  local o_wheel = O.wheel
  love.wheelmoved = function(dx, dy)
    local used = false
    guard("wheel", function()
      used = RM.browser.on_wheel(dx, dy)
    end)
    if used then
      return
    end
    if o_wheel then
      return o_wheel(dx, dy)
    end
  end

  -- ---------------------------------------------------------------- leaving the game
  local o_quit = O.quit
  love.quit = function(...)
    guard("quit", function()
      RM.recorder.finish("abandoned")
      if RM.player.active then
        RM.profile.guard_end() -- (the player's profile and settings are never left in the replay's state)
      end
    end)
    if o_quit then
      return o_quit(...)
    end
  end
  return true
end

return H
