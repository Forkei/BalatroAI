-- Smoke test of the mod as the game loads it: main.lua with a stand-in for Steamodded and for LÖVE, then keys through
-- the installed love.* hooks: F8 opens the list, Enter plays the replay, Space / Right / Left / End drive it, the
-- overlay and the list are drawn every few frames (with a fake graphics module that only checks the calls are valid).
--   cd tools/headless_oracle && BALATRO_SRC=../../vendor/balatro_src/ luajit ../../replay_mod/dev/t_main.lua BASE
local MODDIR = (os.getenv("REPLAY_MOD") or "../../replay_mod")
local Env = dofile(MODDIR .. "/dev/headless_env.lua")
local base = arg[1]
local MODROOT = Env.MOD
local D, H = Env.D, Env.H

-- ---- stand-ins -----------------------------------------------------------------------------------------------
local fs = Env.fs_for(base)
Env.clock = 0
local drawn = { rect = 0, print = 0, errors = 0 }
local function fake_font(px)
  return {
    getWidth = function(_, t) return #tostring(t) * px * 0.5 end,
    getHeight = function() return px end,
    setFilter = function() end,
  }
end
local gfx = setmetatable({
  getDimensions = function() return 1920, 1080 end,
  newFont = function(_, px) return fake_font(px or 12) end,
  getCanvas = function() return nil end,
  print = function() drawn.print = drawn.print + 1 end,
  rectangle = function() drawn.rect = drawn.rect + 1 end,
}, { __index = function() return function() end end })
love.graphics = gfx
love.filesystem = {
  getInfo = function(p) return fs.exists(p) and {} or nil end,
  read = function(p) return fs.read(p) end,
  write = function(p, d) return fs.write(p, d) end,
  createDirectory = function(p) return fs.mkdir(p) end,
  remove = function(p) fs.remove(p) return true end,
  getDirectoryItems = function(p) return fs.list(p) end,
  getSaveDirectory = function() return base end,
}
love.data = { compress = function(_, _, s) return s end, decompress = function(_, _, s) return s end }
love.timer = { getTime = function() return Env.clock end, getFPS = function() return 60 end }
love.keyboard = { setKeyRepeat = function() end }
love.mouse = { getPosition = function() return 10, 10 end }
love.system = { openURL = function() end }
local frames_game = 0
love.update = function(dt)
  G:update(dt)
  frames_game = frames_game + 1
end
love.draw = function() end
love.keypressed = function() end
love.mousepressed = function() end
love.mousereleased = function() end
love.mousemoved = function() end
love.quit = function() end
Controller = Controller -- (the harness' stub class)
function Controller:L_cursor_press() end
function Controller:queue_R_cursor_press() end
Controller.button_press_update = function() end
_G.sendInfoMessage = function(m, l) if os.getenv("VERBOSE") then print("[" .. tostring(l) .. "] " .. tostring(m)) end end
_G.create_toggle = function() return {} end
_G.UIBox_button = function() return {} end

local mod = { config = { record = true }, path = MODROOT }
SMODS = {
  current_mod = mod,
  load_file = function(p)
    local f, err = loadfile(MODROOT .. p)
    return f, err
  end,
}
G.UIT = G.UIT or { ROOT = 1, R = 2, T = 3 }

-- the vanilla headless game: pack states / locks / menu as in the other tests
local MOD_HOST_TEST = true
local chunk = assert(loadfile(MODROOT .. "main.lua"))
chunk()
local RM = BalatroReplay
RM.fp.state_alias = { TAROT_PACK = "SMODS_BOOSTER_OPENED", PLANET_PACK = "SMODS_BOOSTER_OPENED",
  SPECTRAL_PACK = "SMODS_BOOSTER_OPENED", STANDARD_PACK = "SMODS_BOOSTER_OPENED", BUFFOON_PACK = "SMODS_BOOSTER_OPENED" }
RM.fp.locked_override = false
RM.host.headless = true
RM.host.start_run = function(proto, stake, seed)
  G.OVERLAY_MENU = nil
  G.SETTINGS.paused = false
  Env.clear_stale()
  G.E_MANAGER:clear_queue()
  local ok, err = D.new_run(seed, { stake = stake, deck = proto.key })
  Env.clear_stale()
  return ok, err
end
RM.host.go_to_menu = function() G:delete_run() G.STATE = G.STATES.MENU G.STATE_COMPLETE = false end
RM.host.after_call = function(method) Env.after_call(method) end
Env.RM = RM

local fails = 0
local function check(cond, what)
  print((cond and "ok   " or "FAIL ") .. what)
  if not cond then fails = fails + 1 end
end
local function frame(n)
  for _ = 1, (n or 1) do
    Env.clock = Env.clock + 0.1
    love.update(0.1)
    love.draw()
  end
end

G.STATE = G.STATES.MENU
-- the player's profile: what the replay must leave as it found it
local function profile_state()
  local t = {}
  for k, c in pairs(G.P_CENTERS) do t[#t + 1] = k .. ":" .. tostring(c.unlocked) .. tostring(c.discovered) .. tostring(c.alerted) end
  for k, c in pairs(G.P_TAGS) do t[#t + 1] = k .. ":" .. tostring(c.discovered) end
  table.sort(t)
  local prof = G.PROFILES[G.SETTINGS.profile]
  t[#t + 1] = "career=" .. tostring(prof.career_stats and prof.career_stats.c_rounds)
  t[#t + 1] = "speed=" .. tostring(G.SETTINGS.GAMESPEED) .. " fps=" .. tostring(G.FPS_CAP) .. " nosave=" .. tostring(G.F_NO_SAVING)
  return table.concat(t, ";")
end
G.PROFILES[G.SETTINGS.profile].career_stats = { c_rounds = 5 }
G.P_CENTERS.j_blueprint.unlocked = true  -- this player has unlocked Blueprint; the replay (a fresh profile) must not keep it away
local before = profile_state()
frame(2)
check(RM.recorder.installed, "the recorder wrapped the game's button functions")
check(BALATRO_REPLAY_HOOKED == true, "the love hooks are installed")

-- what a recording keeps of the profile, and what applying it does
do
  local cap = RM.profile.capture()
  G.P_CENTERS.j_blueprint.unlocked = false
  local cap_locked = RM.profile.capture()
  G.P_CENTERS.j_blueprint.unlocked = true
  local cap_open = RM.profile.capture()
  check(#cap_open.unlocked_off == #cap_locked.unlocked_off - 1, "the profile capture lists the locked jokers and vouchers (" .. #cap_locked.unlocked_off .. " locked)")
  RM.profile.apply(cap_locked)
  check(G.P_CENTERS.j_blueprint.unlocked == false, "applying a recorded profile locks what was locked")
  RM.profile.apply(cap_open)
  check(G.P_CENTERS.j_blueprint.unlocked == true, "...and unlocks what was open")
  RM.profile.apply({ unlock_mode = "fresh" })
  check(G.P_CENTERS.j_blueprint.unlocked == false, "this project's 'fresh' profile locks the same cards as a new game profile")
  G.P_CENTERS.j_blueprint.unlocked = true
end

-- the list
love.keypressed("f8")
check(RM.browser.is_open, "F8 opens the replay list")
frame(3)
check(#RM.browser.entries >= 1, "the list shows " .. #RM.browser.entries .. " replay(s)")
love.keypressed("down")
love.keypressed("up")
love.keypressed("return")
check(RM.player.active, "Enter starts the replay")
check(not RM.browser.is_open, "the list closes")
local P = RM.player
local n = 0
while not P.ready and n < 400 do frame(1) n = n + 1 end
check(P.ready, "the player is ready (the run is on its first position)")
check(RM.overlay.S.active and RM.overlay.S.total == P.N, "the overlay is on with " .. P.N .. " moves")
-- it plays (starts in playing mode); pause with Space
frame(20)
check(P.pos > 0, "it plays by itself (move " .. P.pos .. ")")
love.keypressed("space")
n = 0
while P.mode ~= "paused" and n < 200 do frame(1) n = n + 1 end
check(P.mode == "paused", "Space pauses")
local at = P.pos
love.keypressed("right")
n = 0
while P.pos == at and n < 400 do frame(1) n = n + 1 end
frame(10)
check(P.pos == at + 1, "Right steps one move (" .. at .. " -> " .. P.pos .. ")")
love.keypressed("left")
n = 0
while P.pos ~= at and n < 600 do frame(1) n = n + 1 end
frame(10)
check(P.pos == at, "Left steps back one move")
-- view only: what a click would have done is blocked, what a viewer may use is not
do
  local function press(target)
    local ctl = { cursor_down = { target = target }, button_registry = {} }
    Controller.L_cursor_press(ctl, 5, 5)
    return ctl.cursor_down.target
  end
  local on_hand = { is = function(_, c) return c == Card end, area = G.hand }
  local on_deck = { is = function(_, c) return c == Card end, area = G.deck }
  check(press(on_hand) == G.ROOM, "view only: a click on a hand card does nothing")
  check(press(on_deck) == on_deck, "view only: the deck can still be opened")
  check(press({ config = { button = "play_cards_from_highlighted" } }) == G.ROOM, "view only: the Play button does nothing")
  check(press({ config = { button = "buy_from_shop" } }) == G.ROOM, "view only: Buy does nothing")
  local opts = { config = { button = "options" } }
  check(press(opts) == opts, "view only: Options can still be opened")
  local pad_clicked = false
  local ctl = { button_registry = { x = { { click = false } } }, locks = {} }
  Controller.button_press_update(ctl, "x", 0.016)
  check(ctl.button_registry.x[1].click == false, "view only: a game pad's action button does not click")
  local blocked0 = RM.overlay.stat.blocked or 0
  Controller.queue_R_cursor_press({}, 1, 1)
  check((RM.overlay.stat.blocked or 0) == blocked0 + 1, "view only: a right click is dropped")
end
love.keypressed("up")
frame(5)
check(G.P_CENTERS.j_blueprint.unlocked == false, "while the replay plays, the shop pools are those of its recording (Blueprint locked)")
check(G.F_NO_SAVING == true, "while the replay plays, the game does not save the run")
check(P.speed_idx > 3, "Up speeds up")
love.keypressed("end")
n = 0
while P.pos ~= P.N and n < 3000 do frame(1) n = n + 1 end
frame(10)
check(P.pos == P.N and P.mode == "ended", "End jumps to the end of the run")
check(P.resyncs == 0, "no resync on the way")
love.keypressed("escape")
n = 0
while P.active and n < 400 do frame(1) n = n + 1 end
check(not P.active, "Esc leaves the replay")
frame(5)
check(RM.browser.is_open, "the list is back")
check(profile_state() == before, "the player's profile, unlocks, game speed and frame cap are exactly as before the replay")
check(drawn.rect > 100 and drawn.print > 50, "the overlay and the list were drawn (" .. drawn.rect .. " rectangles, " .. drawn.print .. " texts)")
check(RM.err == nil, "no error caught by the hooks" .. (RM.err and (": " .. RM.err) or ""))
print(fails == 0 and "ALL OK" or (fails .. " FAILED"))
os.exit(fails == 0 and 0 or 1)
