-- Replay Viewer (a Steamodded mod): records your runs and plays recorded runs back inside the game.
-- Entry point: loads the modules, connects them to the game and installs the hooks. Everything the mod does to the game
-- goes through the game's own functions; no game file is shipped (see README.md).
local mod = SMODS.current_mod
local RM = {}
BalatroReplay = RM
RM.VERSION = "0.3.0"
RM.mod = mod

-- ---------------------------------------------------------------- the host: the game's files, clock and log
local lfs = love.filesystem
RM.host = {
  now = function()
    return love.timer.getTime()
  end,
  log = function(msg)
    sendInfoMessage(tostring(msg), "REPLAY")
  end,
  compress = function(s)
    return love.data.compress("string", "deflate", s, 1)
  end,
  decompress = function(s)
    local ok, out = pcall(love.data.decompress, "string", "deflate", s)
    return ok and out or nil
  end,
  fs = {
    read = function(p)
      if not lfs.getInfo(p) then
        return nil
      end
      return lfs.read(p)
    end,
    write = function(p, data)
      return lfs.write(p, data) and true or false
    end,
    exists = function(p)
      return lfs.getInfo(p) ~= nil
    end,
    mkdir = function(p)
      return lfs.createDirectory(p)
    end,
    remove = function(p)
      return lfs.remove(p)
    end,
    list = function(p)
      return lfs.getDirectoryItems(p)
    end,
  },
}

-- ---------------------------------------------------------------- modules
for _, name in ipairs({ "json", "fp", "moments", "store", "profile", "moves", "archive", "share", "exchange", "overlay", "player", "recorder", "browser", "debug", "hooks" }) do
  local chunk, err = SMODS.load_file("src/" .. name .. ".lua")
  if not chunk then
    error("Replay Viewer: " .. tostring(err))
  end
  RM[name] = chunk(RM)
end
RM.fresh_profile = assert(SMODS.load_file("src/fresh_profile.lua"))()

-- ---------------------------------------------------------------- settings
function RM.config()
  return mod.config or {}
end

-- ---------------------------------------------------------------- play a replay
-- Returns true, or a sentence saying why not.
function RM.start_replay(r)
  if RM.player.active then
    return "a replay is already playing"
  end
  if not (G and G.STATE == G.STATES.MENU) then
    return "start replays from the main menu"
  end
  -- the game's own screen wipe (it plays when a run is left or started) must be over: starting a run while the last wipe
  -- is still being taken down makes the game itself crash (button_callbacks.lua, G.screenwipe is nil)
  if G.screenwipe or RM.player.leaving then
    return "the game is still changing screens: try again in a second"
  end
  -- the Python viewer in harness/ (it runs through balatrobot) draws and reads keys too: never both at once
  if rawget(_G, "BB_REPLAY") and type(BB_REPLAY.S) == "table" and BB_REPLAY.S.active then
    return "another replay viewer is active (balatrobot's replay viewer): close it first"
  end
  local h = r.header or {}
  local why = RM.moves.playback_error(r)
  if why then return why end
  local notes = {}
  local g = h.game or {}
  if g.balatro and tostring(g.balatro) ~= tostring(G.VERSION) and not tostring(G.VERSION):find(tostring(g.balatro), 1, true) then
    notes[#notes + 1] = "recorded on game version " .. tostring(g.balatro)
  end
  -- other mods than the recording had change the shops and the cards
  if g.mods then
    local mine, theirs, diff = {}, {}, {}
    local function id(entry)
      return tostring(entry):match("^(%S+)")
    end
    local skip = { balatroreplay = true, balatrobot = true, lovely = true }
    for _, m in ipairs(RM.recorder.mods_list()) do
      mine[id(m)] = true
    end
    for _, m in ipairs(g.mods) do
      theirs[id(m)] = true
    end
    for k in pairs(mine) do
      if not theirs[k] and not skip[k] then
        diff[#diff + 1] = "+" .. k
      end
    end
    for k in pairs(theirs) do
      if not mine[k] and not skip[k] then
        diff[#diff + 1] = "-" .. k
      end
    end
    if #diff > 0 then
      table.sort(diff)
      notes[#notes + 1] = "mods differ from the recording (" .. table.concat(diff, " ") .. "), the shops may too"
    end
  end
  RM.player.on_leave = function(failed)
    RM.browser.open()
    if failed then
      RM.browser.say("The replay stopped: " .. tostring(failed), "bad")
    end
  end
  local ok, why = RM.player.start(r, {})
  if not ok then
    return why
  end
  if #notes > 0 then
    RM.overlay.say("Note: " .. table.concat(notes, "; "), 6, "warn")
  end
  return true
end

-- ---------------------------------------------------------------- one frame (called from love.update)
RM.frames = 0
function RM.frame(dt)
  RM.frames = RM.frames + 1
  RM.exchange.update()
  if not RM.recorder.installed and RM.frames % 30 == 1 then
    RM.recorder.install()
  end
  RM.recorder.enabled = RM.config().record ~= false
  RM.recorder.tick(dt)
  RM.player.tick()
  RM.debug.tick()
end

-- ---------------------------------------------------------------- settings screen (Mods > Replay Viewer > Config)
G.FUNCS.rplay_open_browser = function()
  G.FUNCS.exit_overlay_menu()
  RM.browser.open()
end

mod.config_tab = function()
  local ok, def = pcall(function()
    local nodes = {
      create_toggle({ label = "Record my runs (they appear in the replay list)", ref_table = mod.config, ref_value = "record" }),
      {
        n = G.UIT.R, config = { align = "cm", padding = 0.05 },
        nodes = { { n = G.UIT.T, config = { text = "Replays are saved in the game's save folder, under " .. RM.store.ROOT, scale = 0.32, colour = G.C.UI.TEXT_LIGHT } } },
      },
      {
        n = G.UIT.R, config = { align = "cm", padding = 0.05 },
        nodes = { { n = G.UIT.T, config = { text = "Open the replay list from the main menu with F8", scale = 0.32, colour = G.C.UI.TEXT_LIGHT } } },
      },
      UIBox_button({ label = { "Open the replay list" }, button = "rplay_open_browser", minw = 5, scale = 0.45, colour = G.C.BLUE }),
    }
    return { n = G.UIT.ROOT, config = { r = 0.1, align = "cm", padding = 0.1, colour = G.C.CLEAR, minw = 8, minh = 3 }, nodes = nodes }
  end)
  if ok then
    return def
  end
  return { n = G.UIT.ROOT, config = { align = "cm", padding = 0.2, colour = G.C.CLEAR },
    nodes = { { n = G.UIT.T, config = { text = "Replay Viewer: press F8 on the main menu for the replay list.", scale = 0.4, colour = G.C.UI.TEXT_LIGHT } } } }
end

-- ---------------------------------------------------------------- go
RM.hooks.install()
RM.recorder.install() -- (again from RM.frame until the game's button functions exist)
sendInfoMessage("Replay Viewer " .. RM.VERSION .. " loaded", "REPLAY")
