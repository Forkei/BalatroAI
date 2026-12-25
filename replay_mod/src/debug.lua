-- Developer readout, OFF by default. When the file BalatroReplays/_debug exists, the mod writes its state a few times a
-- second to BalatroReplays/_state.json (what is on screen, the player's position, mode and counters, the last events,
-- the recorder). Meant for automated tests that read it from outside. Nothing is written when the file is absent.
local RM = ...
local D = {}

local FLAG, OUT = "BalatroReplays/_debug", "BalatroReplays/_state.json"
D.on = false
D.every = 6 -- frames between two writes

local function state_name()
  if not (G and G.STATES) then
    return nil
  end
  for k, v in pairs(G.STATES) do
    if v == G.STATE then
      return k
    end
  end
end

local function tail(t, n)
  local out = {}
  for i = math.max(1, #t - n + 1), #t do
    out[#out + 1] = t[i]
  end
  return out
end

function D.snapshot()
  local P, B, O, R = RM.player, RM.browser, RM.overlay, RM.recorder
  local S = O.S or {}
  local ev = {}
  for _, e in ipairs(tail(P.events or {}, 14)) do
    local d = e[3]
    if type(d) == "table" then
      local c = {}
      for k, v in pairs(d) do
        if type(v) ~= "table" then
          c[k] = v
        end
      end
      d = c
    end
    ev[#ev + 1] = { t = e[1], what = e[2], d = d }
  end
  local f = {}
  pcall(function()
    local x = RM.fp.compute(P.fpv or 4)
    f = { fp = x.fp, state = x.state, pending = x.pending, locked = x.locked, overlay_open = x.overlay_open, main = x.main }
  end)
  local rec = R.cur
  return {
    version = RM.VERSION, t = RM.host.now(), frames = RM.frames, err = RM.err, g_state = state_name(),
    profile = G.SETTINGS and G.SETTINGS.profile, screenwipe = G.screenwipe ~= nil,
    hand_usage = (function() local t = {} local u = G.PROFILES and G.PROFILES[G.SETTINGS.profile] and G.PROFILES[G.SETTINGS.profile].hand_usage for k, v in pairs(u or {}) do t[tostring(k)] = v.count end return t end)(), gamespeed = G.SETTINGS and G.SETTINGS.GAMESPEED,
    browser = { open = B.is_open, sel = B.sel, n = #B.entries, names = (function() local t = {} for i, e in ipairs(B.entries) do t[i] = e.name end return t end)(), message = B.message and B.message.text },
    player = {
      active = P.active, ready = P.ready, mode = P.mode, pos = P.pos, N = P.N, busy = P.busy, speed_idx = P.speed_idx,
      resyncs = P.resyncs, restores = P.restores, mismatch = P.mismatch, failed = P.failed, leaving = P.leaving ~= nil,
      name = P.r and P.r._name, n_seeks = #(P.seek_log or {}), near_matches = P.near_matches, resync_log = P.resync_log, t_start = P.t_start, ev_n = P.ev_n, seeks = tail(P.seek_log or {}, 6), events = ev, log = tail(P.log_lines or {}, 12),
      guard = RM.profile.guard_active(), dropped_saves = RM.profile.dropped(),
    },
    overlay = { active = S.active, visible = S.visible, help = S.help, mode = S.mode, pos = S.pos,
      toast = O.toast and O.toast.text, keys = O.stat and O.stat.keys },
    recorder = { on = R.enabled, installed = R.installed, errors = R.errors,
      cur = rec and { name = rec.r and rec.r._name, moves = rec.r and rec.r.moves and #rec.r.moves } or nil },
    fp = f,
  }
end

-- Screenshot of the game's own frame (works with the window hidden): create the file BalatroReplays/_shot; the next
-- frame is written to BalatroReplays/_shot.png and the file is removed.
function D.after_draw()
  if D.on and RM.host.fs.exists("BalatroReplays/_shot") then
    RM.host.fs.remove("BalatroReplays/_shot")
    love.graphics.captureScreenshot(function(img)
      local data = img:encode("png")
      love.filesystem.write("BalatroReplays/_shot.png", data)
    end)
  end
end

function D.tick()
  local fr = RM.frames
  if fr % 30 == 0 then
    D.on = RM.host.fs.exists(FLAG)
  end
  if not D.on or fr % D.every ~= 0 then
    return
  end
  local ok, s = pcall(D.snapshot)
  if ok then
    local ok2, txt = pcall(RM.json.encode, s)
    if ok2 then
      RM.host.fs.write(OUT, txt)
    end
  end
end

return D
