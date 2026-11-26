-- Two jobs around the player's profile:
--   1. capture / apply the part of it that decides which cards a shop can offer (which jokers and vouchers are
--      unlocked, which tag-requirement cards are discovered), so a replay sees the shops of the run it shows;
--   2. protect the profile while a replay plays: nothing the replayed run does (unlocks, discoveries, career stats,
--      the saved run, the settings) may reach the player's save files.
local RM = ...
local M = {}

local function sorted_keys(t)
  local ks = {}
  for k in pairs(t) do
    ks[#ks + 1] = k
  end
  table.sort(ks)
  return ks
end

-- Tags whose appearance depends on a card being discovered: tag.requires = a center key
local function tag_requirements()
  local req = {}
  for _, t in pairs(G.P_TAGS or {}) do
    if type(t.requires) == "string" then
      req[t.requires] = true
    end
  end
  return req
end

-- What decides the shop pools in the player's profile right now
function M.capture()
  local off = {}
  for k, c in pairs(G.P_CENTERS) do
    if (c.set == "Joker" or c.set == "Voucher") and c.unlocked == false then
      off[#off + 1] = k
    end
  end
  table.sort(off)
  local disc = RM.json.obj({})
  for k in pairs(tag_requirements()) do
    local c = G.P_CENTERS[k]
    disc[k] = (c and c.discovered) and true or false
  end
  return { unlocked_off = off, tag_discovered = disc }
end

-- Make the pools what the recording saw. p = header.profile of a replay: unlocked_off / tag_discovered (version 3), or
-- unlock_mode = "fresh" | "full" (this project's version 2 replays)
function M.apply(p)
  if not p then
    return false
  end
  local off, disc
  if p.unlocked_off then
    off, disc = p.unlocked_off, p.tag_discovered or {}
  elseif p.unlock_mode == "fresh" then
    local fresh = RM.fresh_profile
    off, disc = fresh.unlocked_off, fresh.tag_discovered
  elseif p.unlock_mode == "full" then
    off, disc = {}, nil
  else
    return false
  end
  local is_off = {}
  for _, k in ipairs(off) do
    is_off[k] = true
  end
  for k, c in pairs(G.P_CENTERS) do
    if c.set == "Joker" or c.set == "Voucher" then
      c.unlocked = not is_off[k]
    end
  end
  for k in pairs(tag_requirements()) do
    local c = G.P_CENTERS[k]
    if c then
      if disc then
        c.discovered = disc[k] and true or false
      else
        c.discovered = true
      end
    end
  end
  return true
end

-- ---------------------------------------------------------------- protection while a replay plays
local guard = nil

local function copy_flags(tab)
  local out = {}
  for k, v in pairs(tab or {}) do
    out[k] = { v.unlocked, v.discovered, v.alerted }
  end
  return out
end

local function put_flags(tab, saved)
  for k, f in pairs(saved) do
    local v = tab[k]
    if v then
      v.unlocked, v.discovered, v.alerted = f[1], f[2], f[3]
    end
  end
end

function M.guard_active()
  return guard ~= nil
end

function M.guard_begin()
  if guard then
    return
  end
  local slot = G.SETTINGS and G.SETTINGS.profile
  guard = {
    slot = slot,
    profile = (slot and G.PROFILES and G.PROFILES[slot]) and copy_table(G.PROFILES[slot]) or nil,
    centers = copy_flags(G.P_CENTERS), blinds = copy_flags(G.P_BLINDS), tags = copy_flags(G.P_TAGS),
    seals = copy_flags(G.P_SEALS),
    no_saving = G.F_NO_SAVING, no_ach = G.F_NO_ACHIEVEMENTS,
    gamespeed = G.SETTINGS and G.SETTINGS.GAMESPEED, fps_cap = G.FPS_CAP,
  }
  -- the game's own switches: no run saving (the player's continue-run file stays as it is), no achievements
  G.F_NO_SAVING = true
  G.F_NO_ACHIEVEMENTS = true
  -- the files the profile lives in are never written while the replay plays
  guard.o_save_progress = Game.save_progress
  guard.o_save_settings = Game.save_settings
  guard.o_remove_save = remove_save
  Game.save_progress = function() end
  Game.save_settings = function(self)
    guard.o_save_settings(self)
    -- the settings file must not keep the replay's game speed
    local c = {}
    for k, v in pairs(G.SETTINGS) do
      c[k] = v
    end
    c.GAMESPEED = guard.gamespeed
    G.ARGS.save_settings = c
  end
  _G.remove_save = function() end
end

function M.guard_end()
  if not guard then
    return
  end
  local g = guard
  guard = nil
  Game.save_progress = g.o_save_progress
  Game.save_settings = g.o_save_settings
  _G.remove_save = g.o_remove_save
  G.F_NO_SAVING = g.no_saving
  G.F_NO_ACHIEVEMENTS = g.no_ach
  if g.slot and g.profile and G.PROFILES then
    G.PROFILES[g.slot] = g.profile
  end
  put_flags(G.P_CENTERS, g.centers)
  put_flags(G.P_BLINDS, g.blinds)
  put_flags(G.P_TAGS, g.tags)
  put_flags(G.P_SEALS, g.seals)
  if G.SETTINGS then
    G.SETTINGS.GAMESPEED = g.gamespeed
  end
  G.FPS_CAP = g.fps_cap
end

function M.original_gamespeed()
  return guard and guard.gamespeed or (G.SETTINGS and G.SETTINGS.GAMESPEED)
end

M.sorted_keys = sorted_keys

return M
