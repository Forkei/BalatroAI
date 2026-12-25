-- Test environment: the REAL game code (tools/headless_oracle, vanilla Balatro 1.0.1o under standalone LuaJIT with UI
-- stubs) with the mod's modules loaded on top and a host that uses plain files and a virtual clock.
--
-- Run from the headless oracle folder (its driver.lua loads harness.lua by a relative path):
--   cd tools/headless_oracle && BALATRO_SRC=../../vendor/balatro_src/ luajit ../../replay_mod/dev/<test>.lua ...
local Env = {}

local MOD = (os.getenv("REPLAY_MOD") or "../../replay_mod"):gsub("\\", "/")
if MOD:sub(-1) ~= "/" then
  MOD = MOD .. "/"
end
Env.MOD = MOD

local D = dofile("driver.lua")
local H = D.H
Env.D, Env.H = D, H

-- the real save_run (the harness stubs it): misc_functions.lua, verbatim
H.load_region("functions/misc_functions.lua", "function save_run", "function remove_save")
-- (load_region returns the chunk's value; the function got defined globally by the chunk)
-- permissive stub of the input controller (but `is` must be nil: Game:delete_run() tests every field of G with it)
G.CONTROLLER = setmetatable({ locked = false }, {
  __index = function(t, k)
    if k == "is" then
      return nil
    end
    local v = H.permissive()
    rawset(t, k, v)
    return v
  end,
})
-- snapshots written by the real (Steamodded) game lack the field the vanilla card area code wants (card_limit)
do
  local o_load = CardArea.load
  function CardArea:load(t)
    o_load(self, t)
    local c = self.config
    if c.card_limit == nil and c.card_limits then
      c.card_limit = c.card_limits.total_slots or c.card_limits.base
    end
    c.temp_limit = c.temp_limit or c.card_limit
  end
end

-- Game:delete_run() nils every field of G whose `.is` is truthy (the permissive stubs): put the stubs back afterwards
do
  local o_delete = Game.delete_run
  function Game:delete_run()
    local keep = { UIDEF = G.UIDEF, blind_prompt_box = G.blind_prompt_box, hand_text_area = G.hand_text_area,
      CONTROLLER = G.CONTROLLER, SOUND_MANAGER = G.SOUND_MANAGER, SAVE_MANAGER = G.SAVE_MANAGER, HTTP_MANAGER = G.HTTP_MANAGER,
      ASSET_ATLAS = G.ASSET_ATLAS, ANIMATION_ATLAS = G.ANIMATION_ATLAS, SHADERS = G.SHADERS }
    o_delete(self)
    for k, v in pairs(keep) do
      G[k] = v
    end
  end
end
G.PROFILES[G.SETTINGS.profile].high_scores.current_streak = { amt = 0 } -- (an unseeded run that is lost resets it)
G.STATE = G.STATES.MENU
G.F_NO_SAVING = false
G.FILE_HANDLER = {}

-- consumeable usage: the harness noops it; put the game's own back (kept by the harness as H.real)
_G.set_consumeable_usage = H.real.set_consumeable_usage

-- ---------------------------------------------------------------- files
local IS_WIN = package.config:sub(1, 1) == "\\"
local function native(p)
  if IS_WIN then
    return (p:gsub("/", "\\"))
  end
  return p
end
Env.native = native

local function shell_q(p)
  return '"' .. native(p) .. '"'
end

local function fs_for(base)
  base = base:gsub("\\", "/")
  if base:sub(-1) ~= "/" then
    base = base .. "/"
  end
  local fs = { base = base }
  function fs.read(p)
    local f = io.open(base .. p, "rb")
    if not f then
      return nil
    end
    local s = f:read("*a")
    f:close()
    return s
  end
  function fs.write(p, data)
    local f = io.open(base .. p, "wb")
    if not f then
      return false
    end
    f:write(data)
    f:close()
    return true
  end
  function fs.exists(p)
    local f = io.open(base .. p, "rb")
    if f then
      f:close()
      return true
    end
    return false
  end
  function fs.mkdir(p)
    if IS_WIN then
      os.execute("mkdir " .. shell_q(base .. p) .. " >nul 2>nul")
    else
      os.execute("mkdir -p " .. shell_q(base .. p) .. " 2>/dev/null")
    end
    return true
  end
  function fs.remove(p)
    os.remove(base .. p)
  end
  function fs.list(p)
    local out = {}
    local h = io.popen((IS_WIN and ("dir /b " .. shell_q(base .. p) .. " 2>nul") or ("ls -1 " .. shell_q(base .. p) .. " 2>/dev/null")))
    if h then
      for line in h:lines() do
        out[#out + 1] = line
      end
      h:close()
    end
    return out
  end
  return fs
end
Env.fs_for = fs_for

-- ---------------------------------------------------------------- the mod
function Env.load_mod(base_dir, opts)
  opts = opts or {}
  local RM = { MOD = MOD }
  Env.RM = RM
  Env.clock = 0
  RM.host = {
    headless = true,
    now = function()
      return Env.clock
    end,
    log = function(msg)
      if opts.verbose then
        print("  [mod] " .. msg)
      end
    end,
    fs = fs_for(base_dir),
    compress = function(s)
      return s
    end,
    decompress = function(s)
      return s
    end,
    start_run = function(proto, stake, seed)
      G.OVERLAY_MENU = nil
      G.SETTINGS.paused = false
      Env.clear_stale() -- (the real Game:delete_run takes every card area of the old run down and empties the event queue)
      G.E_MANAGER:clear_queue()
      local ok, err = D.new_run(seed, { stake = stake, deck = proto.key })
      Env.clear_stale()
      return ok, err
    end,
    save_run = function()
      save_run()
    end,
    go_to_menu = function() -- (the real one plays a screen wipe that the stubbed UI does not have)
      G:delete_run()
      G.STATE = G.STATES.MENU
      G.STATE_COMPLETE = false
    end,
    -- what the real UI does and the stubbed one does not (see Env.after_call)
    after_call = function(method)
      Env.after_call(method)
    end,
  }
  local function load(name)
    local chunk = assert(loadfile(MOD .. "src/" .. name .. ".lua"))
    local m = chunk(RM)
    RM[name] = m
    return m
  end
  for _, n in ipairs({ "json", "fp", "moments", "store", "profile", "moves", "overlay", "player" }) do
    load(n)
  end
  RM.fresh_profile = dofile(MOD .. "src/fresh_profile.lua")
  -- the headless game has no blind panel with a skip button: a stand-in (the same as human_sim.lua's) so skips play
  RM.moves.skip_element = function(on_deck)
    local t = Tag(G.GAME.round_resets.blind_tags[on_deck], nil, on_deck)
    return { UIBox = { get_UIE_by_ID = function() return { config = { ref_table = t } } end } }
  end
  for _, n in ipairs(opts.extra or {}) do
    load(n)
  end
  -- the vanilla headless game names the pack states differently from the Steamodded game the replays were made with
  RM.fp.state_alias = { TAROT_PACK = "SMODS_BOOSTER_OPENED", PLANET_PACK = "SMODS_BOOSTER_OPENED",
    SPECTRAL_PACK = "SMODS_BOOSTER_OPENED", STANDARD_PACK = "SMODS_BOOSTER_OPENED", BUFFOON_PACK = "SMODS_BOOSTER_OPENED" }
  RM.fp.locked_override = false
  return RM
end

function Env.clear_stale()
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster, G.pack_cards }) do
    if a and a.cards then
      a:remove()
    end
  end
  G.pack_cards = nil
end

-- What the real UI does and the stubbed one does not: take the pack's card area down when the pack is over, take the
-- shop's areas down when the shop is left (tools/headless_oracle/replay_actions.lua does the same). Called after a move
-- (by the player's host hook and by the simulated person).
function Env.after_call(method)
  if method == "next_round" then
    D.pump()
    for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
      if a and a.cards then
        a:remove()
      end
    end
  elseif method == "pack" or method == "buy" then
    D.pump()
    local s = G.STATE
    local in_pack = s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK or s == G.STATES.SPECTRAL_PACK
      or s == G.STATES.STANDARD_PACK or s == G.STATES.BUFFOON_PACK
    if not in_pack and G.pack_cards and G.pack_cards.cards then
      for i = #G.pack_cards.cards, 1, -1 do
        local c = G.pack_cards.cards[i]
        G.pack_cards:remove_card(c)
        c:remove()
      end
      if G.pack_cards.remove then
        G.pack_cards:remove()
      end
      G.pack_cards = nil
    end
  end
end

-- one frame: the game, then the mod's per-frame work
function Env.frame(dt)
  dt = dt or 0.1
  local ok, err = pcall(function()
    G:update(dt)
  end)
  if not ok then
    error("game error: " .. tostring(err), 0)
  end
  Env.clock = Env.clock + dt
  if Env.RM.recorder and Env.RM.recorder.tick then
    Env.RM.recorder.tick(dt)
  end
  Env.RM.player.tick()
end

return Env
