-- Headless oracle harness: boots the REAL game code under standalone LuaJIT
-- with stubs only for rendering/input classes. Mirrors main.lua's require
-- order (main.lua:2-29). Game logic — misc_functions, game.lua, globals,
-- state/common events, card, cardarea, blind, back, tag — is 100% verbatim.
--
-- Usage: local H = dofile("harness.lua"); H.boot()

local M = {}

local ROOT = (os.getenv("BALATRO_SRC") or "../../vendor/balatro_src/"):gsub("\\", "/")
if ROOT:sub(-1) ~= "/" then ROOT = ROOT .. "/" end

----------------------------------------------------------------------------
-- Permissive table: missing keys materialize nested permissive tables;
-- callable. Lets UI object graphs "just work" without real classes.
----------------------------------------------------------------------------
local permissive_mt
local function permissive()
  return setmetatable({}, permissive_mt)
end
local function num_side(a, b)
  if type(a) == 'number' then return a end
  if type(b) == 'number' then return b end
  return 0
end
permissive_mt = {
  __index = function(tbl, k)
    if k == nil then return nil end
    local v = permissive()
    rawset(tbl, k, v)
    return v
  end,
  __call = function()
    return permissive()
  end,
  -- UI code does arithmetic/concat on layout values; absorb it.
  __add = num_side,
  __sub = num_side,
  __mul = num_side,
  __div = num_side,
  __mod = num_side,
  __pow = num_side,
  __unm = function() return 0 end,
  __concat = function(a, b)
    if type(a) == 'string' or type(a) == 'number' then return tostring(a) end
    if type(b) == 'string' or type(b) == 'number' then return tostring(b) end
    return ''
  end,
  __lt = function() return false end,
  __le = function() return false end,
  __tostring = function() return 'permissive' end,
}
M.permissive = permissive

----------------------------------------------------------------------------
-- love stub
----------------------------------------------------------------------------
love = {
  graphics = permissive(),
  filesystem = {
    getInfo = function() return nil end,
    read = function() return nil end,
    remove = function() end,
    append = function() end,
    write = function() end,
    createDirectory = function() end,
    getDirectoryItems = function() return {} end,
    getSaveDirectory = function() return "." end,
  },
  timer = { getTime = function() return 0 end, getFPS = function() return 60 end, step = function() end },
  system = { getOS = function() return "Windows" end, openURL = function() end,
    getPowerInfo = function() return "unknown" end },
  thread = {
    getChannel = function() return { push = function() end, pop = function() end, demand = function() end } end,
    newThread = function() return { start = function() end } end,
  },
  window = permissive(),
  joystick = { getJoysticks = function() return {} end, loadGamepadMappings = function() end },
  audio = permissive(),
  math = permissive(),
  mouse = permissive(),
  keyboard = permissive(),
  event = permissive(),
  image = permissive(),
  font = permissive(),
}

----------------------------------------------------------------------------
-- Loader
----------------------------------------------------------------------------
local function load_file(rel)
  local path = ROOT .. rel .. ".lua"
  local f = assert(io.open(path, "r"), "missing source file " .. path)
  local src = f:read("*a")
  f:close()
  local chunk, err = loadstring(src, "@" .. rel)
  if not chunk then error("parse error in " .. rel .. ": " .. tostring(err)) end
  local ok, run_err = pcall(chunk)
  if not ok then error("runtime error loading " .. rel .. ": " .. tostring(run_err)) end
end
M.load_file = load_file

-- Extract source between two anchors (start inclusive, stop exclusive) and
-- load it — pulls individual verbatim functions out of files we otherwise skip.
function M.load_region(rel, start_anchor, stop_anchor)
  local path = ROOT .. rel
  local f = assert(io.open(path, "r"), "missing source file " .. path)
  local src = f:read("*a")
  f:close()
  local s = assert(src:find(start_anchor, 1, true), start_anchor .. " not found in " .. rel)
  local e = assert(src:find(stop_anchor, 1, true), stop_anchor .. " not found in " .. rel)
  assert(s < e, "bad anchor order for " .. rel)
  local chunk = assert(loadstring(src:sub(s, e - 1), "@" .. rel .. ":" .. start_anchor))
  return chunk()
end

----------------------------------------------------------------------------
-- Boot
----------------------------------------------------------------------------
function M.boot()
  -- game.lua:2471 prints 'LONG DT' every frame when driven with big dt.
  local raw_print = print
  print = function(a, ...)
    if type(a) == 'string' and a:find('^LONG DT') then return end
    raw_print(a, ...)
  end

  load_file("engine/object")
  require("bit")
  load_file("engine/string_packer")

  -- Input/controller: stub class with permissive instances.
  Controller = Object:extend()
  function Controller:init() end
  local controller_stub = permissive()

  load_file("back")
  load_file("tag")
  load_file("engine/event") -- real EventManager + Event

  -- Node/Moveable: try the real ones — they only need G tables at init time.
  G = permissive()
  G.ID = 0
  load_file("engine/node")
  load_file("engine/moveable")

  -- Sprites and text are pure rendering: stub as permissive-instance classes.
  local function stub_class()
    return setmetatable({}, {
      __call = function() return permissive() end,
      __index = function() return function() return permissive() end end,
    })
  end
  Sprite = stub_class()
  AnimatedSprite = stub_class()
  DynaText = stub_class()
  UIBox = stub_class()
  UIElement = stub_class()
  Particles = stub_class()
  Card_Character = stub_class()

  load_file("functions/misc_functions")
  load_file("game")
  load_file("globals")
  -- engine/ui and functions/UI_definitions are skipped (pure UI); noop the
  -- entry points other files call at runtime.
  load_file("functions/state_events")
  load_file("functions/common_events")
  load_file("functions/button_callbacks")
  load_file("card")
  load_file("cardarea")
  load_file("blind")
  load_file("challenges")

  -- Runtime noops for UI/persistence functions invoked from game logic.
  -- NOTE: ease_dollars / ease_chips / ease_round / ease_ante are NOT noop'd:
  -- they mutate G.GAME state (money, chip display state, round counters)
  -- and the real implementations from common_events.lua must run.
  local noops = {
    'play_sound', 'attention_text', 'update_hand_text',
    'ease_colour', 'ease_background_colour',
    'ease_background_colour_blind', 'card_eval_status_text', 'juice_card',
    'juice_card_until', 'highlight_card', 'check_for_unlock',
    'check_and_set_high_score', 'inc_career_stat', 'set_hand_usage',
    'set_joker_usage', 'set_consumeable_usage', 'set_voucher_usage',
    'set_deck_usage', 'set_spectral_usage', 'discover_card', 'unlock_card',
    -- NOTE: reset_idol_card / reset_mail_rank / reset_ancient_card /
    -- reset_castle_card are REAL game logic (seeded draws at start_run and
    -- every end_round; The Idol / Mail-In Rebate / Ancient Joker / Castle
    -- read the results) — they must NOT be noop'd.
    'save_run', 'save_with_action', 'remove_save', 'set_screentype',
    'alert_no_space', 'set_profile_progress',
    'set_discover_tallies', 'set_alerts', 'notify_alert', 'delay',
    'send_score', 'send_name', 'set_joker_win', 'set_joker_loss',
    'set_deck_win', 'set_deck_loss', 'set_challenge_unlock',
    'convert_save_to_meta', 'init_localization', 'boot_timer',
    'timer_checkpoint', 'play_area_status_text', 'get_front_spriteinfo',
    'get_stake_sprite', 'unlock_notify', 'update_canvas_juice',
    'modulate_sound',
  }
  -- The game's own versions stay reachable as M.real[name] (loaded from the user's copy of the game, never stored here),
  -- for the scenarios that need one of them back (for example the run-state half of set_consumeable_usage).
  M.real = M.real or {}
  for _, name in ipairs(noops) do
    M.real[name] = _G[name]
    _G[name] = function() end
  end
  -- card_eval_status_text is display-only EXCEPT for one dispatch at its end:
  -- `extra.playing_cards_created` reaches playing_card_joker_effects, which is
  -- real logic (DNA's copy notifies Hologram through it). Keep that dispatch,
  -- drop the UI.
  _G.card_eval_status_text = function(_card, _eval_type, _amt, _percent, _dir, extra)
    local created = extra and extra.playing_cards_created
    if created then playing_card_joker_effects(created) end
  end
  -- localize: display-only. Shape-aware: description queries return a table
  -- of "lines"; name/text queries return a string.
  localize = function(args)
    if type(args) == 'table' then
      if args.type == 'raw_descriptions' or args.type == 'descriptions'
        or args.type == 'tutorial' or args.type == 'quips' then
        return { '' }
      end
      return 'loc'
    end
    return tostring(args)
  end

  -- Targeted _G fallback: pure-UI constructor families from the skipped
  -- engine/ui.lua + functions/UI_definitions.lua resolve to permissive
  -- factories. Everything else stays strict (nil) so logic bugs surface.
  local UI_PREFIXES = { '^create_UIBox', '^create_tabs', '^create_option_cycle',
    '^create_toggle', '^create_slider', '^create_text_input', '^create_keyboard_input',
    '^create_badge', '^create_popup', '^set_screen_positions', '^create_transition',
    '^UIBox_' }
  setmetatable(_G, {
    __index = function(_, k)
      if type(k) == 'string' then
        for _, pat in ipairs(UI_PREFIXES) do
          if k:find(pat) then
            local fn = function() return permissive() end
            rawset(_G, k, fn)
            return fn
          end
        end
      end
      return nil
    end,
  })

  -- The booster-pack UIDEFs (create_UIBox_arcana_pack & friends,
  -- UI_definitions.lua:1629-1900) carry ONE piece of real logic each: they
  -- create the G.pack_cards CardArea sized from G.GAME.pack_size that
  -- Card:open's content events emplace into (card.lua:1786-1794). Without
  -- it the permissive fallback swallows the contents. Re-expressed here (the
  -- surrounding UI table is dropped).
  local function pack_cards_area(w_mult)
    local size = G.GAME.pack_size
    local area_w = size * G.CARD_W * (w_mult or 1)
    local opts = { card_limit = size, type = 'consumeable', highlight_limit = 1 }
    G.pack_cards = CardArea(G.ROOM.T.x + 9 + G.hand.T.x, G.hand.T.y, area_w, 1.05 * G.CARD_H, opts)
    return permissive()
  end
  rawset(_G, 'create_UIBox_arcana_pack', function() return pack_cards_area() end)
  rawset(_G, 'create_UIBox_spectral_pack', function() return pack_cards_area() end)
  rawset(_G, 'create_UIBox_standard_pack', function() return pack_cards_area(1.1) end)
  rawset(_G, 'create_UIBox_buffoon_pack', function() return pack_cards_area(1.1) end)
  rawset(_G, 'create_UIBox_celestial_pack', function() return pack_cards_area() end)

  -- create_card_for_shop (UI_definitions.lua:742-800) is real shop-item
  -- generation logic that happens to live in the UI file — load it verbatim.
  M.load_region("functions/UI_definitions.lua", "function create_card_for_shop",
    "function create_shop_card_ui")
  rawset(_G, 'create_shop_card_ui', function() end)

  -- add_tag: real-logic core of UI_definitions.lua:1252-1272 (UI dropped).
  rawset(_G, 'add_tag', function(_tag)
    for i = 1, #G.GAME.tags do
      G.GAME.tags[i]:apply_to_run({ type = 'tag_add', tag = _tag })
    end
    G.GAME.tags[#G.GAME.tags + 1] = _tag
    _tag.HUD_tag = permissive()
  end)

  -- create_UIBox_blind_select carries REAL logic the game depends on:
  -- computing blind_on_deck and stamping its state 'Select'
  -- (the on-deck blind), PLUS per-blind-choice logic from
  -- create_UIBox_blind_choice: the 'orbital' stream draws (one per
  -- Small/Big/Boss per ante; the Orbital tag reads these) and the blind_ante
  -- initialisation. The rest is UI. These few lines are re-expressed here
  -- rather than copied; the scenarios in tools/review24 check them against
  -- the real game.
  -- NOTE: _poker_hands is built via pairs(G.GAME.hands) — hash iteration
  -- order. Standalone LuaJIT's hash layout for this table DIFFERS from the
  -- LuaJIT bundled in the shipped LOVE binary; the certification ground
  -- truth is the shipped game's order, captured live from Steam Balatro
  -- v1.0.1o via a logging lovely patch (harness certdiag, 2026-07-17), so
  -- the iteration below uses that order explicitly. Keep in sync with
  -- engine/src/scoring.rs HANDS_PAIRS_ORDER.
  rawset(_G, 'SHIPPED_HANDS_PAIRS_ORDER', {
    'Flush House', 'Full House', 'Flush', 'Pair', 'High Card',
    'Straight Flush', 'Straight', 'Two Pair', 'Flush Five',
    'Five of a Kind', 'Three of a Kind', 'Four of a Kind',
  })
  rawset(_G, 'draw_orbital_choices', function()
    -- One 'orbital' stream draw per blind of the ante (Small, Big, Boss) when it has none yet; the Orbital tag reads them.
    local ante = G.GAME.round_resets.ante
    G.GAME.orbital_choices = G.GAME.orbital_choices or {}
    G.GAME.orbital_choices[ante] = G.GAME.orbital_choices[ante] or {}
    for _, kind in ipairs({ 'Small', 'Big', 'Boss' }) do
      if not G.GAME.orbital_choices[ante][kind] then
        local visible = {}
        for _, name in ipairs(SHIPPED_HANDS_PAIRS_ORDER) do
          if G.GAME.hands[name].visible then visible[#visible + 1] = name end
        end
        G.GAME.orbital_choices[ante][kind] = pseudorandom_element(visible, pseudoseed('orbital'))
      end
    end
  end)
  rawset(_G, 'create_UIBox_blind_select', function()
    -- The blind on deck is the first of Small / Big / Boss that is not yet Defeated, Skipped or Hidden, and it is
    -- stamped 'Select'.
    local states = G.GAME.round_resets.blind_states
    local function passed(kind) return states[kind] == 'Defeated' or states[kind] == 'Skipped' or states[kind] == 'Hide' end
    local on_deck = 'Boss'
    if not passed('Small') then on_deck = 'Small' elseif not passed('Big') then on_deck = 'Big' end
    G.GAME.blind_on_deck = on_deck
    states[on_deck] = 'Select'
    draw_orbital_choices()
    G.GAME.round_resets.blind_ante = G.GAME.round_resets.blind_ante or G.GAME.round_resets.ante
    return permissive()
  end)

  return M
end

----------------------------------------------------------------------------
-- Game-state bring-up (mirrors Game:start_up + start_run essentials).
----------------------------------------------------------------------------
function M.new_game()
  -- set_globals already ran: globals.lua:522 does `G = Game()` and
  -- Game:init calls self:set_globals(). Re-running it would wipe the
  -- G.FUNCS entries the later-loaded callback files registered.
  G.CONTROLLER = permissive()
  G.SETTINGS.paused = false
  G.SETTINGS.GAMESPEED = 1000
  G.SETTINGS.profile = G.SETTINGS.profile or 1
  G.SETTINGS.tutorial_complete = true
  G.SETTINGS.tutorial_progress = nil
  -- Profile stat tables read directly by sticker/usage helpers.
  local prof = G.PROFILES[G.SETTINGS.profile]
  if type(prof) ~= 'table' then prof = {}; G.PROFILES[G.SETTINGS.profile] = prof end
  prof.joker_usage = prof.joker_usage or {}
  prof.consumeable_usage = prof.consumeable_usage or {}
  prof.voucher_usage = prof.voucher_usage or {}
  prof.hand_usage = prof.hand_usage or {}
  prof.deck_usage = prof.deck_usage or {}
  prof.career_stats = prof.career_stats or {}
  prof.high_scores = prof.high_scores or {}
  prof.challenge_progress = prof.challenge_progress or { completed = {}, unlocked = {} }
  G.ASSET_ATLAS = permissive()
  G.ANIMATION_ATLAS = permissive()
  G.SHADERS = permissive()
  love.resize = function() end
  G.E_MANAGER = EventManager() -- real (engine/event.lua); pump via M.pump()
  G.SPEEDFACTOR = 1
  -- Metrics/HTTP thread: pop must return nil (no responses), push swallows.
  G.HTTP_MANAGER = {
    out_channel = { pop = function() return nil end, push = function() end },
    in_channel = { pop = function() return nil end, push = function() end },
  }
  G.SAVE_MANAGER = {
    channel = { push = function() end, pop = function() return nil end },
  }
  G.SOUND_MANAGER = {
    channel = { push = function() end, pop = function() return nil end },
  }
  -- UI-side G.FUNCS entries defined in the skipped UI files.
  for _, name in ipairs({ 'blind_chip_UI_scale', 'tutorial_controller' }) do
    if rawget(G.FUNCS or {}, name) == nil then G.FUNCS[name] = function() end end
  end
  -- UI boxes normally created by UI_definitions side effects.
  G.blind_prompt_box = permissive()
  G.UIDEF = permissive()
  G.hand_text_area = permissive()
  -- G.UIDEF.shop() carries real logic: it creates the three shop CardAreas
  -- (re-expressed here, without the sprites and UI).
  G.UIDEF.shop = function()
    local function shop_area(width_in_cards, height_in_cards, opts)
      return CardArea(G.hand.T.x + 0, G.hand.T.y + G.ROOM.T.y + 9,
        width_in_cards * G.CARD_W, height_in_cards * G.CARD_H, opts)
    end
    G.shop_jokers = shop_area(G.GAME.shop.joker_max * 1.02, 1.05,
      { card_limit = G.GAME.shop.joker_max, type = 'shop', highlight_limit = 1 })
    G.shop_vouchers = shop_area(2.1, 1.05, { card_limit = 1, type = 'shop', highlight_limit = 1 })
    G.shop_booster = shop_area(2.4, 1.15,
      { card_limit = 2, type = 'shop', highlight_limit = 1, card_w = 1.27 * G.CARD_W })
    G.SHOP_SIGN = permissive()
    return permissive()
  end
  G:init_item_prototypes()
  -- The main menu normally creates the first game object
  -- (Game:main_menu → prep_stage(..., true)); start_run reads it at
  -- game.lua:2037 before replacing it.
  G.GAME = G:init_game_object()
  return G
end

----------------------------------------------------------------------------
-- start_run essentials (mirrors Game:start_run for a fresh seeded run,
-- minus UI). The deck build follows the game's run start semantics, through
-- the real card_from_control.
----------------------------------------------------------------------------
function M.start_run(seed, back_key)
  back_key = back_key or 'b_red'
  G.GAME = G:init_game_object()
  G.GAME.pseudorandom = { seed = seed, hashed_seed = pseudohash(seed) }

  G.GAME.selected_back = Back(G.P_CENTERS[back_key])
  G.GAME.viewed_back = G.GAME.selected_back

  G.playing_cards = {}
  G.deck = CardArea(0, 0, 2, 3, { card_limit = 52, type = 'deck' })
  G.hand = CardArea(0, 0, 2, 3, { card_limit = 8, type = 'hand' })
  G.play = CardArea(0, 0, 2, 3, { card_limit = 5, type = 'play' })
  G.jokers = CardArea(0, 0, 2, 3, { card_limit = 5, type = 'joker' })
  G.consumeables = CardArea(0, 0, 2, 3, { card_limit = 2, type = 'joker' })
  G.discard = CardArea(0, 0, 2, 3, { card_limit = 1e9, type = 'discard' })

  -- game.lua:2306-2321: round_resets from defaults + back application.
  G.GAME.stake = 1
  G.GAME.starting_params = get_starting_params()
  G.GAME.selected_back:apply_to_run()

  -- game.lua:2338-2373: build card_protos and create the deck.
  local card_protos = {}
  local params = G.GAME.starting_params
  for key in pairs(G.P_CARDS) do
    if params.erratic_suits_and_ranks then
      local _
      _, key = pseudorandom_element(G.P_CARDS, pseudoseed('erratic'))
    end
    local rank, suit = key:sub(3, 3), key:sub(1, 1)
    local face = rank == 'K' or rank == 'Q' or rank == 'J'
    if not (params.no_faces and face) then card_protos[#card_protos + 1] = { s = suit, r = rank } end
  end
  table.sort(card_protos, function(a, b) return a.s .. a.r < b.s .. b.r end)
  for _, v in ipairs(card_protos) do
    card_from_control(v)
  end
  G.GAME.starting_deck_size = #G.playing_cards

  -- game.lua:2381-2383.
  G.GAME.current_round.discards_left = G.GAME.round_resets.discards
  G.GAME.current_round.hands_left = G.GAME.round_resets.hands
  G.deck:shuffle()

  return G
end

return M
