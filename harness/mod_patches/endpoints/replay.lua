-- src/lua/endpoints/replay.lua
--
-- BalatroAI replay viewer: the controller (harness/replay_view.py) talks to the in-game overlay through this one
-- endpoint. All logic lives in src/lua/replay_view.lua (BB_REPLAY), which can be reloaded at run time (op "reload").
--   set    {state}            merge overlay state (active, visible, mode, speed, pos, total, cur, tl, toast ...)
--   poll   {}                 drain the command queue the key / mouse hooks filled
--   fp     {}                 fingerprint of the current game position
--   inject {key | mouse}      push the same LOVE events a key press / mouse click produces (test path)
--   speed  {gamespeed, fps_cap, animation_fps}
--   close_overlays {}         close the game's own menu overlay (deck view, run info) and clear card highlights
--   info   {}                 window size, overlay state, counters, last draw error
--   reload {}                 re-execute replay_view.lua without restarting the game

---@type Endpoint
return {

  name = "replay",

  description = "Replay viewer overlay: state, command queue, position fingerprint, test input, game speed",

  schema = {
    op = { type = "string", required = true, description = "Operation" },
    state = { type = "table", required = false, description = "Overlay state to merge (op set)" },
    key = { type = "string", required = false, description = "LOVE key name to inject (op inject)" },
    mouse = { type = "table", required = false, description = "Mouse event to inject: {x,y,type,button}" },
    gamespeed = { type = "number", required = false, description = "G.SETTINGS.GAMESPEED" },
    fps_cap = { type = "number", required = false, description = "G.FPS_CAP (0 = uncapped)" },
    animation_fps = { type = "number", required = false, description = "G.ANIMATION_FPS" },
  },

  requires_state = nil,

  execute = function(args, send_response)
    if not BB_REPLAY then
      send_response({ message = "replay_view.lua not loaded", name = BB_ERROR_NAMES.INTERNAL_ERROR })
      return
    end
    local ok, res = pcall(BB_REPLAY.endpoint, args)
    if not ok then
      send_response({ message = "replay: " .. tostring(res), name = BB_ERROR_NAMES.INTERNAL_ERROR })
      return
    end
    send_response(res)
  end,
}
