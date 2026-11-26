-- GAME-OVER TICKS (the development log 29.28). end_round runs `calculate_rental` and `calculate_perishable` on every joker
-- BEFORE its game-over branch (state_events.lua:99-110 vs :115): the round that loses the run still pays its rent and counts the
-- perishable tally down. Found by the first lockstep on a fully unlocked profile (UW448BFW: tally 2 in the game, 3 in the engine).
-- Each scenario runs in a fresh LuaJIT process (a game over keeps the event queue busy); the scenario name is the first argument.
--   cwd tools/headless_oracle:  BALATRO_SRC=<.../vendor/balatro_src/> luajit ../lockstep/gen_gameover.lua <scenario>
-- The run is lost by playing ONE card four times against the Small Blind with its requirement set to 2000, the jokers below owned.
-- Row: GO \t scenario \t state \t dollars \t chips \t jokers      (jokers: key:perish_tally|-:debuff:rental;...)
-- The Rust test (engine/tests/gameover_ticks.rs) replays the same scenarios; `regen_gameover.sh` rewrites the fixture.
local D = dofile("driver.lua")
if os.getenv("GO_DT") then -- diagnostic: pump with another frame length (the shipped game runs at ~1/60; the sweep's JB_DT)
  local dt = tonumber(os.getenv("GO_DT"))
  D.pump = function(max_frames)
    local stable, last_chips = 0, nil
    for _ = 1, max_frames or math.floor(600 * 0.1 / dt) do
      local okf, err = pcall(function() G:update(dt) end)
      if not okf then return false, err end
      local blocking = 0
      for _, q in pairs(G.E_MANAGER.queues or {}) do for _, ev in ipairs(q) do if ev.blocking then blocking = blocking + 1 end end end
      local chips = G.GAME and G.GAME.chips or 0
      if blocking == 0 and chips == last_chips then stable = stable + 1; if stable >= math.floor(0.6 / dt) then return true end else stable = 0 end
      last_chips = chips
    end
    return false, "pump frame cap reached without quiescence"
  end
end
local sc = arg and arg[1] or "go_perish"
local function sname()
  for k, v in pairs(G.STATES) do if v == G.STATE then return k end end
  return tostring(G.STATE)
end
local function add(key, flags)
  local card = create_card("Joker", G.jokers, nil, nil, nil, nil, key)
  card:add_to_deck(); G.jokers:emplace(card)
  if flags:find("p") then card:set_perishable(true) end
  if flags:find("r") then card:set_rental(true) end
  if flags:find("1") then card.ability.perish_tally = 1 end
  return card
end
local function jokers()
  local t = {}
  for _, j in ipairs(G.jokers.cards) do
    t[#t + 1] = table.concat({ j.config.center.key, j.ability.perishable and tostring(j.ability.perish_tally) or "-",
      j.debuff and "1" or "0", j.ability.rental and "1" or "0" }, ":")
  end
  return #t > 0 and table.concat(t, ";") or "-"
end
local function num(x) return string.format("%.17g", x) end
local function row()
  print(table.concat({ "GO", sc, sname(), num(G.GAME.dollars), num(G.GAME.chips), jokers() }, "\t"))
end
local function ok(r, e) return r or G.STATE == G.STATES.GAME_OVER end

assert(D.new_run("GOVR0001", {}))
G.blind_select_opts = D.H.permissive()
if sc == "go_perish" then add("j_joker", "p")
elseif sc == "go_perish_last" then add("j_joker", "p1")
elseif sc == "go_rental" then add("j_joker", "r")
elseif sc == "go_rental_perish_two" then add("j_joker", "rp"); add("j_greedy_joker", "r"); add("j_lusty_joker", "p")
elseif sc == "go_plain" then add("j_joker", "")
elseif sc == "go_bones_saved" or sc == "go_bones_lost" then add("j_mr_bones", ""); add("j_joker", "rp")
else error("unknown scenario " .. sc) end
assert(D.pump())
assert(D.select_blind())
G.GAME.blind.chips = 2000 -- unbeatable with four single cards; the 25% line of Mr. Bones is 500
for i = 1, 4 do
  if i == 4 and sc == "go_bones_saved" then G.GAME.chips = 600 end -- 600 >= 25% of 2000: Mr. Bones saves the run
  assert(ok(D.play({ 1 })))
end
row()
