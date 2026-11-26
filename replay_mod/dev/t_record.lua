io.stdout:setvbuf("no")
-- The recorder on the real game code: a simulated person plays runs through the game's own button functions with the
-- recorder installed. Checks that (1) the recorder changes nothing about how the run goes (same run with the recorder
-- off gives the same positions), (2) the recording replays, move for move, to the positions the person saw.
--   cd tools/headless_oracle && BALATRO_SRC=../../vendor/balatro_src/ luajit ../../replay_mod/dev/t_record.lua BASE [runs] [max_actions]
local MODDIR = (os.getenv("REPLAY_MOD") or "../../replay_mod")
local Env = dofile(MODDIR .. "/dev/headless_env.lua")
local Sim = dofile(MODDIR .. "/dev/human_sim.lua")
local base = arg[1]
local runs = tonumber(arg[2] or "3")
local max_actions = tonumber(arg[3] or "150")

if package.config:sub(1, 1) == "\\" then
  os.execute('rmdir /s /q "' .. Env.native(base .. "/BalatroReplays") .. '" >nul 2>nul')
else
  os.execute('rm -rf "' .. base .. '/BalatroReplays"')
end
local RM = Env.load_mod(base, { extra = { "recorder" }, verbose = os.getenv("VERBOSE") ~= nil })
RM.moves.skip_element = Sim.skip_element
local R = RM.recorder
assert(R.install(), "the recorder could not install its wrappers")

local fails = 0
local function check(cond, what)
  print((cond and "ok   " or "FAIL ") .. what)
  if not cond then
    fails = fails + 1
  end
end

local function settled()
  local f = RM.fp.compute(3)
  return f.ok and f.pending == 0 and f.state_complete and not f.locked, f
end

local MAP = { end_shop = "next_round", pick = "pack", skip_pack = "pack", pack = "buy" }

-- Play one run with the simulated person; returns the list of {action, fp, main} after every action
local function play_run(seed, stake, deck, starter)
  Sim.seed(7 + #(seed or "x"))
  G.OVERLAY_MENU = nil
  local proto = G.P_CENTERS[deck]
  if starter then
    starter()
  else
    local ok, err = RM.host.start_run(proto, stake, seed)
    assert(ok ~= false, err)
  end
  local seq = {}
  local n_act, idle = 0, 0
  for _ = 1, 40000 do
    Env.frame(0.1)
    local ok_s, f = settled()
    if f.state == "GAME_OVER" then
      for _ = 1, 20 do
        Env.frame(0.1)
      end
      break
    end
    if ok_s then
      -- a person needs a moment to look at the table before the next click
      for _ = 1, 4 do
        Env.frame(0.1)
      end
    end
    if ok_s and settled() then
      local did = Sim.act(Env.D)
      if did then
        Env.after_call(MAP[did])
        n_act = n_act + 1
        idle = 0
        for _ = 1, 3 do
          Env.frame(0.1)
        end
        local _, f2 = settled()
        local guard = 0
        while not settled() do
          local _, fs_ = settled()
          if fs_.state == "GAME_OVER" then
            break
          end
          Env.frame(0.1)
          guard = guard + 1
          if guard > 3000 then
            print("     (the game never settled after '" .. did .. "': " .. tostring(fs_.main) .. " pending=" .. tostring(fs_.pending) ..
              " complete=" .. tostring(fs_.state_complete) .. "; the simulated person gives up this run)")
            return seq
          end
        end
        for _ = 1, 4 do
          Env.frame(0.1)
        end
        local _, f3 = settled()
        seq[#seq + 1] = { did, f3.fp, f3.main, RM.fp.compute(3, true).full }
        if n_act >= max_actions then
          break
        end
      else
        idle = idle + 1
        if idle > 400 then
          break
        end
      end
    end
  end
  return seq
end

local total_moves, total_ok = 0, 0

local function replay_and_check(name, label, n_actions)
  local r, why = RM.store.load(name)
  check(r ~= nil, label .. ": the replay can be read back" .. tostring(why or ""))
  if not r then
    return
  end
  local kinds = {}
  for _, mv in ipairs(r.moves) do
    kinds[mv.kind] = (kinds[mv.kind] or 0) + 1
  end
  local ks = {}
  for k, v in pairs(kinds) do
    ks[#ks + 1] = k .. "=" .. v
  end
  table.sort(ks)
  local nsnap = 0
  for _ in pairs(r.snapshots) do
    nsnap = nsnap + 1
  end
  print(string.format("     %d moves (%d actions of the person), %d snapshots, %d key moments, starts from %s; %s", #r.moves, n_actions,
    nsnap, #r.moments, (r.start or {}).from or "?", table.concat(ks, " ")))
  local P = RM.player
  assert(P.start(r, { speed_idx = 7 }))
  local frames = 0
  while P.active and frames < 300000 do
    Env.frame(0.1)
    frames = frames + 1
    if P.ready and P.mode == "ended" and not P.quit then
      P.request_quit()
    end
  end
  Env.frame(0.1)
  local ok_n, bad_n = 0, 0
  for _, e in ipairs(P.events) do
    if e[2] == "move" then
      if e[3].ok then
        ok_n = ok_n + 1
      else
        bad_n = bad_n + 1
      end
    end
  end
  total_moves, total_ok = total_moves + #r.moves, total_ok + ok_n
  check(ok_n == #r.moves and bad_n == 0 and not P.failed,
    string.format("%s replays: %d / %d moves reach the recorded fingerprint, %d resyncs%s", label, ok_n, #r.moves, P.resyncs,
      P.failed and (", FAILED: " .. P.failed) or ""))
  if bad_n > 0 or P.failed then
    for j = math.max(1, #P.log_lines - 3), #P.log_lines do
      print("     log: " .. P.log_lines[j])
    end
  end
end

for i = 1, runs do
  local seed = string.format("REC%05d", 100 + i)
  local deck = ({ "b_red", "b_black", "b_blue" })[(i - 1) % 3 + 1]
  local stake = ({ 1, 3, 8 })[(i - 1) % 3 + 1]
  -- A: without the recorder
  R.enabled = false
  local a = play_run(seed, stake, deck)
  check(R.cur == nil, string.format("run %d (%s %s stake %d): recorder off records nothing", i, seed, deck, stake))
  -- B: with it
  R.enabled = true
  local b = play_run(seed, stake, deck)
  R.finish("abandoned")
  local same = (#a == #b)
  local first
  for k = 1, math.min(#a, #b) do
    if a[k][1] ~= b[k][1] or a[k][2] ~= b[k][2] then
      same = false
      first = first or k
    end
  end
  if first then
    print("     A: " .. tostring(a[first][1]) .. " " .. tostring(a[first][3]))
    print("     B: " .. tostring(b[first][1]) .. " " .. tostring(b[first][3]))
    local la, lb = {}, {}
    for l in a[first][4]:gmatch("[^\n]+") do la[#la + 1] = l end
    for l in b[first][4]:gmatch("[^\n]+") do lb[#lb + 1] = l end
    for i = 1, math.max(#la, #lb) do
      if la[i] ~= lb[i] then print("     A| " .. tostring(la[i])); print("     B| " .. tostring(lb[i])) end
    end
  end
  check(same, string.format("run %d: the same %d actions give the same positions with the recorder on and off%s", i, #a,
    first and (" (first difference at action " .. first .. ")") or ""))
  local name = R.last_saved
  check(name ~= nil, "run " .. i .. ": a replay was written: " .. tostring(name))
  if name then
    replay_and_check(name, "run " .. i, #b)
  end
end

-- an UNSEEDED run (the game picks the seed) and a run CONTINUED from a saved position (starts from a snapshot)
do
  R.enabled = true
  R.last_saved = nil
  local b = play_run(nil, 2, "b_red")
  local seed_used = G.GAME.pseudorandom.seed
  R.finish("abandoned")
  check(R.last_saved ~= nil, "unseeded run: a replay was written (the game's own seed was " .. tostring(seed_used) .. ")")
  if R.last_saved then
    local r = RM.store.load(R.last_saved)
    check(r.header.seed == seed_used, "unseeded run: the replay carries the seed the game chose")
    replay_and_check(R.last_saved, "unseeded run", #b)
  end
  -- continue: take a position of a running game, load it the way the Continue button does
  R.last_saved = nil
  RM.host.start_run(G.P_CENTERS.b_blue, 1, "CONT0001")
  for _ = 1, 5 do Env.frame(0.1) end
  local text = RM.moves.snapshot_text()
  local b2 = play_run(nil, 1, "b_blue", function()
    G.OVERLAY_MENU = nil
    local ok = RM.moves.load_snapshot_text(text)
    assert(ok, "could not load the saved position")
  end)
  R.finish("abandoned")
  check(R.last_saved ~= nil, "continued run: a replay was written")
  if R.last_saved then
    local r = RM.store.load(R.last_saved)
    check((r.start or {}).from == "snapshot", "continued run: the replay starts from its first snapshot")
    replay_and_check(R.last_saved, "continued run", #b2)
  end
end
-- a run recorded on a profile with EVERYTHING unlocked plays back exactly on a profile with nothing unlocked
do
  R.enabled = true
  R.last_saved = nil
  RM.profile.apply({ unlock_mode = "full" })
  local b = play_run("PROF0001", 1, "b_red")
  R.finish("abandoned")
  RM.profile.apply({ unlock_mode = "fresh" })
  check(R.last_saved ~= nil, "profile test: a run on a fully unlocked profile was recorded")
  if R.last_saved then
    local r = RM.store.load(R.last_saved)
    check(#r.header.profile.unlocked_off == 0, "the recording says: nothing was locked")
    replay_and_check(R.last_saved, "fully unlocked run replayed on a fresh profile", #b)
    check(G.P_CENTERS.j_blueprint.unlocked == false, "...and the fresh profile is back afterwards")
  end
end
print(string.format("%d of %d recorded moves replayed to identical fingerprints", total_ok, total_moves))
print(fails == 0 and "ALL OK" or (fails .. " FAILED"))
os.exit(fails == 0 and 0 or 1)
