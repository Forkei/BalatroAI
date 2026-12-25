-- The replay player: loads a replay folder, puts the game on its run, replays the recorded moves one by one through the
-- game's own functions (moves.lua), checks the fingerprint of the position before and after every move and heals
-- itself from the snapshots when the game differs. A Lua port of this project's Python controller (replay_view.py);
-- it runs as one coroutine that the host resumes once per frame (P.tick), so nothing blocks the game.
local RM = ...
local P = {}

local SPEEDS = { 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0 }
local DEFAULT_SPEED_IDX = 3 -- x1.5 (1-based)
P.SPEEDS = SPEEDS

local function now()
  return RM.host.now()
end

local function speed_label(level)
  return "x" .. string.format("%g", level)
end

local Y = coroutine.yield -- one frame

-- ---------------------------------------------------------------- state
P.active = false
P.co = nil
P.log_lines = {}
P.events = {}

local function log(msg)
  P.log_lines[#P.log_lines + 1] = msg
  if #P.log_lines > 200 then
    table.remove(P.log_lines, 1)
  end
  RM.host.log(msg)
end
P.log = log

P.ev_n = 0
local function ev(what, detail)
  P.ev_n = P.ev_n + 1
  P.events[#P.events + 1] = { now(), what, detail }
  if #P.events > 2000 then
    table.remove(P.events, 1)
  end
end

local function fpc()
  return RM.fp.compute(P.fpv)
end

-- ---------------------------------------------------------------- waiting
local function pump_commands(defer)
  local cmds = RM.overlay.poll()
  for _, c in ipairs(cmds) do
    P.deferred[#P.deferred + 1] = c
  end
  local keep = {}
  while #P.deferred > 0 do
    local c = table.remove(P.deferred, 1)
    if defer and c.cmd ~= "toggle_pause" and c.cmd ~= "speed" and c.cmd ~= "quit" then
      keep[#keep + 1] = c
    else
      P.handle(c)
    end
  end
  P.deferred = keep
end

local function wait(seconds)
  local t_end = now() + seconds
  while now() < t_end do
    pump_commands(true)
    Y()
  end
end
P.wait = wait

-- Wait until no blocking event is pending, the state is complete, the controller is free and the fingerprint has been
-- the same for stable_s seconds. Returns the last fingerprint (unsettled = true if the timeout hit).
local function settle(min_wait, timeout, stable_s)
  local t0 = now()
  local last, since, f = nil, nil, {}
  while now() - t0 < timeout do
    f = fpc()
    if f.state == "GAME_OVER" then
      f.unsettled = false
      wait(0.4)
      return f
    end
    local ok = f.ok and f.pending == 0 and f.state_complete and not f.locked
    if ok and f.fp == last then
      since = since or now()
    else
      since = nil
    end
    last = ok and f.fp or nil
    if since and now() - since >= (stable_s or 0.12) and now() - t0 >= min_wait then
      f.unsettled = false
      return f
    end
    pump_commands(true)
    Y()
  end
  f.unsettled = true
  return f
end
P.settle = settle

local function wait_for(cond, timeout)
  local t0 = now()
  while now() - t0 < timeout do
    if cond() then
      return true
    end
    pump_commands(true)
    Y()
  end
  return false
end

-- ---------------------------------------------------------------- speed
local function set_speed(gs, uncapped)
  if G.SETTINGS then
    G.SETTINGS.GAMESPEED = gs
  end
  if uncapped then
    G.FPS_CAP = nil
  else
    G.FPS_CAP = P.orig and P.orig.fps_cap or G.FPS_CAP
  end
end

local function pace_level()
  return SPEEDS[P.speed_idx]
end

local function pace_apply(force, uncapped, level)
  local gs = level or pace_level()
  local key = tostring(gs) .. (uncapped and "u" or "")
  if force or P.pace_applied ~= key then
    set_speed(gs, uncapped or gs >= 8)
    P.pace_applied = key
  end
end

local function announce_s()
  local l = pace_level()
  return l < 8 and math.min(2.0, 1.1 / l) or 0.0
end

local function after_s()
  local l = pace_level()
  return l < 8 and math.min(1.5, 0.8 / l) or 0.0
end

-- ---------------------------------------------------------------- overlay
local function cur_payload(k)
  local h = P.r.header
  if k <= 0 then
    local deck = tostring(h.deck or "?"):lower():gsub("^%l", string.upper)
    local stake = tostring(h.stake or "?"):lower():gsub("^%l", string.upper)
    return { n = 0, words = string.format("The run starts: seed %s, %s deck, %s stake", tostring(h.seed), deck, stake),
      value = P.moves[1] and P.moves[1].value or nil }
  end
  local mv = P.moves[k]
  local words = mv.words .. ((mv.result and mv.result ~= "") and ("   =   " .. mv.result) or "")
  if P.caption then
    words = P.caption
  end
  return { n = k, words = words, value = mv.value }
end

local function push(toast, kind, ttl, extra)
  local st = { active = true, mode = P.mode, speed = speed_label(pace_level()), pos = P.pos, total = P.N,
    cur = cur_payload(P.pos) }
  for k, v in pairs(extra or {}) do
    st[k] = v
  end
  if toast then
    st.toast = { text = toast, kind = kind or "info", ttl = ttl or 2.5 }
  end
  RM.overlay.set(st)
end

local function set_mode(mode, toast, kind, ttl)
  P.mode = mode
  push(toast, kind, ttl)
end

-- ---------------------------------------------------------------- position checks
-- The shipped game (Steamodded) is not vanilla in two small ways that a recording made on the vanilla rules can show:
-- it may order two cards that differ only by their seal the other way round in the hand, and a standard-pack card may
-- come with another seal. Both are part of the position. When the position is not the recorded one but one of those
-- changes makes it so (the fingerprint is the proof), make it, the way a player would drag a card / the pack would
-- have rolled: no snapshot jump. Returns true when the game now is the recorded position.
local function permutations(list)
  if #list <= 1 then
    return { { list[1] } }
  end
  local out = {}
  for i = 1, #list do
    local rest = {}
    for j = 1, #list do
      if j ~= i then
        rest[#rest + 1] = list[j]
      end
    end
    for _, p in ipairs(permutations(rest)) do
      table.insert(p, 1, list[i])
      out[#out + 1] = p
    end
  end
  return out
end

local function heal_twins(want)
  local groups = RM.fp.hand_twin_groups()
  if #groups == 0 then
    return false
  end
  local combos = { {} }
  for _, g in ipairs(groups) do
    local perms = permutations(g)
    local nxt = {}
    for _, c in ipairs(combos) do
      for _, p in ipairs(perms) do
        local m = {}
        for k2, v in pairs(c) do
          m[k2] = v
        end
        for j, slot in ipairs(g) do
          m[slot] = p[j]
        end
        nxt[#nxt + 1] = m
      end
    end
    combos = nxt
    if #combos > 240 then
      return false
    end
  end
  local orig = G.hand.cards
  for _, m in ipairs(combos) do
    local arr, same = {}, true
    for i = 1, #orig do
      arr[i] = orig[m[i] or i]
      same = same and (m[i] or i) == i
    end
    if not same then
      G.hand.cards = arr
      local f = RM.fp.compute(P.fpv)
      G.hand.cards = orig
      if f.fp == want then
        local order = {}
        for i = 1, #orig do
          order[i] = (m[i] or i) - 1
        end
        if RM.moves.apply("rearrange", { hand = order }) then
          return true
        end
        return false
      end
    end
  end
  return false
end

local SEALS = { false, "Red", "Blue", "Gold", "Purple" }
local function heal_pack_seals(want)
  local cards = G.pack_cards and G.pack_cards.cards
  if not cards or #cards == 0 or #cards > 5 then
    return false
  end
  local n = #cards
  local orig = {}
  for i = 1, n do
    orig[i] = cards[i].seal
  end
  local function set_all(idx) -- idx[i] = index into SEALS
    for i = 1, n do
      cards[i].seal = SEALS[idx[i]] or nil
    end
  end
  local idx = {}
  for i = 1, n do
    idx[i] = 1
  end
  local found
  while true do
    set_all(idx)
    if RM.fp.compute(P.fpv).fp == want then
      found = {}
      for i = 1, n do
        found[i] = SEALS[idx[i]] or nil
      end
      break
    end
    local i = 1 -- next assignment
    while i <= n do
      idx[i] = idx[i] + 1
      if idx[i] <= #SEALS then
        break
      end
      idx[i] = 1
      i = i + 1
    end
    if i > n then
      break
    end
  end
  for i = 1, n do -- (put the real seals back before changing anything the proper way)
    cards[i].seal = orig[i]
  end
  if not found then
    return false
  end
  for i = 1, n do
    if found[i] ~= orig[i] then
      cards[i]:set_seal(found[i], true, true)
    end
  end
  return true
end

local function matches(k, f)
  local want = P.fps[k]
  if want == nil then
    return true -- the recording has no fingerprint for this position (it never settled): nothing to check
  end
  if f.fp == want then
    return true
  end
  local mv = k >= 1 and P.moves[k] or nil
  if f.ok and (f.state == "SELECTING_HAND" or f.state == "DRAW_TO_HAND" or f.state == "SMODS_BOOSTER_OPENED"
      or f.state == "STANDARD_PACK" or f.state == "HAND_PLAYED") and f.pending == 0 then
    P.heal_failed = P.heal_failed or {}
    local hkey = tostring(want) .. tostring(f.fp)
    local okh, healed = true, false
    if not P.heal_failed[hkey] then
      okh, healed = xpcall(function()
        return heal_twins(want) or heal_pack_seals(want)
      end, debug.traceback)
      if not (okh and healed) then
        P.heal_failed[hkey] = true
      end
    end
    if not okh then
      log("healing a position failed: " .. tostring(healed))
    elseif healed then
      P.twin_heals = (P.twin_heals or 0) + 1
      log(string.format("position %d: the cards differed from the recording only in order / seal (the shipped game's rules): made them the recorded ones", k))
      return RM.fp.compute(P.fpv).fp == want
    end
  end
  -- the same position with the round score one chip off (see fp.near_main): hash again with the recorded score text
  local near = mv and f.main and RM.fp.near_main(f.main, mv.fp_main)
  if near and RM.fp.compute(P.fpv, false, near).fp == want then
    P.near_matches = (P.near_matches or 0) + 1
    return true
  end
  return (mv and mv.fp_note and f.state == mv.fp_state and f.unsettled) and true or false
end

local function close_overlays()
  local was = G.OVERLAY_MENU ~= nil
  if was and G.FUNCS and G.FUNCS.exit_overlay_menu then
    G.FUNCS.exit_overlay_menu()
  end
  if G.hand and G.hand.highlighted and #G.hand.highlighted > 0 then
    G.hand:unhighlight_all()
  end
  return was
end
P.close_overlays = close_overlays

P.matches = matches -- (for the tests)

local function snapshot_for(k, dir)
  local best
  for _, s in ipairs(P.snaps) do
    if not P.bad_snaps[s] then
      if dir == "le" and s <= k then
        best = s
      elseif dir == "ge" and s >= k then
        return s
      end
    end
  end
  return dir == "le" and best or nil
end

-- load the snapshot of position j into the game; true if the position is the recorded one afterwards
local function load_snap(j)
  local text = RM.store.read_snapshot(P.r, j)
  if not text then
    P.bad_snaps[j] = true
    return false, "the snapshot file is missing or unreadable"
  end
  local ok, err = RM.moves.load_snapshot_text(text)
  if not ok then
    P.bad_snaps[j] = true
    return false, err
  end
  local f = settle(0.2, 12.0)
  if not matches(j, f) then
    -- the game's own save of this position does not give the recorded position back: never seek by it again
    log("snapshot of move " .. j .. " does not reproduce the recorded position: not used")
    P.bad_snaps[j] = true
    return false, "mismatch"
  end
  return true
end

-- ---------------------------------------------------------------- moving the game
local function run_move(mv, fast)
  local gs = (G.SETTINGS and G.SETTINGS.GAMESPEED) or 1
  if mv.kind == "cash_out" then
    local ok = wait_for(function()
      return RM.moves.ready("cash_out") and RM.fp.pending_events() == 0
    end, math.max(10.0, 30.0 / math.max(gs, 0.5)))
    if not ok then
      return nil, "the round evaluation never finished"
    end
    if mv.payout then
      wait_for(function()
        return G.GAME.current_round.dollars == mv.payout
      end, 3.0)
    end
  end
  for ci, call in ipairs(mv.rpc or {}) do
    local method, params = call[1], call[2]
    if not wait_for(function()
      return RM.moves.ready(method)
    end, 12.0) then
      return nil, "the game was not ready for " .. method
    end
    -- a second call of the same move (a buy followed by the joker drag) needs the first one to have landed: the real
    -- game moves a bought card through its event queue (the headless one runs events at once)
    if ci > 1 then
      wait_for(function()
        return RM.fp.pending_events() == 0
      end, 8.0)
    end
    local ok, err = RM.moves.apply(method, params)
    if not ok then
      return nil, method .. ": " .. tostring(err)
    end
    if RM.host.after_call then
      RM.host.after_call(method, params)
    end
    if method == "rearrange" or method == "sort" then
      wait(0.1)
    end
  end
  if fast then
    return settle(0.05, 25.0, 0.06)
  end
  return settle(0.2, 25.0, 0.12)
end

local ensure, restore, resync, exec_move

-- SELF-HEALING, before EVERY recorded move: is the game on the position this move expects? If not (something was
-- changed: a card dragged, a screen opened ...) the snapshot of that position is restored first.
function ensure(k_prev)
  if P.before_check then -- test hook: change the game right before the check
    local cb = P.before_check
    P.before_check = nil
    cb()
  end
  local f = fpc()
  if f.overlay_open then
    close_overlays()
    f = settle(0.05, 6.0, 0.05)
  elseif (not f.ok or f.pending > 0 or not f.state_complete or f.locked) and f.state ~= "GAME_OVER" then
    f = settle(0.05, 8.0, 0.05)
  end
  if P.fpv < 3 and f.highlighted and f.highlighted > 0 then
    G.hand:unhighlight_all()
    f = fpc()
  end
  if matches(k_prev, f) then
    return false
  end
  log(string.format("position %d was changed before move %d: restoring from its snapshot (game %s)", k_prev, k_prev + 1,
    tostring(f.main)))
  ev("restore_before_move", { k = k_prev + 1 })
  P.restores = P.restores + 1
  restore(k_prev, "restored (the game had been changed)")
  return true
end

function exec_move(k, fast, check)
  if check ~= false then
    ensure(k - 1)
  end
  return run_move(P.moves[k], fast)
end

local function start_game()
  local h = P.r.header
  RM.profile.apply(h.profile)
  if G.STATE ~= G.STATES.MENU then
    RM.moves.go_to_menu()
    wait_for(function()
      return G.STATE == G.STATES.MENU
    end, 20.0)
    wait(0.5)
  end
  -- the game's screen wipe of the way to the menu must be over before the next run starts (else the game crashes itself)
  wait_for(function()
    return not G.screenwipe
  end, 10.0)
  set_speed(8, true)
  P.pace_applied = nil
  local started = false
  if (P.r.start or {}).from ~= "snapshot" then
    local ok, err = RM.moves.start_run(h)
    if not ok then
      return nil, err
    end
    local f = settle(0.5, 25.0)
    started = true
    if f.fp ~= P.fps[0] and P.fps[0] ~= nil then
      log("the start position differs from the recording: loading its first snapshot")
      started = false
    end
  end
  if not started then
    if P.snaps[1] == 0 and not P.bad_snaps[0] then
      local ok, err = load_snap(0)
      if not ok then
        return nil, "the first position cannot be loaded: " .. tostring(err)
      end
    elseif (P.r.start or {}).from == "snapshot" then
      return nil, "this replay starts from a snapshot it does not have"
    end
  end
  P.pos = 0
  pace_apply(true)
  return true
end

function restore(k, why)
  local j = snapshot_for(k, "le")
  set_speed(16, true)
  if j == nil then
    local ok, err = start_game() -- no snapshot at or before k: a new run, played forward
    if not ok then
      error(err, 0)
    end
    j = 0
  else
    local ok = load_snap(j)
    if not ok then
      return restore(k, why) -- that snapshot was marked bad: try the one before it
    end
  end
  P.pos = j
  for kk = j + 1, k do
    local f, err = exec_move(kk, true, false)
    P.pos = kk
    if not f then
      log("restore fast-forward: " .. tostring(err))
      break
    end
    if not matches(kk, f) then
      log("restore fast-forward out of step at " .. kk)
      break
    end
  end
  pace_apply(true)
  push(why, "warn", 3.0)
end

-- The game does not match the recording after move k: restore from the next snapshot instead of going on wrong.
function resync(k, why, full)
  P.resyncs = P.resyncs + 1
  local j = snapshot_for(k, "ge")
  ev("resync", { k = k, to = j })
  P.resync_log[#P.resync_log + 1] = { k = k, to = j, why = why or "?", mode = P.mode, full = full }
  if j == nil then
    P.pos = math.max(0, k - 1)
    set_mode("paused", string.format("Out of step at move %d and no snapshot ahead: paused", k), "bad", 6.0)
    return
  end
  log(string.format("!! out of step after move %d: resynced from the snapshot of move %d", k, j))
  set_mode(P.mode, string.format("resynced (snapshot of move %d)", j), "warn", 3.0)
  set_speed(16, true)
  while j do
    if load_snap(j) then
      break
    end
    j = snapshot_for(k, "ge") -- that snapshot was bad (and is now marked): the next one
  end
  if j == nil then
    P.pos = math.max(0, k - 1)
    set_mode("paused", string.format("Out of step at move %d and no usable snapshot ahead: paused", k), "bad", 6.0)
    return
  end
  settle(0.2, 10.0)
  P.pos = j
  pace_apply(true)
end

local function resume_check()
  local closed = close_overlays()
  local f = settle(0.15, 6.0)
  local ok = f.ok and matches(P.pos, f) and not f.overlay_open and not (P.fpv < 3 and f.highlighted > 0)
  if closed or not ok then
    if not matches(P.pos, f) then
      log(string.format("position changed while paused (move %d): restoring from its snapshot", P.pos))
      ev("restore_after_pause", P.pos)
      restore(P.pos, "position changed while paused: restored")
    end
  end
end

local function play_next(announce, stay)
  P.busy = true
  local k = P.pos + 1
  local mv = P.moves[k]
  P.pos = k
  push()
  if announce then
    wait(announce_s())
  end
  pace_apply()
  local t0 = now()
  local ok_run, f, err = pcall(exec_move, k)
  local ok = false
  if ok_run and f then
    P.pos = k -- (a pre-move restore moves P.pos to k-1)
    ok = matches(k, f)
    if not ok then
      f = settle(0.4, 10.0)
      ok = matches(k, f)
    end
    if not ok and P.fps[k] ~= nil then
      -- the game finishes a few things in non-blocking events after it looks settled (the round-end blind panel going
      -- away, at the slow speeds or on a busy computer): give it a moment before calling the position wrong
      ok = wait_for(function()
        return fpc().fp == P.fps[k]
      end, 3.0)
    end
  else
    log(string.format("move %d: the game refused: %s", k, tostring(ok_run and err or f)))
  end
  ev("move", { k = k, ok = ok, s = now() - t0 })
  if not ok then
    local g = fpc()
    log(string.format("move %d (%s) differs: game %s | recorded %s", k, tostring(mv.kind), tostring(g.main), tostring(mv.fp_main)))
    if P.opts.stop_on_mismatch then -- (tests: stop with the differing position still on the table)
      P.mismatch = k
      P.mismatch_fp = RM.fp.compute(P.fpv, true)
      P.quit = true
      P.busy = false
      return
    end
    local gd = RM.fp.compute(P.fpv, true)
    resync(k, "move " .. tostring(mv.kind) .. " differs: game " .. tostring(g.main) .. " | recorded " .. tostring(mv.fp_main), gd.full)
  end
  push()
  P.busy = false
  if P.pos >= P.N then
    set_mode("ended", P.label_at[P.N] or "End of the run", "info", 6.0)
    return
  end
  if not stay then
    wait(after_s())
  end
end

local function seek(target, why)
  P.busy = true
  target = math.max(0, math.min(P.N, math.floor(target)))
  local t0 = now()
  local prev_mode = P.mode
  local label = P.label_at[target]
  P.mode = "seeking"
  push("Seeking to move " .. target .. (label and (": " .. label) or ""), "info", 8.0)
  set_speed(16, true)
  local used
  local j = snapshot_for(target, "le")
  local ff_from
  if target >= P.pos and (j == nil or j <= P.pos) then
    ff_from, used = P.pos, "forward" -- nothing better than where we are: play forward silently
  elseif j == nil then
    local ok, err = start_game()
    if not ok then
      error(err, 0)
    end
    ff_from, used = 0, "restart"
  else
    local ok = load_snap(j)
    if not ok then
      j = nil
      local ok2, err = start_game()
      if not ok2 then
        error(err, 0)
      end
      ff_from, used = 0, "restart"
    else
      P.pos = j
      ff_from, used = j, "snapshot " .. j
    end
  end
  local n_ff = 0
  for kk = ff_from + 1, target do
    local okr, f = pcall(exec_move, kk, true, false)
    if not okr then
      f = nil
    end
    P.pos = kk
    n_ff = n_ff + 1
    if not (f and matches(kk, f)) then
      f = settle(0.3, 8.0)
      if not matches(kk, f) then
        resync(kk, "seek fast-forward differs")
        break
      end
    end
  end
  P.pos = math.min(P.pos, P.N)
  local f = settle(0.1, 8.0)
  local ok = matches(P.pos, f)
  if not ok then
    log(string.format("seek landed on move %d but the game differs: game %s", P.pos, tostring(f.main)))
    resync(P.pos, "seek landed on a different position: " .. tostring(f.main))
    f = settle(0.1, 8.0)
    ok = matches(P.pos, f)
  end
  local rec = { target = target, landed = P.pos, ok = ok, via = used, ff_moves = n_ff, s = now() - t0, why = why }
  P.seek_log[#P.seek_log + 1] = rec
  ev("seek", rec)
  pace_apply(true)
  P.mode = (P.pos >= P.N) and "ended" or ((prev_mode == "playing") and "playing" or "paused")
  P.busy = false
  push("At move " .. P.pos .. (label and (": " .. label) or ""), "info", 2.2)
end

local function step(d)
  if P.mode == "playing" then
    P.mode = "paused"
  end
  if d > 0 then
    if P.pos >= P.N then
      push("End of the run", "info", 1.5)
      return
    end
    resume_check()
    play_next(true, true)
  else
    if P.pos <= 0 then
      push("Start of the run", "info", 1.5)
      return
    end
    seek(P.pos - 1, "step back")
  end
end

local function moment(d)
  local target
  if d > 0 then
    for _, m in ipairs(P.moment_pos) do
      if m > P.pos then
        target = m
        break
      end
    end
  else
    for _, m in ipairs(P.moment_pos) do
      if m < P.pos then
        target = m
      end
    end
  end
  if not target then
    push("No further key moment in that direction", "info", 1.5)
    return
  end
  seek(target, "moment")
end

function P.handle(c)
  local cmd = c.cmd
  ev("cmd", c)
  if cmd == "toggle_pause" then
    if P.mode == "playing" then
      set_mode("paused")
    elseif P.mode == "paused" or P.mode == "ended" then
      if not P.busy then
        if P.pos >= P.N then
          seek(0, "restart")
        end
        resume_check()
      end
      set_mode("playing")
    end
  elseif cmd == "step" then
    step(c.dir or 1)
  elseif cmd == "speed" then
    if (c.dir or 1) > 0 then
      P.speed_idx = math.min(#SPEEDS, P.speed_idx + 1)
    else
      P.speed_idx = math.max(1, P.speed_idx - 1)
    end
    pace_apply()
    push("Speed " .. speed_label(pace_level()), "info", 1.2)
  elseif cmd == "moment" then
    moment(c.dir or 1)
  elseif cmd == "seek" then
    seek(c.move or 0, c.via or "key")
  elseif cmd == "seek_end" then
    seek(P.N, "key")
  elseif cmd == "quit" then
    P.quit = true
  end
end

-- ---------------------------------------------------------------- the main coroutine
local function run()
  local ok, err = start_game()
  if not ok then
    error(err, 0)
  end
  RM.overlay.set({ active = true, view_only = true, visible = true, help = true, mode = "paused",
    speed = speed_label(pace_level()), pos = 0, total = P.N, cur = cur_payload(0), tl = RM.moments.timeline_payload(P.r),
    has_value = P.has_value })
  RM.overlay.poll() -- keys pressed before the player was ready are not commands
  if P.opts.start_at and P.opts.start_at > 0 then
    seek(P.opts.start_at, "start-at")
  end
  set_mode(P.opts.paused and "paused" or "playing")
  P.ready = true
  while not P.quit do
    pump_commands(false)
    if P.quit then
      break
    end
    if P.mode == "playing" then
      if P.pos >= P.N then
        set_mode("ended", P.label_at[P.N] or "End of the run", "info", 6.0)
      else
        play_next(true)
      end
    else
      if P.opts.exit_at_end and P.mode == "ended" then
        wait(P.opts.exit_at_end)
        log("end of the run reached: leaving")
        break
      end
      Y()
    end
  end
  P.leave()
end

-- Start playing a loaded replay (from the main menu).
function P.start(r, opts)
  if P.active then
    return nil, "a replay is already playing"
  end
  if P.leaving then -- the last replay is still handing the profile back
    P.leaving = nil
    RM.profile.guard_end()
  end
  P.opts = opts or {}
  P.r = r
  P.moves = r.moves
  P.N = #r.moves
  P.fpv = ((r.header.fingerprint or {}).version) or 2
  P.fps = { [0] = (r.start or {}).fp }
  for i, mv in ipairs(r.moves) do
    P.fps[i] = mv.fp
  end
  P.snaps = RM.store.snapshot_indices(r)
  P.bad_snaps = {}
  P.pos = 0
  P.mode = "paused"
  P.speed_idx = P.opts.speed_idx or DEFAULT_SPEED_IDX
  P.pace_applied = nil
  P.deferred = {}
  P.events = {}
  P.seek_log = {}
  P.resyncs, P.restores = 0, 0
  P.resync_log = {}
  P.log_lines = {}
  P.t_start = now()
  P.caption = nil
  P.busy = false
  P.quit = false
  P.ready = false
  P.failed = nil
  local hp = (r.header.player or {}).kind
  P.has_value = (hp == "net") or (P.N > 0 and r.moves[1].value ~= nil)
  P.moment_pos, P.major_pos, P.label_at = {}, {}, {}
  local seen = {}
  for _, m in ipairs(r.moments) do
    if not seen[m.m] then
      seen[m.m] = true
      P.moment_pos[#P.moment_pos + 1] = m.m
    end
    if m.major or not P.label_at[m.m] then
      P.label_at[m.m] = m.l
    end
  end
  table.sort(P.moment_pos)
  P.orig = { gamespeed = G.SETTINGS and G.SETTINGS.GAMESPEED, fps_cap = G.FPS_CAP }
  RM.profile.guard_begin()
  P.active = true
  RM.overlay.reset()
  P.co = coroutine.create(run)
  return true
end

-- The host calls this once per frame.
function P.tick()
  if P.leaving then
    -- the player's profile and files stay protected until the game is back at the main menu
    local L = P.leaving
    if (G.STATE == G.STATES.MENU and not G.screenwipe) or now() - L.t0 > 25 then
      P.leaving = nil
      RM.profile.guard_end() -- also puts the game speed and the frame cap back
      if P.on_leave then
        P.on_leave(L.failed)
      end
    end
  end
  if not P.co then
    return
  end
  local ok, err = coroutine.resume(P.co)
  if not ok then
    log("the replay stopped: " .. tostring(err))
    P.failed = tostring(err)
    P.co = nil
    P.leave(true)
  elseif coroutine.status(P.co) == "dead" then
    P.co = nil
  end
end

function P.request_quit()
  P.quit = true
end

-- Leave the replay: overlay off, the player's settings back, the main menu.
function P.leave(failed)
  if not P.active then
    return
  end
  P.active = false
  RM.overlay.set({ active = false })
  RM.overlay.reset()
  pcall(close_overlays)
  if P.orig then
    G.SETTINGS.GAMESPEED = P.orig.gamespeed
    G.FPS_CAP = P.orig.fps_cap
  end
  P.leaving = { failed = failed and P.failed or nil, t0 = now() }
  pcall(RM.moves.go_to_menu)
end

return P
