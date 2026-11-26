-- Self-healing, seeking and snapshots on the real game code: play a few moves, tamper with the game, check that the
-- player notices (fingerprint) and restores the position from a snapshot, then seek around.
local Env = dofile((os.getenv("REPLAY_MOD") or "../../replay_mod") .. "/dev/headless_env.lua")
local base, name = arg[1], arg[2]
local RM = Env.load_mod(base, { verbose = os.getenv("VERBOSE") ~= nil })
-- snapshots written by the real (Steamodded) game lack a field the vanilla card area code wants
local o_load = CardArea.load
function CardArea:load(t)
  o_load(self, t)
  local c = self.config
  if c.card_limit == nil and c.card_limits then
    c.card_limit = c.card_limits.total_slots or c.card_limits.base
  end
  c.temp_limit = c.temp_limit or c.card_limit
end

local r = assert(RM.store.load(name))
local P = RM.player
local fails = 0
local function check(cond, what)
  print((cond and "ok   " or "FAIL ") .. what)
  if not cond then
    fails = fails + 1
  end
end
local function run_until(cond, max)
  local n = 0
  while P.active and not cond() and n < (max or 60000) do
    Env.frame(0.1)
    n = n + 1
  end
  return cond()
end

assert(P.start(r, { speed_idx = 7, paused = true }))
check(run_until(function() return P.ready end), "the player is ready at move 0")
local function cmd(c) RM.overlay.q[#RM.overlay.q + 1] = c end
local function idle() return P.ready and not P.busy and #RM.overlay.q == 0 and #P.deferred == 0 end

-- 1. step forward 12 moves
for i = 1, 12 do
  cmd({ cmd = "step", dir = 1 })
  run_until(function() return P.pos == i and idle() and P.mode ~= "x" end)
end
check(P.pos == 12 and P.resyncs == 0, "12 single steps, no resync")

-- 2. tamper: drag the hand order / the money, then step: the player must heal before the move
local function tamper_hand()
  local cs = G.hand.cards
  if #cs >= 2 then
    cs[1], cs[2] = cs[2], cs[1]
  end
end
-- find a position with a hand on the table
local before = P.restores
cmd({ cmd = "seek", move = 20 })
run_until(function() return P.pos == 20 and idle() end)
check(P.pos == 20, "seek to move 20 (landed " .. P.pos .. ")")
local f = RM.fp.compute(P.fpv)
check(f.fp == P.fps[20], "position 20 matches its recorded fingerprint after the seek")
P.before_check = function()
  G.GAME.dollars = G.GAME.dollars + 7
end
cmd({ cmd = "step", dir = 1 })
run_until(function() return P.pos == 21 and idle() end)
f = RM.fp.compute(P.fpv)
check(P.restores == before + 1, "a changed position is noticed and restored before the move")
check(f.fp == P.fps[21], "...and the move then lands on the recorded position 21")

-- 3. seek back and far forward, to key moments and the end
cmd({ cmd = "seek", move = 3 })
run_until(function() return P.pos == 3 and idle() end)
f = RM.fp.compute(P.fpv)
check(P.pos == 3 and f.fp == P.fps[3], "seek back to move 3")
cmd({ cmd = "moment", dir = 1 })
run_until(function() return idle() and P.pos > 3 end)
check(P.pos > 3 and RM.fp.compute(P.fpv).fp == P.fps[P.pos], "next key moment: move " .. P.pos)
cmd({ cmd = "seek_end" })
run_until(function() return P.pos == P.N and idle() end)
f = RM.fp.compute(P.fpv)
check(P.pos == P.N and (f.fp == P.fps[P.N] or (r.moves[P.N].fp_note and f.state == r.moves[P.N].fp_state)), "seek to the end (move " .. P.N .. ")")
check(P.resyncs == 0, "no resync during all that")
for _, e in ipairs(P.seek_log) do
  print(string.format("     seek to %d via %s: %d moves played forward, ok=%s", e.target, e.via, e.ff_moves, tostring(e.ok)))
end
cmd({ cmd = "quit" })
run_until(function() return not P.active end)
check(not P.active, "leaves cleanly")
Env.frame(0.1)

-- 4. a recording that does not match the game at move 30 (a wrong check code): the player resyncs from the next snapshot
do
  local r2 = assert(RM.store.load(name))
  r2.moves[30].fp = "deadbeefdeadbeef"
  assert(P.start(r2, { speed_idx = 7, start_at = 26 }))
  run_until(function() return P.pos >= 36 end, 40000)
  local resyncs = P.resyncs
  cmd({ cmd = "quit" })
  run_until(function() return not P.active end)
  Env.frame(0.1)
  check(resyncs >= 1, "a wrong position is noticed after the move and resynced (" .. resyncs .. " resyncs)")
  local bad_after = 0
  for _, e in ipairs(P.events) do
    if e[2] == "move" and e[3].k > 31 and not e[3].ok then bad_after = bad_after + 1 end
  end
  check(bad_after == 0, "...and the moves after it match again")
end
print(fails == 0 and "ALL OK" or (fails .. " FAILED"))
os.exit(fails == 0 and 0 or 1)
