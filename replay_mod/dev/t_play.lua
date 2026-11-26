-- Replays a recorded run through the mod's player on the real game code (headless) and counts fingerprint matches.
--   cd tools/headless_oracle && BALATRO_SRC=../../vendor/balatro_src/ luajit ../../replay_mod/dev/t_play.lua BASE NAME [maxmoves] [profile]
-- BASE holds BalatroReplays/NAME (see prep_headless_replay.py). profile: "fresh" (default) or "full".
local Env = dofile((os.getenv("REPLAY_MOD") or "../../replay_mod") .. "/dev/headless_env.lua")
local base, name, maxmoves = arg[1], arg[2], tonumber(arg[3] or "0")
local RM = Env.load_mod(base, { verbose = os.getenv("VERBOSE") ~= nil })
local r, why = RM.store.load(name)
assert(r, why)
if maxmoves and maxmoves > 0 then
  while #r.moves > maxmoves do
    r.moves[#r.moves] = nil
  end
end
local P = RM.player

-- count the matches the player sees
local ok_moves, bad_moves, first_bad = 0, 0, nil
local orig_ev = nil
assert(P.start(r, { speed_idx = 7 }))
local t0 = os.clock()
local frames = 0
while P.active and frames < 400000 do
  Env.frame(0.1)
  frames = frames + 1
  if P.ready and P.mode == "ended" and not P.quit then
    P.request_quit()
  end
end
for _, e in ipairs(P.events) do
  if e[2] == "move" then
    if e[3].ok then
      ok_moves = ok_moves + 1
    else
      bad_moves = bad_moves + 1
      first_bad = first_bad or e[3].k
    end
  end
end
print(string.format("%s: %d moves in the recording, %d played ok (fingerprint equal), %d out of step%s, %d resyncs, %d restores, %d frames, %.1fs cpu",
  name, #r.moves, ok_moves, bad_moves, first_bad and (" (first: move " .. first_bad .. ")") or "", P.resyncs, P.restores, frames, os.clock() - t0))
if P.failed then
  print("FAILED:", P.failed)
end
for i = math.max(1, #P.log_lines - 6), #P.log_lines do
  print("  log:", P.log_lines[i])
end
os.exit((bad_moves == 0 and not P.failed and ok_moves == #r.moves) and 0 or 1)
