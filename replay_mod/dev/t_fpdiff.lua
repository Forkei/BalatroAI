-- Play until the first move whose fingerprint differs from the recording, then show what the game looks like there
local Env = dofile((os.getenv("REPLAY_MOD") or "../../replay_mod") .. "/dev/headless_env.lua")
local base, name, n = arg[1], arg[2], tonumber(arg[3] or "1000")
local RM = Env.load_mod(base)
local r = assert(RM.store.load(name))
while #r.moves > n do r.moves[#r.moves] = nil end
local P = RM.player
assert(P.start(r, { speed_idx = 7, stop_on_mismatch = true }))
local frames = 0
while P.active and frames < 200000 do
  Env.frame(0.1)
  frames = frames + 1
  if P.ready and P.mode == "ended" then P.request_quit() end
end
if P.mismatch then
  local k = P.mismatch
  local mv = r.moves[k]
  local f = P.mismatch_fp
  print("first difference at move " .. k, mv.kind, mv.words)
  print("recorded: ", mv.fp, mv.fp_main)
  print("game:     ", f.fp)
  print(f.full)
  print("rng:", f.rng_list)
  local text = RM.store.read_snapshot(r, k)
  if text then
    local ok, err = RM.moves.load_snapshot_text(text)
    for _ = 1, 60 do Env.frame(0.1) end
    local g = RM.fp.compute(P.fpv, true)
    print("--- the same position loaded from its snapshot:", g.fp)
    print(g.full)
  end
else
  print("no difference in", #r.moves, "moves")
end
