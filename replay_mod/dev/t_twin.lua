-- The shipped game's two small differences from vanilla (seal twins ordered the other way in the hand, another seal on
-- a standard-pack card) are healed without a snapshot jump. Plays a replay headless, and at every position that has
-- seal twins in the hand / a pack card: tampers with the game the way the shipped game differs, then asks the player's
-- position check. Needs a replay with such positions (long runs with many seals have them).
--   cd tools/headless_oracle && luajit ../../replay_mod/dev/t_twin.lua BASE NAME [maxmoves]
local Env = dofile((os.getenv("REPLAY_MOD") or "../../replay_mod") .. "/dev/headless_env.lua")
local base, name, maxmoves = arg[1], arg[2], tonumber(arg[3] or "400")
local RM = Env.load_mod(base, {})
local r = assert(RM.store.load(name))
while #r.moves > maxmoves do r.moves[#r.moves] = nil end
local P = RM.player
assert(P.start(r, { speed_idx = 7, paused = true }))
local nh, np, bad = 0, 0, 0
local frames = 0
local done_at = {}
local function ok(c, what) if not c then bad = bad + 1; print("FAIL", what) end end
while P.active and frames < 800000 and P.mode ~= "ended" do
  Env.frame(0.1)
  frames = frames + 1
  if P.ready and not P.busy then
    local want = P.fps[P.pos]
    local f = RM.fp.compute(P.fpv)
    if want and f.fp == want and f.pending == 0 and not done_at[P.pos] then
      done_at[P.pos] = true
      local groups = RM.fp.hand_twin_groups()
      if #groups > 0 and nh < 12 then
        local g = groups[1]
        local order = {}
        for i = 1, #G.hand.cards do order[i] = i - 1 end
        order[g[1]], order[g[2]] = order[g[2]], order[g[1]] -- swap the first two twins
        assert(RM.moves.apply("rearrange", { hand = order }))
        local f2 = RM.fp.compute(P.fpv)
        ok(f2.fp ~= want, "swap changed the position at " .. P.pos)
        ok(P.matches(P.pos, f2), "twins healed at " .. P.pos)
        ok(RM.fp.compute(P.fpv).fp == want, "position is the recorded one after the heal at " .. P.pos)
        nh = nh + 1
      end
      if G.pack_cards and #G.pack_cards.cards > 0 and np < 6 then
        local cs, had = G.pack_cards.cards, {}
        for i = 1, math.min(3, #cs) do
          had[i] = cs[i].seal
          cs[i]:set_seal(had[i] == "Red" and "Blue" or "Red", true, true) -- up to three cards with another seal
        end
        local f2 = RM.fp.compute(P.fpv)
        ok(f2.fp ~= want, "seal change changed the position at " .. P.pos)
        ok(P.matches(P.pos, f2), "pack seals healed at " .. P.pos)
        local same = RM.fp.compute(P.fpv).fp == want
        for i = 1, #had do same = same and cs[i].seal == had[i] end
        ok(same, "pack cards are as recorded after the heal at " .. P.pos)
        np = np + 1
      end
    end
    if #RM.overlay.q == 0 then RM.overlay.push({ cmd = "step", dir = 1 }) end
  end
end
print(string.format("t_twin: %d hand-twin cases, %d pack-seal cases, %d failures, heals counted %s", nh, np, bad, tostring(P.twin_heals)))
os.exit((bad == 0 and nh > 0 and np > 0) and 0 or 1)
