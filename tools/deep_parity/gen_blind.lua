-- Deep-ante blind requirement vectors (endless mode, antes far beyond 8).
-- Drives the REAL game under the headless oracle and records f64 BITS (not
-- printed decimals) of
--   BA  scaling ante bits          get_blind_amount(ante) (pure, the real function)
--   BB  stake deck ante blind bits G.GAME.blind.chips after the REAL
--                                  Blind:set_blind(key): amount * mult * ante_scaling
--                                  (Plasma deck ante_scaling 2 via the real Back:apply_to_run)
--   BW  stake deck ante blind bits chips after the REAL Blind:disable() of The Wall
--                                  (/2) and Violet Vessel (/3)
--   BC  chips blind cmp            the end-of-round test `chips - blind >= 0`
--                                  for chips/blind in {finite, inf, nan} pairs, evaluated by the
--                                  real expression (state_events.lua:96/1139, game.lua:3196)
--   MOD op a b bits                Lua's % on doubles and 10^x / x^y spot checks that the engine
--                                  must reproduce (LuaJIT: a - floor(a/b)*b, pow)
--
-- Run from tools/headless_oracle:
--   BALATRO_SRC=.../vendor/balatro_src/ luajit ../deep_parity/gen_blind.lua > ../../engine/tests/fixtures/deep_blind_vectors.tsv
-- Pass `nojit` as the first argument to run the interpreter only (the fixture must
-- be identical: asserted by the committed md5 in the log).

local ffi = require("ffi")
-- usage: gen_blind.lua [nojit] <group> [stake deck]; groups: ba, bb, misc.
-- A fresh process per (stake, deck) because the mutated live blind leaves the
-- event queues non-quiescent for the next new_run.
local ai = 1
if arg and arg[ai] == "nojit" then jit.off(); ai = ai + 1 end
local GROUP = arg[ai]; ai = ai + 1

local function bits(x)
  local d = ffi.new("double[1]", x)
  local u = ffi.cast("uint32_t*", d)
  return string.format("%08x%08x", u[1], u[0])
end

local D = dofile("driver.lua")

local out = io.stdout

-- BA: the pure function, all three scalings, plus the nil-scaling default.
if GROUP == "ba" then
assert(D.new_run("DEEPBLND", { stake = 1 }))
for _, scaling in ipairs({ 1, 2, 3 }) do
  G.GAME.modifiers.scaling = scaling
  for ante = -1, 60 do
    out:write(string.format("BA\t%d\t%d\t%s\n", scaling, ante, bits(get_blind_amount(ante))))
  end
end
G.GAME.modifiers.scaling = nil
for ante = 1, 45 do
  out:write(string.format("BA\t0\t%d\t%s\n", ante, bits(get_blind_amount(ante))))
end
-- PRE: the intermediate `math.floor(a*(b+(k*c)^d)^c)` of the verbatim formula
-- (before the 2-significant-digit truncation), to expose pow ulp differences
-- that the truncation would hide. Same expression, same operand order.
local tops = { [1] = 50000, [2] = 100000, [3] = 200000 }
for scaling = 1, 3 do
  for ante = 9, 40 do
    local k = 0.75
    local a, b, c, d = tops[scaling], 1.6, ante - 8, 1 + 0.2 * (ante - 8)
    local t1 = (k * c) ^ d
    local t2 = (b + t1) ^ c
    local amount = math.floor(a * t2)
    out:write(string.format("PRE\t%d\t%d\t%s\t%s\t%s\n", scaling, ante, bits(t1), bits(t2), bits(amount)))
  end
end

end
-- The boss keys, in a fixed order.
local keys = {}
for k, v in pairs(G.P_BLINDS) do keys[#keys + 1] = k end
table.sort(keys)

-- BB / BW: the real Blind object. stake 1 (scaling 1), 3 (scaling 2), 6 (scaling 3);
-- decks Red and Plasma (ante_scaling 2).
if GROUP == "bb" then
  local stake, deck = tonumber(arg[ai]), arg[ai + 1]
  do
    local okr, er = D.new_run("DEEPBLND", { stake = stake, deck = deck })
    if not okr then error("new_run " .. stake .. " " .. deck .. ": " .. tostring(er)) end
    assert(D.select_blind())
    local base_scaling = G.GAME.modifiers.scaling
    local base_as = G.GAME.starting_params.ante_scaling
    assert(base_as == (deck == "b_plasma" and 2 or 1))
    for ante = 1, 45 do
      G.GAME.round_resets.ante = ante
      for _, key in ipairs(keys) do
        local ok, err = pcall(function() G.GAME.blind:set_blind(G.P_BLINDS[key]) end)
        if not ok then error("set_blind " .. key .. ": " .. tostring(err)) end
        out:write(string.format("BB\t%d\t%s\t%d\t%s\t%s\n", stake, deck, ante, key,
          bits(G.GAME.blind.chips)))
        if key == "bl_wall" or key == "bl_final_vessel" then
          G.GAME.blind:disable()
          out:write(string.format("BW\t%d\t%s\t%d\t%s\t%s\n", stake, deck, ante, key,
            bits(G.GAME.blind.chips)))
        end
      end
    end
  end
end

if GROUP == "misc" then
-- BC: the round-end comparison, the real expression on interesting pairs.
local inf, nan = math.huge, 0 / 0
local vals = {
  { "0", 0 }, { "1", 1 }, { "300", 300 }, { "1e15", 1e15 }, { "9e15", 9007199254740993 },
  { "1e300", 1e300 }, { "1.7e308", 1.7e308 }, { "inf", inf }, { "nan", nan }, { "-inf", -inf },
}
for _, c in ipairs(vals) do
  for _, b in ipairs(vals) do
    local r = (c[2] - b[2] >= 0) and 1 or 0
    -- Mr. Bones: chips/blind >= 0.25 (card.lua:3048)
    local m = (c[2] / b[2] >= 0.25) and 1 or 0
    out:write(string.format("BC\t%s\t%s\t%d\t%d\n", c[1], b[1], r, m))
  end
end

-- MOD: operations the engine's get_blind_amount depends on. Every value the
-- engine needs is generated from the real operator on the real doubles.
local mods = {
  { 2 ^ 53, 10 }, { 2 ^ 53 + 2, 10 }, { 1e20, 1e18 }, { 4.1999999e25, 1e24 }, { 9.3e30, 1e29 },
  { 1.1e249, 1e247 }, { 4.5e288, 1e287 }, { 5, inf }, { inf, inf }, { inf, 5 }, { 5, 0 },
  { -5, 3 }, { 5, -3 }, { 7.5, 2 }, { 1e308, 10 },
}
for _, m in ipairs(mods) do
  out:write(string.format("MOD\t%%\t%s\t%s\t%s\n", bits(m[1]), bits(m[2]), bits(m[1] % m[2])))
end
-- floor(log10(x) - 1) and 10^that for a ladder of magnitudes
for e = 0, 308 do
  local x = 1.0000001 * 10 ^ e
  local f = math.floor(math.log10(x) - 1)
  out:write(string.format("MOD\tp10\t%s\t%s\t%s\n", bits(x), bits(f), bits(10 ^ f)))
end
end
