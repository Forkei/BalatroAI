-- Ground truth generator: runs Balatro's exact RNG chain under LuaJIT and
-- prints values for parity testing against non-Lua reimplementations.
-- pseudohash is loaded from the user's copy of the game at run time.
local GAME_ROOT = (os.getenv("BALATRO_SRC") or "../../vendor/balatro_src/"):gsub("\\", "/")
if GAME_ROOT:sub(-1) ~= "/" then GAME_ROOT = GAME_ROOT .. "/" end
-- Source text of one top-level game function (from its header to the first `end` at column 0), read at run time
-- from the user's own copy of the game; nothing of it is stored in this repository.
local function game_function(file, header)
  local f = assert(io.open(GAME_ROOT .. file, "r"), "game source not found: set BALATRO_SRC")
  local src = f:read("*a")
  f:close()
  local s = assert(src:find(header, 1, true), "anchor not found: " .. header)
  local e = assert(src:find("\nend", s, true), "no end for " .. header)
  return src:sub(s, e + 3)
end
assert(loadstring(game_function("functions/misc_functions.lua", "function pseudohash(str)")))()

local seeds = { "TESTSEED", "ALEEB7HB", "AAAAAAAA", "7NPU2LVS", "shuffle1TESTSEED" }
for _, s in ipairs(seeds) do
  io.write(string.format("pseudohash\t%s\t%.17g\n", s, pseudohash(s)))
end

-- pseudoseed stream simulation (state advance formula from misc_functions.lua:311)
local state = pseudohash("shuf" .. "TESTSEED")
local hashed = pseudohash("TESTSEED")
for i = 1, 5 do
  state = math.abs(tonumber(string.format("%.13f", (2.134453429141 + state * 1.72431234) % 1)))
  io.write(string.format("pseudoseed_step\t%d\t%.17g\n", i, (state + hashed) / 2))
end

-- LuaJIT math.random after math.randomseed(double)
local test_seeds = { 0.5, 0.12345678901234567, 0.98765432109876543 }
for _, d in ipairs(test_seeds) do
  math.randomseed(d)
  for i = 1, 4 do
    io.write(string.format("random\t%.17g\t%d\t%.17g\n", d, i, math.random()))
  end
  math.randomseed(d)
  io.write(string.format("randint\t%.17g\t1_52\t%d\n", d, math.random(1, 52)))
end
