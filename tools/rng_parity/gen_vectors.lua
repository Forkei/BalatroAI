-- Generates RNG parity vectors for engine/tests/rng_parity.rs.
-- Run: luajit gen_vectors.lua > ../../engine/tests/fixtures/rng_vectors.tsv
-- pseudohash is the game's own (loaded at run time); the pseudoseed stream step is written out below.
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

-- pseudohash: the game's own function, loaded from the user's copy of the game at run time.
assert(loadstring(game_function("functions/misc_functions.lua", "function pseudohash(str)")))()

local function fmt(x)
  return string.format("%.17g", x)
end

-- Section A: pseudohash over realistic context keys and edge cases.
local seeds = { "TESTSEED", "AAAAAAAA", "7NPU2LVS", "ALEEB7HB", "IGOTNOTH", "OOOOO155" }
local key_templates = {
  "shuffle", "front", "Joker1", "Joker2", "Joker3", "Joker4",
  "rarity1", "rarity2", "edi1", "edi2", "cdt", "Tarot1", "Planet1",
  "Spectral1", "shop_pack1", "shop_pack2", "Voucher1", "Tag1", "boss",
  "stdset1", "stdseal1", "stdedition1", "erratic", "wheel_of_fortune",
  "lucky_mult", "lucky_money", "misprint", "8ball", "gros_michel", "cavendish",
}
for _, s in ipairs(seeds) do
  for _, k in ipairs(key_templates) do
    for ante = 1, 3 do
      local str = k .. ante .. s
      io.write("A\t", str, "\t", fmt(pseudohash(str)), "\n")
    end
  end
  io.write("A\t", s, "\t", fmt(pseudohash(s)), "\n")
end
-- Long keys (NaN-degeneration territory) + tiny keys.
local edge = {
  "erraticXEQH7CP9", "a", "Z", "1",
  string.rep("erratic", 8) .. "TESTSEED",
  string.rep("Q", 64), string.rep("z9", 40),
}
for _, str in ipairs(edge) do
  io.write("A\t", str, "\t", fmt(pseudohash(str)), "\n")
end

-- Section B: full chain — per-key stream advance + randomseed + draws,
-- exactly like pseudorandom(key) / pseudorandom(key, min, max).
for _, s in ipairs(seeds) do
  local hashed = pseudohash(s)
  for _, k in ipairs({ "shuffle", "front", "Joker1", "erratic", "lucky_mult" }) do
    local state = pseudohash(k .. s)
    for step = 1, 8 do
      state = math.abs(tonumber(string.format("%.13f", (2.134453429141 + state * 1.72431234) % 1)))
      local seedval = (state + hashed) / 2
      math.randomseed(seedval)
      local r1 = math.random()
      local i52 = math.random(1, 52)
      local i5 = math.random(1, 5)
      local in3 = math.random(3)
      io.write("B\t", s, "\t", k, "\t", step, "\t", fmt(seedval), "\t",
        fmt(r1), "\t", i52, "\t", i5, "\t", in3, "\n")
    end
  end
end

-- Section C: raw randomseed(d) → sequences, covering the double range.
local raw = { 0.0, 1.0, 0.5, 1e-9, 0.9999999999999999, 0.123456789,
  0.31927207822235459, 2.5, 100.25, 1e6 + 0.75 }
for _, d in ipairs(raw) do
  math.randomseed(d)
  local outs = {}
  for i = 1, 6 do outs[#outs + 1] = fmt(math.random()) end
  for i = 1, 3 do outs[#outs + 1] = math.random(1, 1000000) end
  io.write("C\t", fmt(d), "\t", table.concat(outs, "\t"), "\n")
end

-- Section D: NaN chain — pseudohash NaN feeding the whole pipeline.
-- Real in-game case: seed "XEQH7CP9", stream key "erratic" (Erratic deck).
local nan_seed = "XEQH7CP9"
local nan_key = "erratic" .. nan_seed
local nh = pseudohash(nan_key)
if nh ~= nh then
  local state = nh
  local hashed = pseudohash(nan_seed)
  for step = 1, 3 do
    state = math.abs(tonumber(string.format("%.13f", (2.134453429141 + state * 1.72431234) % 1)))
    local seedval = (state + hashed) / 2
    math.randomseed(seedval)
    io.write("D\t", nan_key, "\t", step, "\t", fmt(math.random()), "\t", math.random(1, 52), "\n")
  end
else
  io.write("D\tNO_NAN_CASE\t0\t0\t0\n")
end
