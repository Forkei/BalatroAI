-- REVIEW: independent re-derivation of get_blind_amount (antes 0..120, scaling 1..3) from the game's Lua formula under standalone LuaJIT;
-- run:  luajit review_blind_amount.lua > ../../engine/tests/fixtures/review_blind_amount.tsv   (rows: scaling, ante, IEEE-754 bits)
-- the game's own get_blind_amount (loaded from the user's copy at run time), scaling 1..3
local ffi = require("ffi")
G = { GAME = { modifiers = {} } }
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
assert(loadstring(game_function("functions/misc_functions.lua", "function get_blind_amount(ante)")))()
local box = ffi.new("double[1]")
local w = ffi.cast("uint32_t*", box)
for sc = 1, 3 do
  G.GAME.modifiers.scaling = sc
  for ante = 0, 120 do
    box[0] = get_blind_amount(ante)
    io.write(string.format("%d\t%d\t%08x%08x\n", sc, ante, tonumber(w[1]), tonumber(w[0])))
  end
end
