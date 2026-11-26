-- Blind-requirement ladder to ante 60 for scalings 1/2/3, straight from the
-- REAL get_blind_amount (misc_functions.lua:919), plus the derived per-blind
-- chip requirements (amount * mult) and the game's own display string
-- (number_format) so the "naneinf" edge is observable.
--
-- Run from tools/headless_oracle:
--   BALATRO_SRC=/path/to/balatro_src/ \
--   luajit ../frontier/gen_blind_ladder.lua > ../../engine/tests/fixtures/blind_ladder_vectors.tsv
--
-- Row: BL <scaling> <ante> <amount> <small> <big> <boss x2> <boss x6> <number_format(boss x2)>
-- numbers are %.17g (exact round trip) or nan / inf.
local D = dofile("driver.lua")
assert(D.new_run("LADDER"))

local function f(x)
  if x ~= x then return "nan" end
  if x == math.huge then return "inf" end
  if x == -math.huge then return "-inf" end
  return string.format("%.17g", x)
end

for _, scaling in ipairs({ 1, 2, 3 }) do
  G.GAME.modifiers.scaling = scaling
  for ante = 1, 60 do
    local amt = get_blind_amount(ante)
    local nf = number_format(amt * 2)
    io.write(table.concat({ "BL", scaling, ante, f(amt), f(amt * 1), f(amt * 1.5), f(amt * 2), f(amt * 6), nf }, "\t"), "\n")
  end
end
