-- fp.lua number text and the one-chip tolerance, with no game: luajit t_fpnum.lua   (from replay_mod/dev)
local RM = { MOD = "../" }
local chunk = assert(loadfile("../src/fp.lua"))
local fp = chunk(RM)
local function eq(a, b, what) if a ~= b then error(what .. ": got " .. tostring(a) .. " want " .. tostring(b), 0) end end
eq(fp.numstr(2398120058), "2398120058", "above 2^31")
eq(fp.numstr(94000000000), "94000000000", "9.4e10")
eq(fp.numstr(-5), "-5", "negative")
eq(fp.numstr(0), "0", "zero")
eq(fp.numstr(-0), "0", "negative zero")
eq(fp.numstr(1 / 0), "inf", "inf")
eq(fp.numstr(2 ^ 60), string.format("%.5g", 2 ^ 60), "huge")
local a = "st=ROUND_EVAL|a=8|r=26|$=62|ch=578259|h=2|d=0|b=|bc=0|won=true"
local b = "st=ROUND_EVAL|a=8|r=26|$=62|ch=578258|h=2|d=0|b=|bc=0|won=true"
eq(fp.near_main(a, b), "578258", "one chip")
eq(fp.near_main(a, a), nil, "equal")
eq(fp.near_main(a, (b:gsub("ch=578258", "ch=578300"))), nil, "too far")
eq(fp.near_main(a, (b:gsub("%$=62", "$=63"))), nil, "other field differs")
eq(fp.near_main(a, (b:gsub("bc=0", "bc=5"))), nil, "bc differs")
print("t_fpnum: ok")
