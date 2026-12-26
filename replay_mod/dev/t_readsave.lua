-- A save file that came from somebody else is read as data and never run: moves.parse_save, no game: luajit t_readsave.lua
-- (from replay_mod/dev)
local moves = assert(loadfile("../src/moves.lua"))({})
local function check(c, what) if not c then error("t_readsave: " .. what, 0) end end
local function read(text) local ok, t = pcall(moves.parse_save, text) return ok and t or nil end
local t = read('return {["GAME"]={["dollars"]=4,},["STATE"]=1,["cardAreas"]={},}')
check(t and t.GAME.dollars == 4 and t.STATE == 1, "a normal save is read")
TOUCHED = false
check(read("TOUCHED = true return {}") == nil and TOUCHED == false, "a save cannot set a global")
check(read('os.exit(1) return {}') == nil, "a save cannot reach os")
check(read('return {io.open("x", "w")}') == nil, "a save cannot reach io")
check(read(string.dump(function() return {} end)) == nil, "bytecode is refused")
check(read("not lua {") == nil, "garbage is refused")
print("t_readsave: ok")
