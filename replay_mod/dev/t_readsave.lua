-- A save file that came from somebody else cannot run code: moves.read_save, with no game: luajit t_readsave.lua
-- (from replay_mod/dev)
local moves = assert(loadfile("../src/moves.lua"))({})
local function check(c, what) if not c then error("t_readsave: " .. what, 0) end end
local t = moves.read_save('return {["GAME"]={["dollars"]=4,},["STATE"]=1,}')
check(t and t.GAME.dollars == 4 and t.STATE == 1, "a normal save is read")
TOUCHED = false
check(moves.read_save('TOUCHED = true return {}') and TOUCHED == false, "a save cannot set a global")
check(moves.read_save('os.exit(1) return {}') == nil, "a save cannot reach os")
check(moves.read_save('return {io.open("x", "w")}') == nil, "a save cannot reach io")
check(moves.read_save(string.dump(function() return {} end)) == nil, "bytecode is refused")
check(moves.read_save("not lua {") == nil, "garbage is refused")
print("t_readsave: ok")
