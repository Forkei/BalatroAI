-- Debug helper: drop the (possibly truncated) trailing scenario of a shard
-- file that is still being written, so merge.lua can build a partial fixture
-- from an in-progress regen.   luajit trim_partial.lua in.tsv out.tsv
local f = assert(io.open(arg[1], "rb"))
local t = f:read("*a")
f:close()
local last = 0
for pos in t:gmatch("()\nSC\t") do last = pos end
local cut = last > 0 and t:sub(1, last) or t
local o = assert(io.open(arg[2], "wb"))
o:write(cut)
o:close()
