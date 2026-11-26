-- The Lua key-moment code must give exactly what this project's Python code stored in the replay files.
package.path = "../src/?.lua;" .. package.path
local json = require("json")
local moments = require("moments")
local total, bad = 0, 0
for _, path in ipairs(arg) do
  local f = assert(io.open(path, "rb"))
  local r = json.decode(f:read("*a"))
  f:close()
  local mine = moments.compute(r.moves, r.header)
  local bands = moments.ante_bands(r.moves)
  local ok = (#mine == #r.moments)
  for i, m in ipairs(r.moments) do
    local x = mine[i]
    if not x or x.m ~= m.m or x.k ~= m.k or x.l ~= m.l or (x.major or false) ~= (m.major or false) then
      ok = false
      bad = bad + 1
      if bad < 6 then
        print("DIFF", i, m.m, m.k, m.l, "|", x and x.m, x and x.k, x and x.l)
      end
    end
  end
  for i, b in ipairs(r.ante_bands) do
    if not bands[i] or bands[i].a ~= b.a or bands[i].s ~= b.s or bands[i].e ~= b.e then
      ok = false
      bad = bad + 1
    end
  end
  total = total + #r.moments
  print(path, ok and "OK" or "MISMATCH", #mine, "moments", #bands, "bands")
end
assert(bad == 0, bad .. " differences")
print("moments ok:", total)
