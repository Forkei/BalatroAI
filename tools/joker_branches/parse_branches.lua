-- Static enumeration of every (joker name, context) branch of
-- Card:calculate_joker (vendor/balatro_src/card.lua:2291-4062) plus the
-- joker-specific code that lives outside it.
--
-- Output (stdout, TSV):  BRANCH <ability.name> <context> <card.lua line>
--
-- A branch is a source line that tests `self.ability.name == '<Name>'` (or the
-- Name in a `self.ability.name == 'X' or ... == 'Y'` chain) inside a context
-- block of calculate_joker. The context is the innermost enclosing
-- `context.<flag>` arm of the dispatch ladder (card.lua:2335-3409 `elseif
-- context.X then`; 3410+ before / after-joker_main; the `individual` arm is
-- split by `context.cardarea == G.play / G.hand`). `other` arms are reported
-- as `other`. The generic prototype-config effects (config.mult / t_mult /
-- t_chips / x_mult handled without a name test) are reported under the
-- pseudo-name `<config:...>`.
--
-- Run:  luajit parse_branches.lua [path/to/card.lua] > branches.tsv

local path = arg and arg[1]
if not path then
  local root = (os.getenv("BALATRO_SRC") or "../../vendor/balatro_src/"):gsub("\\", "/")
  if root:sub(-1) ~= "/" then root = root .. "/" end
  path = root .. "card.lua"
end

local lines = {}
for l in io.lines(path) do lines[#lines + 1] = l end

local START, END = nil, nil
for i, l in ipairs(lines) do
  if l:find("^function Card:calculate_joker") then START = i end
  if START and not END and i > START and l:find("^function ") then END = i - 1 end
end
assert(START and END, "calculate_joker bounds")

-- Context ladder: arms are `elseif context.X then` at 8 spaces (card.lua:2335-3396),
-- the first being `if context.open_booster then`.
local ctx = "head"
local sub = nil
local out = {}
local seen = {}

local function emit(name, c, ln)
  local k = name .. "\t" .. c
  if not seen[k] then
    seen[k] = true
    out[#out + 1] = { name = name, ctx = c, line = ln }
  end
end

for i = START, END do
  local l = lines[i]
  local arm = l:match("^        if context%.([%w_]+) then") or l:match("^        elseif context%.([%w_]+)")
  if arm then ctx = arm; sub = nil end
  if l:match("^        else%s*$") and i > START + 1000 then ctx = "main"; sub = nil end
  if ctx == "individual" then
    if l:find("context.cardarea == G.play") then sub = "play" end
    if l:find("context.cardarea == G.hand") then sub = "hand" end
  end
  if ctx == "main" then
    if l:find("^                if context%.before then") then sub = "before" end
    if l:find("^                elseif context%.after then") then sub = "after" end
    if l:match("^                else%s*$") then sub = "joker_main" end
  end
  local c = ctx
  if sub then c = ctx .. "." .. sub end
  -- all name tests on this line
  -- (`name ==  'Bloodstone'` has two spaces, card.lua:3247: whitespace-tolerant)
  -- both quote styles ("Driver's License" holds an apostrophe)
  for nm in l:gmatch("self%.ability%.name%s*==%s*\"([^\"]+)\"") do emit(nm, c, i) end
  for nm in l:gmatch("self%.ability%.name%s*==%s*'([^']+)'") do emit(nm, c, i) end
  -- generic prototype-config effects of the joker_main/after block
  if ctx == "main" then
    if l:find("self%.ability%.mult > 0") or l:find("self%.ability%.h_mult") then emit("<config:mult>", c, i) end
    if l:find("self%.ability%.t_mult > 0") then emit("<config:t_mult>", c, i) end
    if l:find("self%.ability%.t_chips > 0") then emit("<config:t_chips>", c, i) end
    if l:find("self%.ability%.x_mult > 1") then emit("<config:x_mult>", c, i) end
  end
end

table.sort(out, function(a, b)
  if a.name ~= b.name then return a.name < b.name end
  return a.line < b.line
end)
for _, r in ipairs(out) do
  io.write(string.format("BRANCH\t%s\t%s\t%d\n", r.name, r.ctx, r.line))
end
