-- Merge gen_vectors.lua shard outputs into the committed fixtures.
--   luajit merge.lua [--update] <fixture.tsv> <coverage.tsv> shard0.tsv shard1.tsv ...
-- fixture: T (token dictionary) / S (scenario) / H (per-observation hashes);
-- coverage: summed COV / COVX rows (calculate_joker contexts reached / fired).
-- ERR rows (an oracle pump failure) abort the merge: partial state must never
-- become ground truth.
-- With --update the existing fixture / coverage files are the base: scenarios
-- present in the shard files replace their old version (a partial re-run of a
-- few jokers / families); coverage counts of an update are added to the old
-- ones (the reached / fired > 0 facts stay exact, the totals become indicative).

local args = {}
for i = 1, #arg do args[i] = arg[i] end
local update = false
if args[1] == "--update" then
  update = true
  table.remove(args, 1)
end
local out_fix, out_cov = args[1], args[2]
local scen, order = {}, {}
local cov, covx = {}, {}
local errors
local function add(t, k, r, f)
  local e = t[k] or { 0, 0 }
  e[1] = e[1] + r
  e[2] = e[2] + f
  t[k] = e
end
local function fields(line)
  local f = {}
  for x in (line .. "\t"):gmatch("([^\t]*)\t") do f[#f + 1] = x end
  return f
end
local function put_scenario(s)
  if not scen[s.id] then order[#order + 1] = s.id end
  scen[s.id] = s
end

if update then
  local dict = {}
  local pending
  for line in io.lines(out_fix) do
    local f = fields(line)
    if f[1] == "T" then
      dict[tonumber(f[2])] = f[3]
    elseif f[1] == "S" then
      local toks = {}
      for n in f[7]:gmatch("%d+") do toks[#toks + 1] = dict[tonumber(n)] end
      pending = { id = f[2], seed = f[3], boss = f[4], joker = f[5], program = f[6], tok = toks, hash = {} }
    elseif f[1] == "H" then
      for h in f[3]:gmatch("[^,]+") do pending.hash[#pending.hash + 1] = h end
      put_scenario(pending)
    end
  end
  for line in io.lines(out_cov) do
    local f = fields(line)
    add(f[1] == "COV" and cov or covx, f[2] .. "\t" .. f[3], tonumber(f[4]), tonumber(f[5]))
  end
end

local cur
for i = 3, #args do
  for line in io.lines(args[i]) do
    local f = fields(line)
    if f[1] == "SC" then
      cur = { id = f[2], seed = f[3], boss = f[4], joker = f[5], program = f[6], tok = {}, hash = {} }
      put_scenario(cur)
    elseif f[1] == "ST" then
      cur.tok[#cur.tok + 1] = f[4]
      cur.hash[#cur.hash + 1] = f[5]
    elseif f[1] == "ERR" then
      io.stderr:write("ORACLE ERROR in ", f[2], " at #", f[3], " ", f[4], ": ", f[5], "\n")
      errors = (errors or 0) + 1
    elseif f[1] == "COV" then
      add(cov, f[2] .. "\t" .. f[3], tonumber(f[4]), tonumber(f[5]))
    elseif f[1] == "COVX" then
      add(covx, f[2] .. "\t" .. f[3], tonumber(f[4]), tonumber(f[5]))
    end
  end
end
if errors then
  io.stderr:write(errors, " oracle errors: fixtures not written\n")
  os.exit(1)
end
table.sort(order)

local dict, nd, lines = {}, 0, {}
local function tid(tok)
  if not dict[tok] then
    nd = nd + 1
    dict[tok] = nd
    lines[#lines + 1] = string.format("T\t%d\t%s", nd, tok)
  end
  return dict[tok]
end
local body = {}
for _, id in ipairs(order) do
  local s = scen[id]
  local ids = {}
  for _, t in ipairs(s.tok) do ids[#ids + 1] = tid(t) end
  body[#body + 1] = table.concat({ "S", s.id, s.seed, s.boss, s.joker, s.program, table.concat(ids, ",") }, "\t")
  body[#body + 1] = table.concat({ "H", s.id, table.concat(s.hash, ",") }, "\t")
end
local fh = assert(io.open(out_fix, "w"))
fh:write(table.concat(lines, "\n"), "\n", table.concat(body, "\n"), "\n")
fh:close()

local keys = {}
for k in pairs(cov) do keys[#keys + 1] = "COV\t" .. k end
for k in pairs(covx) do keys[#keys + 1] = "COVX\t" .. k end
table.sort(keys)
local ch = assert(io.open(out_cov, "w"))
for _, k in ipairs(keys) do
  local kind, rest = k:match("^(%w+)\t(.*)$")
  local e = (kind == "COV" and cov or covx)[rest]
  ch:write(string.format("%s\t%s\t%d\t%d\n", kind, rest, e[1], e[2]))
end
ch:close()
io.stderr:write(string.format("merged %d scenarios, %d tokens in the dictionary\n", #order, nd))
