-- Branch-matrix report: joins the static branch list (parse_branches.lua)
-- with the coverage of the oracle battery (gen_vectors.lua COV rows) and the
-- fixture, and prints the matrix size and the branches the battery never
-- fired.   luajit matrix_report.lua   (from tools/joker_branches)
local fix = "../../engine/tests/fixtures/"
local function rows(path)
  local t = {}
  for line in io.lines(path) do
    local f = {}
    for x in (line .. "\t"):gmatch("([^\t]*)\t") do f[#f + 1] = x end
    t[#t + 1] = f
  end
  return t
end
local branches = rows(fix .. "joker_branch_branches.tsv")
local cov = {}
for _, f in ipairs(rows(os.getenv("JB_COV") or (fix .. "joker_branch_coverage.tsv"))) do
  if f[1] == "COV" then
    cov[f[2] .. "\t" .. f[3]] = { reached = tonumber(f[4]), fired = tonumber(f[5]) }
  end
end
local nscen, nobs, njokers = 0, 0, {}
for _, f in ipairs(rows(os.getenv("JB_VEC") or (fix .. "joker_branch_vectors.tsv"))) do
  if f[1] == "S" then
    nscen = nscen + 1
    njokers[f[5]] = true
    local n = 0
    for _ in f[7]:gmatch("%d+") do n = n + 1 end
    nobs = nobs + n
  end
end
local nj = 0
for _ in pairs(njokers) do nj = nj + 1 end
local total, fired, reached, missing = 0, 0, 0, {}
for _, b in ipairs(branches) do
  -- b = BRANCH name ctx line
  total = total + 1
  -- Generic prototype-config rows have no name test; the named jokers that
  -- take those paths stand in for them (Joker: config mult, Jolly Joker:
  -- t_mult, Sly Joker: t_chips, The Duo: type-gated x_mult, Obelisk: x_mult
  -- reset in `before`).
  local PROXY = { ["<config:mult>\tmain.joker_main"] = "Joker\tmain.joker_main",
    ["<config:t_mult>\tmain.joker_main"] = "Jolly Joker\tmain.joker_main",
    ["<config:t_chips>\tmain.joker_main"] = "Sly Joker\tmain.joker_main",
    ["<config:x_mult>\tmain.joker_main"] = "The Duo\tmain.joker_main",
    ["<config:x_mult>\tmain.before"] = "Obelisk\tmain.before" }
  local c = cov[PROXY[b[2] .. "\t" .. b[3]] or (b[2] .. "\t" .. b[3])]
  if b[2] == "Blueprint" or b[2] == "Brainstorm" then
    -- the copier branch sits at the head of the function (any context): it
    -- counts as fired when any context of the copier returned an effect
    c = { reached = 0, fired = 0 }
    for k, v in pairs(cov) do
      if k:sub(1, #b[2] + 1) == b[2] .. "\t" then c.reached = c.reached + v.reached; c.fired = c.fired + v.fired end
    end
  end
  if c and c.fired > 0 then
    fired = fired + 1
  elseif c and c.reached > 0 then
    reached = reached + 1
    missing[#missing + 1] = string.format("reached, never fired: %s / %s (card.lua:%s)", b[2], b[3], b[4])
  else
    missing[#missing + 1] = string.format("never reached:       %s / %s (card.lua:%s)", b[2], b[3], b[4])
  end
end
print(string.format("scenarios %d, observations %d, jokers+families %d", nscen, nobs, nj))
print(string.format("static (name, context) branches of Card:calculate_joker: %d", total))
print(string.format("  fired by the battery: %d, reached only: %d, never reached: %d", fired, reached, total - fired - reached))
table.sort(missing)
for _, m in ipairs(missing) do print("  " .. m) end

-- Boss-blind methods (COVX rows named "Blind <boss>", gen_vectors.lua hook_blind):
-- which Blind methods fired for every boss of the boss.* family.
local blinds, fn_fired, fn_total = {}, {}, {}
for _, f in ipairs(rows(os.getenv("JB_COV") or (fix .. "joker_branch_coverage.tsv"))) do
  if f[1] == "COVX" and f[2]:sub(1, 6) == "Blind " then
    local nm, fn = f[2]:sub(7), f[3]
    blinds[nm] = blinds[nm] or {}
    if tonumber(f[5]) > 0 then blinds[nm][#blinds[nm] + 1] = fn end
    fn_total[fn] = (fn_total[fn] or 0) + 1
    if tonumber(f[5]) > 0 then fn_fired[fn] = (fn_fired[fn] or 0) + 1 end
  end
end
local names = {}
for nm in pairs(blinds) do names[#names + 1] = nm end
table.sort(names)
print(string.format("\nboss blinds with Blind-method coverage: %d", #names))
for _, fn in ipairs({ "set_blind", "drawn_to_hand", "stay_flipped", "debuff_card", "debuff_hand", "press_play", "modify_hand", "disable", "defeat" }) do
  print(string.format("  Blind:%s fired for %d of %d bosses", fn, fn_fired[fn] or 0, fn_total[fn] or 0))
end
