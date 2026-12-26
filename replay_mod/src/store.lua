-- Replay folders: BalatroReplays/<name>/replay.json + snaps/sNNNN.jkr, inside the game's save directory.
-- Format "balatro-replay/2" (this project's AI recordings) and "balatro-replay/3" (what this mod records; the same file
-- with more header fields, the sort call and fingerprint version 3). Everything goes through RM.host.fs.
local RM = ...
local M = {}

M.ROOT = "BalatroReplays"
M.SCHEMAS = { ["balatro-replay/2"] = true, ["balatro-replay/3"] = true }
M.SCHEMA = "balatro-replay/3"

local function fs()
  return RM.host.fs
end

function M.join(...)
  return (table.concat({ ... }, "/"):gsub("//+", "/"))
end

function M.snap_name(k)
  return string.format("snaps/s%04d.jkr", k)
end

-- names of the replay folders (those with a replay.json), newest first by name
function M.list()
  local out = {}
  local names = fs().list(M.ROOT) or {}
  table.sort(names)
  for _, name in ipairs(names) do
    local p = M.join(M.ROOT, name, "replay.json")
    if fs().exists(p) then
      out[#out + 1] = name
    end
  end
  return out
end

-- Byte caps keep font measurement bounded. Only copy complete Unicode scalars.
function M.clean_text(s,limit)
  limit=limit or 128
  if #s<=limit and not s:find("[^ -~]") then return s end
  local out,n,i={},0,1
  while i<=#s and i<=limit and n<limit do
    local a,b=s:byte(i,i+1)
    local len=a<128 and 1 or a>=194 and a<=223 and 2 or
      a>=224 and a<=239 and 3 or a>=240 and a<=244 and 4 or 0
    for j=1,len-1 do
      local c=s:byte(i+j)
      if not c or c<128 or c>191 then len=0 break end
    end
    if len>1 and ((a==224 and b<160) or (a==237 and b>=160) or
        (a==240 and b<144) or (a==244 and b>=144)) then len=0 end
    local chunk=len==0 and "\239\191\189" or s:sub(i,i+len-1)
    if a<32 or a==127 or (a==194 and len==2 and b<160) then chunk="" end
    if n+#chunk>limit then break end
    out[#out+1],n,i=chunk,n+#chunk,i+math.max(1,len)
  end
  return table.concat(out)
end

local caps={words=512,result=512,l=256,recorded=48,seed=64}
function M.clean(t,step)
  local n=0
  for k,v in pairs(t) do
    n=n+1
    if step and n%256==0 then step() end
    -- Reject ambiguous keys rather than merging two fields on truncation.
    if type(k)=="string" then assert(k==M.clean_text(k)) end
    if type(v)=="string" then
      t[k]=M.clean_text(v,caps[k])
    elseif type(v)=="table" then
      M.clean(v,step)
    end
  end
  return t
end

-- Read the replay of a folder name. Returns the replay table (with ._dir, ._name) or nil, why.
function M.load(name,step)
  local dir = M.join(M.ROOT, name)
  local text = fs().read(M.join(dir, "replay.json"))
  if not text then
    return nil, "no replay.json in " .. dir
  end
  local ok, r = pcall(function() return M.clean(RM.json.decode(text,step),step) end)
  if not ok then
    return nil, "replay.json is damaged: " .. tostring(r)
  end
  if type(r) ~= "table" or not M.SCHEMAS[r.schema or ""] then
    return nil, "unknown replay format " .. tostring(r and r.schema)
  end
  r._dir, r._name = dir, name
  r.moves = r.moves or {}
  r.snapshots = r.snapshots or {}
  r.header = r.header or {}
  -- Refresh cached labels from recordings made before endless losses were distinguished.
  if not r.moments or not r.ante_bands or (r.header.result or {}).outcome == "WON" then
    r.moments = RM.moments.compute(r.moves, r.header)
    r.ante_bands = RM.moments.ante_bands(r.moves)
  end
  M.clean(r.moments,step)
  return r
end

-- A one-line summary of a replay folder for the list (reads the file, so the caller caches it)
function M.summary(name)
  local r, why = M.load(name)
  if not r then
    return { name = name, error = why }
  end
  return M.describe(r, name)
end

function M.describe(r, name)
  local h = r.header
  local res = h.result or {}
  local pl = h.player or {}
  assert(not res.ante or type(res.ante)=="number")
  assert(not res.best_hand or (type(res.best_hand)=="number" and res.best_hand==res.best_hand))
  assert(not res.best_hand_type or type(res.best_hand_type)=="string")
  return {
    name = name, seed = h.seed, deck = h.deck, stake = h.stake, outcome = res.outcome, ante = res.ante,
    moves = #r.moves, who = pl.kind or "?", recorded = h.recorded, best = res.best_hand, hand = res.best_hand_type,
  }
end

function M.save(r)
  local out = {}
  for k, v in pairs(r) do
    if type(k) ~= "string" or k:sub(1, 1) ~= "_" then
      out[k] = v
    end
  end
  fs().mkdir(r._dir)
  local text = RM.json.encode(out, " ")
  local final = M.join(r._dir, "replay.json")
  if not fs().write(final, text) then
    return nil, "could not write " .. final
  end
  if RM.share and r._name then pcall(RM.share.written,r._name,out) end
  return true
end

function M.write_snapshot(r, k, text)
  fs().mkdir(M.join(r._dir, "snaps"))
  local rel = M.snap_name(k)
  local data = RM.host.compress(text)
  if not fs().write(M.join(r._dir, rel), data) then
    return nil
  end
  return rel
end

-- the text of the game's save data of position k, or nil
function M.read_snapshot(r, k)
  local rel = r.snapshots[tostring(k)]
  if not rel or not rel:match("^snaps/[%w_%-]+%.jkr$") then
    return nil
  end
  local data = fs().read(M.join(r._dir, rel))
  if not data or data == "" then
    return nil
  end
  if data:sub(1, 6) == "return" then
    return data
  end
  if RM.archive then
    local ok, text = pcall(RM.archive.inflate, data, 8000000)
    return ok and text or nil
  end
  return RM.host.decompress(data)
end

function M.snapshot_indices(r)
  local out = {}
  for k in pairs(r.snapshots or {}) do
    out[#out + 1] = tonumber(k)
  end
  table.sort(out)
  return out
end

return M
