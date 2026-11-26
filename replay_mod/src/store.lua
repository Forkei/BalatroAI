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

-- Read the replay of a folder name. Returns the replay table (with ._dir, ._name) or nil, why.
function M.load(name)
  local dir = M.join(M.ROOT, name)
  local text = fs().read(M.join(dir, "replay.json"))
  if not text then
    return nil, "no replay.json in " .. dir
  end
  local ok, r = pcall(RM.json.decode, text)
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
  if not r.moments or not r.ante_bands then
    r.moments = RM.moments.compute(r.moves, r.header)
    r.ante_bands = RM.moments.ante_bands(r.moves)
  end
  return r
end

-- A one-line summary of a replay folder for the list (reads the file, so the caller caches it)
function M.summary(name)
  local r, why = M.load(name)
  if not r then
    return { name = name, error = why }
  end
  local h = r.header
  local res = h.result or {}
  local pl = h.player or {}
  return {
    name = name, seed = h.seed, deck = h.deck, stake = h.stake, outcome = res.outcome, ante = res.ante,
    moves = #r.moves, who = pl.kind or "?", recorded = h.recorded, snapshots = 0,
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
  if not rel then
    return nil
  end
  local data = fs().read(M.join(r._dir, rel))
  if not data or data == "" then
    return nil
  end
  if data:sub(1, 6) == "return" then
    return data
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
