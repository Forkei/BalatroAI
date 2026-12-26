local RM = ...
local S = {limit=9999999, input=70000000}
local fs, store, zip, json = RM.host.fs, RM.store, RM.archive, RM.json

-- Snapshot density changes in transit. Identify the run by start and actions.
function S.identity(r,step)
  local h, actions = r.header, {}
  for i,m in ipairs(r.moves) do actions[i]={rpc=m.rpc,fp=m.fp} end
  local s=json.encode({seed=h.seed,deck=h.deck,stake=h.stake,date=h.recorded,start=r.start,moves=actions},nil,step)
  return #s .. "-" .. zip.checksum(s,step)
end

-- The manifest is authoritative. Only use cached rows for folders actually
-- present, and verify snapshot coverage on matching runs before reuse.
local indexPath=store.ROOT.."/index.json"
local rows,byId,dirty
local function init()
  if rows then return end
  local ok,data=pcall(function() return json.decode((assert(fs.read(indexPath)))) end)
  rows=ok and type(data)=="table" and data or json.obj()
  byId={}
end

function S.flush()
  if dirty then
    local ok,saved=pcall(function() return fs.write(indexPath,json.encode(rows)) end)
    if ok and saved then dirty=false end
  end
end

local function stat(name)
  local info=fs.getInfo or (love and love.filesystem and love.filesystem.getInfo)
  if info then return info(store.join(store.ROOT,name,"replay.json")) end
end

local function index(name,r,step)
  init()
  local e=store.describe(r,name)
  local info=stat(name)
  e.size,e.modified=info and info.size,info and info.modtime
  e.id,e.count=S.identity(r,step),0
  for _,path in pairs(r.snapshots or {}) do
    if step then step() end
    if path:match("^snaps/[%w_%-]+%.jkr$") and fs.exists(store.join(store.ROOT,name,path)) then
      e.count=e.count+1
    end
  end
  rows[name],dirty=e,true
  return e
end

function S.written(name,r)
  index(name,r)
  S.flush()
end

function S.repair(name,step)
  local ok,e=pcall(function() return index(name,assert(store.load(name,step)),step) end)
  if ok then return e end
  return {name=name,error=true}
end

function S.library(step)
  if rows and not dirty and not fs.exists(indexPath) then rows=nil end
  init()
  local entries,seen={},{}
  local names=fs.list(store.ROOT) or {}
  table.sort(names)
  for i,name in ipairs(names) do
    if step then step("Checking library",i,#names) end
    local info=stat(name)
    if info or fs.exists(store.join(store.ROOT,name,"replay.json")) then
      seen[name]=true
      local e=rows[name]
      if type(e)~="table" or e.name~=name or type(e.id)~="string" or type(e.count)~="number"
          or (info and (e.size~=info.size or e.modified~=info.modtime)) then
        if e then rows[name],dirty=nil,true end
        e=step and S.repair(name,step) or {name=name,pending=true}
      end
      entries[#entries+1]=e
    end
  end
  for name in pairs(rows) do
    if not seen[name] then rows[name],dirty=nil,true end
  end
  S.flush()
  byId={}
  for _,e in ipairs(entries) do
    if e.id then
      local matches=byId[e.id] or {}
      matches[#matches+1]=e.name
      byId[e.id]=matches
    end
  end
  return entries
end

local snapshot_budget=64000000

local function validate(r)
  assert(store.SCHEMAS[r.schema] and #r.moves>0)
  local h=r.header
  for _,k in ipairs({"seed","deck","stake","deck_key","recorded"}) do
    local v=h[k]
    if v~=nil then assert(type(v)=="string" and #v<=368 and not v:find("%c")) end
  end
  assert(h.seed and h.seed~="" and h.deck and h.stake)
  for _,k in ipairs({"profile","game","fingerprint","result","player"}) do
    assert(h[k]==nil or type(h[k])=="table")
  end
  local res=h.result or {}
  assert(not res.outcome or type(res.outcome)=="string")
  assert(not res.best_hand_type or type(res.best_hand_type)=="string")
  assert(not res.ante or (type(res.ante)=="number" and res.ante>=0 and res.ante<1e9))
  local profile=h.profile or {}
  assert(not profile.unlocked_off or type(profile.unlocked_off)=="table")
  assert(not profile.tag_discovered or type(profile.tag_discovered)=="table")
  assert(not h.stake_n or (type(h.stake_n)=="number" and h.stake_n>=1 and h.stake_n<10000))
  assert(not r.start or type(r.start)=="table")
  assert(not h.game or not h.game.mods or type(h.game.mods)=="table")
  assert(not res.best_hand or (type(res.best_hand)=="number" and res.best_hand==res.best_hand))
  for _,mod in ipairs((h.game or {}).mods or {}) do assert(type(mod)=="string" and mod:find("%S")) end
  for i,m in ipairs(r.moves) do
    assert(type(m)=="table" and m.i==i and type(m.rpc)=="table" and (not m.words or type(m.words)=="string"))
    for _,call in ipairs(m.rpc) do
      assert(RM.moves.supports(call[1]) and type(call[2])=="table")
    end
  end
  r.moments=RM.moments.compute(r.moves,h)
  r.ante_bands=RM.moments.ante_bands(r.moves)
  RM.moments.timeline_payload(r)
end

function S.decode(data, zipped, preview, step)
  assert(#data<=S.input)
  local files,prefix
  if zipped then
    files=zip.read(data,preview,step)
    for path in pairs(files) do
      if path=="replay.json" or path:match("^[^/]+/replay%.json$") then
        assert(not prefix)
        prefix=path:sub(1,-12)
      end
    end
    data=files[assert(prefix).."replay.json"]
  end
  if step then step("Reading replay",1,1) end
  assert(#data<=zip.file_limit)
  if love and love.system and love.system.getOS then
    assert(require("utf8").len(data))
  end
  local r=store.clean(json.decode(data,step),step)
  if type(r)=="table" then
    for k in pairs(r) do if k:sub(1,1)=="_" then r[k]=nil end end
  end
  validate(r)
  store.clean(r.moments,step)
  if preview and zipped then return r end
  local snaps,total,count={},0,0
  local paths,seen=json.obj(),{}
  local expected=0
  for _ in pairs(r.snapshots or {}) do expected=expected+1 end
  for key,path in pairs(r.snapshots or {}) do
    if step then step("Checking snapshots",count+1,expected) end
    assert(key:match("^%d+$") and tostring(tonumber(key))==key and tonumber(key)<=#r.moves and path:match("^snaps/[%w_%-]+%.jkr$"))
    if files then
      local bytes=assert(files[prefix..path])
      local text=bytes
      if text:sub(1,6)~="return" then text=zip.inflate(bytes,math.min(zip.file_limit,snapshot_budget-total),step) end
      total,count=total+#text,count+1
      assert(total<=snapshot_budget and count<=4095 and not seen[path])
      seen[path]=true
      RM.moves.parse_save(text,step)
      local safe=store.snap_name(tonumber(key))
      paths[key],snaps[safe]=safe,bytes
    end
  end
  r.snapshots=paths
  for i,m in ipairs(r.moves) do m.snap=paths[tostring(i)] end
  if not preview and (r.start or {}).from=="snapshot" and not r.snapshots["0"] then
    if not zipped then error("Continued replay needs the ZIP",0) end
    error("Missing starting snapshot")
  end
  return r,snaps
end

local function import(data,zipped,check,repair)
  local ok,r,snaps=pcall(S.decode,data,zipped,false,check)
  if not ok then return nil,r=="Continued replay needs the ZIP" and r or "Invalid replay" end
  local id=S.identity(r,check)
  check()
  -- Reuse a superset only. Save upgrades separately so failed writes and
  -- partially overlapping imports cannot destroy an existing recording.
  local best,coverage=nil,-1
  repair()
  local names=byId[id] or {}
  table.sort(names,function(a,b) return rows[a].count>rows[b].count end)
  for i,name in ipairs(names) do
    if best and coverage>=rows[name].count then break end
    check("Checking matches",i,#names)
    local valid,count=pcall(function()
      local other=assert(store.load(name,check))
      if S.identity(other,check)~=id then return end
      local n=0
      for key,path in pairs(other.snapshots) do
        check()
        if path:match("^snaps/[%w_%-]+%.jkr$") and fs.exists(other._dir.."/"..path) then
          n=n+1
        elseif r.snapshots[key] then return end
      end
      for key in pairs(r.snapshots) do if not other.snapshots[key] then return end end
      return n
    end)
    if valid and count and count>coverage then best,coverage=name,count end
  end
  check()
  if best then return best end
  local i=1
  while fs.exists(store.ROOT.."/import"..i) or fs.exists(store.ROOT.."/import"..i.."/replay.json") do i=i+1 end
  local name="import"..i
  local dir=store.join(store.ROOT,name)
  local written={}
  local function write(path,bytes)
    written[#written+1]=dir.."/"..path
    assert(fs.write(written[#written],bytes))
  end
  local saved=pcall(function()
    assert(fs.mkdir(dir.."/snaps"))
    local n=0
    for _ in pairs(snaps) do n=n+1 end
    for path,bytes in pairs(snaps) do
      check("Saving",#written+1,n+1)
      write(path,bytes)
    end
    check("Saving",n+1,n+1)
    r._dir,r._name=nil,nil
    write("replay.json",json.encode(r,nil,check))
  end)
  if not saved then
    for _,path in ipairs(written) do fs.remove(path) end
    fs.remove(dir.."/snaps")
    fs.remove(dir)
    return nil,"Could not save replay"
  end
  pcall(S.written,name,r)
  return name
end

function S.import(data,zipped,step,maintenance)
  local started=os.clock()
  local function check(...)
    if step then step(...) else assert(os.clock()-started<=36) end
  end
  -- Existing libraries may predate the index. Charge only input work to
  -- the replay timeout, while keeping repairs cancellable and frame sliced.
  local function repair()
    local before=os.clock()
    if maintenance then maintenance(true) end
    S.library(step or function() end)
    if maintenance then maintenance(false) end
    started=started+(os.clock()-before)
  end
  local ok,name,why=pcall(import,data,zipped,check,repair)
  if not ok then return nil,"Invalid replay" end
  return name,why
end

local function label(s)
  return (tostring(s or "Unknown"):lower():gsub("^%l",string.upper))
end

function S.pack(name,work)
  local r=assert(store.load(name,work))
  local h,dir=r.header,r._dir
  r._dir,r._name=nil,nil
  local res=h.result or {}
  local title=string.format("%s %s deck %s stake %s ante %s",h.seed,label(h.deck),label(h.stake),
    (res.outcome or "unknown"):lower(),res.ante or "-")
  title=title:gsub("[^%w %-]","_"):sub(1,170)..".zip"
  local keys,original=store.snapshot_indices(r),r.snapshots
  local expanded,step={},1
  local required=(r.start or {}).from=="snapshot"
  if required and not original["0"] then error("Missing "..store.snap_name(0),0) end
  repeat
    local entries,size,total={},22,0
    r.snapshots=json.obj()
    for i=1,#keys,step do
      if work then work("Exporting snapshots",i,#keys) end
      local key=tostring(keys[i])
      local path=original[key]
      assert(path:match("^snaps/[%w_%-]+%.jkr$"))
      local data=fs.read(dir.."/"..path)
      if not data and required and key=="0" then error("Missing "..path,0) end
      -- Match both the ZIP entry and nested save limits of the importer.
      -- Cache only lengths across thinning attempts.
      if not expanded[key] then
        local n=data and #data or math.huge
        if n<=zip.file_limit and data:sub(1,6)~="return" then
          local ok,text=pcall(zip.inflate,data,zip.file_limit,work)
          n=ok and #text or math.huge
        end
        expanded[key]=n
      end
      local n=expanded[key]
      if n<=zip.file_limit and total+n<=snapshot_budget then
        total=total+n
        size=size+#data+76+2*#path
        if size>S.limit then break end
        entries[#entries+1]={path,data}
        r.snapshots[key]=path
      elseif required and key=="0" then
        error("Cannot export starting snapshot")
      end
    end
    if #entries<#keys then h.snapshots_thinned={original=#keys,kept=#entries} end
    for i,m in ipairs(r.moves) do if m.snap then m.snap=r.snapshots[tostring(i)] end end
    local data=json.encode(r,nil,work)
    if #data<=zip.file_limit and size+#data+98<=S.limit and #entries<4096 then
      entries[#entries+1]={"replay.json",data}
      return zip.write(entries,work),title
    end
    step=step*2
  until step>math.max(1,#keys)*2
  error("Replay too large")
end
return S
