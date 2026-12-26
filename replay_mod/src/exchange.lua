-- The Steamodded native filesystem is only used for Downloads. Replay storage
-- always uses LOVE's save directory. Never use a shell or open a dropped path.
local R = ...
local X = {}
local root, share = R.store.ROOT, R.share
local native = rawget(_G,"NFS")
if not native and love.system and love.system.getOS then
  local ok,lib=pcall(require,"nativefs")
  if ok then native=lib end
end

local function downloads()
  if not native then return end
  local home=os.getenv("HOME")
  local profile=os.getenv("USERPROFILE")
  -- Proton can expose both a private Windows profile and the Linux home via Z:.
  local function host_path(path)
    if profile and path:sub(1,1)=="/" then return "Z:"..path end
    return path
  end
  local dirs={}
  local function add(path)
    if path and path~="" then dirs[#dirs+1]=host_path(path):gsub("\\","/") end
  end
  add(os.getenv("XDG_DOWNLOAD_DIR"))
  if home then
    local config=(os.getenv("XDG_CONFIG_HOME") or home.."/.config").."/user-dirs.dirs"
    local f=io.open(host_path(config),"rb")
    if f then
      local dir=(f:read(16384) or ""):match('XDG_DOWNLOAD_DIR="([^"]+)"')
      f:close()
      if dir then add((dir:gsub("^%$HOME",function() return home end))) end
    end
    if home:sub(1,1)=="/" then add(home.."/Downloads") end
  end
  if profile then add(profile.."/Downloads") end
  if home and home:sub(1,1)~="/" then add(home.."/Downloads") end
  for _,dir in ipairs(dirs) do
    local ok,info=pcall(native.getInfo,dir)
    if ok and info and info.type=="directory" then return dir end
  end
end

function X.export(name,step)
  local bytes,title=share.pack(name,step)
  if step then step("Saving ZIP",1,1) end
  local function save(dir,api)
    local file=title
    local i=1
    while api.getInfo(dir.."/"..file) do
      i=i+1
      file=title:sub(1,-5).." ("..i..").zip"
    end
    if api.write(dir.."/"..file,bytes) then return file end
  end
  local dir=downloads()
  local ok,file
  if dir then ok,file=pcall(save,dir,native) end
  if not ok or not file then
    file=assert(save(root,love.filesystem))
    dir=love.filesystem.getSaveDirectory().."/"..root
  end
  dir=dir:gsub("\\","/"):gsub("%%","%%25"):gsub("#","%%23"):gsub(" ","%%20")
  if dir:sub(1,1)~="/" then dir="/"..dir end
  pcall(love.system.openURL,"file://"..dir)
  return file
end

function X.read(source)
  local info=source.api.getInfo(source.path)
  assert(info and info.type=="file" and info.size<=share.input)
  return assert(source.api.read(source.path,info.size))
end

-- Yield between candidates so a large Downloads directory doesn't block F8.
function X.scan()
  return coroutine.wrap(function()
    local function scan(dir,api)
      for _,name in ipairs(api.getDirectoryItems(dir) or {}) do
        local zipped=name:lower():match("%.zip$")~=nil
        if zipped or name:lower()=="replay.json" then
          local source={api=api,path=dir.."/"..name,zipped=zipped}
          local ok,e=pcall(function()
            local start,elapsed=R.host.now(),0
            local function step()
              local dt=R.host.now()-start
              if dt>=0.004 then
                elapsed=elapsed+dt
                assert(elapsed<12)
                coroutine.yield(false)
                start=R.host.now()
              end
            end
            local r=share.decode(X.read(source),zipped,true,step)
            local summary=R.store.describe(r,name)
            summary.source,summary.id=source,share.identity(r,step)
            summary.count=0
            if zipped then
              for _ in pairs(r.snapshots or {}) do summary.count=summary.count+1 end
            end
            return summary
          end)
          coroutine.yield(ok and e or false)
        end
      end
    end
    scan(root,love.filesystem)
    local dir=downloads()
    if dir then scan(dir,native) end
  end)
end

-- Only resume work on the menu. Count active work, excluding frames
-- spent waiting for the game or for the next update.
local function menu()
  return not R.player.active and G and G.STATE==G.STATES.MENU
end

local queue={}
X.results={}
local function start(source)
  local job={elapsed=0,label=source.export and "Exporting 0/1" or "Reading 0/1",
    export=source.export,number=#X.results+1}
  X.job=job
  local function step(label,i,n)
    if label then job.label=label.." "..i.."/"..n end
    assert(not job.cancelled)
    if R.host.now()-job.start>=0.025 then coroutine.yield() end
    assert(not job.cancelled)
  end
  job.thread=coroutine.create(function()
    coroutine.yield()
    assert(not job.cancelled)
    if source.export then return X.export(source.export,step) end
    local data
    if source.file then
      local f=source.file
      assert(f:open("r"))
      local size=f:getSize()
      assert(size<=share.input)
      data=assert(f:read(size))
    else
      data=X.read(source)
    end
    step()
    return share.import(data,source.zipped,step,function(active)
      local now=R.host.now()
      if active then job.elapsed=job.elapsed+now-job.chargeFrom end
      job.maintenance,job.chargeFrom=active,now
    end)
  end)
  job.file=source.file
end

function X.begin(source)
  if X.job then
    queue[#queue+1]=source
  else
    X.results={}
    start(source)
  end
  if not menu() then
    R.browser.say("Replay opens at the menu ("..(1+#queue).." queued)")
    X.notice=R.browser.message
  end
end

function X.drop(file,zipped)
  X.begin({file=file,zipped=zipped})
end

function X.cancel()
  if X.job then X.job.cancelled=true end
end

function X.update()
  local j,b=X.job,R.browser
  if not j or not menu() then return end
  X.notice=nil
  if not b.is_open then b.open() end
  j.start=R.host.now()
  j.chargeFrom=j.start
  local ok,name,why=coroutine.resume(j.thread)
  if not j.maintenance then j.elapsed=j.elapsed+R.host.now()-j.chargeFrom end
  if coroutine.status(j.thread)~="dead" then
    if j.elapsed>=36 then j.cancelled,j.timeout=true,true end
    b.say(j.label.."   Esc to cancel"..(#queue>0 and "   "..#queue.." queued" or ""))
    return
  end
  X.job=nil
  if j.file then pcall(j.file.close,j.file) end
  local message,kind
  if j.cancelled then
    message,kind=(j.export and "Export" or "Import")..(j.timeout and " took too long" or " cancelled"),"warn"
  elseif j.export then
    if ok then message=name
    else message,kind=tostring(name):match("^Missing snaps/.*") or "Export failed","bad" end
  elseif ok and name then
    b.open(name)
    local e=b.entries[b.sel]
    message="Opened "..R.store.clean_text(tostring(e and e.name==name and e.seed or name))
  else
    message,kind=ok and why or "Invalid replay","bad"
  end
  local result={text=message,kind=kind}
  X.results[j.number]=result
  b.say(message,kind)
  if #queue>0 then start(table.remove(queue,1)) end
end
return X
