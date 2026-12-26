-- Isolated in-memory LOVE host. Run from replay_mod.
local raw=[=[{"schema":"balatro-replay/3","header":{"seed":"AAA","deck":"BLUE","stake":"BLUE"},"moves":[{"i":1,"words":"x","rpc":[["select",{}]]}]}]=]
local failures=0
local function test(label,fn)
  local files,fs={},{}
  function fs.read(p) return files[p],files[p] and #files[p] end
  function fs.write(p,s) files[p]=s return true end
  function fs.exists(p) return files[p]~=nil end
  function fs.mkdir() return true end
  function fs.remove(p) files[p]=nil end
  function fs.list()
    local t={}
    for p in pairs(files) do
      local n=p:match("^BalatroReplays/([^/]+)/replay%.json$")
      if n then t[#t+1]=n end
    end
    return t
  end
  function fs.getInfo(p) if files[p] then return {size=#files[p],modtime=1,type="file"} end end
  function fs.getDirectoryItems() return {} end
  function fs.getSaveDirectory() return "/test" end
  love={filesystem=fs,system={openURL=function() end}}
  G={STATE=1,STATES={MENU=1}}
  local R={host={fs=fs,now=os.clock},player={}}
  for _,k in ipairs{"json","moments","store","moves","archive","share","exchange","browser"} do
    R[k]=assert(loadfile("src/"..k..".lua"))(R)
  end
  local X=R.exchange
  local function drop(s)
    X.drop({open=function() return true end,close=function() end,
      getSize=function() return #s end,read=function() return s end},false)
  end
  local function drain()
    for i=1,5000 do if not X.job then return i-1 end X.update() end
    error("stalled")
  end
  local ok,why=pcall(fn,R,files,drop,drain)
  print(ok and "PASS" or "FAIL",label,why or "")
  if not ok then failures=failures+1 end
end
local first="BalatroReplays/import1/replay.json"
test("persistent index and changed folders",function(R,f)
  local S=R.share
  assert(S.import(raw,false))
  local r=R.store.load("import1")
  r._name,r._dir,r.header.seed="rec","BalatroReplays/rec","BBB"
  assert(R.store.save(r))
  R.share=assert(loadfile("src/share.lua"))(R)
  local load,n=R.store.load,0
  R.store.load=function(...) n=n+1 return load(...) end
  R.browser.open()
  assert(#R.browser.entries==2 and not R.browser.entries[1].pending and n==0)
  assert(R.share.import(raw:gsub("AAA","CCC"),false) and n==0)
  f[first]=raw:gsub("AAA","CHANGED")
  assert(R.share.import(f[first],false)=="import1")
  f[first]=nil
  R.browser.open()
  assert(#R.browser.entries==2)
end)
test("two drops and two results",function(R,f,drop,drain)
  drop(raw) drop(raw:gsub("AAA","BBB")) drain()
  assert(#R.host.fs.list()==2 and #R.exchange.results==2)
end)
test("immediate run notice and deferred reads",function(R,f,drop,drain)
  G.STATE=2
  drop(raw) drop(raw:gsub("AAA","BBB"))
  R.exchange.update()
  assert(not next(f) and R.browser.message.text:find("opens at the menu"))
  G.STATE=1 drain()
  assert(#R.host.fs.list()==2)
end)
test("25 ms slices and idle time excluded",function(R,f,drop,drain)
  local t=0
  R.host.now=function() t=t+.005 return t end
  R.share.import=function(_,_,step) for i=1,100 do step() end return "ok" end
  drop(raw)
  local frames=0
  while R.exchange.job and frames<120 do t=t+30 R.exchange.update() frames=frames+1 end
  assert(frames>=17 and frames<30,frames)
end)
test("continued JSON needs ZIP",function(R)
  local r=R.json.decode(raw)
  r.start={from="snapshot"}
  local name,why=R.share.import(R.json.encode(r),false)
  assert(not name and why:find("ZIP"),why)
end)
test("export yields and can be cancelled",function(R,f,drop,drain)
  drop(raw) drain()
  local t=0
  R.host.now=function() t=t+.01 return t end
  R.browser.on_key("e")
  assert(R.exchange.job)
  R.exchange.update()
  assert(R.browser.message.text:find("Esc"))
  R.browser.on_key("escape") drain()
  for p in pairs(f) do assert(not p:match("%.zip$")) end
  R.browser.on_key("e")
  assert(drain()>1 and R.browser.message.text:match("%.zip$"))
end)
if arg[1]=="timing" then
  local function disk(path)
    local file=assert(io.open("../showcase/replays/BLK00002/"..path,"rb"))
    local bytes=file:read("*a")
    file:close()
    return bytes
  end
  local manifest=disk("replay.json")
  test("285 moves, in-memory export and import",function(R,f)
    local r=R.json.decode(manifest)
    assert(#r.moves==285)
    f[first]=manifest
    for _,path in pairs(r.snapshots) do f["BalatroReplays/import1/"..path]=disk(path) end
    local function measure(label)
      local frames,worst,wall,active=0,0,0,0
      while R.exchange.job do
        local t=os.clock()
        R.exchange.update()
        local dt=os.clock()-t
        frames,worst=frames+1,math.max(worst,dt)
        active,wall=active+dt,wall+math.max(1/60,dt)
        assert(frames<5000)
      end
      print(label,"frames",frames,"active seconds",active,"estimated seconds at 60 Hz",wall,"worst slice",worst)
      assert(frames>1 and R.browser.message.kind=="info",R.browser.message.text)
      return wall
    end
    R.browser.open()
    R.browser.on_key("e")
    measure("export")
    local z=assert(f["BalatroReplays/"..R.browser.message.text])
    for path in pairs(f) do f[path]=nil end
    R.exchange.drop({open=function() return true end,close=function() end,
      getSize=function() return #z end,read=function() return z end},true)
    local wall=measure("import")
    assert(f[first] and #R.json.decode(f[first]).moves==285)
    print(wall<4 and "Timing target met" or "Timing target missed")
  end)
  test("1500 existing recordings",function(R,f,drop,drain)
    for i=1,1500 do f["BalatroReplays/a"..i.."/replay.json"]=manifest end
    local load,loads=R.store.load,0
    R.store.load=function(...) loads=loads+1 return load(...) end
    local function measure(s)
      local t=os.clock()
      loads=0
      drop(s)
      local frames=drain()
      print("library seconds",os.clock()-t,"frames",frames,"manifest loads",loads)
      assert(R.browser.message.kind=="info",R.browser.message.text)
    end
    measure(raw)
    assert(f[first] and loads==1500)
    measure(raw:gsub("AAA","BBB"))
    assert(loads==0 and #R.browser.entries==1502)
    measure(raw)
    assert(loads==1 and #R.browser.entries==1502)
  end)
end
assert(failures==0,failures.." failures")
