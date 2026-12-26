local function read(name)
  local f = assert(io.open(arg[1] .. "/" .. name, "rb"))
  local data = f:read("*a")
  f:close()
  return data
end
local files, fs = {}, {}
function fs.read(p) return files[p] end
function fs.exists(p) return files[p] ~= nil end
function fs.mkdir(p) files[p] = true return true end
function fs.write(p, s) files[p] = s return true end
function fs.remove(p) files[p] = nil end
function fs.list() return {"import1"} end
local R = {host = {fs = fs}}
for _, name in ipairs({"json","moments","store","moves","archive","share"}) do
  R[name] = assert(loadfile("src/" .. name .. ".lua"))(R)
end
local S = R.share
for i=0,tonumber(arg[2])-1 do
  assert(not S.import(read(i .. ".zip"), true), i)
  assert(not next(files), i)
end
local name = assert(S.import(read("old.zip"), true))
assert(name == "import1")
assert(not files["BalatroReplays/import1/main.lua"])
assert(S.import(read("root.zip"), true) == name)
assert(S.import(read("replay.json"), false) == name)
local data, title = S.pack(name)
assert(title == "97NRJ29H Blue deck Blue stake won ante 12.zip", title)
local out=assert(io.open(arg[1] .. "/export.zip","wb"))
assert(out:write(data))
out:close()


-- Roll back completed files and a partially written manifest.
local original_write=fs.write
fs.write=function(p,s)
  original_write(p,s)
  return not p:match("json$")
end
assert(not S.import(read("replay.json"):gsub("97NRJ29H","OTHER"),false))
assert(not files["BalatroReplays/import2/replay.json"])
fs.write=original_write

local raw=read("replay.json")
local replay=R.json.decode(raw)
local savedir="BalatroReplays/import1/"
local snapshot=files[savedir.."snaps/s0000.jkr"]
replay.snapshots={["0"]="snaps/s0000.jkr"}
for i=2,12 do
  replay.moves[i]={i=i,ante=1,kind="select",rpc={{"select",R.json.obj()}}}
  local path=R.store.snap_name(i)
  files[savedir..path]=snapshot
  replay.snapshots[tostring(i)]=path
end
files[savedir.."replay.json"]=R.json.encode(replay)
local all=S.pack(name)
S.limit=#all-1
local smaller=S.pack(name)
local thin=S.decode(smaller,true)
assert(#smaller<=S.limit and thin.header.snapshots_thinned.kept==6)
assert(thin.snapshots["0"] and #thin.moves==12)
assert(not R.store.load(name).header.snapshots_thinned)
S.limit=9999999

-- A ZIP below the sharing cap can still exceed the reader's per-file limit.
local first=savedir.."snaps/s0000.jkr"
files[first]=string.rep("x",8000001)
local trimmed=S.decode((S.pack(name)),true)
assert(not trimmed.snapshots["0"] and trimmed.header.snapshots_thinned.kept==11)
replay.start={from="snapshot"}
files[savedir.."replay.json"]=R.json.encode(replay)
assert(not pcall(S.pack,name),"Continue needs snapshot zero")
files[first]=snapshot
local limit=R.archive.file_limit
-- Simulate a nested save expanding past the reader limit.
local inflate=R.archive.inflate
R.archive.inflate=function(data,cap)
  assert(cap==limit)
  error("expanded size exceeded")
end
assert(not pcall(S.pack,name))
R.archive.inflate=inflate
assert(S.decode((S.pack(name)),true).snapshots["0"])
replay.start=nil
files[savedir.."replay.json"]=R.json.encode(replay)

-- Drive the list against in-memory LOVE and Steamodded stand-ins.
local folder
R.host.now=function() return 1 end
R.player={active=false}
G={STATE=1,STATES={MENU=1}}
love={system={openURL=function(url) folder=url end},filesystem=fs,
  graphics=setmetatable({getDimensions=function() return 1920,1080 end},
    {__index=function() return function() end end})}
fs.getSaveDirectory=function() return "/test" end
fs.getDirectoryItems=function() return {"friend.zip"} end
fs.getInfo=function(p) if files[p] then return {type="file",size=#files[p]} end end
files["BalatroReplays/friend.zip"]=read("root.zip")
R.overlay={font=function() return {getHeight=function() return 16 end} end,
  text=function() end,fit=function(_,s) return s end}
R.exchange=assert(loadfile("src/exchange.lua"))(R)
local B=assert(loadfile("src/browser.lua"))(R)
R.browser=B
local function drain()
  for i=1,100 do
    if not R.exchange.job then return end
    R.exchange.update()
  end
  error("import stalled")
end
B.open()
B.draw()
B.draw()
assert(#B.entries==2 and B.entries[2].source)
-- The source sorts below import1, but the new folder import2 sorts above it.
fs.list=function()
  return files["BalatroReplays/import2/replay.json"] and {"import1","import2"} or {"import1"}
end
B.on_mousepressed(500,280,1)
B.on_mousepressed(500,280,1)
drain()
assert(files["BalatroReplays/import2/replay.json"])
assert(B.entries[B.sel].name=="import2", "double-click lost the imported replay")
-- Folder order differs from date order. Keep the chosen run on reopening.
local newer=R.json.decode(files["BalatroReplays/import2/replay.json"])
newer.header.recorded="2026-12-26T18:00:00"
files["BalatroReplays/import2/replay.json"]=R.json.encode(newer)
B.entries,B.sel={},1
B.open()
B.draw()
B.draw()
assert(B.sel==1 and B.entries[1].name=="import2","newest replay not selected")
B.on_key("down")
B.close()
B.open()
assert(B.entries[B.sel].name=="import1","selection changed on reopening")
files["BalatroReplays/import2/replay.json"]=raw
local file={open=function() return true end,close=function() end,
  read=function() return raw end,getSize=function() return #raw end}
R.exchange.drop(file,false)
drain()
assert(B.entries[B.sel].name=="import2")
B.on_key("e")
drain()
assert(folder=="file:///test/BalatroReplays" and files["BalatroReplays/"..title])
B.on_mousepressed(1500,170,1)
drain()
assert(files["BalatroReplays/"..title:sub(1,-5).." (2).zip"])
B.entries[1].ante,B.entries[2].ante=1,9
B.entries[1].best,B.entries[2].best=100,10
B.on_key("s")
assert(B.entries[1].ante==9)
B.on_key("s")
assert(B.entries[1].best==100)
B.close()
R.player.active=true
raw=raw:gsub("97NRJ29H","THIRD")
R.exchange.drop(file,false)
R.exchange.update()
assert(not B.is_open and not files["BalatroReplays/import3/replay.json"])
R.player.active=false
drain()
assert(B.is_open and files["BalatroReplays/import3/replay.json"])
print("PASS rollback, thinning, list discovery, selection, key, button, sorting and quiet drop")

R.host.log=function() end
local recorder=assert(loadfile("src/recorder.lua"))(R)
local rec=R.json.decode(read("replay.json"))
rec._name,rec._dir="sample","BalatroReplays/sample"
rec.moves[1]={i=1,kind="play",ante=1,ante_after=1,cleared=true,req=300,score_after=512,
  play={score=512,hand="Flush"},rpc={{"play",{cards={0,1,2,3,4}}}}}
G.GAME={dollars=21}
G.jokers={cards={{config={center={key="j_joker",name="Joker"}},edition={type="foil"}}}}
recorder.cur={r=rec,started=-25}
recorder.finish("abandoned")
local result=R.store.load("sample").header.result
assert(result.best_hand==512 and result.best_hand_type=="Flush")
assert(result.blinds_beaten==1 and result.final_money==21 and result.play_seconds==26)
assert(result.final_jokers[1].edition=="foil" and result.final_jokers[1].key=="j_joker")
local vector=read("vector")
for _,level in ipairs({0,1,9}) do
  local packed=read("vector"..level)
  assert(R.archive.inflate(packed,#vector)==vector)
  assert(not pcall(R.archive.inflate,packed,#vector-1))
end
print("PASS recorder fields and bounded multi-block inflation")

-- Simulate nativefs without touching a real home directory or opening a folder.
local getenv,open=os.getenv,io.open
for _,case in ipairs({
  {{USERPROFILE="C:\\Users\\A B"}, "C:/Users/A B/Downloads"},
  {{HOME="/Users/A"}, "/Users/A/Downloads"},
  {{HOME="/home/a"}, "/home/a/Received", 'XDG_DOWNLOAD_DIR="$HOME/Received"'},
  {{HOME="/home/a",USERPROFILE="C:/users/steamuser"}, "Z:/home/a/Downloads"},
  {{HOME="/home/a",USERPROFILE="C:/users/steamuser"}, "Z:/home/a/Received",
    'XDG_DOWNLOAD_DIR="$HOME/Received"'},
}) do
  local env,dir,config=unpack(case)
  local saved={}
  os.getenv=function(key) return env[key] end
  io.open=function(path)
    if config and path==(env.USERPROFILE and "Z:" or "")..env.HOME.."/.config/user-dirs.dirs" then
      return {read=function() return config end, close=function() end}
    end
  end
  NFS={
    getInfo=function(p)
      if p==dir then return {type="directory"} end
      if env.HOME and env.USERPROFILE and p==env.USERPROFILE.."/Downloads" then
        return {type="directory"} -- Wine prefix also has a Downloads folder
      end
      if saved[p] then return {type="file",size=#saved[p]} end
    end,
    write=function(p,s) saved[p]=s return true end,
    read=function(p) return saved[p] end,
    getDirectoryItems=function(p) assert(p==dir) return {title,"replay.json"} end,
  }
  local X=assert(loadfile("src/exchange.lua"))(R)
  assert(X.export("import2")==title and saved[dir.."/"..title],dir)
  local url=(dir:sub(1,1)=="/" and "file://" or "file:///")..dir:gsub(" ","%%20")
  assert(folder==url,folder)
  saved[dir.."/replay.json"]=raw
  local next_file=X.scan()
  next_file() -- friend.zip in the save directory
  local zip,bare=next_file(),next_file()
  assert(zip.source.path==dir.."/"..title and zip.source.zipped)
  assert(bare.seed=="THIRD" and not bare.source.zipped)
end
os.getenv,io.open,NFS=getenv,open,nil
print("PASS simulated Windows, macOS, Linux XDG and Proton Downloads")
