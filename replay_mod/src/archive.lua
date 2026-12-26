-- ZIP32, stored or raw DEFLATE. Never mount an untrusted filesystem. LOVE's
-- one-shot decompressor has no output limit, including for nested .jkr data.
local A = {file_limit=8000000}
local band, bxor, shr = bit.band, bit.bxor, bit.rshift
local char, byte, concat = string.char, string.byte, table.concat
local crc = {}
for i=0,255 do
  local c = i
  for _=1,8 do c = bxor(shr(c,1), band(c,1)==1 and 0xedb88320 or 0) end
  crc[i] = c
end
local function checksum(s,step)
  local c = -1
  for i=1,#s do
    if step and i%65536==0 then step() end
    c = bxor(shr(c,8), crc[band(bxor(c,byte(s,i)),255)])
  end
  return bit.bnot(c) % 4294967296
end
A.checksum = checksum

-- Canonical Huffman codes in transmission order.
local function tree(widths)
  local counts, codes, nextcode = {}, {}, {}
  for i=1,15 do counts[i]=0 end
  for _,w in ipairs(widths) do if w>0 then counts[w]=counts[w]+1 end end
  local n = 0
  for w=1,15 do
    nextcode[w], codes[w] = n, {}
    n = n + counts[w]
    assert(n <= 2^w)
    n = n*2
  end
  for i,w in ipairs(widths) do
    if w>0 then
      codes[w][nextcode[w]] = i-1
      nextcode[w] = nextcode[w]+1
    end
  end
  return codes
end
local fixed, distances = {}, {}
for i=0,287 do fixed[i+1] = i<144 and 8 or i<256 and 9 or i<280 and 7 or 8 end
for i=1,32 do distances[i]=5 end
fixed, distances = tree(fixed), tree(distances)
local order = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15}

function A.inflate(s, limit, step)
  local pos, buf, bits = 1,0,0
  local function take(n)
    while bits<n do
      buf = buf + byte(s,pos)*2^bits
      bits,pos = bits+8,pos+1
    end
    local v = band(buf,2^n-1)
    bits,buf = bits-n,shr(buf,n)
    return v
  end
  local function symbol(t)
    local code=0
    for w=1,15 do
      code=code*2+take(1)
      if t[w][code] then return t[w][code] end
    end
    error("invalid code")
  end
  local function dynamic()
    local nl,nd,nc = take(5)+257,take(5)+1,take(4)+4
    local widths = {}
    for i=1,19 do widths[order[i]+1] = i<=nc and take(3) or 0 end
    local lengths, all, dist = tree(widths),{},{}
    while #all<nl+nd do
      local x = symbol(lengths)
      local count = x==16 and take(2)+3 or x==17 and take(3)+3 or x==18 and take(7)+11 or 1
      local v = x==16 and assert(all[#all]) or x>=17 and 0 or x
      for _=1,count do
    if step then step() end all[#all+1]=v end
    end
    assert(#all==nl+nd and all[257]>0)
    for i=nd,1,-1 do dist[i],all[nl+i] = all[nl+i],nil end
    return tree(all),tree(dist)
  end
  local ring,chunks,size = {},{},0
  local function put(c)
    assert(size<limit and c)
    ring[size%32768+1]=c
    size=size+1
    if size%32768==0 then
      chunks[#chunks+1]=concat(ring)
      if step then step() end
    end
  end
  repeat
    if step then step() end
    local last,kind=take(1),take(2)
    if kind==0 then
      take(bits)
      local n=take(16)
      assert(n+take(16)==65535 and pos+n-1<=#s)
      for i=pos,pos+n-1 do put(s:sub(i,i)) end
      pos=pos+n
    else
      assert(kind<3)
      local lit,dist=fixed,distances
      if kind==2 then lit,dist=dynamic() end
      while true do
        local x=symbol(lit)
        if x==256 then break end
        if x<256 then put(char(x))
        else
          assert(x<=285)
          local w=math.floor((x-261)/4)
          local len=x<265 and x-254 or x==285 and 258 or 3+(4+(x-257)%4)*2^w+take(w)
          local d=symbol(dist)
          assert(d<30)
          w=math.floor(d/2)-1
          local back=d<4 and d+1 or 1+(2+d%2)*2^w+take(w)
          assert(back<=size)
          for _=1,len do put(ring[(size-back)%32768+1]) end
        end
      end
    end
  until last==1
  assert(pos==#s+1)
  chunks[#chunks+1]=concat(ring,"",1,size%32768)
  return concat(chunks)
end

local function short(n) return char(n%256,math.floor(n/256)%256) end
local function long(n) return short(n)..short(math.floor(n/65536)) end
function A.write(entries,step)
  local body,index,offset={},{},0
  for i,e in ipairs(entries) do
    if step then step("Writing ZIP",i,#entries) end
    local name,data=e[1],e[2]
    local common=short(20)..short(0)..short(0)..short(0)..short(33)..long(checksum(data,step))
      ..long(#data)..long(#data)..short(#name)..short(0)
    local part="PK\3\4"..common..name..data
    body[#body+1]=part
    index[#index+1]="PK\1\2"..short(20)..common..string.rep("\0",10)..long(offset)..name
    offset=offset+#part
  end
  local directory=concat(index)
  return concat(body)..directory.."PK\5\6"..long(0)..short(#index)..short(#index)..long(#directory)..long(offset)..short(0)
end

function A.read(s, preview, step)
  local function u(i) return byte(s,i)+256*byte(s,i+1) end
  local function v(i) return u(i)+65536*u(i+2) end
  local endpos=#s-21
  while endpos>0 and endpos>=#s-65556 and s:sub(endpos,endpos+3)~="PK\5\6" do endpos=endpos-1 end
  assert(endpos>0 and endpos>=#s-65556 and endpos+21+u(endpos+20)==#s and v(endpos+4)==0)
  local count,first=u(endpos+10),v(endpos+16)+1
  assert(count<=4096 and count==u(endpos+8) and first+v(endpos+12)==endpos)
  local p,total,seen,entries=first,0,{},{}
  for _=1,count do
    if step then step() end
    assert(s:sub(p,p+3)=="PK\1\2" and u(p+34)==0)
    local flags,method,packed,size=u(p+8),u(p+10),v(p+20),v(p+24)
    total=total+size
    assert(size<=A.file_limit and total<=64000000 and band(flags,0xf7f1)==0 and (method==0 or method==8))
    local attr=v(p+38)
    local mode=band(shr(attr,16),0xf000)
    assert((mode==0 or mode==0x8000 or mode==0x4000) and band(attr,1024)==0)
    local n,q=u(p+28),v(p+42)+1
    local name=s:sub(p+46,p+45+n)
    assert(n>0 and n<=512 and not name:find("[\\:%c]") and name:sub(1,1)~="/" and not name:find("//"))
    for part in name:gmatch("[^/]+") do assert(not part:find("[. ]$")) end
    assert(not seen[name:lower()])
    seen[name:lower()]=true
    assert(s:sub(q,q+3)=="PK\3\4" and u(q+6)==flags and u(q+8)==method and u(q+26)==n and s:sub(q+30,q+29+n)==name)
    if band(flags,8)==0 then assert(s:sub(q+14,q+25)==s:sub(p+16,p+27)) end
    local start=q+30+n+u(q+28)
    assert(start+packed<=first)
    entries[#entries+1]={name=name,offset=q,start=start,packed=packed,size=size,method=method,crc=v(p+16)}
    p=p+46+n+u(p+30)+u(p+32)
  end
  assert(p==endpos)
  table.sort(entries,function(a,b) return a.offset<b.offset end)
  local files,prev={},1
  for i,e in ipairs(entries) do
    if step then step("Unpacking",i,count) end
    assert(e.offset>=prev)
    prev=e.start+e.packed
    local manifest=e.name=="replay.json" or e.name:match("^[^/]+/replay%.json$")
    if not preview or manifest then
      local data=s:sub(e.start,prev-1)
      if e.method==8 then data=A.inflate(data,e.size,step) end
      assert(#data==e.size and checksum(data,step)==e.crc)
      if manifest or e.name:match("%.jkr$") then files[e.name]=data end
    end
  end
  return files
end
return A
