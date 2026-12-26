-- Minimal JSON reader / writer (own code). Reads what Python's json module writes (including NaN / Infinity) and writes
-- the same dialect. Empty objects read from a file keep their identity (json.object_mt) so that a round trip does not
-- turn {} into [].
local M = {}

local OBJ = { __name = "json_object" }
M.object_mt = OBJ

function M.obj(t)
  return setmetatable(t or {}, OBJ)
end

local sfind, ssub, sbyte, schar, sformat = string.find, string.sub, string.byte, string.char, string.format
local floor = math.floor

-- ---------------------------------------------------------------- decode
local ESC = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f", n = "\n", r = "\r", t = "\t" }

local function utf8_of(cp)
  if cp < 0x80 then
    return schar(cp)
  elseif cp < 0x800 then
    return schar(0xC0 + floor(cp / 0x40), 0x80 + cp % 0x40)
  elseif cp < 0x10000 then
    return schar(0xE0 + floor(cp / 0x1000), 0x80 + floor(cp / 0x40) % 0x40, 0x80 + cp % 0x40)
  end
  return schar(0xF0 + floor(cp / 0x40000), 0x80 + floor(cp / 0x1000) % 0x40, 0x80 + floor(cp / 0x40) % 0x40,
    0x80 + cp % 0x40)
end

local function fail(s, i, msg)
  local line = 1
  for _ in ssub(s, 1, i):gmatch("\n") do
    line = line + 1
  end
  error(sformat("json: %s at byte %d (line %d)", msg, i, line), 0)
end

local parse_value

local function skip_ws(s, i)
  local _, e = sfind(s, "^[ \t\r\n]*", i)
  return e + 1
end

local function parse_string(s, i, work)
  -- s[i] == '"'
  local j = i + 1
  local buf
  while true do
    local a = sfind(s, '["\\]', j)
    if not a then
      fail(s, i, "unterminated string")
    end
    local c = sbyte(s, a)
    if c == 34 then
      if buf then
        buf[#buf + 1] = ssub(s, j, a - 1)
        return table.concat(buf), a + 1
      end
      return ssub(s, j, a - 1), a + 1
    end
    buf = buf or {}
    if work and #buf%512==0 then work.step() end
    if #buf>65536 then fail(s,i,"too many escapes") end
    buf[#buf + 1] = ssub(s, j, a - 1)
    local e = ssub(s, a + 1, a + 1)
    if e == "u" then
      local hex = ssub(s, a + 2, a + 5)
      if not hex:match("^%x%x%x%x$") then
        fail(s, a, "bad \\u escape")
      end
      local cp = tonumber(hex, 16)
      j = a + 6
      if cp >= 0xD800 and cp < 0xDC00 and ssub(s, j, j + 1) == "\\u" then
        local lo = tonumber(ssub(s, j + 2, j + 5), 16)
        if lo and lo >= 0xDC00 and lo < 0xE000 then
          cp = 0x10000 + (cp - 0xD800) * 0x400 + (lo - 0xDC00)
          j = j + 6
        end
      end
      buf[#buf + 1] = utf8_of(cp>=0xD800 and cp<=0xDFFF and 0xFFFD or cp)
    else
      local r = ESC[e]
      if not r then
        fail(s, a, "bad escape")
      end
      buf[#buf + 1] = r
      j = a + 2
    end
  end
end

function parse_value(s, i, depth, work)
  if work then
    work.nodes=work.nodes+1
    assert(work.nodes<=250000)
    if work.nodes%512==0 then work.step() end
  end
  depth = (depth or 0) + 1
  if depth > 80 then fail(s, i, "too deeply nested") end
  i = skip_ws(s, i)
  local c = sbyte(s, i)
  if c == 123 then -- {
    local t = {}
    i = skip_ws(s, i + 1)
    if sbyte(s, i) == 125 then
      return setmetatable(t, OBJ), i + 1
    end
    while true do
      i = skip_ws(s, i)
      if sbyte(s, i) ~= 34 then
        fail(s, i, "object key expected")
      end
      local k
      k, i = parse_string(s, i, work)
      i = skip_ws(s, i)
      if sbyte(s, i) ~= 58 then
        fail(s, i, "':' expected")
      end
      t[k], i = parse_value(s, i + 1, depth, work)
      i = skip_ws(s, i)
      local d = sbyte(s, i)
      if d == 44 then
        i = i + 1
      elseif d == 125 then
        return t, i + 1
      else
        fail(s, i, "',' or '}' expected")
      end
    end
  elseif c == 91 then -- [
    local t, n = {}, 0
    i = skip_ws(s, i + 1)
    if sbyte(s, i) == 93 then
      return t, i + 1
    end
    while true do
      local v
      v, i = parse_value(s, i, depth, work)
      n = n + 1
      t[n] = v
      i = skip_ws(s, i)
      local d = sbyte(s, i)
      if d == 44 then
        i = i + 1
      elseif d == 93 then
        return t, i + 1
      else
        fail(s, i, "',' or ']' expected")
      end
    end
  elseif c == 34 then
    return parse_string(s, i, work)
  elseif c == 116 and ssub(s, i, i + 3) == "true" then
    return true, i + 4
  elseif c == 102 and ssub(s, i, i + 4) == "false" then
    return false, i + 5
  elseif c == 110 and ssub(s, i, i + 3) == "null" then
    return nil, i + 4
  elseif c == 78 and ssub(s, i, i + 2) == "NaN" then
    return 0 / 0, i + 3
  elseif c == 73 and ssub(s, i, i + 7) == "Infinity" then
    return math.huge, i + 8
  elseif c == 45 and ssub(s, i, i + 8) == "-Infinity" then
    return -math.huge, i + 9
  end
  local a, b = sfind(s, "^-?%d+%.?%d*[eE]?[+-]?%d*", i)
  if not a then
    fail(s, i, "value expected")
  end
  return assert(tonumber(ssub(s, a, b))), b + 1
end

function M.decode(s,step)
  local v, i = parse_value(s, 1, 0, step and {nodes=0,step=step})
  i = skip_ws(s, i)
  if i <= #s then
    fail(s, i, "trailing characters")
  end
  return v
end

-- ---------------------------------------------------------------- encode
local function enc_string(s)
  return '"' .. s:gsub('[%c"\\]', function(c)
    if c == '"' then
      return '\\"'
    elseif c == "\\" then
      return "\\\\"
    elseif c == "\n" then
      return "\\n"
    elseif c == "\r" then
      return "\\r"
    elseif c == "\t" then
      return "\\t"
    end
    return sformat("\\u%04x", sbyte(c))
  end) .. '"'
end

local function enc_number(v)
  if v ~= v then
    return "NaN"
  elseif v == math.huge then
    return "Infinity"
  elseif v == -math.huge then
    return "-Infinity"
  elseif floor(v) == v and v > -1e15 and v < 1e15 then
    return v == 0 and "0" or sformat("%.0f", v) -- ("%d" wraps at 32 bits in the shipped game)
  end
  return sformat("%.17g", v)
end

local function is_array(t)
  if getmetatable(t) == OBJ then
    return false
  end
  local n = 0
  for _ in pairs(t) do
    n = n + 1
  end
  if n == 0 then
    return true
  end
  for i = 1, n do
    if t[i] == nil then
      return false
    end
  end
  return true
end

local function enc(v, out, indent, level, work)
  if work then
    work.nodes=work.nodes+1
    if work.nodes%512==0 then work.step() end
  end
  local tv = type(v)
  if tv == "number" then
    out[#out + 1] = enc_number(v)
  elseif tv == "string" then
    out[#out + 1] = enc_string(v)
  elseif tv == "boolean" then
    out[#out + 1] = v and "true" or "false"
  elseif tv == "table" then
    local nl, pad, pad2 = "", "", ""
    if indent then
      nl = "\n"
      pad = string.rep(indent, level + 1)
      pad2 = string.rep(indent, level)
    end
    if is_array(v) then
      if #v == 0 then
        out[#out + 1] = "[]"
        return
      end
      out[#out + 1] = "[" .. nl
      for i = 1, #v do
        out[#out + 1] = pad
        enc(v[i], out, indent, level + 1, work)
        out[#out + 1] = (i < #v) and ("," .. nl) or nl
      end
      out[#out + 1] = pad2 .. "]"
    else
      local keys = {}
      for k in pairs(v) do
        keys[#keys + 1] = tostring(k)
      end
      table.sort(keys)
      if #keys == 0 then
        out[#out + 1] = "{}"
        return
      end
      out[#out + 1] = "{" .. nl
      for i, k in ipairs(keys) do
        local x = v[k]
        if x == nil then
          x = v[tonumber(k)]
        end
        out[#out + 1] = pad .. enc_string(k) .. (indent and ": " or ":")
        enc(x, out, indent, level + 1, work)
        out[#out + 1] = (i < #keys) and ("," .. nl) or nl
      end
      out[#out + 1] = pad2 .. "}"
    end
  else
    out[#out + 1] = "null"
  end
end

-- indent: nil = compact, a string (e.g. " ") = pretty
function M.encode(v, indent, step)
  local out = {}
  enc(v, out, indent, 0, step and {nodes=0,step=step})
  return table.concat(out)
end

return M
