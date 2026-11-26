#!/usr/bin/env python3
"""Extract Balatro item-prototype tables from vendor/balatro_src/game.lua
into tools/extract_content/content.json and engine/src/content.rs.

Method: the Lua table literals for `self.P_CENTERS`, `self.P_BLINDS` and
`self.P_TAGS` (inside `Game:init_item_prototypes`, game.lua:216) are cut
out by brace matching, wrapped in a tiny Lua chunk that stubs the two
functions those literals call (`localize`, `HEX`), executed under LuaJIT,
and dumped as JSON via an embedded Lua serializer. Sprite coordinates
(`pos`, `soul_pos`) and function values are skipped. Everything else is
kept verbatim so the dump is a faithful, deterministic ground truth.

Regenerate with:
    python tools/extract_content/extract.py
(from the repo root; requires `luajit` on PATH)
"""

import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GAME_LUA = os.path.join(REPO, "vendor", "balatro_src", "game.lua")
OUT_JSON = os.path.join(REPO, "tools", "extract_content", "content.json")
OUT_RS = os.path.join(REPO, "engine", "src", "content.rs")


# ---------------------------------------------------------------------------
# 1. Cut the table literals out of game.lua by brace matching.
# ---------------------------------------------------------------------------

def find_table_literal(src, marker):
    """Return (literal_text, start_line, end_line) for `marker = { ... }`.

    Brace matching skips Lua single/double-quoted strings and `--` line
    comments so braces inside them cannot desync the scan.
    """
    idx = src.find(marker)
    if idx < 0:
        raise SystemExit("marker not found in game.lua: " + marker)
    start = src.index("{", idx + len(marker) - 1)
    i = start
    depth = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == "-" and src.startswith("--", i):
            # line comment (the prototype regions contain no long comments)
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if c in ("'", '"'):
            quote = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    break
                i += 1
            i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                literal = src[start : i + 1]
                start_line = src.count("\n", 0, idx) + 1
                end_line = src.count("\n", 0, i) + 1
                return literal, start_line, end_line
        i += 1
    raise SystemExit("unbalanced braces for marker: " + marker)


# ---------------------------------------------------------------------------
# 2. Lua chunk: stubs + literals + table->JSON serializer.
# ---------------------------------------------------------------------------

LUA_JSON = r"""
-- stubs for the only two calls made inside the table literals
localize = function(s) return s end
HEX = function(s) return s end

local SKIP_KEYS = { pos = true, soul_pos = true }

local function esc(s)
    s = s:gsub('\\', '\\\\'):gsub('"', '\\"')
    s = s:gsub('\n', '\\n'):gsub('\r', '\\r'):gsub('\t', '\\t')
    s = s:gsub('%c', function(c) return string.format('\\u%04x', c:byte()) end)
    return '"' .. s .. '"'
end

local function num(v)
    if v ~= v or v == math.huge or v == -math.huge then
        error('non-finite number in prototype table')
    end
    if v == math.floor(v) and math.abs(v) < 2^53 then
        return string.format('%d', v)
    end
    return string.format('%.14g', v)
end

local function is_array(t)
    local count = 0
    for k in pairs(t) do
        if type(k) ~= 'number' then return false end
        count = count + 1
    end
    return count == #t and count > 0
end

local encode
encode = function(v)
    local tv = type(v)
    if tv == 'nil' then return 'null' end
    if tv == 'boolean' then return v and 'true' or 'false' end
    if tv == 'number' then return num(v) end
    if tv == 'string' then return esc(v) end
    if tv == 'table' then
        if is_array(v) then
            local parts = {}
            for i = 1, #v do
                if type(v[i]) == 'function' then
                    parts[#parts + 1] = 'null'
                else
                    parts[#parts + 1] = encode(v[i])
                end
            end
            return '[' .. table.concat(parts, ',') .. ']'
        end
        local keys = {}
        for k in pairs(v) do
            if type(k) == 'string' and not SKIP_KEYS[k]
               and type(v[k]) ~= 'function' then
                keys[#keys + 1] = k
            end
        end
        table.sort(keys)
        local parts = {}
        for _, k in ipairs(keys) do
            parts[#parts + 1] = esc(k) .. ':' .. encode(v[k])
        end
        return '{' .. table.concat(parts, ',') .. '}'
    end
    error('cannot encode type ' .. tv)
end

local data = {
    P_CENTERS = P_CENTERS_LITERAL,
    P_BLINDS = P_BLINDS_LITERAL,
    P_TAGS = P_TAGS_LITERAL,
}
io.write(encode(data))
"""


def run_luajit(centers_lit, blinds_lit, tags_lit):
    chunk = (
        LUA_JSON.replace("P_CENTERS_LITERAL", centers_lit)
        .replace("P_BLINDS_LITERAL", blinds_lit)
        .replace("P_TAGS_LITERAL", tags_lit)
    )
    fd, path = tempfile.mkstemp(suffix=".lua", prefix="balatro_extract_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(chunk)
        proc = subprocess.run(
            ["luajit", path], capture_output=True, text=True, encoding="utf-8"
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise SystemExit("luajit failed on extracted table literals")
        return json.loads(proc.stdout)
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 3. Rust code generation.
# ---------------------------------------------------------------------------

def rs_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def rs_f64(v):
    s = repr(float(v))
    if "." not in s and "e" not in s and "inf" not in s and "nan" not in s:
        s += ".0"
    return s


def cfg_json(entry):
    cfg = entry.get("config", {})
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def center_row(key, e):
    return (
        "    CenterProto { key: %s, order: %d, set: %s, rarity: %d, cost: %d, "
        "name: %s, unlocked: %s, discovered: %s, blueprint_compat: %s, "
        "eternal_compat: %s, perishable_compat: %s, effect: %s, config_json: %s },"
        % (
            rs_str(key),
            int(e.get("order", 0)),
            rs_str(e.get("set", "")),
            int(e.get("rarity", 0)),
            int(e.get("cost", 0)),
            rs_str(e.get("name", "")),
            "true" if e.get("unlocked", False) else "false",
            "true" if e.get("discovered", False) else "false",
            "true" if e.get("blueprint_compat", False) else "false",
            "true" if e.get("eternal_compat", False) else "false",
            "true" if e.get("perishable_compat", False) else "false",
            rs_str(e.get("effect", "")),
            rs_str(cfg_json(e)),
        )
    )


def blind_row(key, e):
    boss = e.get("boss") or {}
    return (
        "    BlindProto { key: %s, name: %s, order: %d, dollars: %d, mult: %s, "
        "boss: %s, boss_min: %d, boss_max: %d, boss_showdown: %s, debuff_json: %s },"
        % (
            rs_str(key),
            rs_str(e.get("name", "")),
            int(e.get("order", 0)),
            int(e.get("dollars", 0)),
            rs_f64(e.get("mult", 0)),
            "true" if e.get("boss") else "false",
            int(boss.get("min", 0)),
            int(boss.get("max", 0)),
            "true" if boss.get("showdown", False) else "false",
            rs_str(json.dumps(e.get("debuff", {}), sort_keys=True,
                              separators=(",", ":"))),
        )
    )


def tag_row(key, e):
    return (
        "    TagProto { key: %s, name: %s, order: %d, min_ante: %d, "
        "config_json: %s },"
        % (
            rs_str(key),
            rs_str(e.get("name", "")),
            int(e.get("order", 0)),
            int(e.get("min_ante", 0)),
            rs_str(cfg_json(e)),
        )
    )


def sorted_items(d, pred):
    items = [(k, v) for k, v in d.items() if pred(k, v)]
    items.sort(key=lambda kv: (kv[1].get("order", 0), kv[0]))
    return items


def main():
    with open(GAME_LUA, "r", encoding="utf-8") as f:
        src = f.read()

    centers_lit, c0, c1 = find_table_literal(src, "self.P_CENTERS = {")
    blinds_lit, b0, b1 = find_table_literal(src, "self.P_BLINDS = {")
    tags_lit, t0, t1 = find_table_literal(src, "self.P_TAGS = {")

    data = run_luajit(centers_lit, blinds_lit, tags_lit)
    centers = data["P_CENTERS"]
    blinds = data["P_BLINDS"]
    tags = data["P_TAGS"]

    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

    categories = [
        ("JOKERS", lambda k, v: k.startswith("j_") and v.get("set") == "Joker"),
        ("TAROTS", lambda k, v: v.get("set") == "Tarot"),
        ("PLANETS", lambda k, v: v.get("set") == "Planet"),
        ("SPECTRALS", lambda k, v: v.get("set") == "Spectral"),
        ("VOUCHERS", lambda k, v: v.get("set") == "Voucher"),
        ("BACKS", lambda k, v: v.get("set") == "Back"),
        ("EDITIONS", lambda k, v: v.get("set") == "Edition"),
        ("ENHANCEMENTS", lambda k, v: v.get("set") == "Enhanced"),
    ]

    lines = []
    a = lines.append
    a("//! GENERATED by tools/extract_content/extract.py — do not edit.")
    a("//!")
    a("//! Item prototype tables extracted from `vendor/balatro_src/game.lua`,")
    a("//! `Game:init_item_prototypes`:")
    a("//! - `self.P_CENTERS` (game.lua:%d-%d)" % (c0, c1))
    a("//! - `self.P_BLINDS`  (game.lua:%d-%d)" % (b0, b1))
    a("//! - `self.P_TAGS`    (game.lua:%d-%d)" % (t0, t1))
    a("//!")
    a("//! Each category array is sorted by `order` ascending, matching how the")
    a("//! game builds `P_CENTER_POOLS` (game.lua:814+). `config_json` is the")
    a("//! entry's `config` subtable as canonical JSON (sorted keys, compact).")
    a("")
    a("/// One `P_CENTERS` prototype (game.lua:%d-%d)." % (c0, c1))
    a("/// Missing fields default to 0 / false / \"\".")
    a("#[derive(Clone, Copy, Debug)]")
    a("pub struct CenterProto {")
    a("    pub key: &'static str,")
    a("    pub order: i32,")
    a("    pub set: &'static str,")
    a("    pub rarity: i32,")
    a("    pub cost: i32,")
    a("    pub name: &'static str,")
    a("    pub unlocked: bool,")
    a("    pub discovered: bool,")
    a("    pub blueprint_compat: bool,")
    a("    pub eternal_compat: bool,")
    a("    pub perishable_compat: bool,")
    a("    pub effect: &'static str,")
    a("    pub config_json: &'static str,")
    a("}")
    a("")
    a("/// One `P_BLINDS` prototype (game.lua:%d-%d). `boss` is true when the" % (b0, b1))
    a("/// entry has a `boss = {min=..,max=..}` subtable; `boss_showdown`")
    a("/// mirrors `boss.showdown` (the five ante-8 finisher blinds).")
    a("#[derive(Clone, Copy, Debug)]")
    a("pub struct BlindProto {")
    a("    pub key: &'static str,")
    a("    pub name: &'static str,")
    a("    pub order: i32,")
    a("    pub dollars: i32,")
    a("    pub mult: f64,")
    a("    pub boss: bool,")
    a("    pub boss_min: i32,")
    a("    pub boss_max: i32,")
    a("    pub boss_showdown: bool,")
    a("    pub debuff_json: &'static str,")
    a("}")
    a("")
    a("/// One `P_TAGS` prototype (game.lua:%d-%d). `min_ante` is 0 when the" % (t0, t1))
    a("/// source has `min_ante = nil` (no ante restriction).")
    a("#[derive(Clone, Copy, Debug)]")
    a("pub struct TagProto {")
    a("    pub key: &'static str,")
    a("    pub name: &'static str,")
    a("    pub order: i32,")
    a("    pub min_ante: i32,")
    a("    pub config_json: &'static str,")
    a("}")

    counts = {}
    for name, pred in categories:
        items = sorted_items(centers, pred)
        counts[name] = len(items)
        a("")
        a("pub static %s: &[CenterProto] = &[" % name)
        for k, v in items:
            a(center_row(k, v))
        a("];")

    blind_items = sorted_items(blinds, lambda k, v: True)
    counts["BLINDS"] = len(blind_items)
    a("")
    a("pub static BLINDS: &[BlindProto] = &[")
    for k, v in blind_items:
        a(blind_row(k, v))
    a("];")

    tag_items = sorted_items(tags, lambda k, v: True)
    counts["TAGS"] = len(tag_items)
    a("")
    a("pub static TAGS: &[TagProto] = &[")
    for k, v in tag_items:
        a(tag_row(k, v))
    a("];")

    a("")
    a("#[cfg(test)]")
    a("mod tests {")
    a("    use super::*;")
    a("")
    a("    fn find<'a>(pool: &'a [CenterProto], key: &str) -> &'a CenterProto {")
    a("        pool.iter().find(|c| c.key == key).unwrap()")
    a("    }")
    a("")
    a("    #[test]")
    a("    fn counts_match_game_lua() {")
    for name, _ in categories:
        a("        assert_eq!(%s.len(), %d);" % (name, counts[name]))
    a("        assert_eq!(BLINDS.len(), %d);" % counts["BLINDS"])
    a("        assert_eq!(TAGS.len(), %d);" % counts["TAGS"])
    a("    }")
    a("")
    a("    #[test]")
    a("    fn pools_sorted_by_order() {")
    for name, _ in categories:
        a("        assert!(%s.windows(2).all(|w| w[0].order <= w[1].order));" % name)
    a("        assert!(BLINDS.windows(2).all(|w| w[0].order <= w[1].order));")
    a("        assert!(TAGS.windows(2).all(|w| w[0].order <= w[1].order));")
    a("    }")
    a("")
    a("    #[test]")
    a("    fn spot_checks() {")
    a("        let j = find(JOKERS, \"j_joker\");")
    a("        assert_eq!(j.cost, 2);")
    a("        assert_eq!(j.rarity, 1);")
    a("        assert_eq!(j.config_json, \"{\\\"mult\\\":4}\");")
    a("        assert_eq!(find(TAROTS, \"c_fool\").set, \"Tarot\");")
    a("        assert_eq!(find(VOUCHERS, \"v_overstock_norm\").name, \"Overstock\");")
    a("        assert_eq!(find(SPECTRALS, \"c_soul\").name, \"The Soul\");")
    a("        assert_eq!(find(BACKS, \"b_red\").name, \"Red Deck\");")
    a("        let ox = BLINDS.iter().find(|b| b.key == \"bl_ox\").unwrap();")
    a("        assert!(ox.boss && ox.boss_min == 6 && ox.boss_max == 10);")
    a("        assert!(!ox.boss_showdown);")
    a("        let small = BLINDS.iter().find(|b| b.key == \"bl_small\").unwrap();")
    a("        assert!(!small.boss && small.dollars == 3);")
    a("        let neg = TAGS.iter().find(|t| t.key == \"tag_negative\").unwrap();")
    a("        assert_eq!(neg.min_ante, 2);")
    a("    }")
    a("}")
    a("")

    with open(OUT_RS, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

    print("wrote", OUT_JSON)
    print("wrote", OUT_RS)
    for name in [n for n, _ in categories] + ["BLINDS", "TAGS"]:
        print("%-13s %d" % (name, counts[name]))
    # report P_CENTERS entries not covered by any category
    covered = set()
    for _, pred in categories:
        covered.update(k for k, v in centers.items() if pred(k, v))
    leftover = sorted(set(centers) - covered)
    if leftover:
        print("uncategorized P_CENTERS keys (excluded from content.rs):")
        for k in leftover:
            print("  %s (set=%s)" % (k, centers[k].get("set")))


if __name__ == "__main__":
    main()
