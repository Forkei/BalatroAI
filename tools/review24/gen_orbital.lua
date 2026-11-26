-- Review finding (section 24.9, fidelity F1): the real game stores the Orbital hands per ante and
-- draws an ante's three hands only once (UI_definitions.lua:1505-1516). Hieroglyph lowers the ante
-- mid-ante, the next blind select is an ante that was already stored: no draw, same hands, the
-- 'orbital' stream stays put, and an Orbital tag taken there levels the STORED hand.
-- Scenario per seed: ante 1 (3 rounds), the first round of ante 2, Hieroglyph in that shop, end shop,
-- Big tag := Orbital, skip Big, then 3 more rounds (ante 1 again, then ante 2 again).
-- Usage (cwd tools/headless_oracle): BALATRO_SRC=<.../vendor/balatro_src/> luajit ../review24/gen_orbital.lua SEED...
-- Row: ORB \t seed \t step \t levels(12, HANDS order) \t orbital stream (%.17g or -) \t this ante's hands S/B/B or - \t ante
local D = dofile("driver.lua")
local function full()
  for k, v in pairs(G.P_CENTERS) do
    if not v.demo and not v.wip then v.alerted = true; v.discovered = true; v.unlocked = true end
  end
end
local HANDS = {"High Card","Pair","Two Pair","Three of a Kind","Straight","Flush","Full House","Four of a Kind","Straight Flush","Five of a Kind","Flush House","Flush Five"}
local function lv()
  local t = {}
  for _, h in ipairs(HANDS) do t[#t+1] = G.GAME.hands[h].level end
  return table.concat(t, ",")
end
local function give(k)
  local c = G.P_CENTERS[k]; G.GAME.used_vouchers[k] = true
  Card.apply_to_run({ ability = { name = c.name, extra = c.config.extra } }, c)
  assert(D.pump())
end
local function skip()
  local kind = G.GAME.blind_on_deck
  local key = G.GAME.round_resets.blind_tags[kind]
  local t = Tag(key, nil, kind)
  local e = { UIBox = { get_UIE_by_ID = function() return { config = { ref_table = t } } end } }
  G.FUNCS.skip_blind(e)
  local ok, err = D.pump(); assert(ok, err)
end
local function end_shop()
  assert(D.end_shop())
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do if a and a.cards then a:remove() end end
  G.shop_jokers, G.shop_vouchers, G.shop_booster = nil, nil, nil
end
local function round()
  assert(D.select_blind()); G.GAME.blind.chips = 0; assert(D.play({1,2,3,4,5})); assert(D.cash_out())
end
for _, seed in ipairs(arg) do
  full()
  assert(D.new_run(seed, {}))
  G.blind_select_opts = D.H.permissive()
  local function row(step)
    local o = G.GAME.orbital_choices and G.GAME.orbital_choices[G.GAME.round_resets.ante]
    local os_ = G.GAME.pseudorandom.orbital
    print(table.concat({"ORB", seed, step, lv(), os_ and string.format("%.17g", os_) or "-",
      o and ((o.Small or '-')..'/'..(o.Big or '-')..'/'..(o.Boss or '-')) or '-', G.GAME.round_resets.ante}, "\t"))
  end
  row("start")
  for i = 1, 3 do round(); end_shop() end
  row("ante2_blind_select")
  round(); row("ante2_small_shop")
  give('v_hieroglyph'); row("hieroglyph")
  end_shop(); row("ante1_again_select")
  G.GAME.round_resets.blind_tags.Big = 'tag_orbital'
  skip(); row("skip_big_orbital")
  for i = 1, 3 do round(); row("afterround" .. i); end_shop(); row("afterselect" .. i) end
end
