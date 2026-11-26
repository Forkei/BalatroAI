-- Env revision 5 parity traces: profile unlocks (tier-2 vouchers, discovered
-- tags), the post-boss shop's next boss / tags, paid boss rerolls (Director's
-- Cut, Retcon) including the boss RNG stream, and the Orbital tag's hand.
-- Drives the REAL game (headless oracle, verbatim game code) and records the
-- state after every action. engine-py/tests/rev5_parity.rs replays the same
-- action tokens through the Rust engine (through `EnvCore` at obs_version 5
-- for the full profile) and requires every column of every row to match.
--
-- The PROFILE is the real game's: a fully unlocked veteran profile is exactly
-- what `G.FUNCS.unlock_all` (button_callbacks.lua:318-345) leaves behind
-- (every P_CENTERS entry: unlocked = true, discovered = true). A partial
-- profile flips only the listed keys. P_CENTERS is restored to the boot state
-- at every `start`, so scenarios do not leak into each other.
--
-- Row (TSV):
--   R5 scenario seed action state dollars ante on_deck boss rerolled
--      boss_stream bosses_used used_vouchers shop_vouchers tag_small tag_big
--      tags orbital shop
--   boss_stream  = G.GAME.pseudorandom.boss (the 'boss' pseudoseed stream, %.17g; '-' before its first draw)
--   bosses_used  = boss=count;... for every boss with a non-zero count ('-' none)
--   used_vouchers= sorted G.GAME.used_vouchers keys ('-' none)
--   shop_vouchers= center:cost;... (only in SHOP, else '-')
--   tag_small / tag_big = G.GAME.round_resets.blind_tags.Small / .Big
--   tags         = keys of the held tags ('-' none)
--   orbital      = G.GAME.orbital_choices[ante] Small,Big,Boss ('-' for an undrawn entry)
--   shop         = center:front:edition:cost;... (only in SHOP)
--
-- Actions: start:<seed>:<boss|->:<profile>   profile = fresh | full | sub=<unlocked keys, '+'>|<discovered keys, '+'>
--   give_voucher:<k>  set_dollars:<n>  select_blind  play:1.2.3.4.5 (round won instantly)
--   cash_out  buy_voucher:<i>  end_shop  skip  force_tags:<a>,<b>  reroll_boss
--   run_info (the Run Info > Blinds tab draws the ante's orbital hands; no other effect)
--   reroll (shop reroll)
--
-- Run from tools/headless_oracle (BALATRO_SRC when the checkout has no vendor/):
--   cd tools/headless_oracle
--   luajit ../rev5_parity/gen_vectors.lua [group] > ../../engine/tests/fixtures/rev5_vectors.tsv
-- groups: vouch_full, vouch_given, vouch_fresh, tags_full, tags_fresh, reroll, postboss

local D = dofile("driver.lua")
local GROUP = arg and arg[1]

local function fatal(...)
  io.stderr:write(...); io.stderr:write("\n"); os.exit(1)
end

local function state_name()
  for k, v in pairs(G.STATES) do
    if v == G.STATE then return k end
  end
  return tostring(G.STATE)
end

local SC, SEED

-- ------------------------------------------------------------ profiles

local ORIG = {}
for k, v in pairs(G.P_CENTERS) do ORIG[k] = { unlocked = v.unlocked, discovered = v.discovered } end

local function split(s, sep)
  local t = {}
  for part in (s or ''):gmatch("[^" .. sep .. "]+") do t[#t + 1] = part end
  return t
end

local function unlock_all_entries(tab)
  for _, v in pairs(tab) do
    local playable = not (v.demo or v.wip)
    if playable then v.alerted, v.discovered, v.unlocked = true, true, true end
  end
end

local function apply_profile(profile)
  for k, v in pairs(G.P_CENTERS) do
    v.unlocked = ORIG[k].unlocked
    v.discovered = ORIG[k].discovered
  end
  if profile == 'full' then
    -- The effect of G.FUNCS.unlock_all on the centers.
    unlock_all_entries(G.P_CENTERS)
  elseif profile:sub(1, 4) == 'sub=' then
    local u, d = profile:sub(5):match("^([^|]*)|(.*)$")
    for _, k in ipairs(split(u, '+')) do
      if not G.P_CENTERS[k] then fatal("unknown center ", k) end
      G.P_CENTERS[k].unlocked = true
    end
    for _, k in ipairs(split(d, '+')) do
      if not G.P_CENTERS[k] then fatal("unknown center ", k) end
      G.P_CENTERS[k].discovered = true
    end
  elseif profile ~= 'fresh' then
    fatal("bad profile ", profile)
  end
end

-- ------------------------------------------------------------ rows

local function norm(key) return (key:gsub("_%d+$", "")) end

local function cell(c)
  local key = c.config.center_key or '-'
  local front = ((key == 'c_base' or key:match('^m_')) and c.config.card_key) or '-'
  return table.concat({ key, front, c.edition and c.edition.type or '-',
    tostring(c.cost) }, ':')
end

local function shop_str()
  if G.STATE ~= G.STATES.SHOP then return '-', '-' end
  local a = {}
  for _, c in ipairs(G.shop_jokers.cards) do a[#a + 1] = cell(c) end
  local v = {}
  for _, c in ipairs(G.shop_vouchers.cards) do
    v[#v + 1] = c.config.center_key .. ':' .. tostring(c.cost)
  end
  return #v > 0 and table.concat(v, ';') or '', #a > 0 and table.concat(a, ';') or ''
end

local function used_vouchers_str()
  local t = {}
  for k, v in pairs(G.GAME.used_vouchers) do if v then t[#t + 1] = k end end
  table.sort(t)
  return #t > 0 and table.concat(t, ",") or "-"
end

local function bosses_used_str()
  local t = {}
  for k, v in pairs(G.GAME.bosses_used) do
    if v and v > 0 then t[#t + 1] = k .. "=" .. tostring(v) end
  end
  table.sort(t)
  return #t > 0 and table.concat(t, ";") or "-"
end

local function tags_str()
  local t = {}
  for _, tag in ipairs(G.GAME.tags) do t[#t + 1] = tag.key end
  return #t > 0 and table.concat(t, ",") or "-"
end

local function orbital_str()
  local o = G.GAME.orbital_choices and G.GAME.orbital_choices[G.GAME.round_resets.ante]
  if not o then return "-,-,-" end
  return (o.Small or '-') .. "," .. (o.Big or '-') .. "," .. (o.Boss or '-')
end

local function emit(action)
  local vouchers, shop = shop_str()
  local bs = G.GAME.pseudorandom.boss
  io.write(table.concat({
    "R5", SC, SEED, action, state_name(),
    string.format("%.17g", G.GAME.dollars),
    tostring(G.GAME.round_resets.ante),
    tostring(G.GAME.blind_on_deck),
    G.GAME.round_resets.blind_choices.Boss,
    G.GAME.round_resets.boss_rerolled and "1" or "0",
    bs and string.format("%.17g", bs) or "-",
    bosses_used_str(), used_vouchers_str(), vouchers,
    G.GAME.round_resets.blind_tags.Small or '-', G.GAME.round_resets.blind_tags.Big or '-',
    tags_str(), orbital_str(), shop,
  }, "\t"))
  io.write("\n")
end

-- ------------------------------------------------------------ actions

local function clear_areas()
  for _, name in ipairs({ 'shop_jokers', 'shop_vouchers', 'shop_booster', 'pack_cards' }) do
    local a = G[name]
    if a and a.cards then
      for i = #a.cards, 1, -1 do
        local c = a.cards[i]
        a:remove_card(c)
        c:remove()
      end
    end
    G[name] = nil
  end
end

local function act_start(seed, boss, profile)
  SEED = seed
  clear_areas()
  apply_profile(profile)
  G.FORCE_BOSS = (boss ~= '-') and boss or nil
  assert(D.new_run(seed))
  G.blind_select_opts = D.H.permissive()
  emit("start:" .. seed .. ":" .. boss .. ":" .. profile)
end

local function act_give_voucher(key)
  G.GAME.used_vouchers[key] = true
  -- the redeem path (Card:redeem -> apply_to_run); a stand-in `self` carries the ability
  -- fields the Reroll Surplus / Glut branch reads (Back's nil `self` would crash there)
  local c = G.P_CENTERS[key]
  Card.apply_to_run({ ability = { name = c.name, extra = c.config.extra } }, c)
  assert(D.pump())
  emit("give_voucher:" .. key)
end

local function act_set_dollars(n)
  G.GAME.dollars = n
  emit("set_dollars:" .. n)
end

local function act_force_tags(a, b)
  G.GAME.round_resets.blind_tags.Small = a
  G.GAME.round_resets.blind_tags.Big = b
  emit("force_tags:" .. a .. "," .. b)
end

local function act_skip()
  local kind = G.GAME.blind_on_deck
  local key = G.GAME.round_resets.blind_tags[kind]
  local t = Tag(key, nil, kind)
  local e = { UIBox = { get_UIE_by_ID = function()
    return { config = { ref_table = t } }
  end } }
  G.FUNCS.skip_blind(e)
  local ok, err = D.pump()
  if not ok then fatal("skip pump: ", tostring(err), " ", SC, " ", SEED) end
  emit("skip")
end

local function act_select_blind()
  assert(D.select_blind())
  emit("select_blind")
end

local function act_win_round()
  G.GAME.blind.chips = 0
  assert(D.play({ 1, 2, 3, 4, 5 }))
  assert(G.STATE == G.STATES.ROUND_EVAL, "expected ROUND_EVAL, got " .. state_name())
  emit("play:1.2.3.4.5")
end

local function act_cash_out()
  assert(D.cash_out())
  assert(G.STATE == G.STATES.SHOP, "expected SHOP, got " .. state_name())
  emit("cash_out")
end

local function act_end_shop()
  assert(D.end_shop())
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
  G.shop_jokers, G.shop_vouchers, G.shop_booster = nil, nil, nil
  emit("end_shop")
end

local function act_reroll()
  assert(D.reroll_shop())
  emit("reroll")
end

local function act_buy_voucher(i)
  local c = G.shop_vouchers.cards[i + 1]
  if not c then fatal("no voucher ", i) end
  G.FUNCS.use_card({ config = { ref_table = c } })
  assert(D.pump())
  emit("buy_voucher:" .. i)
end

-- The Run Info > Blinds tab builds create_UIBox_blind_choice for Small, Big
-- and Boss in that order; each draws the ante's 'orbital' hand when it has none
-- yet. Same draw the harness makes for the blind-select screen.
local function act_run_info()
  draw_orbital_choices()
  emit("run_info")
end

local function reroll_boss_allowed()
  return ((G.GAME.dollars - G.GAME.bankrupt_at) - 10 >= 0) and
    (G.GAME.used_vouchers["v_retcon"] or
      (G.GAME.used_vouchers["v_directors_cut"] and not G.GAME.round_resets.boss_rerolled))
end

local function act_reroll_boss()
  if not reroll_boss_allowed() then fatal("reroll_boss not allowed") end
  G.FUNCS.reroll_boss()
  local ok, err = D.pump()
  if not ok then fatal("reroll_boss pump: ", tostring(err)) end
  emit("reroll_boss")
end

-- ------------------------------------------------------------ scenarios

local TIER1 = {
  'v_overstock_norm', 'v_clearance_sale', 'v_hone', 'v_reroll_surplus', 'v_crystal_ball',
  'v_telescope', 'v_grabber', 'v_wasteful', 'v_tarot_merchant', 'v_planet_merchant',
  'v_seed_money', 'v_blank', 'v_magic_trick', 'v_directors_cut', 'v_paint_brush',
}
-- (v_hieroglyph is left out of the given sets: it lowers the ante at once.)

local TIER2 = {
  'v_overstock_plus', 'v_liquidation', 'v_glow_up', 'v_reroll_glut', 'v_omen_globe',
  'v_observatory', 'v_nacho_tong', 'v_recyclomancy', 'v_tarot_tycoon', 'v_planet_tycoon',
  'v_money_tree', 'v_antimatter', 'v_illusion', 'v_petroglyph', 'v_retcon', 'v_palette',
}

-- one round: pick the blind on deck, win it at once, cash out
local function round_to_shop()
  act_select_blind(); act_win_round(); act_cash_out()
end

-- Buy the shop voucher when affordable (always, with set_dollars), skipping the
-- ante-lowering Hieroglyph before ante 3.
local function buy_shop_vouchers()
  act_set_dollars(500)
  local n = #G.shop_vouchers.cards
  for i = n, 1, -1 do
    local c = G.shop_vouchers.cards[i]
    local key = c and c.config.center_key
    if c and not (key == 'v_hieroglyph' and G.GAME.round_resets.ante < 3) then
      act_buy_voucher(i - 1)
    end
  end
end

local function play_antes(n_antes, with_info)
  for ante = 1, n_antes do
    for blind = 1, 3 do
      round_to_shop()
      buy_shop_vouchers()
      if with_info and blind == 3 then act_run_info() end
      act_end_shop()
      if G.STATE ~= G.STATES.BLIND_SELECT then fatal("expected BLIND_SELECT after end_shop") end
    end
  end
end

local SEEDS = {}
for i = 1, 40 do SEEDS[i] = string.format("R5%02dV%03d", i, (i * 59) % 1000) end

local function want(group) return (not GROUP) or GROUP == group end
local NSEEDS = tonumber(os.getenv("R5_N") or "") or 6

-- vouch_full: fully unlocked profile, vouchers redeemed as they come (tier-2 appear
-- once their tier-1 is owned), 5 antes.
if want("vouch_full") then
  for idx = 1, NSEEDS do
    SC = "vouch_full"
    act_start(SEEDS[idx], '-', 'full')
    play_antes(5, false)
  end
end

-- vouch_given: fully unlocked profile, k tier-1 vouchers owned from the start
-- (k = 15 leaves a pool of tier-2 vouchers only), 6 antes.
if want("vouch_given") then
  for idx = 1, NSEEDS do
    local k = ({ 15, 8, 15, 4, 15, 11 })[(idx - 1) % 6 + 1]
    SC = "vouch_given" .. k
    act_start(SEEDS[10 + idx], '-', 'full')
    for j = 1, k do act_give_voucher(TIER1[((j - 1 + idx) % #TIER1) + 1]) end
    play_antes(6, false)
  end
end

-- vouch_fresh: the same starts on a FRESH profile: tier-2 vouchers never appear.
if want("vouch_fresh") then
  for idx = 1, NSEEDS do
    SC = "vouch_fresh"
    act_start(SEEDS[10 + idx], '-', 'fresh')
    for j = 1, 15 do act_give_voucher(TIER1[j]) end
    play_antes(4, false)
  end
end

-- tags_full / tags_fresh: a run that only reads the skip tags the game offers (8 antes,
-- every blind played), on a fully unlocked and on a fresh profile.
if want("tags_full") then
  for idx = 1, NSEEDS * 3 do
    SC = "tags_full"
    act_start(SEEDS[20 + (idx % 20) + 1], '-', 'full')
    for ante = 1, 7 do
      act_select_blind(); act_win_round(); act_cash_out(); act_end_shop()
      act_select_blind(); act_win_round(); act_cash_out(); act_end_shop()
      act_select_blind(); act_win_round(); act_cash_out(); act_end_shop()
    end
  end
end
if want("tags_fresh") then
  for idx = 1, NSEEDS * 3 do
    SC = "tags_fresh"
    act_start(SEEDS[20 + (idx % 20) + 1], '-', 'fresh')
    for ante = 1, 7 do
      act_select_blind(); act_win_round(); act_cash_out(); act_end_shop()
      act_select_blind(); act_win_round(); act_cash_out(); act_end_shop()
      act_select_blind(); act_win_round(); act_cash_out(); act_end_shop()
    end
  end
end

-- reroll: Director's Cut (once per ante) and Retcon (unlimited): the voucher is
-- given, then at every blind-select screen the boss is rerolled as often as the
-- button allows (Director's Cut: once, Retcon: up to 3 times), then the ante is
-- played to the next one. Records the boss, the boss stream, bosses_used, rerolled flag.
local function reroll_run(name, idx, vouchers, per_ante, profile)
  SC = name
  act_start(SEEDS[30 + idx], '-', profile)
  for _, v in ipairs(vouchers) do act_give_voucher(v) end
  for ante = 1, 5 do
    -- on the blind-select screen of the Small blind: roll the boss
    for r = 1, per_ante do
      act_set_dollars(60)
      if reroll_boss_allowed() then act_reroll_boss() end
    end
    -- a second attempt in the same ante must be refused by Director's Cut
    act_set_dollars(60)
    local before = reroll_boss_allowed()
    emit("can_reroll:" .. (before and "1" or "0"))
    for blind = 1, 3 do
      round_to_shop()
      act_end_shop()
    end
  end
end
if want("reroll") then
  for idx = 1, NSEEDS do
    reroll_run("reroll_dc", idx, { 'v_directors_cut' }, 2, 'fresh')
    reroll_run("reroll_retcon", idx, { 'v_directors_cut', 'v_retcon' }, 3, 'full')
  end
end

-- postboss: the shop right after a boss: the next ante's boss and skip tags are
-- already drawn (cash_out) and the Run Info draws the orbital hands. Several
-- antes, with a Run Info after every post-boss cash-out and a forced Orbital tag
-- on the next ante's Small blind.
if want("postboss") then
  for idx = 1, NSEEDS * 2 do
    SC = "postboss"
    act_start(SEEDS[idx], '-', (idx % 2 == 0) and 'full' or 'fresh')
    for ante = 1, 6 do
      for blind = 1, 3 do
        act_select_blind(); act_win_round(); act_cash_out()
        if blind == 3 then act_run_info() end
        act_end_shop()
      end
    end
  end
end

-- ------------------------------------------------------------------------
-- Plays under The Psychic and Aura on face-down cards (row type R5P, own fixture:
-- engine/tests/fixtures/rev5_play_vectors.tsv, groups `psychic` and `aura`).
--   R5P scenario seed action state chips hands_left discards_left hands_played aura_stream hand consumables
--   hands_played = sum of G.GAME.hands[*].played;  aura_stream = G.GAME.pseudorandom.aura ('-' none)
--   hand = card_key:edition:facing(f|b) of every hand card, sorted ('-' empty); consumables = center keys
--   Actions: start:<seed>:<boss|-> select_blind play:1.2.3.4.5 (round won instantly) win_round cash_out end_shop
--     play_live:<p.q> (blind chips 1e300 first)  discard:<p.q>  craft_consumable:<k>
--     facedown:<k> (flip hand card k to its back)  edition:<k>:foil (set the edition of hand card k)
--     aura:<slot>:<k>:<usable 0|1> (highlight hand card k, Use Aura if the real can_use_consumeable allows)
-- ------------------------------------------------------------------------

local function hand_str()
  local t = {}
  for _, c in ipairs(G.hand.cards) do
    t[#t + 1] = (c.config.card_key or '?') .. ':' .. (c.edition and c.edition.type or '-') ..
      ':' .. (c.facing == 'back' and 'b' or 'f')
  end
  table.sort(t)
  return #t > 0 and table.concat(t, ",") or "-"
end

local function cons_str()
  local t = {}
  for _, c in ipairs(G.consumeables.cards) do t[#t + 1] = c.config.center_key end
  return #t > 0 and table.concat(t, ",") or "-"
end

local function emit_play(action)
  local played = 0
  for _, h in pairs(G.GAME.hands) do played = played + h.played end
  local cr = G.GAME.current_round
  local au = G.GAME.pseudorandom.aura
  io.write(table.concat({
    "R5P", SC, SEED, action, state_name(),
    string.format("%.17g", G.GAME.chips), tostring(cr.hands_left), tostring(cr.discards_left),
    tostring(played), au and string.format("%.17g", au) or "-", hand_str(), cons_str(),
  }, "\t"))
  io.write("\n")
end

local function pstart(seed, boss)
  SEED = seed
  clear_areas()
  apply_profile('fresh')
  G.FORCE_BOSS = (boss ~= '-') and boss or nil
  assert(D.new_run(seed))
  G.blind_select_opts = D.H.permissive()
  emit_play("start:" .. seed .. ":" .. boss)
end

local function pplay_live(pos)
  G.GAME.blind.chips = 1e300
  assert(D.play(pos))
  emit_play("play_live:" .. table.concat(pos, "."))
end

local function pdiscard(pos)
  assert(D.discard(pos))
  emit_play("discard:" .. table.concat(pos, "."))
end

local function pselect()
  assert(D.select_blind())
  emit_play("select_blind")
end

local function pwin()
  G.GAME.blind.chips = 0
  assert(D.play({ 1, 2, 3, 4, 5 }))
  assert(G.STATE == G.STATES.ROUND_EVAL, "expected ROUND_EVAL, got " .. state_name())
  emit_play("play:1.2.3.4.5")
  assert(D.cash_out())
  emit_play("cash_out")
  assert(D.end_shop())
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
  G.shop_jokers, G.shop_vouchers, G.shop_booster = nil, nil, nil
  emit_play("end_shop")
end

if want("psychic") then
  -- under The Psychic every play of fewer than 5 cards scores 0 (blind.lua:519-527) but is legal and
  -- uses up a hand; the exact consequences (chips, hands left, hands played, refill) are recorded
  local PLANS = {
    { { 1 }, { 1, 2, 3, 4 }, { 1, 2, 3, 4, 5 } },
    { { 1, 2 }, { 2, 3, 4 }, { 1, 2, 3, 4, 5 } },
    { { 3 }, { 1, 2, 3, 4, 5 }, { 1, 2 } },
    { { 1, 2, 3, 4 }, { 4 }, { 2, 3, 4, 5 } },
  }
  for idx = 1, NSEEDS * 2 do
    SC = "psychic"
    pstart(SEEDS[idx], 'bl_psychic')
    for _ = 1, 2 do pselect(); pwin() end
    pselect()
    assert(G.GAME.blind.name == 'The Psychic', "boss is " .. tostring(G.GAME.blind.name))
    local plan = PLANS[(idx - 1) % #PLANS + 1]
    for k, pos in ipairs(plan) do
      if idx % 3 == 0 and k == 2 then pdiscard({ 1, 2 }) end
      pplay_live(pos)
    end
  end
end

if want("aura") then
  -- Aura (card.lua:1545) needs ONE highlighted card without an edition; a face-down card can be
  -- highlighted and used on like any other (its facing is not read), and a hidden edition makes the
  -- Use button inactive.
  local function facedown(k)
    G.hand.cards[k]:flip()
    assert(D.pump())
    emit_play("facedown:" .. k)
  end
  local function set_edition(k)
    G.hand.cards[k]:set_edition({ foil = true }, true, true)
    assert(D.pump())
    emit_play("edition:" .. k .. ":foil")
  end
  local function craft(key)
    add_center_consumable = nil
    local card = Card(G.consumeables.T.x, G.consumeables.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
    card:add_to_deck()
    G.consumeables:emplace(card)
    assert(D.pump())
    emit_play("craft_consumable:" .. key)
  end
  local function use_aura(slot, k)
    G.hand:unhighlight_all()
    G.hand:add_to_highlighted(G.hand.cards[k])
    local aura = G.consumeables.cards[slot]
    local can = aura:can_use_consumeable(nil, true) and not aura:check_use()
    if can then
      G.FUNCS.use_card({ config = { ref_table = aura } })
      assert(D.pump())
    end
    G.hand:unhighlight_all()
    emit_play("aura:" .. slot .. ":" .. k .. ":" .. (can and "1" or "0"))
  end
  for idx = 1, NSEEDS * 3 do
    SC = "aura"
    pstart(SEEDS[idx], '-')
    pselect()
    craft('c_aura'); craft('c_aura')
    local a, b = (idx % 7) + 1, ((idx + 3) % 7) + 1
    if a == b then b = b % 8 + 1 end
    facedown(a); facedown(b)
    if idx % 2 == 0 then set_edition(b) end         -- the second face-down card hides an edition
    use_aura(1, a)                                  -- face-down, no edition: usable
    use_aura(1, b)                                  -- face-down, edition if idx even: not usable then
    if idx % 4 == 0 then use_aura(1, (b % 8) + 1) end
  end
end

io.stderr:write('rev5 fixtures done @ ', string.format('%.1fs', os.clock()), '\n')
