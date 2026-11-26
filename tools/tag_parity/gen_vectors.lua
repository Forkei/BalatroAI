-- Skip-tag / boss-reroll / Observatory parity traces. Drives the REAL game
-- (headless oracle) through skip-blind scenarios that yield each of the 24
-- tags (the tags are FORCED via G.GAME.round_resets.blind_tags, exactly like
-- tools/boss_parity does) and records, after every action, the state the tags
-- can change: dollars, the ante's boss, boss_rerolled, reroll cost, the tag
-- list, jokers (edition, sell cost), consumables, hand size, deck/hand counts,
-- the whole shop (cards with editions and costs, ALL vouchers, packs), and an
-- open pack's contents. The Rust test engine/tests/tag_parity.rs replays the
-- identical action tokens through balatro_engine::game::Game and must match
-- every column of every row.
--
-- Row (TSV):
--   TG scenario seed action state dollars chips ante on_deck boss rerolled
--      reroll_cost tags skips jokers jslots consumables cslots hand_size deck
--      hand shop vouchers boosters pack todo
--   tags       = keys of G.GAME.tags ('-' none)
--   jokers     = key:edition:sell_cost:debuff;...   ('-')
--   consumables= key:edition;...                    ('-')
--   shop       = center:front:edition:cost;...      (only in SHOP, else '-')
--   vouchers   = center:cost;...                    (only in SHOP)
--   boosters   = packkey(normalized):cost;...       (only in SHOP)
--   pack       = choices|center:front:edition:seal;...  in a *_PACK state
--   todo       = poker hand of every owned To Do List, in joker order ('-' none)
-- Pack keys are normalized (trailing _<n> dropped): the booster tags pick
-- `p_arcana_mega_<math.random(1,2)>` with the UNSEEDED PRNG; both variants have
-- identical configs.
--
-- Actions: start:<seed>[:boss]  force_tags:<a>,<b>  craft_joker:<k>
--   craft_consumable:<k>  set_joker_slots:<n>  forge_joker:<k>  give_voucher:<k>  set_dollars:<n>  skip
--   select_blind  play:1.2.3.4.5 (round won instantly)  play_live:<p.q.r>
--   cash_out  end_shop  reroll  buy_joker:<i>  buy_voucher:<i>
--   open_pack:<i>  pack_pick:<i>  pack_skip  reroll_boss
--
-- Run from tools/headless_oracle (BALATRO_SRC when the checkout has no vendor/):
--   cd tools/headless_oracle
--   luajit ../tag_parity/gen_vectors.lua [group] > ../../engine/tests/fixtures/tag_vectors.tsv
-- group (optional) restricts to one scenario group so runs can be parallelised
-- and concatenated.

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

-- To Do List picks its hand from `pairs(G.GAME.hands)` — the STANDALONE LuaJIT
-- hash order, which differs from the shipped binary's (the engine models the
-- shipped order). Re-map every To Do pick through the same draw index into the
-- shipped-order pool (technique of tools/joker_parity/gen_wave9.lua).
local SHIPPED = {
  'Flush House', 'Full House', 'Flush', 'Pair', 'High Card',
  'Straight Flush', 'Straight', 'Two Pair', 'Flush Five',
  'Five of a Kind', 'Three of a Kind', 'Four of a Kind',
}
local function remap_todo(card, exclude)
  local picked = card.ability.to_do_poker_hand
  if not picked then return end
  local std = {}
  for k, v in pairs(G.GAME.hands) do
    if v.visible and k ~= exclude then std[#std + 1] = k end
  end
  local idx
  for i, k in ipairs(std) do
    if k == picked then idx = i; break end
  end
  if not idx then return end
  local ship = {}
  for _, k in ipairs(SHIPPED) do
    if G.GAME.hands[k].visible and k ~= exclude then ship[#ship + 1] = k end
  end
  card.ability.to_do_poker_hand = ship[idx]
end
local function todo_sync()
  for _, jk in ipairs(G.jokers.cards) do
    if jk.config.center_key == 'j_todo_list' then
      if not jk._todo_shipped then
        remap_todo(jk, nil)
        jk._todo_shipped = jk.ability.to_do_poker_hand
      elseif jk.ability.to_do_poker_hand ~= jk._todo_shipped then
        remap_todo(jk, jk._todo_shipped)
        jk._todo_shipped = jk.ability.to_do_poker_hand
      end
    end
  end
end

-- The real game's G.FUNCS.end_consumeable queues `G.booster_pack:remove()`
-- (UIBox teardown, 0.2s, non-blocking), which dissolves every UNPICKED pack
-- card -- clearing their used_jokers marks -- long before a follow-up tag pack
-- (opened >= 1.7s later) creates its contents. The harness stubs UIBox, so the
-- teardown never happens and stale marks would leak into the next pool draw.
-- Do it explicitly at the same point.
local function dissolve_pack_cards()
  if G.pack_cards and G.pack_cards.cards then
    for i = #G.pack_cards.cards, 1, -1 do
      local c = G.pack_cards.cards[i]
      G.pack_cards:remove_card(c)
      c:remove()
    end
    if G.pack_cards.remove then G.pack_cards:remove() end
    G.pack_cards = nil
  end
end
do
  local orig = G.FUNCS.end_consumeable
  G.FUNCS.end_consumeable = function(e, delayfac)
    dissolve_pack_cards()
    return orig(e, delayfac)
  end
end

local function norm(key) return (key:gsub("_%d+$", "")) end

local function cell(c)
  local key = c.config.center_key or '-'
  local front = ((key == 'c_base' or key:match('^m_')) and c.config.card_key) or '-'
  return table.concat({ key, front, c.edition and c.edition.type or '-',
    tostring(c.cost) }, ':')
end

local function shop_str()
  if G.STATE ~= G.STATES.SHOP then return '-', '-', '-' end
  local a = {}
  for _, c in ipairs(G.shop_jokers.cards) do a[#a + 1] = cell(c) end
  local v = {}
  for _, c in ipairs(G.shop_vouchers.cards) do
    v[#v + 1] = c.config.center_key .. ':' .. tostring(c.cost)
  end
  local b = {}
  for _, c in ipairs(G.shop_booster.cards) do
    b[#b + 1] = norm(c.config.center_key) .. ':' .. tostring(c.cost)
  end
  return table.concat(a, ';'), #v > 0 and table.concat(v, ';') or '',
    #b > 0 and table.concat(b, ';') or ''
end

local function in_pack()
  local s = G.STATE
  return s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK
    or s == G.STATES.SPECTRAL_PACK or s == G.STATES.STANDARD_PACK
    or s == G.STATES.BUFFOON_PACK
end

local function pack_str()
  if not in_pack() then return '-' end
  local t = {}
  for _, c in ipairs(G.pack_cards.cards) do
    local key = c.config.center_key
    local front = ((key == 'c_base' or key:match('^m_')) and c.config.card_key) or '-'
    t[#t + 1] = table.concat({ key, front, c.edition and c.edition.type or '-',
      c.seal or '-' }, ':')
  end
  return tostring(G.GAME.pack_choices) .. '|' .. table.concat(t, ';')
end

local function jokers_str()
  local t = {}
  for _, c in ipairs(G.jokers.cards) do
    t[#t + 1] = string.format("%s:%s:%d:%d", c.config.center_key,
      c.edition and c.edition.type or '-', c.sell_cost, c.debuff and 1 or 0)
  end
  return #t > 0 and table.concat(t, ";") or "-"
end

local function consumables_str()
  local t = {}
  for _, c in ipairs(G.consumeables.cards) do
    t[#t + 1] = c.config.center_key .. ':' .. (c.edition and c.edition.type or '-')
  end
  return #t > 0 and table.concat(t, ";") or "-"
end

local function tags_str()
  local t = {}
  for _, tag in ipairs(G.GAME.tags) do t[#t + 1] = tag.key end
  return #t > 0 and table.concat(t, ",") or "-"
end

local function todo_str()
  local t = {}
  for _, c in ipairs(G.jokers.cards) do
    if c.config.center_key == 'j_todo_list' then t[#t + 1] = c.ability.to_do_poker_hand end
  end
  return #t > 0 and table.concat(t, ";") or "-"
end

local function emit(action)
  todo_sync()
  local shop, vouchers, boosters = shop_str()
  local cr = G.GAME.current_round
  io.write(table.concat({
    "TG", SC, SEED, action, state_name(),
    string.format("%.17g", G.GAME.dollars),
    string.format("%.17g", G.GAME.chips),
    tostring(G.GAME.round_resets.ante),
    tostring(G.GAME.blind_on_deck),
    G.GAME.round_resets.blind_choices.Boss,
    G.GAME.round_resets.boss_rerolled and "1" or "0",
    tostring(cr.reroll_cost),
    tags_str(), tostring(G.GAME.skips or 0),
    jokers_str(), tostring(G.jokers.config.card_limit),
    consumables_str(), tostring(G.consumeables.config.card_limit),
    tostring(G.hand.config.card_limit),
    tostring(#G.deck.cards), tostring(#G.hand.cards),
    shop, vouchers, boosters, pack_str(), todo_str(),
  }, "\t"))
  io.write("\n")
end

-- ------------------------------------------------------------- actions

local function add_center(key)
  if not G.P_CENTERS[key] then fatal("unknown center ", key) end
  local area = G.P_CENTERS[key].set == 'Joker' and G.jokers or G.consumeables
  local card = Card(area.T.x, area.T.y, G.CARD_W, G.CARD_H, nil, G.P_CENTERS[key])
  card:add_to_deck()
  area:emplace(card)
end

local function act_start(seed, boss)
  SEED = seed
  G.FORCE_BOSS = boss
  assert(D.new_run(seed))
  -- reroll_boss (button_callbacks.lua:2801) rebuilds the boss blind UIBox:
  -- give its UI references a permissive stand-in.
  G.blind_select_opts = D.H.permissive()
  emit("start:" .. seed .. (boss and (":" .. boss) or ""))
end

local function act_force_tags(a, b)
  G.GAME.round_resets.blind_tags.Small = a
  G.GAME.round_resets.blind_tags.Big = b
  emit("force_tags:" .. a .. "," .. b)
end

local function act_craft_joker(key)
  add_center(key); assert(D.pump()); emit("craft_joker:" .. key)
end

-- The real create_card + add_to_deck path of a pack / tag Joker (edition and
-- sticker rolls, To Do List's hand), unlike add_center's hand-built Card.
local function act_forge_joker(key)
  local c = create_card('Joker', G.jokers, nil, nil, nil, nil, key, 'frg')
  c:add_to_deck()
  G.jokers:emplace(c)
  assert(D.pump()); emit("forge_joker:" .. key)
end

local function act_craft_consumable(key)
  add_center(key); assert(D.pump()); emit("craft_consumable:" .. key)
end

local function act_give_voucher(key)
  -- Back:apply_to_run's starting-voucher path (back.lua:176-180).
  G.GAME.used_vouchers[key] = true
  Card.apply_to_run(nil, G.P_CENTERS[key])
  assert(D.pump())
  emit("give_voucher:" .. key)
end

local function act_set_dollars(n)
  G.GAME.dollars = n
  emit("set_dollars:" .. n)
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

local function act_play_live(pos)
  G.GAME.blind.chips = 1e300
  assert(D.play(pos))
  emit("play_live:" .. table.concat(pos, "."))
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
  emit("end_shop")
end

local function act_reroll()
  assert(D.reroll_shop())
  emit("reroll")
end

-- booster UIBox teardown is a stub in the harness: clear G.pack_cards once
-- the pack state is left (same workaround as tools/sort_id_parity).
local function close_pack_area_if_done()
  if in_pack() then return end
  if G.pack_cards and G.pack_cards.cards then
    for i = #G.pack_cards.cards, 1, -1 do
      local c = G.pack_cards.cards[i]
      G.pack_cards:remove_card(c)
      c:remove()
    end
    if G.pack_cards.remove then G.pack_cards:remove() end
    G.pack_cards = nil
  end
end

local function act_buy_joker(i)
  local c = G.shop_jokers.cards[i + 1]
  if not c then fatal("no shop card ", i) end
  G.FUNCS.buy_from_shop({ config = { ref_table = c } })
  assert(D.pump())
  emit("buy_joker:" .. i)
end

local function act_buy_voucher(i)
  local c = G.shop_vouchers.cards[i + 1]
  if not c then fatal("no voucher ", i) end
  G.FUNCS.use_card({ config = { ref_table = c } })
  assert(D.pump())
  emit("buy_voucher:" .. i)
end

local function act_open_pack(i)
  local p = G.shop_booster.cards[i + 1]
  if not p then fatal("no booster ", i) end
  G.FUNCS.use_card({ config = { ref_table = p } })
  assert(D.pump())
  emit("open_pack:" .. i)
end

local function act_pack_pick(i)
  local card = G.pack_cards.cards[i + 1]
  if not card then fatal("no pack card ", i) end
  G.FUNCS.use_card({ config = { ref_table = card } })
  assert(D.pump())
  close_pack_area_if_done()
  emit("pack_pick:" .. i)
end

local function act_pack_skip()
  G.FUNCS.skip_booster()
  assert(D.pump())
  close_pack_area_if_done()
  emit("pack_skip")
end

-- Paid reroll (Director's Cut / Retcon): the reroll_boss_button predicate
-- (button_callbacks.lua:2784-2788) gates the real G.FUNCS.reroll_boss.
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

-- ------------------------------------------------------------ policies

-- A pack card is takeable with no hand targets when it is a Joker with a free
-- slot (or Negative), a playing card, a Planet, or a consumable whose real
-- can_use_consumeable() holds with nothing highlighted.
local function pick_candidate()
  for i, c in ipairs(G.pack_cards.cards) do
    local set = c.ability.set
    if set == 'Joker' then
      local neg = c.edition and c.edition.negative
      if #G.jokers.cards < G.jokers.config.card_limit + (neg and 1 or 0) then return i - 1 end
    elseif set == 'Default' or set == 'Enhanced' then
      return i - 1
    elseif c.ability.consumeable then
      G.hand:unhighlight_all()
      c:update(1 / 60)
      if c:can_use_consumeable(nil, true) and not c:check_use() then return i - 1 end
    end
  end
  return nil
end

-- mode 'pick': take legal cards until the pack closes; 'skip': skip at once;
-- 'one': take one legal card then skip the rest.
local function pack_chain(mode)
  local guard = 0
  while in_pack() do
    guard = guard + 1
    if guard > 8 then fatal("pack chain runaway") end
    if mode == 'skip' then
      act_pack_skip()
    else
      local i = pick_candidate()
      if not i then
        act_pack_skip()
      else
        local before = G.GAME.pack_choices
        act_pack_pick(i)
        if mode == 'one' and in_pack() then act_pack_skip() end
        local _ = before
      end
    end
  end
end

local function shop_session(opts)
  act_set_dollars(100)
  if opts.rerolls then
    for _ = 1, opts.rerolls do act_reroll() end
  end
  -- Free joker (couponed / tag-edition cards cost 0).
  if opts.buy_free then
    -- every free Joker the slots allow when buy_all_free, else the first one
    local guard = 0
    while guard < 6 do
      guard = guard + 1
      local bought = false
      for i, c in ipairs(G.shop_jokers.cards) do
        if c.ability.set == 'Joker' and c.cost == 0 then
          local neg = c.edition and c.edition.negative
          if #G.jokers.cards < G.jokers.config.card_limit + (neg and 1 or 0) then
            act_buy_joker(i - 1)
            bought = true
            break
          end
        end
      end
      if not bought or not opts.buy_all_free then break end
    end
  end
  -- Vouchers: redeem the LAST first (so slot order changes), then the rest.
  if opts.buy_vouchers then
    local n = #G.shop_vouchers.cards
    for i = n, 1, -1 do
      local c = G.shop_vouchers.cards[i]
      if c and c.cost <= G.GAME.dollars - G.GAME.bankrupt_at then
        act_buy_voucher(i - 1)
      end
    end
  end
  -- Free packs (Coupon): open every cost-0 pack.
  if opts.open_free then
    local guard = 0
    while guard < 3 do
      guard = guard + 1
      local idx
      for i, c in ipairs(G.shop_booster.cards) do
        if c.cost == 0 then idx = i - 1; break end
      end
      if not idx then break end
      act_open_pack(idx)
      pack_chain(opts.pack_mode or 'pick')
    end
  end
end

-- ----------------------------------------------------------- scenarios

-- first (smallest-size, then lexicographic) hand-position subset per poker
-- hand text available in the current hand
local function subsets_by_text()
  local n = #G.hand.cards
  local best = {}
  local function rec(start, cur)
    if #cur >= 1 then
      local cards = {}
      for _, p in ipairs(cur) do cards[#cards + 1] = G.hand.cards[p] end
      local text = G.FUNCS.get_poker_hand_info(cards)
      if not best[text] then
        local copy = {}
        for k, v in ipairs(cur) do copy[k] = v end
        best[text] = copy
      end
    end
    if #cur == 5 then return end
    for i = start, n do
      cur[#cur + 1] = i; rec(i + 1, cur); cur[#cur] = nil
    end
  end
  rec(1, {})
  return best
end


local SEEDS = {}
for i = 1, 20 do SEEDS[i] = string.format("TG%02dK%03d", i, (i * 37) % 1000) end

-- Skip Small (tag a) and Big (tag b), resolving packs; then play the boss
-- round and sit in the shop.
local function run_pair(name, idx, a, b, opts)
  opts = opts or {}
  SC = name
  local seed = SEEDS[idx]
  act_start(seed, opts.boss)
  act_force_tags(a, b)
  for _, k in ipairs(opts.crafts or {}) do act_craft_joker(k) end
  for _, k in ipairs(opts.cons or {}) do act_craft_consumable(k) end
  for _, v in ipairs(opts.vouchers or {}) do act_give_voucher(v) end
  if opts.dollars then act_set_dollars(opts.dollars) end
  local pm = (idx % 3 == 0) and 'skip' or ((idx % 3 == 1) and 'pick' or 'one')
  act_skip(); pack_chain(pm)
  act_skip(); pack_chain(pm)
  if opts.dc_rerolls then
    for _ = 1, opts.dc_rerolls do
      if reroll_boss_allowed() then act_reroll_boss() end
    end
  end
  assert(G.STATE == G.STATES.BLIND_SELECT, "expected BLIND_SELECT, got " .. state_name())
  act_select_blind()
  act_win_round()
  act_cash_out()
  shop_session({
    rerolls = opts.rerolls or 2, buy_free = true, buy_vouchers = true,
    buy_all_free = opts.buy_all_free,
    open_free = opts.open_free, pack_mode = pm,
  })
  act_end_shop()
  G.FORCE_BOSS = nil
end

local PAIRS = {
  -- name, tag a, tag b, opts
  { "shop_rare_uncommon", "tag_uncommon", "tag_rare", {} },
  { "shop_foil_holo", "tag_foil", "tag_holo", {} },
  { "shop_poly_neg", "tag_polychrome", "tag_negative", {} },
  { "shop_voucher_coupon", "tag_voucher", "tag_coupon", { open_free = true } },
  { "shop_d6_skip", "tag_d6_placeholder", "tag_skip", {} },
  { "pack_charm_meteor", "tag_charm", "tag_meteor", {} },
  { "pack_ethereal_standard", "tag_ethereal", "tag_standard", {} },
  { "pack_buffoon_boss", "tag_buffoon", "tag_boss", {} },
  { "topup_juggle", "tag_top_up", "tag_juggle", {} },
  { "double_foil", "tag_double", "tag_foil", {} },
  { "double_buffoon", "tag_double", "tag_buffoon", {} },
  { "double_boss", "tag_double", "tag_boss", {} },
  { "double_coupon", "tag_double", "tag_coupon", { open_free = true } },
  { "double_voucher", "tag_double", "tag_voucher", {} },
  { "double_uncommon", "tag_double", "tag_uncommon", {} },
  { "double_d6", "tag_double", "tag_d_six", {} },
  { "double_topup", "tag_double", "tag_top_up", {} },
}
-- the D6 tag key is tag_d_six
PAIRS[5][2] = "tag_d_six"

local function want(group) return (not GROUP) or GROUP == group end
-- smoke-test knobs: TG_N seeds per scenario, TG_ONLY scenario-name filter
local NSEEDS = tonumber(os.getenv("TG_N") or "") or 20
local ONLY = os.getenv("TG_ONLY")
local function wanted(name)
  if not ONLY then return true end
  for pat in ONLY:gmatch("[^,]+") do
    if name:find(pat, 1, true) then return true end
  end
  return false
end

if want("pairs") then
  for _, p in ipairs(PAIRS) do
    if wanted(p[1]) then
      for idx = 1, NSEEDS do
        run_pair(p[1], idx, p[2], p[3], p[4])
      end
    end
  end
end

-- Free tag-edition Jokers bought out of the shop (Negative raises the joker
-- slot limit; a full row still accepts a Negative card): 5 crafted jokers, then
-- every free joker the slots allow.
if want("negbuy") then
  local fillers = { 'j_joker', 'j_greedy_joker', 'j_lusty_joker', 'j_wrathful_joker', 'j_gluttenous_joker' }
  for idx = 1, NSEEDS do
    local n = (idx % 3) * 2 + 1 -- 1, 3 or 5 owned jokers
    local crafts = {}
    for k = 1, n do crafts[k] = fillers[k] end
    run_pair("negbuy" .. n, idx, "tag_negative", "tag_uncommon",
      { crafts = crafts, buy_all_free = true, rerolls = 0 })
  end
end

-- Top-up with a full / nearly full joker row and with a Negative creation
-- chance; Rare with every... (rare owned handled by the pool-size guard).
if want("topup") then
  local fillers = { 'j_joker', 'j_greedy_joker', 'j_lusty_joker', 'j_wrathful_joker', 'j_gluttenous_joker' }
  for idx = 1, NSEEDS do
    local n = idx % 6 -- 0..5 owned jokers
    local crafts = {}
    for k = 1, n do crafts[k] = fillers[k] end
    run_pair("topup_slots" .. n, idx, "tag_top_up", "tag_skip", { crafts = crafts })
  end
end

-- Tags consumed at the SECOND shop of an ante: Small is played, the ante
-- voucher is redeemed in shop 1 (current_round.voucher = nil), then Big is
-- skipped for tag Y which fires at shop 2 (so the Voucher Tag adds the ONLY
-- voucher of that shop).
if want("late") then
  for _, y in ipairs({ "tag_voucher", "tag_coupon", "tag_d_six", "tag_foil", "tag_uncommon" }) do
    for idx = 1, NSEEDS do
      SC = "late_" .. y:gsub("^tag_", "")
      act_start(SEEDS[idx], nil)
      act_force_tags("tag_skip", y)
      act_select_blind(); act_win_round(); act_cash_out()
      act_set_dollars(100)
      act_buy_voucher(0)
      act_end_shop()
      act_skip()
      act_select_blind(); act_win_round(); act_cash_out()
      shop_session({ rerolls = 2, buy_free = true, buy_vouchers = true,
        open_free = (y == "tag_coupon"), pack_mode = 'pick' })
      act_end_shop()
    end
  end
end

-- Director's Cut / Retcon paid boss rerolls, and the Boss Tag interplay.
if want("boss") then
  for idx = 1, NSEEDS do
    run_pair("directors_cut", idx, "tag_skip", "tag_skip",
      { vouchers = { 'v_directors_cut' }, dollars = 60, dc_rerolls = 2 })
    run_pair("retcon", idx, "tag_skip", "tag_skip",
      { vouchers = { 'v_directors_cut', 'v_retcon' }, dollars = 60, dc_rerolls = 3 })
    run_pair("boss_tag_then_dc", idx, "tag_boss", "tag_skip",
      { vouchers = { 'v_directors_cut' }, dollars = 60, dc_rerolls = 1 })
  end
end

-- Observatory: Planet cards held in the consumable area, played hands of the
-- planet's type (and not): one round per seed, three live plays + the winning
-- play, with and without jokers; G.GAME.chips is compared after every play.
if want("observatory") then
  local function planet_for(hand_name)
    for _, c in ipairs(G.P_CENTER_POOLS.Planet) do
      if c.config.hand_type == hand_name then return c.key end
    end
  end
  local joker_sets = { {}, { 'j_joker' }, { 'j_joker', 'j_greedy_joker' } }
  local TARGETS = { "Pair", "Two Pair", "Three of a Kind", "Flush", "Straight",
    "Full House", "Four of a Kind", "Straight Flush", "High Card" }
  for idx = 1, NSEEDS do
    SC = "observatory"
    local seed = SEEDS[idx]
    act_start(seed, nil)
    if idx % 5 ~= 0 then act_give_voucher('v_observatory') end
    G.consumeables.config.card_limit = 8
    emit("set_cons_slots:8")
    for _, k in ipairs(joker_sets[(idx % 3) + 1]) do act_craft_joker(k) end
    act_select_blind()
    for n = 1, 4 do
      local by_text = subsets_by_text()
      -- rotate through the targets so plays differ across seeds/plays
      local pos, text
      for off = 0, #TARGETS - 1 do
        local t = TARGETS[((idx + 2 * n + off) % #TARGETS) + 1]
        if by_text[t] then pos, text = by_text[t], t; break end
      end
      -- 0, 1 or 2 matching planets; maybe one non-matching planet
      local match_n = (idx + n) % 3
      for _ = 1, match_n do
        if #G.consumeables.cards < G.consumeables.config.card_limit then
          act_craft_consumable(planet_for(text))
        end
      end
      if (idx + n) % 2 == 0 and #G.consumeables.cards < G.consumeables.config.card_limit then
        act_craft_consumable((text == 'Pair') and 'c_pluto' or 'c_mercury')
      end
      if n < 4 then
        act_play_live(pos)
      else
        -- the winning play uses exactly the chosen subset too
        G.GAME.blind.chips = 0
        assert(D.play(pos))
        assert(G.STATE == G.STATES.ROUND_EVAL, "expected ROUND_EVAL, got " .. state_name())
        emit("play:" .. table.concat(pos, "."))
      end
    end
  end
end

-- Rare Tag when (almost) every Rare joker is owned (tag.lua:346-368): with all
-- 20 owned the tag noops ("nope") and the shop slot is a normal roll; with 19
-- owned it still creates the one remaining Rare. Jokers are crafted past the
-- 5-slot limit (set_joker_slots) and the shop is reached without plays.
if want("raresat") then
  for _, n in ipairs({ 19, 20 }) do
    for idx = 1, math.min(NSEEDS, 12) do
      SC = "rare_owned" .. n
      act_start(SEEDS[idx], nil)
      G.jokers.config.card_limit = 30
      emit("set_joker_slots:30")
      for k = 1, n do act_craft_joker(G.P_JOKER_RARITY_POOLS[3][k].key) end
      act_force_tags("tag_rare", "tag_uncommon")
      act_skip(); act_skip()
      act_select_blind(); act_win_round(); act_cash_out()
      act_set_dollars(100)
      act_reroll(); act_reroll()
      act_end_shop()
    end
  end
end

-- To Do List acquired through the REAL creation paths (forged create_card, and
-- the shop reroll hunt), then played: the creation draw ranges over the
-- VISIBLE hands only (9 at run start; card.lua:310-321), the card owner is paid $4 on
-- a matching play, and the round-end re-roll excludes the current hand. The
-- `todo` column pins the chosen hand; `dollars` pins the payout.
local function todo_hand_now()
  for _, c in ipairs(G.jokers.cards) do
    if c.config.center_key == 'j_todo_list' then return c.ability.to_do_poker_hand end
  end
end
local function todo_round(idx)
  act_select_blind()
  local order = { "Pair", "High Card", "Two Pair", "Three of a Kind", "Flush", "Straight" }
  for n = 1, 4 do
    local by_text = subsets_by_text()
    local want_hand = todo_hand_now()
    local pos
    if n <= 2 and want_hand and by_text[want_hand] then
      pos = by_text[want_hand]
    else
      for off = 0, #order - 1 do
        local t = order[((idx + n + off) % #order) + 1]
        if by_text[t] then pos = by_text[t]; break end
      end
      pos = pos or { 1 }
    end
    if n < 4 then
      act_play_live(pos)
    else
      G.GAME.blind.chips = 0
      assert(D.play(pos))
      assert(G.STATE == G.STATES.ROUND_EVAL, "expected ROUND_EVAL, got " .. state_name())
      emit("play:" .. table.concat(pos, "."))
    end
  end
end

if want("todo") then
  local TODO_SEEDS = tonumber(os.getenv("TG_N") or "") or 30
  -- TG_FROM / TG_TO: seed-index window, so the (slow, leaky) group can be run
  -- as several fresh processes and concatenated.
  local FROM = tonumber(os.getenv("TG_FROM") or "") or 1
  local TO = math.min(tonumber(os.getenv("TG_TO") or "") or TODO_SEEDS, TODO_SEEDS)
  for idx = FROM, TO do
    -- (a) forged: 2 To Do Lists created through create_card
    SC = "todo_forge"
    act_start(string.format("TD%02dF%03d", idx, (idx * 53) % 1000), nil)
    act_forge_joker('j_todo_list')
    if idx % 2 == 0 then act_forge_joker('j_todo_list') end
    todo_round(idx)
    act_cash_out()
    act_end_shop()
    todo_round(idx + 1)
    act_cash_out()
    act_end_shop() -- clear the shop areas: a stale G.shop_vouchers would
    -- exclude its voucher from the NEXT run's first voucher pool
  end
  for idx = FROM, TO do
    -- (b) shop: reroll until a To Do List appears, buy it, play two rounds
    SC = "todo_shop"
    act_start(string.format("TD%02dS%03d", idx, (idx * 71) % 1000), nil)
    act_select_blind(); act_win_round(); act_cash_out()
    local got = false
    for r = 0, 150 do
      if r % 20 == 0 then act_set_dollars(100000) end
      for i, c in ipairs(G.shop_jokers.cards) do
        if c.config.center_key == 'j_todo_list' then
          act_buy_joker(i - 1); got = true; break
        end
      end
      if got then break end
      act_reroll()
    end
    act_end_shop()
    todo_round(idx)
    act_cash_out()
    act_end_shop()
    todo_round(idx + 2)
    act_cash_out()
    act_end_shop()
  end
end

io.stderr:write('tag fixtures done @ ', string.format('%.1fs', os.clock()), '\n')
