-- Applying a recorded move to the running game, through the game's own functions (the ones its buttons call), and
-- reading / loading the game's own save data (snapshots). No simulated clicks, no network.
--
-- A recorded move is a list of calls [name, params] in the vocabulary of this project's replay files (balatro-replay/2):
--   select {}                 play the blind that is on deck
--   skip {}                   skip it for its tag
--   play {cards=[..]} / discard {cards=[..]}     0-based positions in the hand
--   cash_out {} / next_round {} (leave the shop) / reroll {}
--   buy {card=i} | {voucher=i} | {pack=i}        0-based position in the shop row
--   buy_and_use {card=i}      sell {joker=i} | {consumable=i}
--   use {consumable=i, cards=[..]}               pack {card=i, targets=[..]} | {skip=true}
--   rearrange {hand=[..]} | {jokers=[..]} | {consumables=[..]}    new order = old positions (0-based)
--   sort {by="value"|"suit"}  (version 3: the hand sort buttons)
local RM = ...
local M = {}

local function state(name)
  return G.STATES[name]
end

local function in_pack()
  local s = G.STATE
  return s == state("TAROT_PACK") or s == state("PLANET_PACK") or s == state("SPECTRAL_PACK")
    or s == state("STANDARD_PACK") or s == state("BUFFOON_PACK") or (G.STATES.SMODS_BOOSTER_OPENED and s == G.STATES.SMODS_BOOSTER_OPENED)
end
M.in_pack = in_pack

-- ---------------------------------------------------------------- helpers
local function highlight(idx)
  if not (G.hand and G.hand.cards) then
    return nil, "no hand on the table"
  end
  G.hand:unhighlight_all()
  for _, i in ipairs(idx or {}) do
    local c = G.hand.cards[i + 1]
    if not c then
      return nil, "no hand card " .. tostring(i)
    end
    if not c.highlighted then
      G.hand:add_to_highlighted(c, true)
    end
  end
  return true
end
M.highlight = highlight

local function dfs_button(root, name)
  local seen = {}
  local function go(n, depth)
    if type(n) ~= "table" or seen[n] or depth > 40 then
      return nil
    end
    seen[n] = true
    if n.config and n.config.button == name then
      return n
    end
    if n.children then
      for _, c in pairs(n.children) do
        local r = go(c, depth + 1)
        if r then
          return r
        end
      end
    end
    return nil
  end
  return go(root, 0)
end

-- the UI element of a button of a UIBox (nil if it is not on screen)
function M.find_button(box, name)
  if not box then
    return nil
  end
  return dfs_button(box.UIRoot or box, name)
end

-- Does a UI element with this id exist in any box on screen?
function M.ui_id_exists(id)
  if RM.host.headless then
    return true
  end
  for _, b in ipairs((G.I and G.I.UIBOX) or {}) do
    if b.get_UIE_by_ID and b:get_UIE_by_ID(id) then
      return true
    end
  end
  return false
end

local function cards_of(area)
  return (area and area.cards) or {}
end

-- ---------------------------------------------------------------- operations
local OPS = {}

function OPS.select()
  if G.STATE ~= state("BLIND_SELECT") then
    return nil, "not at the blind selection"
  end
  local on_deck = G.GAME.blind_on_deck
  local key = G.GAME.round_resets.blind_choices and G.GAME.round_resets.blind_choices[on_deck]
  local proto = key and G.P_BLINDS[key]
  if not proto then
    return nil, "no blind on deck"
  end
  -- The game's select_blind reads the button's own panel (e.UIBox: the tag of the blind) in an event, so it must get the
  -- real button of the blind on deck, as a click would. A bare stand-in crashed the real game (2026-11-26 report:
  -- button_callbacks.lua "attempt to index field 'UIBox'"). Headless runs have no UI and use the stand-in.
  local pane = G.blind_select_opts and G.blind_select_opts[string.lower(on_deck)]
  local e = M.find_button(pane, "select_blind")
  if not e or not e.UIBox then
    if not RM.host.headless then
      return nil, "no select button on the blind yet"
    end
    e = { config = { ref_table = proto } }
  end
  G.FUNCS.select_blind(e)
  return true
end

function OPS.skip()
  if G.STATE ~= state("BLIND_SELECT") then
    return nil, "not at the blind selection"
  end
  local on_deck = G.GAME.blind_on_deck
  if on_deck == "Boss" then
    return nil, "the boss blind cannot be skipped"
  end
  local e = M.skip_element and M.skip_element(on_deck)
  if not e then
    local pane = G.blind_select_opts and G.blind_select_opts[string.lower(on_deck)]
    e = M.find_button(pane, "skip_blind")
  end
  if not e then
    return nil, "no skip button on the blind"
  end
  G.FUNCS.skip_blind(e)
  return true
end

function OPS.play(p)
  if G.STATE ~= state("SELECTING_HAND") then
    return nil, "no hand to play from"
  end
  local ok, err = highlight(p.cards)
  if not ok then
    return nil, err
  end
  local e = G.buttons and M.find_button(G.buttons, "play_cards_from_highlighted") or { config = {} }
  G.FUNCS.play_cards_from_highlighted(e)
  return true
end

function OPS.discard(p)
  if G.STATE ~= state("SELECTING_HAND") then
    return nil, "no hand to discard from"
  end
  if (G.GAME.current_round.discards_left or 0) <= 0 then
    return nil, "no discards left"
  end
  local ok, err = highlight(p.cards)
  if not ok then
    return nil, err
  end
  local e = G.buttons and M.find_button(G.buttons, "discard_cards_from_highlighted") or { config = {} }
  G.FUNCS.discard_cards_from_highlighted(e)
  return true
end

function OPS.cash_out()
  if G.STATE ~= state("ROUND_EVAL") then
    return nil, "not at the round evaluation"
  end
  G.FUNCS.cash_out({ config = {} })
  return true
end

function OPS.next_round()
  if G.STATE ~= state("SHOP") then
    return nil, "not in the shop"
  end
  G.FUNCS.toggle_shop({})
  return true
end

function OPS.reroll()
  if G.STATE ~= state("SHOP") then
    return nil, "not in the shop"
  end
  G.FUNCS.reroll_shop(nil)
  return true
end

function OPS.buy(p)
  if G.STATE ~= state("SHOP") then
    return nil, "not in the shop"
  end
  if p.card ~= nil then
    local c = cards_of(G.shop_jokers)[p.card + 1]
    if not c then
      return nil, "no shop card " .. p.card
    end
    G.FUNCS.buy_from_shop({ config = { ref_table = c } })
  elseif p.voucher ~= nil then
    local c = cards_of(G.shop_vouchers)[p.voucher + 1]
    if not c then
      return nil, "no voucher " .. p.voucher
    end
    G.FUNCS.use_card({ config = { ref_table = c } })
  elseif p.pack ~= nil then
    local c = cards_of(G.shop_booster)[p.pack + 1]
    if not c then
      return nil, "no booster pack " .. p.pack
    end
    G.FUNCS.use_card({ config = { ref_table = c } })
  else
    return nil, "buy what?"
  end
  return true
end

function OPS.buy_and_use(p)
  if G.STATE ~= state("SHOP") then
    return nil, "not in the shop"
  end
  local c = cards_of(G.shop_jokers)[(p.card or -1) + 1]
  if not c then
    return nil, "no shop card " .. tostring(p.card)
  end
  G.FUNCS.buy_from_shop({ config = { ref_table = c, id = "buy_and_use" } })
  return true
end

function OPS.sell(p)
  local area, i = nil, nil
  if p.joker ~= nil then
    area, i = G.jokers, p.joker
  elseif p.consumable ~= nil then
    area, i = G.consumeables, p.consumable
  end
  local c = area and cards_of(area)[i + 1]
  if not c then
    return nil, "nothing to sell there"
  end
  G.FUNCS.sell_card({ config = { ref_table = c } })
  return true
end

function OPS.use(p)
  local c = cards_of(G.consumeables)[(p.consumable or -1) + 1]
  if not c then
    return nil, "no consumable " .. tostring(p.consumable)
  end
  local ok, err = highlight(p.cards)
  if not ok then
    return nil, err
  end
  if RM.host.headless and c.update then
    c:update(1 / 60) -- (the running game refreshes the card every frame; the headless one does not)
  end
  G.FUNCS.use_card({ config = { ref_table = c } }, true, true)
  return true
end

function OPS.pack(p)
  if not in_pack() then
    return nil, "no booster pack is open"
  end
  if p.skip then
    G.FUNCS.skip_booster({})
    return true
  end
  local c = cards_of(G.pack_cards)[(p.card or -1) + 1]
  if not c then
    return nil, "no pack card " .. tostring(p.card)
  end
  local ok, err = highlight(p.targets)
  if not ok then
    return nil, err
  end
  G.FUNCS.use_card({ config = { ref_table = c } })
  return true
end

local function permute(area, order)
  local old = area.cards
  if #order ~= #old then
    return nil, "a permutation of " .. #order .. " for " .. #old .. " cards"
  end
  local seen, new = {}, {}
  for k, i in ipairs(order) do
    if seen[i] or not old[i + 1] then
      return nil, "not a permutation"
    end
    seen[i] = true
    new[k] = old[i + 1]
  end
  area.cards = new
  if area.set_ranks then
    area:set_ranks()
  end
  return true
end

function OPS.rearrange(p)
  if p.hand then
    return permute(G.hand, p.hand)
  elseif p.jokers then
    return permute(G.jokers, p.jokers)
  elseif p.consumables then
    return permute(G.consumeables, p.consumables)
  end
  return nil, "rearrange what?"
end

function OPS.reroll_boss()
  if G.STATE ~= state("BLIND_SELECT") then
    return nil, "not at the blind selection"
  end
  G.FUNCS.reroll_boss()
  return true
end

function OPS.sort(p)
  if not G.hand then
    return nil, "no hand"
  end
  if p.by == "suit" then
    G.FUNCS.sort_hand_suit({})
  else
    G.FUNCS.sort_hand_value({})
  end
  return true
end

-- Apply one call. Returns true, or nil + the reason.
function M.supports(method)
  return OPS[method] ~= nil
end

function M.apply(method, params)
  local f = OPS[method]
  if not f then
    return nil, "unknown call " .. tostring(method)
  end
  local ok, a, b = pcall(f, params or {})
  if not ok then
    return nil, tostring(a)
  end
  return a, b
end

-- Is the game ready for this call (state, nothing in the way)? Used while waiting.
function M.ready(method)
  local s = G.STATE
  local headless = RM.host.headless -- (the headless test game has no UI to look at)
  if method == "select" then
    if s ~= state("BLIND_SELECT") then
      return false
    end
    if headless then
      return true
    end
    local pane = G.blind_select_opts and G.GAME.blind_on_deck and G.blind_select_opts[string.lower(G.GAME.blind_on_deck)]
    local e = M.find_button(pane, "select_blind")
    return e ~= nil and e.UIBox ~= nil
  elseif method == "skip" then
    return s == state("BLIND_SELECT") and (headless or G.blind_select_opts ~= nil)
  elseif method == "play" or method == "discard" then
    return s == state("SELECTING_HAND") and G.hand ~= nil and (headless or G.buttons ~= nil)
  elseif method == "cash_out" then
    return s == state("ROUND_EVAL") and M.ui_id_exists("cash_out_button")
  elseif method == "reroll_boss" then
    return s == state("BLIND_SELECT")
  elseif method == "next_round" or method == "reroll" or method == "buy" or method == "buy_and_use" then
    return s == state("SHOP") and G.shop_jokers ~= nil
  end
  return true
end

-- ---------------------------------------------------------------- the run itself
local STAKES = { WHITE = 1, RED = 2, GREEN = 3, BLACK = 4, BLUE = 5, PURPLE = 6, ORANGE = 7, GOLD = 8 }
M.STAKES = STAKES
M.STAKE_NAMES = { "WHITE", "RED", "GREEN", "BLACK", "BLUE", "PURPLE", "ORANGE", "GOLD" }

local function deck_proto(name)
  local key = "b_" .. string.lower(name)
  if G.P_CENTERS[key] then
    return G.P_CENTERS[key]
  end
  -- a deck of another mod: by its key or its name
  if G.P_CENTERS[name] then
    return G.P_CENTERS[name]
  end
  for _, d in pairs((G.P_CENTER_POOLS or {}).Back or {}) do
    if d.key == name or d.name == name then
      return d
    end
  end
  return nil
end

-- Start a new run on the given deck / stake / seed from the main menu (the way the Play menu does it).
local function setup(header)
  local proto
  if header.deck_key~=nil then
    proto=G.P_CENTERS[header.deck_key]
  elseif type(header.deck)=="string" then
    proto=deck_proto(header.deck)
  end
  if not proto or proto.set~="Back" then return nil,"This deck is unavailable." end
  local stake=header.stake_n
  if stake==nil then stake=STAKES[header.stake] end
  for _,v in pairs(G.P_STAKES or {}) do
    if type(stake)=="number" and stake>=1 and stake%1==0 and v.stake_level==stake then
      return proto,stake
    end
  end
  return nil,"This stake is unavailable."
end

function M.playback_error(r)
  local proto,why=setup(r.header)
  if not proto then return why end
  if #r.moves==0 then return "This replay has no moves." end
  for i,m in ipairs(r.moves) do
    if type(m)~="table" or type(m.words)~="string" or not m.words:find("%S")
        or (m.result~=nil and type(m.result)~="string") then
      return "Missing or invalid description for move "..i
    end
  end
end

function M.start_run(header)
  local proto,stake=setup(header)
  if not proto then return nil,stake end
  if RM.host.start_run then
    return RM.host.start_run(proto, stake, header.seed)
  end
  pcall(G.FUNCS.setup_run, { config = {} })
  pcall(G.FUNCS.exit_overlay_menu)
  if G.GAME.selected_back and G.GAME.selected_back.change_to then
    G.GAME.selected_back:change_to(proto)
    G.GAME.viewed_back:change_to(proto)
  end
  G.FUNCS.start_run(nil, { stake = stake, seed = header.seed })
  return true
end

-- The game's own save data of the position, as the text the game writes (not compressed)
function M.snapshot_text()
  if RM.host.save_run then
    RM.host.save_run()
  else
    local nosave = G.F_NO_SAVING
    G.F_NO_SAVING = false
    save_run()
    G.F_NO_SAVING = nosave
  end
  local t = G.ARGS and G.ARGS.save_run
  if not t then
    return nil
  end
  return STR_PACK(t)
end

-- Snapshots built by the vanilla game code (headless replay builds) lack the center-config keys that Steamodded's
-- Card:set_ability copies into every card's ability (e.g. a booster's `choose`, read by its tooltip: hovering a pack
-- restored from such a snapshot crashed in SMODS pack_loc_vars). Fill each MISSING key from the card's center config,
-- as SMODS set_ability does (except `bonus`); keys the save already has are left alone.
function M.fill_center_config(tbl)
  local P = G and G.P_CENTERS
  if not (P and type(tbl) == "table" and type(tbl.cardAreas) == "table") then return end
  for _, area in pairs(tbl.cardAreas) do
    for _, ct in ipairs(type(area) == "table" and area.cards or {}) do
      local key = ct.save_fields and ct.save_fields.center
      local center = key and P[key]
      local ab = ct.ability
      if center and type(center.config) == "table" and type(ab) == "table" then
        for k, v in pairs(center.config) do
          if k ~= "bonus" and ab[k] == nil then
            ab[k] = type(v) == "table" and copy_table(v) or v
          end
        end
      end
    end
  end
end

-- STR_PACK emits a return followed by literal data. Decode just that grammar,
-- including Lua %q escapes. No compiler, environment, or game unpack hook.
function M.parse_save(s,step)
  local nodes=0
  local i = assert(s:match("^return%s*()"))
  local escapes = {a="\a",b="\b",f="\f",n="\n",r="\r",t="\t",v="\v"}
  local function ws()
    i = s:match("^%s*()", i)
    return s:sub(i,i)
  end
  local function value(depth)
    nodes=nodes+1
    assert(depth<80 and nodes<=250000)
    if step and nodes%512==0 then step() end
    local c = ws()
    if c=="{" then
      i=i+1
      local t,n={},1
      while ws()~="}" do
        local k
        if s:sub(i,i)=="[" then
          i=i+1
          k=value(depth+1)
          assert(type(k)~="table" and ws()=="]")
          i=i+1
          assert(ws()=="=")
          i=i+1
        else
          local key,after=s:match("^([%a_][%w_]*)%s*=%s*()",i)
          if key then k,i=key,after else k,n=n,n+1 end
        end
        t[k]=value(depth+1)
        local sep=ws()
        if sep=="," or sep==";" then i=i+1 else assert(sep=="}") end
      end
      i=i+1
      return t
    elseif c=='"' or c=="'" then
      local parts={}
      i=i+1
      while true do
        if step and #parts%512==0 then step() end
        local j=assert(s:find("["..c.."\\]",i))
        parts[#parts+1]=s:sub(i,j-1)
        i=j+1
        if s:sub(j,j)==c then return table.concat(parts) end
        local digits=s:match("^%d%d?%d?",i)
        local e=s:sub(i,i)
        parts[#parts+1]=digits and string.char(tonumber(digits)) or escapes[e] or e
        i=i+(digits and #digits or 1)
      end
    end
    local token=assert(s:match("^[%w%.%+%-]+",i))
    i=i+#token
    if token=="true" then return true end
    if token=="false" then return false end
    if token=="nil" then return nil end
    return assert(tonumber(token))
  end
  local t=value(0)
  assert(ws()=="" and type(t.GAME)=="table" and type(t.cardAreas)=="table" and type(t.STATE)=="number")
  return t
end

-- Replace the running position by a snapshot (the text of the game's save data).
function M.load_snapshot_text(text)
  local ok, tbl = pcall(M.parse_save, text)
  if not ok or type(tbl) ~= "table" then
    return nil, "not a readable save"
  end
  M.fill_center_config(tbl)
  G:delete_run()
  G.SAVED_GAME = tbl
  local orig_print = print
  print = function(msg, ...)
    if type(msg) == "string" and msg:find("ERROR LOADING GAME: Card area") then
      return
    end
    return orig_print(msg, ...)
  end
  local ok2, err = pcall(function()
    G:start_run({ savetext = G.SAVED_GAME })
  end)
  print = orig_print
  if not ok2 then
    return nil, tostring(err)
  end
  return true
end

function M.go_to_menu()
  if RM.host.go_to_menu then
    return RM.host.go_to_menu()
  end
  if G.STATE ~= state("MENU") then
    G.FUNCS.go_to_menu({})
  end
end

return M
