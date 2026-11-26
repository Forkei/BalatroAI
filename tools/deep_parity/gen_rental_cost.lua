-- Rental shop jokers and Card:set_cost.
--
-- Card:set_cost ends by pinning a rental card at 1 dollar, then deriving the sell cost from the cost and
-- extra_value, then zeroing the cost of a couponed card in a shop area
-- and the game re-runs it over every card (G.I.CARD sweep) whenever a discount
-- voucher is redeemed (Clearance Sale / Liquidation, card.lua:1917-1923) and
-- when Astronomer enters or leaves the jokers (card.lua:616-622 / :672-678).
-- A rental joker therefore stays $1 (a Gold Stake shop joker, stake 8) through
-- those sweeps; the engine re-priced it with the plain discount formula.
--
-- Each scenario is a fresh real run at the stake: clear blind 1, force the
-- shop voucher to Clearance Sale, cash out, buy the voucher (sweep), reroll
-- three times (after each: craft Astronomer into the jokers (sweep), sell it (sweep)),
-- then buy the first non-eternal rental joker and sell it right back
-- (owned sell cost). The state is dumped after every action.
--
-- Row (TSV):
--   RC id seed deck stake action dollars shop owned
--   dollars: %.17g; shop = joker area `center:edition:cost:flags` (flags = e/p/r
--   letters of eternal / perishable / rental, '-' for none);
--   owned = `center:edition:sell_cost;..` ('-' when none)
-- Actions: start, select_blind, play, voucher:<key> (forces G.GAME.current_round.voucher
--   before the cash-out), cash_out, set_dollars:<n>, buy_voucher, reroll,
--   craft_astronomer, sell_joker:<i>, buy_joker:<i>
--
-- Run from tools/headless_oracle:
--   BALATRO_SRC=.../vendor/balatro_src/ luajit ../deep_parity/gen_rental_cost.lua [nojit] > .../rental_cost_vectors.tsv

local ai = 1
if arg and arg[ai] == "nojit" then jit.off(); ai = ai + 1 end

local D = dofile("driver.lua")

local DECKS = { "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost",
  "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic" }

local function state_name()
  for k, v in pairs(G.STATES) do if v == G.STATE then return k end end
  return tostring(G.STATE)
end

local function flags(c)
  local f = ""
  if c.ability.eternal then f = f .. "e" end
  if c.ability.perishable then f = f .. "p" end
  if c.ability.rental then f = f .. "r" end
  return f ~= "" and f or "-"
end

local function shop_str()
  if not (G.STATE == G.STATES.SHOP and G.shop_jokers and G.shop_jokers.cards) then return "-" end
  local t = {}
  for _, c in ipairs(G.shop_jokers.cards) do
    t[#t + 1] = table.concat({ c.config.center_key or '-', c.edition and c.edition.type or '-', tostring(c.cost), flags(c) }, ':')
  end
  return #t > 0 and table.concat(t, ";") or '-'
end

local function owned_str()
  local t = {}
  for _, c in ipairs(G.jokers.cards) do
    t[#t + 1] = table.concat({ c.config.center_key, c.edition and c.edition.type or '-', tostring(c.sell_cost) }, ':')
  end
  return #t > 0 and table.concat(t, ";") or '-'
end

local N = 0
local SEED, DECK, STAKE
local function emit(action)
  io.write(table.concat({
    "RC", N, SEED, DECK, STAKE, action, string.format("%.17g", G.GAME.dollars), shop_str(), owned_str(),
  }, "\t"), "\n")
  io.flush()
end

local function affordable(cost) return cost <= G.GAME.dollars - G.GAME.bankrupt_at end

local function scenario(seed, deck, stake)
  N = N + 1
  SEED, DECK, STAKE = seed, deck, stake
  assert(D.new_run(seed, { stake = stake, deck = deck }))
  emit("start")
  assert(D.select_blind())
  emit("select_blind")
  G.GAME.blind.chips = 0
  assert(D.play({ 1, 2, 3, 4, 5 }))
  emit("play")
  assert(G.STATE == G.STATES.ROUND_EVAL, state_name())
  G.GAME.current_round.voucher = "v_clearance_sale"
  emit("voucher:v_clearance_sale")
  assert(D.cash_out())
  emit("cash_out")
  assert(G.STATE == G.STATES.SHOP, state_name())
  G.GAME.dollars = 200
  emit("set_dollars:200")
  local v = G.shop_vouchers.cards and G.shop_vouchers.cards[1]
  assert(v and v.config.center_key == "v_clearance_sale", "voucher " .. tostring(v and v.config.center_key))
  G.FUNCS.use_card({ config = { ref_table = v } })
  assert(D.pump())
  emit("buy_voucher")
  for _ = 1, 3 do
    G.GAME.dollars = 200
    assert(D.reroll_shop())
    emit("reroll")
    -- Astronomer enters (sweep) and leaves (sweep) over every fresh shop
    add_joker("j_astronomer")
    assert(D.pump())
    emit("craft_astronomer")
    G.FUNCS.sell_card({ config = { ref_table = G.jokers.cards[1] } })
    assert(D.pump())
    emit("sell_joker:0")
  end
  -- buy the first non-eternal rental joker, then sell it back
  for i, c in ipairs(G.shop_jokers.cards) do
    if c.ability.set == 'Joker' and c.ability.rental and not c.ability.eternal and (affordable(c.cost) or c.cost == 0) then
      local negative = c.edition and c.edition.negative
      if #G.jokers.cards < G.jokers.config.card_limit + (negative and 1 or 0) then
        G.FUNCS.buy_from_shop({ config = { ref_table = c } })
        assert(D.pump())
        emit("buy_joker:" .. (i - 1))
        G.FUNCS.sell_card({ config = { ref_table = G.jokers.cards[#G.jokers.cards] } })
        assert(D.pump())
        emit("sell_joker:" .. (#G.jokers.cards))
        break
      end
    end
  end
  for _, a in ipairs({ G.shop_jokers, G.shop_vouchers, G.shop_booster }) do
    if a and a.cards then a:remove() end
  end
  assert(D.end_shop())
end

local SEEDS = { "RENTA", "RENTB", "RENTC", "RENTD", "RENTE", "RENTF", "RENTG", "RENTH", "RENTI", "RENTJ",
  "RENTK", "RENTL", "RENTM", "RENTN", "RENTO", "RENTP", "RENTQ", "RENTR", "RENTS", "RENTT", "RENTU",
  "RENTV", "RENTW", "RENTX" }
for i, seed in ipairs(SEEDS) do
  -- stake 8 (rentals enabled) for most; two stake-7 controls at the end (no rentals)
  local stake = (i <= 22) and 8 or 7
  scenario(seed, DECKS[(i - 1) % #DECKS + 1], stake)
end
