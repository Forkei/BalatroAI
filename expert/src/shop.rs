//! The shop: buy, sell, reroll, leave.
//!
//! Every call returns ONE action; the host calls again until the expert leaves.
//! Order of the rules (the first that fires decides):
//!
//! 1. finish a committed swap (a joker was sold to make room for a named one);
//! 2. use held consumables that are usable in the shop (planets, Hermit ...);
//! 3. sell a joker that earns nothing (expired perishable, destructive, or whose
//!    value fell below `SellWeakBelow`);
//! 4. buy the option with the best SURPLUS = value - price - reserve penalty,
//!    among jokers (also by selling the weakest owned joker when the slots are
//!    full), planets (bought and used on the spot), usable consumables,
//!    the voucher and booster packs;
//! 5. reroll with spare money when the offers are weak and the board needs it;
//! 6. seat the jokers in the engine's order (only when the host leaves that to us);
//! 7. leave.
//!
//! Economy (games.gg primer, Gold-stake guides): interest is $1 per $5 held up to
//! the cap, so money kept at round end is a small return; early the board's
//! growth is worth more, so the reserve starts at 0 in ante 1 and rises by
//! `ReservePerAnte` per ante to the cap; it fades when few rounds remain. A
//! purchase that dips below the reserve pays `DipCost` per dollar of dip.
//!
//! Stake stickers: an eternal joker is a permanent slot commitment
//! (`EternalPenalty`), a perishable joker keeps `PerishFrac` of its value (five
//! rounds), a rental pays `RentalDollars` per round over the horizon. These are
//! applied inside [`crate::jokerval::offer_value`] / here, not as special cases
//! of "never buy".

use crate::act::{kind, ty, Act, N_EXTRA_VOUCHER_ROWS, N_PACKS, SHOP_EXTRA_VOUCHER_ROW0, SHOP_VOUCHER_ROW};
use crate::cons;
use crate::cx::{Cx, Out};
use crate::economy::{self, reserve};
use crate::jokerval::{self, offer_value, weakest_sellable};
use crate::knowledge::{is_inert, pack_kind, voucher_tier};
use crate::params::P;
use crate::reason::Rule;
use balatro_engine::consumables::planet_hand;
use balatro_engine::item_gen::{center_set, Edition as GenEdition};

struct Opt {
    out: Out,
    surplus: f64,
    commit: Option<String>,
}

fn finish(cx: &mut Cx, out: Out) -> Out {
    cx.mem.shop_actions += 1;
    if matches!(out.act, Act::Reroll) {
        cx.mem.rerolls += 1;
    }
    out
}

fn dip(cx: &Cx, price: f64, reserve: f64) -> f64 {
    cx.p.f(P::DipCost) * (reserve - (cx.v.spendable() - price)).max(0.0)
}

/// The price that matters for a purchase: money above `reserve + RichLeeway` is
/// idle (interest is capped, the board is full), so that part of the price
/// counts only `1 - RichDiscount`.
fn eff_price(cx: &Cx, price: f64, reserve: f64) -> f64 {
    let d = cx.p.f(P::RichDiscount);
    if d <= 0.0 {
        return price;
    }
    let slack = (cx.v.spendable() - reserve - cx.p.f(P::RichLeeway)).max(0.0);
    price - d * price.min(slack)
}

fn free_joker_slots(cx: &Cx) -> usize {
    cx.v.joker_slots().saturating_sub(cx.v.jokers().len())
}

/// Dollar value of a voucher.
pub fn voucher_value(cx: &Cx, key: &str) -> f64 {
    let t = match voucher_tier(key) {
        0 => P::VoucherTier0,
        1 => P::VoucherTier1,
        2 => P::VoucherTier2,
        _ => P::VoucherTier3,
    };
    let mut v = cx.p.f(t);
    // The ante-back vouchers buy an extra ante of shops at the price of a hand
    // (Hieroglyph) or a discard (Petroglyph) in every round still to play.
    let glyph = cx.p.f(P::GlyphValue);
    if glyph >= 0.0 && matches!(key, "v_hieroglyph" | "v_petroglyph") {
        v = glyph;
    }
    // Interest-cap vouchers only pay with money to hold.
    if matches!(key, "v_seed_money" | "v_money_tree") && cx.v.dollars() < 40.0 {
        v *= 0.3;
    }
    // Late in the run an unused-slot / reroll voucher cannot pay back.
    let rl = economy::rounds_left(&cx.v);
    if rl < 6.0 && matches!(key, "v_overstock_norm" | "v_overstock_plus" | "v_clearance_sale"
        | "v_liquidation" | "v_reroll_surplus" | "v_reroll_glut" | "v_hone" | "v_glow_up"
        | "v_crystal_ball" | "v_telescope" | "v_observatory" | "v_tarot_merchant" | "v_tarot_tycoon"
        | "v_planet_merchant" | "v_planet_tycoon" | "v_seed_money" | "v_money_tree")
    {
        v *= rl / 6.0;
    }
    v
}

/// Dollar value of opening a pack (expected best pick).
pub fn pack_value(cx: &Cx, key: &str) -> f64 {
    let (k, size) = pack_kind(key);
    let base = match k {
        "Celestial" => cx.p.f(P::PackCelestial),
        "Arcana" => cx.p.f(P::PackArcana),
        "Spectral" => cx.p.f(P::PackSpectral),
        "Standard" => cx.p.f(P::PackStandard),
        _ => {
            let b = cx.p.f(P::PackBuffoon);
            if free_joker_slots(cx) > 0 { b } else { b * cx.p.f(P::BuffoonFullFrac) }
        }
    };
    base * (1.0 + cx.p.f(P::PackSizeBonus) * (size as f64 - 1.0))
}

/// Pack value at the shop: as [`pack_value`], except that with `CelestialCalc`
/// on a Celestial pack is worth what its pick(s) are expected to be worth:
/// normal 3 cards choose 1, jumbo 5 choose 1, mega 5 choose 2 (card texts).
/// A human opens one for the main hand's planet; without Telescope a normal
/// pack shows it only a third of the time, and the other planets level hands
/// the run seldom plays.
pub fn shop_pack_value(cx: &mut Cx, key: &str) -> f64 {
    let f = cx.p.f(P::CelestialCalc);
    let (k, size) = pack_kind(key);
    if f > 0.0 && k == "Celestial" {
        let (n, choose) = if size >= 2.0 { (5, 2) } else if size > 1.0 { (5, 1) } else { (3, 1) };
        return f * cons::celestial_pack_ev(cx, n, choose);
    }
    pack_value(cx, key)
}

pub fn decide(cx: &mut Cx) -> Out {
    let v = cx.v;
    let visit = (v.ante(), v.round());
    if cx.mem.visit.0 != visit.0 || cx.mem.visit.1 != visit.1 {
        cx.mem.visit = (visit.0, visit.1, 0);
        cx.mem.shop_actions = 0;
        cx.mem.rerolls = 0;
        cx.mem.committed_buy = None;
    }
    let cap = cx.p.f(P::ShopActionCap) as u32;
    if cx.mem.shop_actions >= cap {
        return leave(cx);
    }
    let Some(shop) = v.shop() else { return leave(cx) };
    let shop = shop.clone();
    let reserve = reserve(cx);

    // 1. committed swap
    if let Some(key) = cx.mem.committed_buy.clone() {
        cx.mem.committed_buy = None;
        if let Some(i) = shop.jokers.iter().position(|c| c.center_key == key) {
            if cx.legal.shop_buy[i] {
                let o = Out::with(Act::Buy(i), Rule::ShopBuyJokerSwap, key);
                return finish(cx, o);
            }
        }
    }

    // 2. held consumables usable here
    if let Some((i, pl)) = cons::best_held_use(cx, false) {
        let key = cx.v.consumables()[i].key.clone();
        let rule = if planet_hand(&key).is_some() { Rule::ShopUsePlanet } else { Rule::ShopUseConsumable };
        let o = Out::with(Act::UseConsumable(i, pl.targets), rule, format!("{key} v={:.1}", pl.value));
        return finish(cx, o);
    }

    // 3. sell what earns nothing
    {
        // static rule (no calculator call): the unseen value alone is already
        // below the sell threshold (destructive, rental trap) or the joker expired
        let mut worst: Option<(usize, f64)> = None;
        for (i, j) in v.jokers().iter().enumerate() {
            if i >= cx.legal.joker_sell.len() || !cx.legal.joker_sell[i] {
                continue;
            }
            let expired = j.perishable && j.perish_tally == 0;
            let u = if expired { -5.0 } else { jokerval::unseen(cx, j.kind.key(), j.perishable, j.rental) };
            if u < cx.p.f(P::SellWeakBelow) && worst.map(|w| u < w.1).unwrap_or(true) {
                worst = Some((i, u));
            }
        }
        if let Some((i, val)) = worst {
            let o = Out::with(Act::SellJoker(i), Rule::ShopSellWeak, format!("{} v={val:.1}", v.joker_keys()[i]));
            return finish(cx, o);
        }
    }

    // 4. options
    let mut best: Option<Opt> = None;
    let consider = |o: Opt, best: &mut Option<Opt>| {
        if o.surplus > 0.0 && best.as_ref().map(|b| o.surplus > b.surplus).unwrap_or(true) {
            *best = Some(o);
        }
    };
    let free = free_joker_slots(cx);
    let mut weakest: Option<Option<(usize, f64)>> = None;
    let max_sell = (0..v.jokers().len())
        .filter(|&i| i < cx.legal.joker_sell.len() && cx.legal.joker_sell[i])
        .map(|i| v.joker_sell_value(i))
        .fold(0.0f64, f64::max);
    for (i, c) in shop.jokers.iter().enumerate().take(6) {
        let set = center_set(&c.center_key).unwrap_or("Default");
        let price = c.cost as f64;
        match set {
            "Joker" => {
                if is_inert(&c.center_key) {
                    continue;
                }
                let neg = c.edition == Some(GenEdition::Negative);
                // cheap prefilter: affordable now, or after the best possible sale
                if !cx.legal.shop_buy[i] && !(free == 0 && !neg && cx.v.spendable() + max_sell >= price) {
                    continue;
                }
                let mut val = offer_value(cx, &c.center_key, c.edition, c.eternal, c.perishable, c.rental);
                if c.eternal {
                    val -= cx.p.f(P::EternalPenalty);
                }
                if val < cx.p.f(P::MinJokerValue) {
                    continue;
                }
                if cx.legal.shop_buy[i] {
                    let last = free + neg as usize <= 1 && !neg;
                    let s = val - eff_price(cx, price, reserve) - dip(cx, price, reserve) - if last { cx.p.f(P::SlotOpportunity) } else { 0.0 };
                    consider(
                        Opt { out: Out::with(Act::Buy(i), Rule::ShopBuyJoker, format!("{} v={val:.1} ${price}", c.center_key)), surplus: s, commit: None },
                        &mut best,
                    );
                } else if free == 0 && !neg {
                    if weakest.is_none() {
                        weakest = Some(weakest_sellable(cx));
                    }
                    if let Some((w, vw)) = weakest.flatten() {
                        let sw = cx.v.joker_sell_value(w);
                        if cx.v.spendable() + sw >= price {
                            let s = val - vw - cx.p.f(P::SwapMargin) - eff_price(cx, (price - sw).max(0.0), reserve)
                                - dip(cx, price - sw, reserve);
                            consider(
                                Opt {
                                    out: Out::with(Act::SellJoker(w), Rule::ShopBuyJokerSwap, format!("{} for {} v={val:.1}/{vw:.1}", c.center_key, v.joker_keys()[w])),
                                    surplus: s,
                                    commit: Some(c.center_key.clone()),
                                },
                                &mut best,
                            );
                        }
                    }
                }
            }
            "Planet" => {
                if price > cx.v.spendable() {
                    continue;
                }
                let gain = cons::planet_gain(cx, &c.center_key);
                let s = gain - price - dip(cx, price, reserve);
                if s >= cx.p.f(P::PlanetMinGain) {
                    if cx.legal.shop_buy_and_use[i] {
                        consider(Opt { out: Out::with(Act::BuyAndUse(i), Rule::ShopBuyPlanet, format!("{} v={gain:.1}", c.center_key)), surplus: s, commit: None }, &mut best);
                    } else if cx.legal.shop_buy[i] {
                        consider(Opt { out: Out::with(Act::Buy(i), Rule::ShopBuyPlanet, format!("{} v={gain:.1}", c.center_key)), surplus: s, commit: None }, &mut best);
                    }
                }
            }
            "Tarot" | "Spectral" => {
                if cx.legal.shop_buy_and_use[i] {
                    if let Some(pl) = cons::plan(cx, &c.center_key, false, Some((0, 0))) {
                        let s = pl.value - price - dip(cx, price, reserve);
                        if pl.value >= cons::use_min(cx, &c.center_key) && s > 0.0 {
                            consider(Opt { out: Out::with(Act::BuyAndUse(i), Rule::ShopBuyConsumable, format!("{} v={:.1}", c.center_key, pl.value)), surplus: s, commit: None }, &mut best);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(vc) = &shop.voucher {
        if cx.legal.shop_buy[SHOP_VOUCHER_ROW] {
            let price = vc.cost as f64;
            let val = voucher_value(cx, &vc.center_key);
            let s = val - price - dip(cx, price, reserve);
            consider(Opt { out: Out::with(Act::Buy(SHOP_VOUCHER_ROW), Rule::ShopBuyVoucher, format!("{} v={val:.1}", vc.center_key)), surplus: s, commit: None }, &mut best);
        }
    }
    // Vouchers the Voucher Tag added: shown in the unused card rows 4 and 5.
    for (e, vc) in shop.extra_vouchers.iter().enumerate().take(N_EXTRA_VOUCHER_ROWS) {
        let row = SHOP_EXTRA_VOUCHER_ROW0 + e;
        if row < shop.jokers.len() || !cx.legal.shop_buy[row] {
            continue;
        }
        let price = vc.cost as f64;
        let val = voucher_value(cx, &vc.center_key);
        let s = val - price - dip(cx, price, reserve);
        consider(Opt { out: Out::with(Act::Buy(row), Rule::ShopBuyVoucher, format!("{} v={val:.1} extra", vc.center_key)), surplus: s, commit: None }, &mut best);
    }
    for (i, pk) in shop.boosters.iter().enumerate().take(N_PACKS) {
        if !cx.legal.pack_open[i] {
            continue;
        }
        let price = pk.cost as f64;
        let val = shop_pack_value(cx, &pk.center_key);
        let s = val - price - dip(cx, price, reserve);
        consider(Opt { out: Out::with(Act::OpenPack(i), Rule::ShopOpenPack, format!("{} v={val:.1}", pk.center_key)), surplus: s, commit: None }, &mut best);
    }
    if let Some(o) = best {
        if let Some(k) = o.commit {
            cx.mem.committed_buy = Some(k);
        }
        return finish(cx, o.out);
    }

    // 5. reroll
    if let Some(o) = reroll_rule(cx, reserve) {
        return finish(cx, o);
    }
    leave(cx)
}

/// Reroll when money is spare, the offers were weak, and the board needs it.
fn reroll_rule(cx: &mut Cx, reserve: f64) -> Option<Out> {
    let v = cx.v;
    if !cx.legal.allows(ty::REROLL) || cx.mem.rerolls as f64 >= cx.p.f(P::RerollMaxPerShop) {
        return None;
    }
    let cost = v.reroll_cost();
    let free_roll = cost == 0.0;
    if !free_roll && v.spendable() - cost < reserve + cx.p.f(P::RerollSpare) {
        return None;
    }
    let free_slot = free_joker_slots(cx) > 0;
    let early_fill = free_slot && (v.ante() as f64) <= cx.p.f(P::RerollFreeSlotAnte);
    let ad = {
        jokerval::refresh(cx);
        let typical = jokerval::typical(cx);
        economy::adequacy_of_blind(cx, typical, v.blind_on_deck())
    };
    let weak = ad < cx.p.f(P::RerollBoardLimit);
    // Idle money hunts upgrades even for a board that looks adequate: interest is
    // capped, so cash far above the reserve has nothing else to become.
    let rich_at = cx.p.f(P::RichReroll);
    let rich = rich_at > 0.0 && v.spendable() - cost >= reserve + rich_at;
    if early_fill || weak || free_roll || rich {
        return Some(Out::with(Act::Reroll, Rule::ShopReroll, format!("ad={ad:.1} ${:.0}", v.dollars())));
    }
    None
}

/// Seat the jokers in the engine's hand-independent order, one move per call
/// (only when the host leaves ordering to the expert and the move budget allows).
pub fn order_move(cx: &mut Cx) -> Option<Out> {
    if cx.kinds & kind::ORDER == 0 || !cx.legal.allows(ty::MOVE_JOKER) || cx.v.jokers().len() < 2 {
        return None;
    }
    let order = cx.v.macro_order()?;
    let mut cur: Vec<usize> = (0..order.len()).collect();
    for k in 0..order.len() {
        let p = cur.iter().position(|&x| x == order[k]).unwrap();
        if p != k {
            return cx.legal.joker_move[p].then(|| Out::with(Act::MoveJoker(p, k), Rule::ShopMoveJoker, ""));
        }
        let x = cur.remove(p);
        cur.insert(k, x);
    }
    None
}

fn leave(cx: &mut Cx) -> Out {
    order_move(cx).unwrap_or_else(|| Out::new(Act::EndShop, Rule::ShopLeave))
}
