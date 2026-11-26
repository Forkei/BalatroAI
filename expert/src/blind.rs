//! Blind select: play the blind, or skip it for its tag.
//!
//! Human rationale (gameranx "every tag explained", games.gg economy primer,
//! steam discussions): skipping a Small or Big blind forfeits its payout AND
//! the shop that would follow it, so a tag must be worth clearly more than
//! both; the tags that clear that bar are Investment ($25 after the boss) and
//! Economy (doubles money, +$40 at most), Orbital (levels a hand 3 times) and,
//! with a spare run of skips, Skip ($5 per blind skipped so far). Handy and
//! Garbage pay a dollar per hand played / discard unused so far. Double copies
//! the next tag. Juggle gives +3 hand size for one round.
//!
//! The engine models all 24 tags (the env's skip mask follows
//! `game::tag_is_modeled`, and so does [`crate::knowledge::tag_modeled`]). The
//! 16 tags beyond the first 8 are priced by [`other_tag_value`]: a free
//! pack is worth the pack, a free edition joker its edition plus a joker, the
//! Voucher tag the voucher minus its $10 price, and so on. Most of them
//! price below payout + shop value + margin, so they are not worth a skip, which
//! is also what the guides say; `TagOther` scales them (0 = never skip for them).
//! A skip also needs a board that can beat the rest of the ante without that
//! shop: `adequacy >= SkipMinAdequacy`, boss rules included (a board that
//! clears four hands may not clear the Needle's one).

use crate::act::{ty, Act};
use crate::cx::{Cx, Out};
use crate::knowledge::tag_modeled;
use crate::params::P;
use crate::reason::Rule;
use crate::view::calc::{self, Edit};
use balatro_engine::game::BlindKind;

/// Dollar value of taking tag `key` now on the `kind` blind.
pub fn tag_value(cx: &Cx, key: &str, kind: BlindKind) -> f64 {
    let v = &cx.v;
    match key {
        "tag_investment" => 25.0,
        "tag_economy" => v.dollars().clamp(0.0, 40.0),
        "tag_skip" => 5.0 * (v.skips() + 1) as f64,
        "tag_handy" => v.hands_played_total() as f64,
        "tag_garbage" => v.unused_discards() as f64,
        "tag_juggle" => cx.p.f(P::TagJuggle),
        "tag_orbital" => {
            let Some(h) = v.orbital_hand(kind) else { return 0.0 };
            match (calc::board_value(v, &[]), calc::board_value(v, &[Edit::Level(h, 3)])) {
                (Some(b), Some(a)) => cx.p.f(P::DollarPerLn) * (a - b),
                _ => 0.0,
            }
        }
        // Copies the next tag: worth half of the other blind's tag when that
        // is also a modelled tag.
        "tag_double" => {
            let other = if kind == BlindKind::Small { v.tag_big() } else { None };
            other
                .filter(|t| tag_modeled(t) && *t != "tag_double")
                .map(|t| 0.5 * tag_value(cx, t, BlindKind::Big))
                .unwrap_or(0.0)
        }
        _ => cx.p.f(P::TagOther) * other_tag_value(cx, key),
    }
}

/// Dollar value of the 16 tags that are not about money, planets or hand size.
/// Written knowledge (gameranx tag guide, card texts), not measured: each is
/// "what the tag hands you, in the dollars the shop would charge or the value
/// the ESP would put on it".
pub fn other_tag_value(cx: &Cx, key: &str) -> f64 {
    let v = &cx.v;
    let free_slots = v.joker_slots().saturating_sub(v.jokers().len());
    let slot = free_slots > 0;
    let pack = |k: &str| crate::shop::pack_value(cx, k);
    match key {
        // a free Uncommon / Rare joker in the next shop (usable only with room)
        "tag_uncommon" => if slot { 5.0 } else { 2.0 },
        "tag_rare" => if slot { 10.0 } else { 3.0 },
        // free base-edition shop joker with the edition (Negative also adds a slot)
        "tag_foil" => if slot { 5.5 } else { 1.5 },
        "tag_holo" => if slot { 8.0 } else { 4.0 },
        "tag_polychrome" => if slot { 11.0 } else { 7.0 },
        "tag_negative" => if slot { 14.0 } else { 12.0 },
        // an extra voucher in the next shop, still bought at its price
        "tag_voucher" => 0.5 * cx.p.f(P::VoucherTier1),
        // rerolls the boss on the spot: worth the badness of the boss now on deck
        "tag_boss" => {
            let Some(k) = v.boss_key() else { return 0.0 };
            let mult = crate::knowledge::boss_mult(k);
            let (hands, hit) = crate::knowledge::boss_pace(k);
            let hpr = v.hands_per_round().max(1) as f64;
            let h = hands.map(|h| h as f64).unwrap_or(hpr) / hpr;
            let bad = (1.0 - (2.0 / mult) * hit * h).clamp(0.0, 1.0);
            14.0 * (bad + 0.1)
        }
        // free mega / normal packs
        "tag_standard" => pack("p_standard_mega_1"),
        "tag_charm" => pack("p_arcana_mega_1"),
        "tag_meteor" => pack("p_celestial_mega_1"),
        "tag_buffoon" => pack("p_buffoon_mega_1"),
        "tag_ethereal" => pack("p_spectral_normal_1"),
        // the next shop's first cards and packs are free
        "tag_coupon" => 10.0,
        // rerolls start at $0 in the next shop
        "tag_d_six" => 6.0,
        // up to two free Common jokers
        "tag_top_up" => 4.0 * free_slots.min(2) as f64,
        _ => 0.0,
    }
}

/// Decide at the blind-select screen.
pub fn decide(cx: &mut Cx) -> Out {
    let v = cx.v;
    let kind = v.blind_on_deck();
    if kind != BlindKind::Boss && cx.legal.allows(ty::SKIP_BLIND) {
        let tag = match kind {
            BlindKind::Small => v.tag_small(),
            _ => v.tag_big(),
        }
        .map(|s| s.to_string());
        if let Some(tag) = tag.filter(|t| tag_modeled(t)) {
            let payout = match kind {
                BlindKind::Small if v.small_blind_pays() => 3.0,
                BlindKind::Small => 0.0,
                _ => 4.0,
            };
            let tv = tag_value(cx, &tag, kind);
            let cost = payout + cx.p.f(P::SkipShopValue) + cx.p.f(P::SkipMargin);
            if tv > cost {
                // Can the board clear the rest of the ante (boss included)?
                let typical = crate::view::calc::typical_score(&cx.v, &[]);
                let ad = crate::economy::adequacy_of_blind(cx, typical, BlindKind::Boss)
                    .min(crate::economy::adequacy_of_blind(cx, typical, BlindKind::Big));
                if ad >= cx.p.f(P::SkipMinAdequacy) {
                    return Out::with(Act::SkipBlind, Rule::BlindSkipTag, format!("{tag} v={tv:.0} ad={ad:.1}"));
                }
            }
        }
    }
    Out::new(Act::SelectBlind, Rule::BlindPlay)
}
