//! Booster packs: which card to take, or nothing.
//!
//! Human rationale: a pack is a free pick among visible cards, so the question is
//! "is the best card here better than the empty slot / the card I would sell?".
//! * Buffoon: take the joker whose [`offer_value`] is best if a slot is free, or
//!   swap out the weakest owned joker when the gain clears `SwapMargin`
//!   (an eternal joker is discounted by `EternalPenalty`, like in the shop).
//! * Celestial: the planet whose level-up raises the deck's reference score most.
//! * Arcana / Spectral: the best-targeted card by [`cons::plan`]; picking a card
//!   uses it at once. Spectral gambles are never taken.
//! * Standard: a playing card clearly better than the average card of the deck
//!   (enhanced, sealed, edition, or a high card in the main suit).
//! Skipping a pack also feeds Red Card, so a skip is never penalised.

use crate::act::{ty, Act};
use crate::cons::{self, profile};
use crate::cx::{Cx, Out};
use crate::jokerval::{offer_value, weakest_sellable};
use crate::knowledge::is_inert;
use crate::params::P;
use crate::reason::Rule;
use crate::view::HandCard;
use balatro_engine::card::{Enhancement, Suit};
use balatro_engine::item_gen::center_set;

/// A pack playing card as a `HandCard` (front key "H_K", center "m_glass" ...).
fn std_card(front: &str, center: &str, edition: Option<balatro_engine::item_gen::Edition>, seal: Option<balatro_engine::card::Seal>) -> Option<HandCard> {
    let b = front.as_bytes();
    if b.len() < 3 {
        return None;
    }
    let suit = match b[0] as char {
        'S' => Suit::Spades,
        'H' => Suit::Hearts,
        'C' => Suit::Clubs,
        'D' => Suit::Diamonds,
        _ => return None,
    };
    let rank = match b[2] as char {
        'T' => 10,
        'J' => 11,
        'Q' => 12,
        'K' => 13,
        'A' => 14,
        c => c.to_digit(10)? as i32,
    };
    let enh = match center {
        "m_bonus" => Enhancement::Bonus,
        "m_mult" => Enhancement::Mult,
        "m_wild" => Enhancement::Wild,
        "m_glass" => Enhancement::Glass,
        "m_steel" => Enhancement::Steel,
        "m_stone" => Enhancement::Stone,
        "m_gold" => Enhancement::Gold,
        "m_lucky" => Enhancement::Lucky,
        _ => Enhancement::None,
    };
    Some(HandCard {
        rank,
        suit,
        enh,
        edition: edition.map(|e| match e {
            balatro_engine::item_gen::Edition::Foil => balatro_engine::card::Edition::Foil,
            balatro_engine::item_gen::Edition::Holo => balatro_engine::card::Edition::Holo,
            balatro_engine::item_gen::Edition::Polychrome => balatro_engine::card::Edition::Polychrome,
            balatro_engine::item_gen::Edition::Negative => balatro_engine::card::Edition::Negative,
        }),
        seal,
        debuff: false,
        face_down: false,
        forced: false,
        perma: 0.0,
    })
}

pub fn decide(cx: &mut Cx) -> Out {
    let v = cx.v;
    let Some(pack) = v.pack().cloned() else { return Out::new(Act::SkipPack, Rule::PackSkip) };
    let hand_visible = matches!(pack.kind, "Arcana" | "Spectral");
    let pr = profile(cx);
    let free_slot = v.jokers().len() < v.joker_slots();
    let weakest = weakest_sellable(cx);

    struct Pick {
        idx: usize,
        value: f64,
        targets: Vec<usize>,
        rule: Rule,
        note: String,
    }
    let mut best: Option<Pick> = None;
    let mut swap: Option<(usize, f64, usize)> = None; // (sell slot, gain, pack idx)
    for (i, item) in pack.cards.iter().enumerate().take(5) {
        let c = &item.card;
        let set = center_set(&c.center_key).unwrap_or("Default");
        let mut cand: Option<Pick> = None;
        match set {
            "Joker" => {
                if is_inert(&c.center_key) {
                    continue;
                }
                let mut val = offer_value(cx, &c.center_key, c.edition, c.eternal, c.perishable, c.rental);
                if c.eternal {
                    val -= cx.p.f(P::EternalPenalty);
                }
                if val < cx.p.f(P::MinJokerValue) {
                    continue;
                }
                if cx.legal.pack_pick[i] {
                    cand = Some(Pick { idx: i, value: val, targets: vec![], rule: Rule::PackPickJoker, note: format!("{} v={val:.1}", c.center_key) });
                } else if !free_slot {
                    if let Some((w, vw)) = weakest {
                        let gain = val - vw - cx.p.f(P::SwapMargin);
                        if gain > 0.0 && swap.map(|s| gain > s.1).unwrap_or(true) {
                            swap = Some((w, gain, i));
                        }
                    }
                }
            }
            "Planet" => {
                if cx.legal.pack_pick[i] {
                    let g = cons::planet_gain(cx, &c.center_key);
                    cand = Some(Pick { idx: i, value: g, targets: vec![], rule: Rule::PackPickPlanet, note: format!("{} v={g:.1}", c.center_key) });
                }
            }
            "Tarot" | "Spectral" => {
                if cx.legal.pack_pick[i] {
                    if let Some(pl) = cons::plan(cx, &c.center_key, hand_visible, None) {
                        if pl.value >= cons::use_min(cx, &c.center_key) {
                            let rule = if set == "Tarot" { Rule::PackPickTarot } else { Rule::PackPickSpectral };
                            cand = Some(Pick { idx: i, value: pl.value, targets: pl.targets, rule, note: c.center_key.clone() });
                        }
                    }
                }
            }
            _ => {
                if let Some(fk) = &c.front_key {
                    if cx.legal.pack_pick[i] {
                        if let Some(hc) = std_card(fk, &c.center_key, c.edition, item.seal) {
                            let val = cons::card_value(&hc, &pr);
                            if val >= cx.p.f(P::StdCardMin) {
                                cand = Some(Pick { idx: i, value: val, targets: vec![], rule: Rule::PackPickPlayingCard, note: format!("{fk} {}", c.center_key) });
                            }
                        }
                    }
                }
            }
        }
        if let Some(c) = cand {
            if best.as_ref().map(|b| c.value > b.value).unwrap_or(true) {
                best = Some(c);
            }
        }
    }
    if best.is_none() {
        if let Some((w, gain, i)) = swap {
            if cx.legal.joker_sell.get(w).copied().unwrap_or(false) {
                let o = Out::with(Act::SellJoker(w), Rule::PackPickJoker, format!("make room for pack card {i} gain={gain:.1}"));
                return o;
            }
        }
    }
    match best {
        Some(b) if cx.legal.allows(ty::PICK_PACK_CARD) => Out::with(Act::PickPack(b.idx, b.targets), b.rule, b.note),
        _ => Out::new(Act::SkipPack, Rule::PackSkip),
    }
}
