//! Joker wave 2: per-card conditionals + counters (see docs/JOKER_WAVES.md).
//!
//! Wave protocol: this file owns its `Kind` enum, key mapping, ability init,
//! and `calculate` dispatch. It is the ONLY engine file a wave-2 agent edits
//! (plus its own test + fixture + generator). The framework delegates via
//! `JokerKind::W2` — never touch jokers.rs / scoring.rs / lib.rs.
//!
//! Ported (16): j_walkie_talkie, j_fibonacci, j_bloodstone, j_arrowhead,
//! j_onyx_agate, j_rough_gem, j_ticket (Golden Ticket), j_wee, j_photograph,
//! j_baron, j_shoot_the_moon, j_popcorn, j_trousers, j_gros_michel,
//! j_cavendish, j_business. The end-of-round branches (Popcorn decay, Gros
//! Michel/Cavendish extinction — card.lua:2945/3019-3045) landed with the
//! integration pass via the `EndOfRound` context.
//!
//! Jokers originally listed here that landed in other waves:
//! j_ancient/j_castle/j_idol/j_mail/j_raised_fist/j_blue_joker/j_erosion/
//! j_bull/j_stone/j_steel_joker (wave 6a), j_fortune_teller/j_flash/
//! j_hiker (wave 6b).

use crate::card::{Card, Enhancement, Suit};
use crate::hand_eval::HandType;
use crate::jokers::{CardArea, Joker, JokerContext, JokerEffect, JokerGlobals};
use crate::rng::BalatroRng;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    WalkieTalkie,
    Fibonacci,
    Bloodstone,
    Arrowhead,
    OnyxAgate,
    RoughGem,
    GoldenTicket,
    WeeJoker,
    Photograph,
    Baron,
    ShootTheMoon,
    Popcorn,
    SpareTrousers,
    GrosMichel,
    Cavendish,
    BusinessCard,
}

pub fn from_key(key: &str) -> Option<Kind> {
    Some(match key {
        "j_walkie_talkie" => Kind::WalkieTalkie,
        "j_fibonacci" => Kind::Fibonacci,
        "j_bloodstone" => Kind::Bloodstone,
        "j_arrowhead" => Kind::Arrowhead,
        "j_onyx_agate" => Kind::OnyxAgate,
        "j_rough_gem" => Kind::RoughGem,
        // the game key for Golden Ticket really is j_ticket (content.rs).
        "j_ticket" => Kind::GoldenTicket,
        "j_wee" => Kind::WeeJoker,
        "j_photograph" => Kind::Photograph,
        "j_baron" => Kind::Baron,
        "j_shoot_the_moon" => Kind::ShootTheMoon,
        "j_popcorn" => Kind::Popcorn,
        "j_trousers" => Kind::SpareTrousers,
        "j_gros_michel" => Kind::GrosMichel,
        "j_cavendish" => Kind::Cavendish,
        "j_business" => Kind::BusinessCard,
        _ => return None,
    })
}

pub fn key(k: Kind) -> &'static str {
    match k {
        Kind::WalkieTalkie => "j_walkie_talkie",
        Kind::Fibonacci => "j_fibonacci",
        Kind::Bloodstone => "j_bloodstone",
        Kind::Arrowhead => "j_arrowhead",
        Kind::OnyxAgate => "j_onyx_agate",
        Kind::RoughGem => "j_rough_gem",
        Kind::GoldenTicket => "j_ticket",
        Kind::WeeJoker => "j_wee",
        Kind::Photograph => "j_photograph",
        Kind::Baron => "j_baron",
        Kind::ShootTheMoon => "j_shoot_the_moon",
        Kind::Popcorn => "j_popcorn",
        Kind::SpareTrousers => "j_trousers",
        Kind::GrosMichel => "j_gros_michel",
        Kind::Cavendish => "j_cavendish",
        Kind::BusinessCard => "j_business",
    }
}

/// Ability-state init (mirror `Card:set_ability`, card.lua:277-297).
/// `Joker.chips` doubles as `ability.extra.chips` for the kinds whose extra
/// table has a chips field (Wee Joker's scaling counter; Walkie Talkie's
/// static 10 — kept for joker-state parity with the fixture dump).
pub fn init(j: &mut Joker, k: Kind) {
    match k {
        // j_popcorn config = {mult = 20, extra = 4} → ability.mult = 20.
        Kind::Popcorn => j.mult = 20.0,
        // j_walkie_talkie extra = {chips = 10, mult = 4}.
        Kind::WalkieTalkie => j.chips = 10.0,
        // j_wee extra = {chips = 0, chip_mod = 8} — chips defaults to 0.
        _ => {}
    }
}

/// `Card:get_id` (card.lua:957-962) — same sentinel convention as jokers.rs
/// (the helpers there are private to the framework; wave files carry their
/// own copies).
fn get_id(c: &Card) -> i32 {
    if c.is_stone() && !c.vampired {
        -1
    } else {
        c.id
    }
}

/// `Card:is_face()` (card.lua:964-970) with the Pareidolia global.
fn is_face(c: &Card, pareidolia: bool) -> bool {
    if c.debuff {
        return false;
    }
    matches!(get_id(c), 11..=13) || pareidolia
}

/// `Card:is_suit(suit)` — the non-flush-calc path (card.lua:4076-4088).
fn is_suit(c: &Card, suit: Suit, smeared: bool) -> bool {
    if c.debuff {
        return false;
    }
    if c.is_stone() {
        return false;
    }
    if c.enhancement == Enhancement::Wild {
        return true;
    }
    if smeared && c.suit.is_red() == suit.is_red() {
        return true;
    }
    c.suit == suit
}

/// `Card:calculate_joker` branches for wave-2 jokers. `None` where the Lua
/// returns nil / falls through. The generic ability-field checks that open
/// the joker_main branch (card.lua:3653-3671) never fire for these kinds
/// (x_mult stays 1, t_mult/t_chips stay 0), so they are not repeated here.
pub fn calculate(
    j: &mut Joker,
    k: Kind,
    ctx: &JokerContext,
    g: &JokerGlobals,
    rng: &mut BalatroRng,
) -> Option<JokerEffect> {
    match ctx {
        // card.lua:3065-3269 — per SCORING card, play area.
        JokerContext::Individual {
            area: CardArea::Play,
            hand,
            other_card,
        } => {
            let other: &Card = other_card;
            match k {
                // card.lua:3083-3092 — Wee Joker: a scored 2 grows
                // extra.chips by extra.chip_mod (= 8); message-only effect.
                Kind::WeeJoker if get_id(other) == 2 => {
                    j.chips += 8.0;
                    Some(JokerEffect::default())
                }
                // card.lua:3093-3105 — Photograph: the FIRST face card of
                // the scoring hand (scoring order) scores x2 mult
                // (j_photograph extra = 2). Identity compare, like the Lua.
                Kind::Photograph => {
                    let first_face = hand
                        .scoring
                        .iter()
                        .map(|&i| &hand.full_hand[i])
                        .find(|c| is_face(c, g.pareidolia))?;
                    if std::ptr::eq(other, first_face) {
                        Some(JokerEffect {
                            x_mult: 2.0,
                            ..Default::default()
                        })
                    } else {
                        None
                    }
                }
                // card.lua:3150-3158 — Golden Ticket: scored Gold Card pays
                // $4 (j_ticket extra = 4).
                Kind::GoldenTicket if other.enhancement == Enhancement::Gold => {
                    Some(JokerEffect {
                        dollars: 4.0,
                        ..Default::default()
                    })
                }
                // card.lua:3167-3174 — Walkie Talkie: scored 10 or 4 gives
                // +10 chips +4 mult (extra = {chips = 10, mult = 4}).
                Kind::WalkieTalkie if get_id(other) == 10 || get_id(other) == 4 => {
                    Some(JokerEffect {
                        chips: 10.0,
                        mult: 4.0,
                        ..Default::default()
                    })
                }
                // card.lua:3175-3184 — Business Card: scored face card pays
                // $2 half the time (pseudorandom('business') < normal/2;
                // extra = 2 is the odds, the payout is a literal 2).
                Kind::BusinessCard if is_face(other, g.pareidolia) => {
                    if rng.random("business") < g.prob_normal / 2.0 {
                        Some(JokerEffect {
                            dollars: 2.0,
                            ..Default::default()
                        })
                    } else {
                        None
                    }
                }
                // card.lua:3185-3195 — Fibonacci: A, 2, 3, 5, 8 score
                // +8 mult (j_fibonacci extra = 8).
                Kind::Fibonacci if matches!(get_id(other), 2 | 3 | 5 | 8 | 14) => {
                    Some(JokerEffect {
                        mult: 8.0,
                        ..Default::default()
                    })
                }
                // card.lua:3224-3232 — Rough Gem: scored Diamond pays $1
                // (extra = 1).
                Kind::RoughGem if is_suit(other, Suit::Diamonds, g.smeared) => {
                    Some(JokerEffect {
                        dollars: 1.0,
                        ..Default::default()
                    })
                }
                // card.lua:3233-3239 — Onyx Agate: scored Club +7 mult.
                Kind::OnyxAgate if is_suit(other, Suit::Clubs, g.smeared) => Some(JokerEffect {
                    mult: 7.0,
                    ..Default::default()
                }),
                // card.lua:3240-3246 — Arrowhead: scored Spade +50 chips.
                Kind::Arrowhead if is_suit(other, Suit::Spades, g.smeared) => Some(JokerEffect {
                    chips: 50.0,
                    ..Default::default()
                }),
                // card.lua:3247-3254 — Bloodstone: scored Heart has a 1-in-2
                // shot (stream 'bloodstone') at x1.5 mult
                // (extra = {odds = 2, Xmult = 1.5}). The draw only happens
                // when the suit matches (Lua `and` short-circuit).
                Kind::Bloodstone if is_suit(other, Suit::Hearts, g.smeared) => {
                    if rng.random("bloodstone") < g.prob_normal / 2.0 {
                        Some(JokerEffect {
                            x_mult: 1.5,
                            ..Default::default()
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        // card.lua:3271-3340 — per HELD card. Debuffed matches return a
        // message-only effect (still an effect for the red-seal gate,
        // state_events.lua:814).
        JokerContext::Individual {
            area: CardArea::Hand,
            other_card,
            ..
        } => {
            let other: &Card = other_card;
            match k {
                // card.lua:3272-3286 — Shoot the Moon: held Queen gives
                // +13 held-mult (literal 13 in the branch; extra = 13).
                Kind::ShootTheMoon if get_id(other) == 12 => {
                    if other.debuff {
                        Some(JokerEffect::default())
                    } else {
                        Some(JokerEffect {
                            h_mult: 13.0,
                            ..Default::default()
                        })
                    }
                }
                // card.lua:3287-3301 — Baron: held King gives x1.5 mult
                // (j_baron extra = 1.5).
                Kind::Baron if get_id(other) == 13 => {
                    if other.debuff {
                        Some(JokerEffect::default())
                    } else {
                        Some(JokerEffect {
                            x_mult: 1.5,
                            ..Default::default()
                        })
                    }
                }
                _ => None,
            }
        }
        // card.lua:3410-3569 — before hook.
        JokerContext::Before { hand } => match k {
            // card.lua:3412-3419 — Spare Trousers: gain +2 mult
            // (j_trousers extra = 2) when the played hand CONTAINS Two Pair
            // or Full House; message-only return.
            Kind::SpareTrousers
                if hand.results.contains(HandType::TwoPair)
                    || hand.results.contains(HandType::FullHouse) =>
            {
                j.mult += 2.0;
                Some(JokerEffect::default())
            }
            _ => None,
        },
        // card.lua:3631-4058 — joker_main.
        JokerContext::JokerMain { .. } => match k {
            // card.lua:3873-3879 — Wee Joker: +accumulated extra.chips,
            // returned unconditionally (chip_mod = 0 is a numeric no-op).
            Kind::WeeJoker => Some(JokerEffect {
                chip_mod: j.chips,
                ..Default::default()
            }),
            // card.lua:3986-3991 — Spare Trousers: +accumulated mult if > 0.
            Kind::SpareTrousers if j.mult > 0.0 => Some(JokerEffect {
                mult_mod: j.mult,
                ..Default::default()
            }),
            // card.lua:4004-4009 — Popcorn: +ability.mult if > 0 (starts at
            // 20; the -4-per-round decay is a wave-6 end-of-round hook).
            Kind::Popcorn if j.mult > 0.0 => Some(JokerEffect {
                mult_mod: j.mult,
                ..Default::default()
            }),
            // card.lua:4022-4027 — Gros Michel: flat +15 mult
            // (extra = {mult = 15, odds = 6}; extinction is wave 6).
            Kind::GrosMichel => Some(JokerEffect {
                mult_mod: 15.0,
                ..Default::default()
            }),
            // card.lua:4028-4033 — Cavendish: flat x3 mult
            // (extra = {Xmult = 3, odds = 1000}; extinction is wave 6).
            Kind::Cavendish => Some(JokerEffect {
                x_mult_mod: 3.0,
                ..Default::default()
            }),
            _ => None,
        },
        // state_events.lua:99-110 → card.lua:2888-3045 — end of round
        // (integration pass; the whole context is blueprint-guarded).
        JokerContext::EndOfRound { .. } => match k {
            // card.lua:2945-2984 — Popcorn: -extra (4) mult per round;
            // eaten at 0.
            Kind::Popcorn => {
                if j.mult - 4.0 <= 0.0 {
                    Some(JokerEffect {
                        self_destruct: true,
                        ..Default::default()
                    })
                } else {
                    j.mult -= 4.0;
                    Some(JokerEffect::default())
                }
            }
            // card.lua:3019-3045 — Gros Michel / Cavendish extinction:
            // 1-in-odds (6 / 1000) roll on the matching stream. The caller
            // sets the pool flags on self_destruct (game.rs end_round).
            Kind::GrosMichel => {
                if rng.random("gros_michel") < g.prob_normal / 6.0 {
                    Some(JokerEffect {
                        self_destruct: true,
                        ..Default::default()
                    })
                } else {
                    Some(JokerEffect::default()) // "Safe!"
                }
            }
            Kind::Cavendish => {
                if rng.random("cavendish") < g.prob_normal / 1000.0 {
                    Some(JokerEffect {
                        self_destruct: true,
                        ..Default::default()
                    })
                } else {
                    Some(JokerEffect::default())
                }
            }
            _ => None,
        },
        // No wave-2 joker reacts to repetition / other_joker /
        // destroying_card / remove_playing_cards / pre_discard / discard
        // (Castle and Mail-In Rebate are wave 6a — see the module docs).
        _ => None,
    }
}
