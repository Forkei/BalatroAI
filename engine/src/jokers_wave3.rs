//! Joker wave 3: hand-type / state xmult (see docs/JOKER_WAVES.md).
//!
//! Wave protocol: this file owns its `Kind` enum, key mapping, ability init,
//! and `calculate` dispatch. It is the ONLY engine file a wave-3 agent edits
//! (plus its own test + fixture + generator). The framework delegates via
//! `JokerKind::W3` — never touch jokers.rs / scoring.rs / lib.rs.
//!
//! Ported (verified against `vendor/balatro_src/card.lua Card:calculate_joker`
//! branches; configs from the game.lua prototypes, cited per use):
//! The Duo/Trio/Family/Order/Tribe, Flower Pot, Seeing Double, Acrobat,
//! Triboulet, Ramen, Yorick.
//!
//! Landed elsewhere since (integration pass): j_blackboard/j_stencil/
//! j_swashbuckler-reads/j_throwback (wave 6a), j_glass/j_caino/j_campfire/
//! j_lucky_cat/j_madness/j_obelisk/j_hologram/j_vampire/j_constellation/
//! j_card_sharp/j_red_card (wave 6b). Ramen's "eaten at x1" removal is
//! live (`self_destruct`, applied by the discard flows).
//! Still deferred: j_chicot (boss disable timing).

use crate::card::{Card, Enhancement, Suit};
use crate::hand_eval::HandType;
use crate::jokers::{CardArea, HandInfo, Joker, JokerContext, JokerEffect, JokerGlobals};
use crate::rng::BalatroRng;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    TheDuo,
    TheTrio,
    TheFamily,
    TheOrder,
    TheTribe,
    FlowerPot,
    SeeingDouble,
    Acrobat,
    Triboulet,
    Ramen,
    Yorick,
}

pub fn from_key(key: &str) -> Option<Kind> {
    Some(match key {
        "j_duo" => Kind::TheDuo,
        "j_trio" => Kind::TheTrio,
        "j_family" => Kind::TheFamily,
        "j_order" => Kind::TheOrder,
        "j_tribe" => Kind::TheTribe,
        "j_flower_pot" => Kind::FlowerPot,
        "j_seeing_double" => Kind::SeeingDouble,
        "j_acrobat" => Kind::Acrobat,
        "j_triboulet" => Kind::Triboulet,
        "j_ramen" => Kind::Ramen,
        "j_yorick" => Kind::Yorick,
        _ => return None,
    })
}

pub fn key(k: Kind) -> &'static str {
    match k {
        Kind::TheDuo => "j_duo",
        Kind::TheTrio => "j_trio",
        Kind::TheFamily => "j_family",
        Kind::TheOrder => "j_order",
        Kind::TheTribe => "j_tribe",
        Kind::FlowerPot => "j_flower_pot",
        Kind::SeeingDouble => "j_seeing_double",
        Kind::Acrobat => "j_acrobat",
        Kind::Triboulet => "j_triboulet",
        Kind::Ramen => "j_ramen",
        Kind::Yorick => "j_yorick",
    }
}

/// Ability-state init (mirror `Card:set_ability`, card.lua:277-333, for
/// these centers; configs from the game.lua prototypes).
pub fn init(j: &mut Joker, k: Kind) {
    match k {
        // game.lua:506-510 — {Xmult, type}: set_ability copies config.Xmult
        // into ability.x_mult and config.type into ability.type.
        Kind::TheDuo => (j.x_mult, j.hand_type) = (2.0, Some(HandType::Pair)),
        Kind::TheTrio => (j.x_mult, j.hand_type) = (3.0, Some(HandType::ThreeOfAKind)),
        Kind::TheFamily => (j.x_mult, j.hand_type) = (4.0, Some(HandType::FourOfAKind)),
        Kind::TheOrder => (j.x_mult, j.hand_type) = (3.0, Some(HandType::Straight)),
        Kind::TheTribe => (j.x_mult, j.hand_type) = (2.0, Some(HandType::Flush)),
        // game.lua:473 j_ramen {Xmult = 2, extra = 0.01}.
        Kind::Ramen => j.x_mult = 2.0,
        // game.lua:524 j_yorick {extra = {xmult = 1, discards = 23}};
        // card.lua:327-329 — ability.yorick_discards = extra.discards. The
        // counter lives in the generic `chips` slot (`Joker` has no dedicated
        // counter field and the wave protocol forbids adding one).
        Kind::Yorick => j.chips = 23.0,
        // Flower Pot / Seeing Double / Acrobat / Triboulet: config lives in
        // `extra` only (hardcoded at the use sites below); x_mult stays 1.
        Kind::FlowerPot | Kind::SeeingDouble | Kind::Acrobat | Kind::Triboulet => {}
    }
}

/// `Card:get_id` (card.lua:957-962) — local copy; the jokers.rs helper is
/// private and the wave protocol forbids editing that file. Stone Cards get
/// a random negative id in the game; a non-matching sentinel suffices.
fn get_id(c: &Card) -> i32 {
    if c.is_stone() && !c.vampired {
        -1
    } else {
        c.id
    }
}

/// `Card:is_suit(suit, bypass_debuff)` — the non-flush-calc path
/// (card.lua:4076-4087), local copy extended with `bypass_debuff` (the
/// jokers.rs helper is private and lacks the parameter; Flower Pot's
/// non-wild pass calls `is_suit(suit, true)`, card.lua:3816-3819).
fn is_suit(c: &Card, suit: Suit, smeared: bool, bypass_debuff: bool) -> bool {
    if c.debuff && !bypass_debuff {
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

/// `Card:calculate_joker` branches for wave-3 jokers. Debuff is already
/// checked by the framework before delegation (card.lua:2292).
pub fn calculate(
    j: &mut Joker,
    k: Kind,
    ctx: &JokerContext,
    g: &JokerGlobals,
    _rng: &mut BalatroRng,
) -> Option<JokerEffect> {
    match ctx {
        // context.discard — once per discarded card (state_events.lua:404).
        JokerContext::Discard { .. } => match k {
            // card.lua:2757-2787 — Ramen: lose extra (=0.01) x_mult per
            // discarded card; at x_mult - extra <= 1 the joker is EATEN
            // (removed from G.jokers — `self_destruct`, applied by the
            // discard flow in game.rs, integration pass).
            Kind::Ramen => {
                if j.x_mult - 0.01 <= 1.0 {
                    Some(JokerEffect {
                        self_destruct: true,
                        ..Default::default()
                    })
                } else {
                    j.x_mult -= 0.01;
                    Some(JokerEffect::default())
                }
            }
            // card.lua:2788-2801 — Yorick: count down extra.discards (=23)
            // per discarded card; on reaching it, reset the counter and gain
            // extra.xmult (=1). Counter lives in the `chips` slot (see init).
            Kind::Yorick => {
                if j.chips <= 1.0 {
                    j.chips = 23.0; // extra.discards
                    j.x_mult += 1.0; // extra.xmult
                    Some(JokerEffect::default())
                } else {
                    j.chips -= 1.0;
                    None // Lua falls through to a bare `return`
                }
            }
            _ => None,
        },
        // card.lua:3262-3269 — Triboulet: each scored King or Queen gives
        // x_mult = extra (= 2, game.lua:523), applied per repetition.
        JokerContext::Individual {
            area: CardArea::Play,
            other_card,
            ..
        } => match k {
            Kind::Triboulet if matches!(get_id(other_card), 12 | 13) => Some(JokerEffect {
                x_mult: 2.0,
                ..Default::default()
            }),
            _ => None,
        },
        JokerContext::JokerMain { hand } => joker_main(j, k, hand, g),
        _ => None,
    }
}

/// The joker_main-region branches (card.lua:3631-4058) hit by wave 3.
fn joker_main(j: &mut Joker, k: Kind, hand: &HandInfo, g: &JokerGlobals) -> Option<JokerEffect> {
    // card.lua:3653-3659 — generic x_mult, EXCLUDING Seeing Double by name;
    // type-gated ('' passes). Covers The Duo/Trio/Family/Order/Tribe (fixed
    // x_mult + type) and Ramen/Yorick (scaling x_mult, type ''). Mirrors the
    // framework's wave-1 copy, which W3 kinds never reach (delegated first).
    if k != Kind::SeeingDouble
        && j.x_mult > 1.0
        && j.hand_type.is_none_or(|t| hand.results.contains(t))
    {
        return Some(JokerEffect {
            x_mult_mod: j.x_mult,
            ..Default::default()
        });
    }
    // (Generic t_mult/t_chips, card.lua:3660-3671: no wave-3 joker sets them.)
    match k {
        // card.lua:3688-3693 — Acrobat: x extra (=3, game.lua:482) mult on
        // the final hand of the round (hands_left already decremented by
        // ease_hands_played(-1) at play time, state_events.lua:475).
        Kind::Acrobat if g.hands_left == 0 => Some(JokerEffect {
            x_mult_mod: 3.0,
            ..Default::default()
        }),
        // card.lua:3807-3838 — Flower Pot: x extra (=3, game.lua:497) if the
        // scoring hand covers all four suits. Two passes over the scoring
        // hand: non-Wild cards first, each filling the FIRST still-empty
        // suit it matches in H→D→S→C order (elseif chain, is_suit with
        // bypass_debuff = true); then Wild cards the same way (is_suit
        // without bypass, so a debuffed Wild fills nothing).
        Kind::FlowerPot => {
            const ORDER: [Suit; 4] = [Suit::Hearts, Suit::Diamonds, Suit::Spades, Suit::Clubs];
            let mut suits = [0u32; 4];
            for &i in hand.scoring {
                let c = &hand.full_hand[i];
                if c.enhancement != Enhancement::Wild {
                    for (&s, n) in ORDER.iter().zip(suits.iter_mut()) {
                        if is_suit(c, s, g.smeared, true) && *n == 0 {
                            *n += 1;
                            break;
                        }
                    }
                }
            }
            for &i in hand.scoring {
                let c = &hand.full_hand[i];
                if c.enhancement == Enhancement::Wild {
                    for (&s, n) in ORDER.iter().zip(suits.iter_mut()) {
                        if is_suit(c, s, g.smeared, false) && *n == 0 {
                            *n += 1;
                            break;
                        }
                    }
                }
            }
            if suits.iter().all(|&n| n > 0) {
                Some(JokerEffect {
                    x_mult_mod: 3.0,
                    ..Default::default()
                })
            } else {
                None
            }
        }
        // card.lua:3840-3871 — Seeing Double: x extra (=2, game.lua:503) if
        // the scoring hand has a Club AND a card of another suit. Non-Wild
        // cards count EVERY suit they match (independent ifs, no
        // bypass_debuff); Wild cards then fill the first still-empty suit in
        // C→D→S→H order (elseif chain).
        Kind::SeeingDouble => {
            // Index order mirrors the fill order of the wild pass.
            const ORDER: [Suit; 4] = [Suit::Clubs, Suit::Diamonds, Suit::Spades, Suit::Hearts];
            let mut suits = [0u32; 4];
            for &i in hand.scoring {
                let c = &hand.full_hand[i];
                if c.enhancement != Enhancement::Wild {
                    for (&s, n) in ORDER.iter().zip(suits.iter_mut()) {
                        if is_suit(c, s, g.smeared, false) {
                            *n += 1;
                        }
                    }
                }
            }
            for &i in hand.scoring {
                let c = &hand.full_hand[i];
                if c.enhancement == Enhancement::Wild {
                    for (&s, n) in ORDER.iter().zip(suits.iter_mut()) {
                        if is_suit(c, s, g.smeared, false) && *n == 0 {
                            *n += 1;
                            break;
                        }
                    }
                }
            }
            let clubs = suits[0];
            let others = suits[1] > 0 || suits[2] > 0 || suits[3] > 0;
            if clubs > 0 && others {
                Some(JokerEffect {
                    x_mult_mod: 2.0,
                    ..Default::default()
                })
            } else {
                None
            }
        }
        _ => None,
    }
}
