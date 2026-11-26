//! Joker wave 6a: data-ready jokers unlocked by the JokerGlobals conduit
//! (see docs/JOKER_WAVES.md and the wave-2/3 deferral headers).
//!
//! Same wave protocol: this file owns Kind/from_key/key/init/calculate;
//! the framework delegates via `JokerKind::W6A`. Never touch shared files.
//!
//! Ported (13, verified against `vendor/balatro_src/card.lua
//! Card:calculate_joker`; configs from the game.lua prototypes, cited per
//! use): j_bull, j_blue_joker, j_erosion, j_stone, j_steel_joker,
//! j_blackboard, j_stencil, j_throwback, j_raised_fist, j_ancient,
//! j_castle, j_idol, j_mail.
//!
//! Still deferred:
//! - j_card_sharp — fires when `G.GAME.hands[context.scoring_name]
//!   .played_this_round > 1` (card.lua:4040-4045), the PER-HAND-TYPE
//!   this-round play count (state_events.lua:575, reset per round :304).
//!   `JokerGlobals` only carries `hands_played_this_round`
//!   (`G.GAME.current_round.hands_played` — every hand this round
//!   regardless of type, state_events.lua:524) and `hand_played_counts`
//!   (per-type TOTALS for Obelisk). Neither matches (play Pair then Flush:
//!   Card Sharp must NOT fire on the Flush), so porting waits for a
//!   per-type `played_this_round` conduit.
//!
//! Known deviations (documented, not observable in the parity fixtures):
//! - j_stencil: the oracle maintains `ability.x_mult = (card_limit -
//!   #jokers) + <number of Joker Stencils owned>` in `Card:update`
//!   (card.lua:4203-4207). `calculate` can only see THIS joker, so the
//!   stencil count comes from `JokerGlobals::stencil_count` (filled by
//!   `calculate_joker_at`; the joker-branch sweep found that modelling it as
//!   1 was wrong with several Stencils). Negative-edition jokers are
//!   handled exactly: a Negative joker bumps `G.jokers.config.card_limit`
//!   by 1 (card.lua:405-417) AND counts in `#G.jokers.cards`, so the two
//!   terms cancel — Negative jokers never reduce Stencil's xmult. The
//!   caller must put the negative-inclusive card_limit in
//!   `JokerGlobals::joker_slots` (the oracle fixture does).

use crate::card::{Card, Enhancement, Suit};
use crate::jokers::{CardArea, Joker, JokerContext, JokerEffect, JokerGlobals};
use crate::rng::BalatroRng;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Bull,
    BlueJoker,
    Erosion,
    StoneJoker,
    SteelJoker,
    Blackboard,
    JokerStencil,
    Throwback,
    RaisedFist,
    AncientJoker,
    Castle,
    TheIdol,
    MailInRebate,
}

pub fn from_key(key: &str) -> Option<Kind> {
    Some(match key {
        "j_bull" => Kind::Bull,
        "j_blue_joker" => Kind::BlueJoker,
        "j_erosion" => Kind::Erosion,
        "j_stone" => Kind::StoneJoker,
        "j_steel_joker" => Kind::SteelJoker,
        "j_blackboard" => Kind::Blackboard,
        "j_stencil" => Kind::JokerStencil,
        "j_throwback" => Kind::Throwback,
        "j_raised_fist" => Kind::RaisedFist,
        "j_ancient" => Kind::AncientJoker,
        "j_castle" => Kind::Castle,
        "j_idol" => Kind::TheIdol,
        "j_mail" => Kind::MailInRebate,
        _ => return None,
    })
}

pub fn key(k: Kind) -> &'static str {
    match k {
        Kind::Bull => "j_bull",
        Kind::BlueJoker => "j_blue_joker",
        Kind::Erosion => "j_erosion",
        Kind::StoneJoker => "j_stone",
        Kind::SteelJoker => "j_steel_joker",
        Kind::Blackboard => "j_blackboard",
        Kind::JokerStencil => "j_stencil",
        Kind::Throwback => "j_throwback",
        Kind::RaisedFist => "j_raised_fist",
        Kind::AncientJoker => "j_ancient",
        Kind::Castle => "j_castle",
        Kind::TheIdol => "j_idol",
        Kind::MailInRebate => "j_mail",
    }
}

/// Ability-state init (mirror `Card:set_ability`, card.lua:277-297).
/// Everything starts at the shared defaults: Castle's scaling chips
/// (`extra.chips = 0`, game.lua j_castle) live in `Joker::chips` (0);
/// Stencil / Throwback keep `x_mult = 1` until the update mirror below
/// recomputes them from the globals.
pub fn init(_j: &mut Joker, _k: Kind) {}

/// `Card:get_id` (card.lua:957-962) — same sentinel convention as jokers.rs
/// (the framework helpers are private; wave files carry their own copies).
fn get_id(c: &Card) -> i32 {
    if c.is_stone() && !c.vampired {
        -1
    } else {
        c.id
    }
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

/// `Card:calculate_joker` branches for wave-6a jokers. `None` where the Lua
/// returns nil / falls through.
pub fn calculate(
    j: &mut Joker,
    k: Kind,
    ctx: &JokerContext,
    g: &JokerGlobals,
    _rng: &mut BalatroRng,
) -> Option<JokerEffect> {
    // Card:update mirror — the oracle recomputes these every frame
    // (card.lua:4176-4180 Throwback, 4203-4207 Stencil), so they are
    // refreshed on every dispatch to keep `ability.x_mult` state parity.
    match k {
        // x_mult = 1 + G.GAME.skips * extra (extra = 0.25, game.lua
        // j_throwback).
        Kind::Throwback => j.x_mult = 1.0 + g.skips as f64 * 0.25,
        // x_mult = (card_limit - #jokers) + <stencil count, modeled as 1 —
        // see the module header>.
        Kind::JokerStencil => {
            if g.stencil_count > 1 {
                crate::fix_trace("FIX:stencil_count");
            }
            j.x_mult = (g.joker_slots as f64 - g.joker_count as f64)
                + if cfg!(feature = "legacy_sweep_fixes") { 1.0 } else { g.stencil_count as f64 };
        }
        _ => {}
    }
    match ctx {
        // card.lua:3065-3269 — per SCORING card, play area.
        JokerContext::Individual {
            area: CardArea::Play,
            other_card,
            ..
        } => {
            let other: &Card = other_card;
            match k {
                // card.lua:3127-3135 — The Idol: the scored card matching
                // the round's idol rank AND suit scores x2 mult
                // (j_idol extra = 2). get_id: a Stone card never matches;
                // is_suit: Wild cards match any idol suit.
                Kind::TheIdol
                    if g.idol.is_some_and(|(id, suit)| {
                        get_id(other) == id && is_suit(other, suit, g.smeared)
                    }) =>
                {
                    Some(JokerEffect {
                        x_mult: 2.0,
                        ..Default::default()
                    })
                }
                // card.lua:3255-3261 — Ancient Joker: scored card of the
                // round's ancient suit scores x1.5 mult (j_ancient
                // extra = 1.5).
                Kind::AncientJoker
                    if g.ancient_suit
                        .is_some_and(|suit| is_suit(other, suit, g.smeared)) =>
                {
                    Some(JokerEffect {
                        x_mult: 1.5,
                        ..Default::default()
                    })
                }
                _ => None,
            }
        }
        // card.lua:3271-3340 — per HELD card.
        JokerContext::Individual {
            area: CardArea::Hand,
            hand,
            other_card,
        } => {
            let other: &Card = other_card;
            match k {
                // card.lua:3320-3340 — Raised Fist: scan ALL held cards
                // (G.hand.cards, hand order) for the lowest base.id,
                // skipping Stone Cards; `temp_ID >=` means the LAST held
                // copy of the lowest rank wins ties. When the held card
                // being evaluated IS that card, +2x its base.nominal as
                // held-mult; debuffed → message-only (still an effect for
                // the red-seal gate).
                Kind::RaisedFist => {
                    let mut temp_mult = 15.0;
                    let mut temp_id = 15;
                    let mut raised: Option<&Card> = None;
                    for c in hand.held {
                        if temp_id >= c.id && !c.is_stone() {
                            temp_mult = c.nominal();
                            temp_id = c.id;
                            raised = Some(c);
                        }
                    }
                    let rc = raised?;
                    if !std::ptr::eq(rc, other) {
                        return None;
                    }
                    if other.debuff {
                        Some(JokerEffect::default())
                    } else {
                        Some(JokerEffect {
                            h_mult: 2.0 * temp_mult,
                            ..Default::default()
                        })
                    }
                }
                _ => None,
            }
        }
        // card.lua:3631-4058 — joker_main.
        JokerContext::JokerMain { hand } => match k {
            // card.lua:3653-3659 — Throwback and Stencil score through the
            // GENERIC x_mult branch (ability.type is '' for both, so the
            // hand-type gate passes). Stencil's own branch at 3966-3972
            // (fires when free slots > 0) is unreachable for a single
            // Stencil: free > 0 ⇒ x_mult = free + 1 > 1 ⇒ the generic
            // branch already returned.
            Kind::Throwback | Kind::JokerStencil if j.x_mult > 1.0 => Some(JokerEffect {
                x_mult_mod: j.x_mult,
                ..Default::default()
            }),
            // card.lua:3880-3886 — Castle: +accumulated extra.chips
            // (grown in the discard branch below) when > 0.
            Kind::Castle if j.chips > 0.0 => Some(JokerEffect {
                chip_mod: j.chips,
                ..Default::default()
            }),
            // card.lua:3887-3893 — Blue Joker: +2 chips per card left in
            // the full deck (j_blue_joker extra = 2), only when > 0.
            Kind::BlueJoker if g.deck_count > 0 => Some(JokerEffect {
                chip_mod: 2.0 * g.deck_count as f64,
                ..Default::default()
            }),
            // card.lua:3894-3900 — Erosion: +4 mult (j_erosion extra = 4)
            // per card the run is BELOW its starting deck size, only when
            // the difference is positive.
            Kind::Erosion
                if g.starting_deck_size as i64 - g.playing_cards_count as i64 > 0 =>
            {
                Some(JokerEffect {
                    mult_mod: 4.0
                        * (g.starting_deck_size as i64 - g.playing_cards_count as i64) as f64,
                    ..Default::default()
                })
            }
            // card.lua:3922-3928 — Stone Joker: +25 chips (j_stone
            // extra = 25) per Stone card in the run (stone_tally over
            // G.playing_cards, card.lua:4197-4202).
            Kind::StoneJoker if g.stone_tally > 0 => Some(JokerEffect {
                chip_mod: 25.0 * g.stone_tally as f64,
                ..Default::default()
            }),
            // card.lua:3929-3935 — Steel Joker: x(1 + 0.2 * steel_tally)
            // mult (j_steel_joker extra = 0.2; tally card.lua:4185-4190).
            Kind::SteelJoker if g.steel_tally > 0 => Some(JokerEffect {
                x_mult_mod: 1.0 + 0.2 * g.steel_tally as f64,
                ..Default::default()
            }),
            // card.lua:3936-3942 — Bull: +2 chips (j_bull extra = 2) per
            // dollar of `G.GAME.dollars + dollar_buffer` when positive
            // (`JokerGlobals::dollars` carries the buffered sum).
            Kind::Bull if g.dollars > 0.0 => Some(JokerEffect {
                chip_mod: 2.0 * g.dollars.max(0.0),
                ..Default::default()
            }),
            // card.lua:3951-3965 — Blackboard: x3 mult (j_blackboard
            // extra = 3) when EVERY held card is Clubs or Spades via
            // `is_suit(suit, nil, true)` — the flush-calc path: bypasses
            // the debuff gate, Stone never matches, non-debuffed Wilds
            // always match. An empty hand fires (0 == 0).
            Kind::Blackboard
                if hand.held.iter().all(|c| {
                    c.is_suit_flush_calc(Suit::Clubs, g.smeared)
                        || c.is_suit_flush_calc(Suit::Spades, g.smeared)
                }) =>
            {
                Some(JokerEffect {
                    x_mult_mod: 3.0,
                    ..Default::default()
                })
            }
            _ => None,
        },
        // card.lua:2749-2856 — per discarded card, hand order.
        JokerContext::Discard { other_card, .. } => {
            let other: &Card = other_card;
            match k {
                // card.lua:2814-2824 — Castle: every discarded non-debuffed
                // card of the round's castle suit grows extra.chips by
                // extra.chip_mod (= 3, game.lua j_castle); message-only
                // return. is_suit: Wilds match, Stone cards don't.
                Kind::Castle
                    if !other.debuff
                        && g.castle_suit
                            .is_some_and(|suit| is_suit(other, suit, g.smeared)) =>
                {
                    j.chips += 3.0;
                    Some(JokerEffect::default())
                }
                // card.lua:2825-2834 — Mail-In Rebate: every discarded
                // non-debuffed card of the round's mail rank pays $5
                // (j_mail extra = 5, via ease_dollars — surfaced in
                // `JokerEffect::dollars` for the discard flow's caller).
                // get_id: a Stone card of the mail rank never matches.
                Kind::MailInRebate
                    if !other.debuff && g.mail_rank == Some(get_id(other)) =>
                {
                    Some(JokerEffect {
                        dollars: 5.0,
                        ..Default::default()
                    })
                }
                _ => None,
            }
        }
        // No wave-6a joker reacts to before / repetition / other_joker /
        // destroying_card / remove_playing_cards / pre_discard /
        // end_of_round.
        _ => None,
    }
}
