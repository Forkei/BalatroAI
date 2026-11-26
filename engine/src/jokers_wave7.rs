//! Joker wave 7 (final wave): the last ten unimplemented jokers, taking the
//! roster to 150/150. Ground truth is each joker's branch in
//! `vendor/balatro_src/card.lua Card:calculate_joker` plus the
//! blind.lua/state_events.lua/button_callbacks.lua sites it fires at.
//!
//! Wave protocol: this file owns its `Kind` enum, key mapping, ability init,
//! and `calculate` dispatch; the framework delegates via `JokerKind::W7`.
//!
//! Effects resolved OUTSIDE `calculate` (the branch returns a
//! `JokerEffect` flag; game.rs owns the state it reaches across):
//! - Luchador `disable_boss` (SellingSelf) / Chicot `disable_boss`
//!   (SettingBlind) — need the live boss blind.
//! - Ceremonial Dagger `slice_right` (SettingBlind) — destroys the neighbor
//!   and reads its sell value.
//! - Invisible Joker `invisible_duplicate` (SellingSelf) — copies a random
//!   OTHER joker; needs a free slot and the whole board.
//! - Perkeo `perkeo_copy` (EndingShop) — negative-copies a random consumable.
//! - To Do List `todo_reroll` (EndOfRound) — re-rolls the paid hand from the
//!   `to_do` stream + HandLevels visibility.
//!
//! Pure-scoring branches (Loyalty Card xmult, Hanging Chad retrigger, Hit
//! the Road xmult, Driver's License xmult, To Do List $4, Ceremonial's
//! accumulated +mult) return their effect directly.

use crate::hand_eval::HandType;
use crate::jokers::{CardArea, Joker, JokerContext, JokerEffect, JokerGlobals};
use crate::rng::BalatroRng;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Luchador,
    Chicot,
    Invisible,
    Perkeo,
    Ceremonial,
    LoyaltyCard,
    ToDoList,
    HangingChad,
    HitTheRoad,
    DriversLicense,
}

pub fn from_key(key: &str) -> Option<Kind> {
    Some(match key {
        "j_luchador" => Kind::Luchador,
        "j_chicot" => Kind::Chicot,
        "j_invisible" => Kind::Invisible,
        "j_perkeo" => Kind::Perkeo,
        "j_ceremonial" => Kind::Ceremonial,
        "j_loyalty_card" => Kind::LoyaltyCard,
        "j_todo_list" => Kind::ToDoList,
        "j_hanging_chad" => Kind::HangingChad,
        "j_hit_the_road" => Kind::HitTheRoad,
        "j_drivers_license" => Kind::DriversLicense,
        _ => return None,
    })
}

pub fn key(k: Kind) -> &'static str {
    match k {
        Kind::Luchador => "j_luchador",
        Kind::Chicot => "j_chicot",
        Kind::Invisible => "j_invisible",
        Kind::Perkeo => "j_perkeo",
        Kind::Ceremonial => "j_ceremonial",
        Kind::LoyaltyCard => "j_loyalty_card",
        Kind::ToDoList => "j_todo_list",
        Kind::HangingChad => "j_hanging_chad",
        Kind::HitTheRoad => "j_hit_the_road",
        Kind::DriversLicense => "j_drivers_license",
    }
}

/// Ability-state init (mirror `Card:set_ability`; configs from the game.lua
/// prototypes via content.rs). Every joker below keeps its numeric config
/// hardcoded in `calculate` (matching the wave-6b convention), so `extra`
/// stays 0 — the game-flow/scoring dumps only mirror mutated ability slots.
pub fn init(_j: &mut Joker, _k: Kind) {
    // j_ceremonial {mult = 0}, j_loyalty_card / j_todo_list have TABLE extras,
    // j_hanging_chad / j_hit_the_road / j_invisible / j_drivers_license have
    // numeric extras that never mutate — all left at the set_ability defaults
    // (mult 0, x_mult 1, chips/extra 0). Invisible's invis_rounds and
    // Loyalty's hands_played_at_create are dedicated Joker fields, set at
    // creation by game.rs.
}

/// `Card:calculate_joker` branches for wave-7 jokers. `None` where the Lua
/// returns nil / falls through. Debuff is already checked by the framework.
pub fn calculate(
    j: &mut Joker,
    k: Kind,
    ctx: &JokerContext,
    g: &JokerGlobals,
    _rng: &mut BalatroRng,
) -> Option<JokerEffect> {
    match ctx {
        // -------------------------------------------------- joker_main (scoring)
        JokerContext::JokerMain { hand } => match k {
            // card.lua:3632-3652 — Loyalty Card: `loyalty_remaining` is
            // recomputed every scoring hand; x4 mult (extra.Xmult) fires when
            // it equals extra.every (5) — i.e. on every 6th hand played.
            // G.GAME.hands_played is the PRE-increment run total here.
            Kind::LoyaltyCard => {
                let every: i64 = 5; // extra.every
                let n = g.hands_played_total as i64 - j.hands_played_at_create as i64;
                let loyalty_remaining = (every - 1 - n).rem_euclid(every + 1);
                if loyalty_remaining == every {
                    Some(JokerEffect {
                        x_mult_mod: 4.0, // extra.Xmult
                        ..Default::default()
                    })
                } else {
                    None
                }
            }
            // card.lua:3491-3499 — To Do List: the scoring hand type matches
            // the chosen `to_do_poker_hand` → +$4 (extra.dollars). The $4 is
            // applied via the joker_main dollar path in scoring.rs.
            Kind::ToDoList if j.to_do_hand == Some(hand.text) => Some(JokerEffect {
                dollars: 4.0, // extra.dollars
                ..Default::default()
            }),
            // card.lua:3011-... Hit the Road applies via the generic
            // `x_mult > 1` branch (type ''), mirrored here since wave-7 owns
            // its dispatch.
            Kind::HitTheRoad if j.x_mult > 1.0 => Some(JokerEffect {
                x_mult_mod: j.x_mult,
                ..Default::default()
            }),
            // card.lua:3943-3949 — Driver's License: x3 mult (extra) while
            // `driver_tally` (enhanced-card count) is >= 16.
            Kind::DriversLicense if g.enhanced_cards_count >= 16 => Some(JokerEffect {
                x_mult_mod: 3.0, // extra
                ..Default::default()
            }),
            // card.lua:3737-3742 — Ceremonial Dagger: +accumulated mult when
            // > 0 (grown by slicing the neighbor at blind select).
            Kind::Ceremonial if j.mult > 0.0 => Some(JokerEffect {
                mult_mod: j.mult,
                ..Default::default()
            }),
            _ => None,
        },
        // ------------------------------------------------- play repetitions
        // card.lua:3352-3358 — Hanging Chad retriggers the FIRST scoring card
        // extra (2) extra times.
        JokerContext::Repetition {
            area: CardArea::Play,
            is_first_scoring,
            ..
        } => match k {
            Kind::HangingChad if *is_first_scoring => Some(JokerEffect {
                repetitions: 2, // extra
                ..Default::default()
            }),
            _ => None,
        },
        // ------------------------------------------------------- discard
        // card.lua:2835-2845 — Hit the Road: +0.5 (extra) x_mult per
        // non-debuffed Jack discarded (blueprint-guarded).
        JokerContext::Discard { other_card, .. } => match k {
            Kind::HitTheRoad if !other_card.debuff && other_card.id == 11 => {
                j.x_mult += 0.5; // extra
                Some(JokerEffect::default())
            }
            _ => None,
        },
        // ------------------------------------------------ selling this joker
        JokerContext::SellingSelf => match k {
            // card.lua:2355-2359 — Luchador disables the active boss blind.
            Kind::Luchador => Some(JokerEffect {
                disable_boss: true,
                ..Default::default()
            }),
            // card.lua:2371-2393 — Invisible Joker: at >= extra (2) rounds
            // held, duplicate a random other joker.
            Kind::Invisible if j.invis_rounds >= 2 => Some(JokerEffect {
                invisible_duplicate: true,
                ..Default::default()
            }),
            _ => None,
        },
        // ---------------------------------------------------- blind select
        JokerContext::SettingBlind { boss } => match k {
            // card.lua:2492-2500 — Chicot disables the boss at set_blind.
            Kind::Chicot if *boss => Some(JokerEffect {
                disable_boss: true,
                ..Default::default()
            }),
            // card.lua:2561-2570 — Ceremonial Dagger slices the joker to its
            // right (resolved in game.rs, which reads the neighbor's sell
            // value and grows this joker's mult).
            Kind::Ceremonial => Some(JokerEffect {
                slice_right: true,
                ..Default::default()
            }),
            _ => None,
        },
        // ------------------------------------------------------ shop close
        // card.lua:2413-2427 — Perkeo negative-copies a random consumable.
        JokerContext::EndingShop => match k {
            Kind::Perkeo => Some(JokerEffect {
                perkeo_copy: true,
                ..Default::default()
            }),
            _ => None,
        },
        // -------------------------------------------------------- end round
        JokerContext::EndOfRound { .. } => match k {
            // card.lua:2934-2942 — Invisible Joker: +1 round held.
            Kind::Invisible => {
                j.invis_rounds += 1;
                Some(JokerEffect::default())
            }
            // card.lua:3011-3016 — Hit the Road: x_mult resets to 1 each round.
            Kind::HitTheRoad if j.x_mult > 1.0 => {
                j.x_mult = 1.0;
                Some(JokerEffect::default())
            }
            // card.lua:2975-2982 — To Do List: re-roll the paid hand (game.rs
            // resolves the `to_do` stream against HandLevels visibility).
            Kind::ToDoList => Some(JokerEffect {
                todo_reroll: true,
                ..Default::default()
            }),
            _ => None,
        },
        _ => None,
    }
}

/// The `to_do` element pool (visible hands in `pairs(G.GAME.hands)` order —
/// shipped-binary order, kept in sync with `scoring::HANDS_PAIRS_ORDER`),
/// optionally excluding the current pick. `pick_index` (1-based, from the
/// `to_do` stream) selects into it. Shared by set_ability creation and the
/// round-end re-roll so both map the same draw to the same hand.
pub fn todo_pool(visible: &[HandType], exclude: Option<HandType>) -> Vec<HandType> {
    visible
        .iter()
        .copied()
        .filter(|&h| Some(h) != exclude)
        .collect()
}
