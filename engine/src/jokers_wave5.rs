//! Joker wave 5: economy / round hooks (see docs/JOKER_WAVES.md).
//!
//! Wave protocol: this file owns its `Kind` enum, key mapping, ability init,
//! and `calculate` dispatch. It is the ONLY engine file a wave-5 agent edits
//! (plus its own test + fixture + generator). The framework delegates via
//! `JokerKind::W5` — never touch jokers.rs / scoring.rs / lib.rs.
//!
//! Wave-5 jokers split into three tiers (verified against
//! `vendor/balatro_src/card.lua Card:calculate_joker` +
//! `Card:calculate_dollar_bonus` card.lua:1655-1679 and the round-end sites
//! `end_round` state_events.lua:87-268 / `evaluate_round`
//! state_events.lua:1135-1208):
//!
//! 1. Reachable through the EXISTING `JokerContext` dispatch (implemented in
//!    `calculate` below): Faceless Joker (discard), Reserved Parking (held
//!    individual), Bootstraps (joker_main — with a dollars-snapshot caveat,
//!    see `Kind::Bootstraps`).
//! 2. Round-end hooks the engine loop does not call yet. The branches are
//!    implemented here as pub functions with the call shapes game.rs will
//!    need (wave 6 wires them): `calculate_dollar_bonus` (Golden Joker,
//!    Rocket, Cloud 9, Satellite, Delayed Gratification — evaluate_round's
//!    per-joker loop, state_events.lua:1175-1182) and `on_round_end`
//!    (Rocket payout upgrade card.lua:2896-2902, Egg card.lua:2985-2992 —
//!    end_round's `{end_of_round = true}` joker loop,
//!    state_events.lua:99-110, which runs BEFORE evaluate_round, so a boss
//!    round pays Rocket's UPGRADED amount).
//! 3. Fully deferred to wave 6 (kinds registered, no behavior): Gift Card,
//!    Mr. Bones (predicate provided), Matador, To the Moon, Credit Card —
//!    see the per-kind notes on the enum.

use crate::card::Card;
use crate::jokers::{CardArea, Joker, JokerContext, JokerEffect, JokerGlobals, JokerKind};
use crate::rng::BalatroRng;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// j_golden — "Earn $4 at end of round" (card.lua:1658-1660,
    /// calculate_dollar_bonus only).
    Golden,
    /// j_rocket — dollar bonus = `extra.dollars` (card.lua:1664-1666),
    /// upgraded by `extra.increase` (=2) at end of a boss round
    /// (card.lua:2896-2902). The mutable payout lives in `Joker::chips`
    /// (init 1.0 from config `{dollars = 1, increase = 2}`).
    Rocket,
    /// j_delayed_grat — $2 per discard if none used this round
    /// (card.lua:1675-1677). game.rs hook needs
    /// `G.GAME.current_round.discards_used` (== round_resets_discards -
    /// discards_left in the engine, since nothing else grants discards).
    DelayedGratification,
    /// j_cloud_9 — $1 per 9 in the full deck (card.lua:1661-1663);
    /// `nine_tally` is recomputed from G.playing_cards in Card:update
    /// (card.lua:4191-4196), so it is passed as an input, not stored.
    Cloud9,
    /// j_gift — end_of_round adds $1 sell value to every joker AND
    /// consumable (card.lua:2993-3010); applied game-side in
    /// `Game::end_round` (JokerMeta::extra_value; Egg's copy lands in
    /// `Joker::chips` — one accumulator like the game's extra_value).
    GiftCard,
    /// j_to_the_moon — `G.GAME.interest_amount += extra` (=1) on
    /// add_to_deck (card.lua:613-615, remove :670-672), wired in
    /// `Game::joker_added_to_deck_effects`; the payout is evaluate_round's
    /// interest row.
    ToTheMoon,
    /// j_credit_card — `G.GAME.bankrupt_at -= extra` (=20) on add_to_deck
    /// (card.lua:593-595, remove :655-657), wired in
    /// `Game::joker_added_to_deck_effects`.
    CreditCard,
    /// j_egg — end_of_round: own `extra_value += extra` (=3)
    /// (card.lua:2985-2992). extra_value lives in `Joker::chips`. The sell
    /// value it feeds (`set_cost`) is wave-6 (no selling in the engine).
    Egg,
    /// j_faceless — $5 when 3+ face cards are discarded together
    /// (card.lua:2858-2872). Implemented in the Discard context; note the
    /// engine's `jokers::on_discard` drops effect returns, so game.rs must
    /// apply discard dollars in wave 6 (use `on_discard_collect`).
    Faceless,
    /// j_reserved_parking — each held face card has a 1-in-`extra.odds`(=2)
    /// chance of `extra.dollars`(=$1) (card.lua:3302-3319, RNG stream
    /// 'parking'). Fully live: the held-card individual hook already flows
    /// dollars into `PlayResult::dollars`.
    ReservedParking,
    /// j_mr_bones — wired in `Game::play`'s game-over branch:
    /// (card.lua:3047-3063): prevents game over when chips >= 25% of the
    /// blind, then destroys itself. game.rs hook point: the
    /// `hands_left == 0` game-over branch in `Game::play` (the Lua site is
    /// end_round, state_events.lua:96-110). Predicate: `mr_bones_saves`.
    MrBones,
    /// j_matador — DEFERRED (wave 6): $8 when the boss blind ability
    /// triggers (`G.GAME.blind.triggered`), from both the scoring branch
    /// (card.lua:3719-3730) and the debuffed_hand context
    /// (card.lua:2736-2747). The engine has no boss-blind effects yet.
    Matador,
    /// j_satellite — dollar bonus = $1 per unique planet ever used
    /// (card.lua:1667-1674, counts `set == 'Planet'` entries of
    /// `G.GAME.consumeable_usage`); passed as an input (consumables are not
    /// modeled).
    Satellite,
    /// j_bootstraps — +2 mult per $5 owned (card.lua:4046-4051, reads
    /// `G.GAME.dollars + dollar_buffer`). `JokerGlobals` has no dollars
    /// field (jokers.rs is frozen this wave), so the branch reads a dollars
    /// SNAPSHOT from `Joker::chips`. Wave 6 must either add
    /// `JokerGlobals::dollars` or refresh `chips = dollars + dollar_buffer`
    /// before hook 4 of every play (the buffer matters when the same play
    /// earned money earlier, e.g. Reserved Parking — see card.lua:3312).
    Bootstraps,
}

pub fn from_key(key: &str) -> Option<Kind> {
    Some(match key {
        "j_golden" => Kind::Golden,
        "j_rocket" => Kind::Rocket,
        "j_delayed_grat" => Kind::DelayedGratification,
        "j_cloud_9" => Kind::Cloud9,
        "j_gift" => Kind::GiftCard,
        "j_to_the_moon" => Kind::ToTheMoon,
        "j_credit_card" => Kind::CreditCard,
        "j_egg" => Kind::Egg,
        "j_faceless" => Kind::Faceless,
        "j_reserved_parking" => Kind::ReservedParking,
        "j_mr_bones" => Kind::MrBones,
        "j_matador" => Kind::Matador,
        "j_satellite" => Kind::Satellite,
        "j_bootstraps" => Kind::Bootstraps,
        _ => return None,
    })
}

pub fn key(k: Kind) -> &'static str {
    match k {
        Kind::Golden => "j_golden",
        Kind::Rocket => "j_rocket",
        Kind::DelayedGratification => "j_delayed_grat",
        Kind::Cloud9 => "j_cloud_9",
        Kind::GiftCard => "j_gift",
        Kind::ToTheMoon => "j_to_the_moon",
        Kind::CreditCard => "j_credit_card",
        Kind::Egg => "j_egg",
        Kind::Faceless => "j_faceless",
        Kind::ReservedParking => "j_reserved_parking",
        Kind::MrBones => "j_mr_bones",
        Kind::Matador => "j_matador",
        Kind::Satellite => "j_satellite",
        Kind::Bootstraps => "j_bootstraps",
    }
}

// Config constants (game.lua prototypes; each cited at its use site).
/// j_golden config extra (game.lua:462).
const GOLDEN_DOLLARS: f64 = 4.0;
/// j_rocket config extra = {dollars = 1, increase = 2} (game.lua:445).
const ROCKET_BASE_DOLLARS: f64 = 1.0;
const ROCKET_INCREASE: f64 = 2.0;
/// j_delayed_grat config extra (game.lua:404).
const DELAYED_GRAT_DOLLARS: f64 = 2.0;
/// j_cloud_9 config extra (game.lua:444).
const CLOUD9_DOLLARS: f64 = 1.0;
/// j_satellite config extra (game.lua:515).
const SATELLITE_DOLLARS: f64 = 1.0;
/// j_egg config extra (game.lua:416).
const EGG_VALUE_GAIN: f64 = 3.0;
/// j_faceless config extra = {dollars = 5, faces = 3} (game.lua:427).
const FACELESS_DOLLARS: f64 = 5.0;
const FACELESS_FACES: usize = 3;
/// j_reserved_parking config extra = {odds = 2, dollars = 1} (game.lua:454).
const PARKING_ODDS: f64 = 2.0;
const PARKING_DOLLARS: f64 = 1.0;
/// j_bootstraps config extra = {mult = 2, dollars = 5} (game.lua:521).
const BOOTSTRAPS_MULT: f64 = 2.0;
const BOOTSTRAPS_PER_DOLLARS: f64 = 5.0;
/// j_gift config extra (game.lua:451) — sell value added to every joker +
/// consumable at end of round (card.lua:2993-3010). Wave-6 wiring.
pub const GIFT_SELL_BONUS: f64 = 1.0;
/// j_to_the_moon config extra (game.lua:456) — interest_amount delta while
/// the joker is in play (card.lua:613-615 / :670-672). Wave-6 wiring.
pub const TO_THE_MOON_INTEREST: f64 = 1.0;
/// j_credit_card config extra (game.lua:388) — `bankrupt_at` drops by this
/// while the joker is in play (card.lua:593-595 / :655-657). Wave-6 wiring.
pub const CREDIT_CARD_LIMIT: f64 = 20.0;
/// j_matador config extra (game.lua:504) — dollars per boss-ability trigger
/// (card.lua:3719-3730 and :2736-2747). Wave-6 wiring (boss effects).
pub const MATADOR_DOLLARS: f64 = 8.0;

/// Ability-state init (mirror `Card:set_ability` for these centers).
pub fn init(j: &mut Joker, k: Kind) {
    match k {
        // ability.extra.dollars — the mutable end-of-round payout
        // (card.lua:1664, upgraded at :2897). Lives in the generic `chips`
        // slot, which no shared code reads.
        Kind::Rocket => j.chips = ROCKET_BASE_DOLLARS,
        // ability.extra_value starts nil (== 0) — Egg accumulates it
        // (card.lua:2986). Same `chips` slot, per-kind semantics.
        Kind::Egg => j.chips = 0.0,
        // Dollars snapshot (see Kind::Bootstraps docs). Callers/tests set
        // it; 0 (< $5) is a safe default.
        Kind::Bootstraps => j.chips = 0.0,
        _ => {}
    }
}

/// `Card:get_id` for wave-5 checks (card.lua:957-962) — same sentinel
/// convention as jokers.rs (private there, so mirrored).
fn get_id(c: &Card) -> i32 {
    if c.is_stone() && !c.vampired {
        -1
    } else {
        c.id
    }
}

/// `Card:is_face()` (card.lua:964-970) with the Pareidolia global
/// (mirrors the private jokers.rs helper). Debuffed cards are never faces,
/// which makes the `other_card.debuff` sub-branches of Reserved Parking
/// (card.lua:3305) unreachable outside boss-debuff contexts.
fn is_face(c: &Card, pareidolia: bool) -> bool {
    if c.debuff {
        return false;
    }
    matches!(get_id(c), 11..=13) || pareidolia
}

/// `Card:calculate_joker` branches for wave-5 jokers reachable through the
/// existing contexts. `self.debuff` is already checked by the caller
/// (jokers.rs, card.lua:2292).
pub fn calculate(
    _j: &mut Joker,
    k: Kind,
    ctx: &JokerContext,
    g: &JokerGlobals,
    rng: &mut BalatroRng,
) -> Option<JokerEffect> {
    match ctx {
        // card.lua:2858-2872 — Faceless Joker: once per discard action
        // (when other_card is the last highlighted card), $5 if the
        // discarded cards include >= 3 faces. The Lua pays via an
        // ease_dollars event and returns nil; the dollars ride the effect
        // here so the caller can apply them (see `on_discard_collect`).
        JokerContext::Discard {
            full_hand, is_last, ..
        } => {
            if k == Kind::Faceless && *is_last {
                let faces = full_hand.iter().filter(|c| is_face(c, g.pareidolia)).count();
                if faces >= FACELESS_FACES {
                    return Some(JokerEffect {
                        dollars: FACELESS_DOLLARS,
                        nested_dollars: true,
                        ..Default::default()
                    });
                }
            }
            None
        }
        // card.lua:3302-3319 — Reserved Parking: per held card, if it is a
        // face card, roll pseudorandom('parking') against
        // probabilities.normal (1, matching scoring.rs) / odds (2). The
        // roll is only consumed when is_face passes (Lua `and`
        // short-circuit), and a debuffed card never reaches the roll (see
        // `is_face`).
        JokerContext::Individual {
            area: CardArea::Hand,
            other_card,
            ..
        } => {
            if k == Kind::ReservedParking
                && is_face(other_card, g.pareidolia)
                && rng.random("parking") < g.prob_normal / PARKING_ODDS
            {
                return Some(JokerEffect {
                    dollars: PARKING_DOLLARS,
                    ..Default::default()
                });
            }
            None
        }
        // card.lua:4046-4051 — Bootstraps: +extra.mult (2) per
        // extra.dollars ($5) owned, floored; reads the dollars snapshot in
        // `j.chips` (see Kind::Bootstraps for the wave-6 contract).
        // math.floor == f64::floor for negatives (Credit Card debt gives
        // floor(-k/5) < 1 → no bonus), and the Lua gate is `>= 1`.
        // card.lua:3719-3731 (joker_main) / :2735-2746 (debuffed_hand) —
        // Matador: +$8 (extra = 8, game.lua:520) when the boss blind ability
        // triggered. `ease_dollars` is an event, so the money is only
        // delivered through the returned `dollars` (and `dollar_buffer`).
        JokerContext::DebuffedHand => {
            if k == Kind::Matador && g.blind_triggered && !cfg!(feature = "legacy_sweep_fixes") {
                crate::fix_trace("FIX:matador");
                return Some(JokerEffect {
                    dollars: MATADOR_DOLLARS,
                    ..Default::default()
                });
            }
            None
        }
        JokerContext::JokerMain { .. } => {
            if k == Kind::Matador && g.blind_triggered && !cfg!(feature = "legacy_sweep_fixes") {
                crate::fix_trace("FIX:matador");
                return Some(JokerEffect {
                    dollars: MATADOR_DOLLARS,
                    ..Default::default()
                });
            }
            if k == Kind::Bootstraps {
                // `g.dollars` = G.GAME.dollars + dollar_buffer at hook time
                // (the same read Bull uses); the old `j.chips` snapshot was
                // never refreshed by game.rs, so Bootstraps never scored.
                let steps = if cfg!(feature = "legacy_sweep_fixes") {
                    (_j.chips / BOOTSTRAPS_PER_DOLLARS).floor()
                } else {
                    (g.dollars / BOOTSTRAPS_PER_DOLLARS).floor()
                };
                if steps >= 1.0 {
                    crate::fix_trace("FIX:bootstraps");
                    return Some(JokerEffect {
                        mult_mod: BOOTSTRAPS_MULT * steps,
                        ..Default::default()
                    });
                }
            }
            None
        }
        // No wave-5 joker acts in the remaining contexts (verified against
        // card.lua: none of the 14 names appear in before/joker-main
        // (other than Bootstraps)/repetition/other_joker/destroying/
        // remove/pre_discard branches).
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Round-end hooks (NOT yet called by game.rs — wave 6 wires these).
// ---------------------------------------------------------------------------

/// Inputs to `calculate_dollar_bonus` that live outside the joker
/// (G.GAME.current_round and friends).
#[derive(Clone, Copy, Debug, Default)]
pub struct RoundEndState {
    /// `G.GAME.current_round.discards_used` (Delayed Gratification).
    pub discards_used: u32,
    /// `G.GAME.current_round.discards_left`.
    pub discards_left: u32,
    /// Distinct `set == 'Planet'` entries in `G.GAME.consumeable_usage`
    /// (Satellite, card.lua:1668-1671).
    pub planets_used: u32,
    /// Count of `get_id() == 9` across the FULL deck (`G.playing_cards`) —
    /// recomputed in Card:update (card.lua:4191-4196); see `nine_tally`.
    pub nine_tally: u32,
}

/// `Card:calculate_dollar_bonus()` (card.lua:1655-1679) for wave-5 kinds.
/// Call per joker in slot order from evaluate_round's bonus loop
/// (state_events.lua:1175-1182). Returns None where the Lua returns nil.
pub fn calculate_dollar_bonus(j: &Joker, s: &RoundEndState) -> Option<f64> {
    // card.lua:1656 — debuffed jokers never pay.
    if j.debuff {
        return None;
    }
    let JokerKind::W5(k) = j.kind else {
        return None;
    };
    match k {
        // card.lua:1658-1660.
        Kind::Golden => Some(GOLDEN_DOLLARS),
        // card.lua:1661-1663 — gated on nine_tally > 0.
        Kind::Cloud9 if s.nine_tally > 0 => Some(CLOUD9_DOLLARS * s.nine_tally as f64),
        // card.lua:1664-1666 — the (possibly upgraded) payout state.
        Kind::Rocket => Some(j.chips),
        // card.lua:1667-1674 — nil when no planets were ever used.
        Kind::Satellite if s.planets_used > 0 => {
            Some(SATELLITE_DOLLARS * s.planets_used as f64)
        }
        // card.lua:1675-1677.
        Kind::DelayedGratification if s.discards_used == 0 && s.discards_left > 0 => {
            Some(s.discards_left as f64 * DELAYED_GRAT_DOLLARS)
        }
        _ => None,
    }
}

/// The wave-5 slice of end_round's `{end_of_round = true}` joker loop
/// (state_events.lua:99-110 → card.lua:2888-3063), which runs BEFORE
/// evaluate_round — a boss round therefore pays Rocket's upgraded amount.
/// `boss_blind` = `G.GAME.blind.boss`.
///
/// Gift Card belongs here too (card.lua:2993-3010) but needs an
/// `extra_value` slot on every joker/consumable — wave 6.
pub fn on_round_end(jokers: &mut [Joker], boss_blind: bool) {
    for j in jokers.iter_mut() {
        // card.lua:2292 — debuffed jokers never trigger.
        if j.debuff {
            continue;
        }
        let JokerKind::W5(k) = j.kind else { continue };
        match k {
            // card.lua:2896-2902 — Rocket: payout += extra.increase on
            // boss defeat.
            Kind::Rocket if boss_blind => j.chips += ROCKET_INCREASE,
            // card.lua:2985-2992 — Egg: own sell value += extra.
            Kind::Egg => j.chips += EGG_VALUE_GAIN,
            _ => {}
        }
    }
}

/// Mr. Bones' save predicate (card.lua:3047-3048): on game over, survive if
/// the round score reached >= 25% of the blind. The caller (wave 6) must
/// also destroy the joker (`start_dissolve`, card.lua:3049-3057) and skip
/// debuffed copies.
pub fn mr_bones_saves(chips: f64, blind_chips: f64) -> bool {
    chips / blind_chips >= 0.25
}

/// Cloud 9's `nine_tally` (card.lua:4191-4196): count of `get_id() == 9`
/// over the FULL deck (G.playing_cards — every card owned this run,
/// wherever it currently sits).
pub fn nine_tally(all_cards: &[Card]) -> u32 {
    all_cards.iter().filter(|c| get_id(c) == 9).count() as u32
}

/// Discard-flow variant of `jokers::on_discard` (state_events.lua:394-409)
/// that also RETURNS the joker dollars earned (Faceless Joker) — the Lua
/// pays these via ease_dollars events inside calculate_joker
/// (card.lua:2864-2869). Same dispatch order as `jokers::on_discard`;
/// game.rs should switch to this in wave 6 and add the result to
/// `Game::dollars`.
pub fn on_discard_collect(
    jokers: &mut [Joker],
    discarded: &[Card],
    g: &JokerGlobals,
    rng: &mut BalatroRng,
) -> f64 {
    let mut dollars = 0.0;
    for joker in jokers.iter_mut() {
        joker.calculate_joker(
            &JokerContext::PreDiscard {
                full_hand: discarded,
                hook: false,
            },
            g,
            rng,
        );
    }
    for (i, card) in discarded.iter().enumerate() {
        for joker in jokers.iter_mut() {
            if let Some(e) = joker.calculate_joker(
                &JokerContext::Discard {
                    other_card: card,
                    full_hand: discarded,
                    is_last: i == discarded.len() - 1,
                },
                g,
                rng,
            ) {
                dollars += e.dollars;
            }
        }
    }
    dollars
}
