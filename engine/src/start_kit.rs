//! Start kit: a run that begins already holding jokers, consumables and
//! vouchers (and a starting-money delta), reproducing what the real game's
//! Challenge-mode start does for those fields.
//!
//! Ground truth: `Game:start_run` game.lua:2063-2100 (`args.challenge`
//! branch). The order of operations there, which `Game::new_run_kit` mirrors:
//!
//! 1. `selected_back:apply_to_run()` (game.lua:2061) runs first, so the
//!    deck's own starting vouchers / consumables / money come before the kit.
//! 2. SYNCHRONOUSLY, in the start_run call: every kit voucher id is written to
//!    `G.GAME.used_vouchers` (game.lua:2092). The first shop voucher
//!    (`get_next_voucher_key`, game.lua:2178) is drawn afterwards from a pool
//!    that therefore already excludes the kit vouchers and, for a tier-2
//!    voucher, already sees its tier-1 as owned.
//! 3. `rules.modifiers` `dollars` REPLACES `starting_params.dollars`
//!    (game.lua:2104, after the Back's additive `dollars`); the engine's
//!    `StartKit::dollars` is the delta over the run's own start (4 + deck
//!    bonus), which is `value - (4 + deck bonus)` of that modifier.
//! 4. Everything else is queued as events and runs after start_run returns,
//!    before the player's first action and before the blind-select screen is
//!    built (the screen's 'orbital' draws read the post-kit ante): jokers
//!    (`add_joker(id, edition, ...)` then `set_eternal(true)`), then
//!    consumables (`add_joker(id)` - the same function, which routes
//!    consumeable centers to `G.consumeables`), then vouchers
//!    (`Card.apply_to_run(nil, center)`, one `apply_voucher` each).
//!
//! `add_joker` (common_events.lua:372-384) does NOT check the card limit
//! (`CardArea:emplace` only tracks `max_jokers`), so a kit may exceed the joker
//! or consumable slots; the run then simply cannot buy until it sells. Eternal
//! is applied through `Card:set_eternal`, which is a no-op for a center that is
//! not `eternal_compat` (card.lua:506-511).
//!
//! Challenge-only reads in the Lua (`G.GAME.challenge`, `G.challenge_tab`):
//! see the audit in the development log (every one is a profile / stats /
//! unlock / discovery guard that a seeded run already takes; none changes
//! gameplay), so the engine carries no "challenge" flag.
//!
//! One deliberate departure: `Card.apply_to_run(nil, center)` is called with
//! `self == nil`, and the Reroll Surplus / Reroll Glut branch reads
//! `self.ability.extra` (card.lua:1927), so the real game CRASHES when a
//! challenge lists either voucher. The kit applies the effect the redeem path
//! has (reroll cost -2); tests/start_kit_parity.rs checks it against the oracle
//! with the call's `self` repaired.

use crate::content;
use crate::item_gen::Edition;

/// One kit joker (`challenge.jokers[k]`: `id`, `edition`, `eternal`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KitJoker {
    pub key: String,
    pub edition: Option<Edition>,
    pub eternal: bool,
    /// `challenge.jokers[k].pinned` (game.lua:2073): the joker is pinned to the left of the
    /// joker area (`Joker::pinned`). Only `On a Knife's Edge` sets it.
    pub pinned: bool,
}

impl KitJoker {
    pub fn plain(key: &str) -> KitJoker {
        KitJoker { key: key.to_string(), edition: None, eternal: false, pinned: false }
    }
}

/// What a run starts with beyond a plain start.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StartKit {
    pub jokers: Vec<KitJoker>,
    /// Consumable center keys (tarot / planet / spectral).
    pub consumables: Vec<String>,
    /// Voucher center keys, applied in order (list a tier-1 before its tier-2).
    pub vouchers: Vec<String>,
    /// Starting-money delta over the run's own start (4 + the deck's bonus).
    pub dollars: f64,
}

impl StartKit {
    pub fn is_empty(&self) -> bool {
        self.jokers.is_empty()
            && self.consumables.is_empty()
            && self.vouchers.is_empty()
            && self.dollars == 0.0
    }

    /// Reject keys that are not real centers of the right set.
    pub fn validate(&self) -> Result<(), String> {
        for j in &self.jokers {
            if !content::JOKERS.iter().any(|c| c.key == j.key) {
                return Err(format!("start kit: unknown joker {:?}", j.key));
            }
        }
        for k in &self.consumables {
            let ok = content::TAROTS
                .iter()
                .chain(content::PLANETS)
                .chain(content::SPECTRALS)
                .any(|c| c.key == k);
            if !ok {
                return Err(format!("start kit: unknown consumable {k:?}"));
            }
        }
        for k in &self.vouchers {
            if !content::VOUCHERS.iter().any(|c| c.key == k) {
                return Err(format!("start kit: unknown voucher {k:?}"));
            }
        }
        if !self.dollars.is_finite() {
            return Err("start kit: dollars must be finite".to_string());
        }
        Ok(())
    }
}

/// Parse an edition name as `card.edition.type` spells it.
pub fn parse_edition(s: &str) -> Option<Edition> {
    match s {
        "foil" => Some(Edition::Foil),
        "holo" => Some(Edition::Holo),
        "polychrome" => Some(Edition::Polychrome),
        "negative" => Some(Edition::Negative),
        _ => None,
    }
}

/// The tier-1 voucher a tier-2 voucher requires (`requires` in game.lua:
/// 592-624), `None` for a tier-1 voucher.
pub fn voucher_requires(key: &str) -> Option<&'static str> {
    crate::item_gen::VOUCHER_REQUIRES
        .iter()
        .find(|(t2, _)| *t2 == key)
        .map(|(_, t1)| *t1)
}

/// What a run on this deck starts with, for sampling a kit that is a legal
/// start: `(joker slots, free consumable slots)` - the slots minus the
/// consumables the deck itself hands out (Magic: 3 slots, two Fools; Ghost: 2
/// slots, one Hex; Nebula: 1 slot). tests/start_kit_slots.rs ties this to
/// `Game::new_run_deck_staked` for every deck.
pub fn deck_start_slots(deck_key: &str) -> (usize, usize) {
    match deck_key {
        "b_black" => (6, 2),
        "b_painted" => (4, 2),
        "b_magic" => (5, 1),
        "b_nebula" => (5, 1),
        "b_ghost" => (5, 1),
        _ => (5, 2),
    }
}
