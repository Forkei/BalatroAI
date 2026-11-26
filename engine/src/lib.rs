//! balatro-engine: 1:1 headless reimplementation of Balatro v1.0.1o.
//!
//! Ground truth is the extracted game source in `vendor/balatro_src/`.
//! Every module must have parity tests against LuaJIT oracles before it
//! counts as done (see docs/ARCHITECTURE.md, "three-rung validation").

pub mod card;
pub mod card_order;
pub mod challenge;
mod challenge_data;
pub mod consumables;
pub mod content;
pub mod deck;
pub mod descriptors;
pub mod determinize;
pub mod frontier;
pub mod game;
pub mod hand_eval;
pub mod hand_fast;
pub mod item_gen;
pub mod joker_order;
pub mod jokers;
pub mod jokers_wave2;
pub mod jokers_wave3;
pub mod jokers_wave5;
pub mod jokers_wave6a;
pub mod jokers_wave6b;
pub mod jokers_wave7;
#[cfg(feature = "pick_trace")]
pub mod pick_trace;
pub mod preview;
pub mod rng;
pub mod scoring;
pub mod solver;
pub mod start_kit;
pub mod tactics;

// The four adversarial-review fixes, each switched back by its own diagnostic feature
// (`legacy_review_fixes` = all four; see engine/Cargo.toml).
/// The Plant's face debuff honours Pareidolia (blind.lua:630 -> card.lua:967).
pub(crate) const FIX_PLANT_PAREIDOLIA: bool =
    !cfg!(any(feature = "legacy_review_fixes", feature = "legacy_review_plant_pareidolia"));
/// `Blind:debuff_card` re-runs after a joker add / remove and a card base / ability change
/// (card.lua:143, :365, :561, :641, :698).
pub(crate) const FIX_DEBUFF_REFRESH: bool =
    !cfg!(any(feature = "legacy_review_fixes", feature = "legacy_review_debuff_refresh"));
/// A re-added (un-debuffed / copied) Turtle Bean restores its REMAINING bonus (card.lua:606).
pub(crate) const FIX_BEAN_READD: bool =
    !cfg!(any(feature = "legacy_review_fixes", feature = "legacy_review_bean"));
/// `set_ability` rebuilds `ability`: The Pillar's `played_this_ante` mark is dropped (card.lua:276-298).
pub(crate) const FIX_PLAYED_MARK: bool =
    !cfg!(any(feature = "legacy_review_fixes", feature = "legacy_review_played_mark"));

/// The hand size is the game's signed `real_card_limit`; a draw with `card_limit <= 0` and an
/// empty hand ends the run; the Manacle disable draws by the Lua's rule (the development log
/// 29.24). Switched back by `legacy_hand_size_fix` (the old behaviour: the stored value is
/// floored at 0 at every change and nothing ends the run).
pub(crate) const FIX_HAND_SIZE: bool = !cfg!(feature = "legacy_hand_size_fix");

/// DIAGNOSTIC (feature `pick_trace`): log that a joker-sweep fix changed
/// behaviour here (the golden-digest test prints it as a PICKTRACE line).
#[inline]
pub(crate) fn fix_trace(kind: &'static str) {
    #[cfg(feature = "pick_trace")]
    pick_trace::note(kind, true, &[]);
    #[cfg(not(feature = "pick_trace"))]
    let _ = kind;
}
