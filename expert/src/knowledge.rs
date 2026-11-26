//! Written Balatro knowledge: the part of joker / voucher / tag value that an
//! immediate-score calculation cannot see.
//!
//! The shop values a joker as
//!
//! `value = DollarPerLn * d(board value) + unseen(joker)`
//!
//! where `d(board value)` is what the engine computes (the weighted mean
//! ln-score of reference hands built from the public deck, with the best joker
//! order, with and without the joker), and `unseen` is this table: income,
//! growth that has not happened yet (a scaling joker starts at zero), and
//! utility the reference hands do not exercise (hand size, discards, saves,
//! free consumables). Everything in this file is a CLASS (a small integer), not
//! a magnitude: the magnitudes are the named parameters (`params.rs`), so
//! tuning moves classes, never individual jokers.
//!
//! Sources (generic web guides, read 2026-11; where they disagree the engine
//! decides and a unit test or the measured panel settles it):
//!  * games.gg "A New Player's Primer to Balatro" (economy guide): money is the
//!    engine of a run, keep a slot for a late xmult joker once the economy is
//!    stable; <https://games.gg/balatro/guides/balatro-economy-guide/>
//!  * Gold-stake guides (mancunion.com 2025-09 "a guide to gold stake balatro",
//!    switchbladegaming.com "balatro gold stake guide", digitaltrends.com):
//!    scaling xmult jokers (Constellation, Hologram, Vampire, Campfire) carry
//!    late antes, one chips + one or two mult + xmult template, xmult rightmost,
//!    rentals are the economy trap ($3 per round);
//!  * Tag guides (gameranx.com "Balatro every tag explained", steam discussions):
//!    Investment ($25 after the boss) and Economy are the tags worth a skip,
//!    skipping costs the shop that follows; the sources disagree on the Orbital
//!    size (3 vs 6 levels): the engine implements 3 (`Game::apply_immediate_tags`);
//!  * the engine itself: any joker whose key `Joker::by_key` does not implement
//!    is inert (a placeholder) and must not be bought.
//! The classes below are my reading of those sources and of the card texts, not
//! a measurement; `docs`/the failure digest are where wrong classes show up.

use balatro_engine::jokers::Joker;

/// Static class of a joker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JokerInfo {
    /// Dollars per round the joker earns (flat; dynamic ones are handled by
    /// [`econ_dynamic`]).
    pub econ: f32,
    /// Growth class 0..3: how much its score grows after it is bought.
    pub scale: u8,
    /// Utility class -3..3: hand size, discards, saves, free consumables,
    /// penalties (negative = destructive).
    pub util: i8,
    /// The joker is a copy joker (value depends on its neighbours).
    pub copier: bool,
}

/// Utility class of a joker that raises hand size (Juggler, Troubadour, Turtle
/// Bean): negative, because the env names only the first 8 hand slots.
pub const HAND_SIZE_UTIL: i8 = -1;

const fn ji(econ: f32, scale: u8, util: i8) -> JokerInfo {
    JokerInfo { econ, scale, util, copier: false }
}

/// Class of a joker by key (all 150 listed explicitly; unknown keys get the
/// neutral class).
pub fn joker_info(key: &str) -> JokerInfo {
    match key {
        // --- plain scoring jokers: the calculator sees all of their value ---
        "j_joker" | "j_greedy_joker" | "j_lusty_joker" | "j_wrathful_joker"
        | "j_gluttenous_joker" | "j_jolly" | "j_zany" | "j_mad" | "j_crazy" | "j_droll"
        | "j_sly" | "j_wily" | "j_clever" | "j_devious" | "j_crafty" | "j_half" | "j_stencil"
        | "j_mime" | "j_banner" | "j_mystic_summit" | "j_loyalty_card" | "j_misprint"
        | "j_dusk" | "j_raised_fist" | "j_fibonacci" | "j_steel_joker" | "j_scary_face"
        | "j_abstract" | "j_hack" | "j_pareidolia" | "j_gros_michel" | "j_even_steven"
        | "j_odd_todd" | "j_scholar" | "j_blackboard" | "j_ice_cream" | "j_blue_joker"
        | "j_cavendish" | "j_card_sharp" | "j_baron" | "j_photograph" | "j_erosion"
        | "j_stone" | "j_baseball" | "j_bull" | "j_popcorn" | "j_ancient" | "j_ramen"
        | "j_walkie_talkie" | "j_selzer" | "j_smiley" | "j_acrobat" | "j_sock_and_buskin"
        | "j_swashbuckler" | "j_throwback" | "j_hanging_chad" | "j_bloodstone"
        | "j_arrowhead" | "j_onyx_agate" | "j_flower_pot" | "j_idol" | "j_seeing_double"
        | "j_duo" | "j_trio" | "j_family" | "j_order" | "j_tribe" | "j_shoot_the_moon"
        | "j_drivers_license" | "j_bootstraps" | "j_triboulet" => {
            ji(0.0, 0, 0)
        }
        // --- economy (flat per-round income; see econ_dynamic for the rest) ---
        "j_golden" => ji(4.0, 0, 0),
        "j_delayed_grat" => ji(2.0, 0, 0),
        "j_business" => ji(1.5, 0, 0),
        "j_faceless" => ji(1.5, 0, 0),
        "j_todo_list" => ji(2.0, 0, 0),
        "j_reserved_parking" => ji(1.5, 0, 0),
        "j_mail" => ji(1.5, 0, 0),
        "j_rough_gem" => ji(1.5, 0, 0),
        "j_gift" => ji(2.0, 0, 1),
        "j_matador" => ji(1.0, 0, 0),
        "j_ticket" => ji(0.5, 0, 0),
        "j_midas_mask" => ji(1.0, 0, 1),
        "j_trading" => ji(1.5, 0, 0),
        // dynamic economy (econ_dynamic): value comes from the state
        "j_cloud_9" | "j_to_the_moon" | "j_satellite" | "j_rocket" | "j_egg" => ji(0.0, 0, 0),
        // --- scaling: starts at zero, grows with play ---
        "j_constellation" | "j_caino" => ji(0.0, 3, 0),
        "j_green_joker" | "j_hologram" | "j_vampire" | "j_hiker" | "j_trousers"
        | "j_obelisk" | "j_wee" | "j_space" | "j_burnt" | "j_campfire" | "j_invisible" => {
            ji(0.0, 2, 0)
        }
        "j_supernova" | "j_ride_the_bus" | "j_runner" | "j_square" | "j_red_card"
        | "j_lucky_cat" | "j_glass" | "j_flash" | "j_castle" | "j_hit_the_road" | "j_yorick"
        | "j_fortune_teller" | "j_dna" => ji(0.0, 1, 0),
        // --- utility ---
        // Hand size above 8 is a handicap in this env, not a gain: plays and
        // discards can only name the first 8 slots (the hand is sorted high to
        // low), so the tactician's lines that use a 9th card cannot be played
        // (the play falls back to the best nameable preview, a discard of the
        // low card is trimmed and the card stays stuck). See [`voucher_tier`]:
        // Paint Brush took the slot-cap fallbacks from 637 to 6008 per 2000 games.
        "j_juggler" | "j_troubadour" | "j_turtle_bean" => ji(0.0, 0, HAND_SIZE_UTIL),
        "j_chicot" | "j_perkeo" | "j_mr_bones" => ji(0.0, 0, 3),
        "j_drunkard" | "j_splash" | "j_luchador" | "j_diet_cola"
        | "j_brainstorm" | "j_blueprint" | "j_cartomancer" | "j_astronomer" | "j_credit_card" => {
            JokerInfo { econ: 0.0, scale: 0, util: 2, copier: matches!(key, "j_brainstorm" | "j_blueprint") }
        }
        "j_four_fingers" | "j_shortcut" | "j_smeared" | "j_marble" | "j_8_ball"
        | "j_sixth_sense" | "j_superposition" | "j_seance" | "j_riff_raff" | "j_vagabond"
        | "j_hallucination" | "j_certificate" | "j_chaos" | "j_oops" | "j_burglar"
        | "j_ring_master" => ji(0.0, 0, 1),
        // --- risky or harmful for a bot that does not manage them ---
        "j_ceremonial" | "j_madness" => ji(0.0, 0, -3),
        "j_stuntman" => ji(0.0, 0, -2),
        "j_merry_andy" => ji(0.0, 0, -1),
        _ => ji(0.0, 0, 0),
    }
}

/// How a joker scores: 2 = multiplies the mult (xmult, fixed or conditional),
/// 1 = adds flat chips / mult, 0 = neither (economy, utility, copiers, scaling
/// cards whose class already carries their future). The guides' rule (one
/// chips + one or two mult + xmult; "flat mult wins ante 1-3, xmult wins ante
/// 8") and the ESP's own TUNE boards agree: on 2000 games, flat +mult jokers
/// held at the end win 3-11% (Lusty, Zany, Wily, Walkie Talkie, Wrathful, Joker,
/// Sly, Even Steven), xmult ones 38-69% (Cavendish, Blackboard, Baseball, Card
/// Sharp, Blueprint, Duo). The calculator sees the ln-gain of either NOW; it
/// cannot see that the requirement grows ~x2.5 an ante while a flat +4 mult
/// shrinks in ln terms as the board grows and an x1.5 does not.
pub fn score_kind(key: &str) -> u8 {
    match key {
        "j_cavendish" | "j_card_sharp" | "j_blackboard" | "j_baseball" | "j_duo" | "j_trio"
        | "j_family" | "j_order" | "j_tribe" | "j_ancient" | "j_acrobat" | "j_seeing_double"
        | "j_flower_pot" | "j_idol" | "j_photograph" | "j_bloodstone" | "j_triboulet"
        | "j_drivers_license" | "j_loyalty_card" | "j_ramen" | "j_throwback" | "j_steel_joker"
        | "j_baron" => 2,
        "j_joker" | "j_greedy_joker" | "j_lusty_joker" | "j_wrathful_joker" | "j_gluttenous_joker"
        | "j_jolly" | "j_zany" | "j_mad" | "j_crazy" | "j_droll" | "j_sly" | "j_wily" | "j_clever"
        | "j_devious" | "j_crafty" | "j_half" | "j_mystic_summit" | "j_misprint" | "j_raised_fist"
        | "j_fibonacci" | "j_scary_face" | "j_abstract" | "j_even_steven" | "j_odd_todd"
        | "j_scholar" | "j_smiley" | "j_walkie_talkie" | "j_gros_michel" | "j_popcorn"
        | "j_ice_cream" | "j_blue_joker" | "j_banner" | "j_bull" | "j_arrowhead" | "j_onyx_agate"
        | "j_swashbuckler" | "j_stone" | "j_erosion" | "j_shoot_the_moon" => 1,
        _ => 0,
    }
}

/// Expected life in rounds of a joker that decays or destroys itself, from its
/// card text (a fresh copy; about 3.5 hands played and 8 cards discarded per
/// round): Ice Cream -5 chips per hand from 100 (20 hands), Popcorn -4 mult per
/// round from 20, Seltzer 10 hands, Ramen -0.01 xmult per discarded card from
/// x2 (100 cards), Gros Michel a 1-in-6 extinction roll per round. The
/// calculator prices these at their current strength as if it lasted the whole
/// run; a human counts only the rounds they will still be there. `None` = lasts.
pub fn decay_life(key: &str) -> Option<f64> {
    match key {
        "j_ice_cream" => Some(6.0),
        "j_popcorn" => Some(5.0),
        "j_selzer" => Some(3.0),
        "j_ramen" => Some(12.0),
        "j_gros_michel" => Some(6.0),
        _ => None,
    }
}

/// Jokers whose calculator value is read in a shop state that flatters them:
/// the macro objective scores a neutral round with every discard still in hand
/// (Banner: +30 chips per discard left, but the tactician spends discards
/// before most plays) and the full deck in the draw pile (Blue Joker: +2 chips
/// per card left in the deck, about 35 on an average play, not 52).
pub fn shop_state_flattered(key: &str) -> bool {
    matches!(key, "j_banner" | "j_blue_joker")
}

/// Is the joker inert in the engine (no implementation: it only occupies a
/// slot)? Such cards must never be bought.
pub fn is_inert(key: &str) -> bool {
    Joker::by_key(key).is_none()
}

/// Dynamic per-round income of the jokers whose payout depends on the state.
pub fn econ_dynamic(key: &str, deck_nines: usize, dollars: f64, interest_cap: f64, planets_used: usize,
                    bosses_beaten: i32) -> f64 {
    match key {
        // $1 per 9 in the full deck at round end.
        "j_cloud_9" => deck_nines as f64,
        // +$1 per $5 held, on top of interest, to the same cap.
        "j_to_the_moon" => (dollars.clamp(0.0, interest_cap) / 5.0).floor(),
        // +$1 per distinct planet used so far.
        "j_satellite" => planets_used as f64,
        // $1, +$2 after each boss: pays 1 + 2*bosses.
        "j_rocket" => 1.0 + 2.0 * bosses_beaten.max(0) as f64,
        // Sells for +$3 more every round.
        "j_egg" => 3.0,
        _ => 0.0,
    }
}

/// Voucher class 0 (best) .. 3 (worst), by key.
pub fn voucher_tier(key: &str) -> u8 {
    match key {
        // +1 joker slot, +hands per round, +hand size, -1 ante: the strongest effects
        "v_antimatter" | "v_grabber" | "v_nacho_tong" | "v_hieroglyph" | "v_petroglyph" => 0,
        // more cards to find the build, more discards, cheaper shop
        "v_overstock_norm" | "v_overstock_plus" | "v_wasteful" | "v_recyclomancy" | "v_hone"
        | "v_glow_up" | "v_clearance_sale" | "v_liquidation" | "v_reroll_surplus"
        | "v_reroll_glut" | "v_crystal_ball" | "v_planet_merchant" | "v_planet_tycoon"
        | "v_seed_money" | "v_money_tree" => 1,
        "v_telescope" | "v_observatory" | "v_tarot_merchant" | "v_tarot_tycoon"
        | "v_omen_globe" | "v_directors_cut" | "v_retcon" | "v_magic_trick" | "v_illusion" => 2,
        // +1 hand size: a handicap in this env (8 nameable slots, see the hand-size
        // jokers in `joker_info`). Measured on TUNE-2000 with tier-1 vouchers at $14:
        // games holding Paint Brush won 9.1 points less than the same seeds without
        // it, and slot-cap fallbacks rose from 637 to 6008.
        "v_paint_brush" | "v_palette" => 3,
        _ => 3,
    }
}

/// Does the engine apply the effect of skip tag `key`? Since the tag wave the
/// engine models all 24 tags, and the env's skip mask follows the engine's own
/// predicate; this IS that predicate (never a copy of its list, so the ESP
/// cannot drift from the engine again).
pub fn tag_modeled(key: &str) -> bool {
    balatro_engine::game::tag_is_modeled(key)
}

/// Booster pack kind from its key ("p_buffoon_mega_1" -> ("Buffoon", mega)).
pub fn pack_kind(key: &str) -> (&'static str, f32) {
    let kind = if key.contains("arcana") {
        "Arcana"
    } else if key.contains("celestial") {
        "Celestial"
    } else if key.contains("spectral") {
        "Spectral"
    } else if key.contains("standard") {
        "Standard"
    } else {
        "Buffoon"
    };
    let size = if key.contains("mega") {
        2.0
    } else if key.contains("jumbo") {
        1.5
    } else {
        1.0
    };
    (kind, size)
}

/// The chip-requirement multiplier printed on a blind (Wall 4, Violet Vessel 6,
/// Needle 1, the rest 2): the game's own blind table.
pub fn boss_mult(key: &str) -> f64 {
    balatro_engine::content::BLINDS.iter().find(|b| b.key == key).map(|b| b.mult).unwrap_or(2.0)
}

/// How a boss changes what a board can do in the round it is played: `(hands,
/// hit)` = the hands the boss leaves (`None` = the usual count) and the factor
/// on the share of hands that land a typical clean play. The chip requirement
/// multiplier (Wall x4, Violet Vessel x6, Needle x1) is NOT here: the engine's
/// `blind_requirements` already carries it. The factors are my reading of the
/// boss texts (written knowledge, not measured): a boss that removes a resource
/// the typical play relies on (discards, hand types, a suit or the faces,
/// half the base score) is worth well under 1, one that only costs money or
/// information is near 1. The Needle leaves ONE hand, so every build is
/// four times less adequate against it than its four-hand average says.
pub fn boss_pace(key: &str) -> (Option<u32>, f64) {
    match key {
        "bl_needle" => (Some(1), 1.0),
        "bl_flint" => (None, 0.5),
        "bl_water" => (None, 0.7),
        "bl_eye" => (None, 0.65),
        "bl_mouth" => (None, 0.8),
        "bl_psychic" | "bl_arm" => (None, 0.85),
        "bl_club" | "bl_goad" | "bl_window" | "bl_head" | "bl_plant" => (None, 0.8),
        "bl_final_leaf" => (None, 0.5),
        "bl_final_acorn" | "bl_final_heart" => (None, 0.85),
        "bl_manacle" | "bl_hook" | "bl_house" | "bl_wheel" | "bl_fish" | "bl_pillar" | "bl_mark"
        | "bl_final_bell" => (None, 0.9),
        _ => (None, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_engine::content::JOKERS;

    #[test]
    fn every_joker_has_a_class_and_inert_ones_are_known() {
        let mut inert = Vec::new();
        for c in JOKERS {
            let _ = joker_info(c.key);
            if is_inert(c.key) {
                inert.push(c.key);
            }
        }
        // The engine implements (nearly) all 150; anything inert must be an
        // explicit, reviewed list so a regression is visible.
        assert!(inert.len() <= 5, "unexpectedly many inert jokers: {inert:?}");
    }

    #[test]
    fn danger_jokers_are_negative_and_legendaries_positive() {
        assert!(joker_info("j_ceremonial").util < 0);
        assert!(joker_info("j_madness").util < 0);
        assert!(joker_info("j_chicot").util > 0);
        assert!(joker_info("j_golden").econ >= 4.0);
        assert_eq!(joker_info("j_constellation").scale, 3);
    }

    #[test]
    fn modeled_tags_match_the_env_mask() {
        assert!(tag_modeled("tag_economy") && tag_modeled("tag_investment"));
        assert!(tag_modeled("tag_negative") && tag_modeled("tag_voucher"));
        assert!(!tag_modeled("tag_not_in_the_engine"));
    }

    #[test]
    fn vouchers_rank_hands_above_planets() {
        assert!(voucher_tier("v_grabber") < voucher_tier("v_telescope"));
        assert_eq!(voucher_tier("v_blank"), 3);
    }
}
