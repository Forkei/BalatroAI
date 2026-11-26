//! Regression guards for the engine-vs-Lua deviations the descriptor probes
//! exposed (docs/DESCRIPTORS.md section 6). They were pinned here while the
//! engine was wrong (each test asserted today's wrong behaviour); the joker
//! branch sweep fixed every one of them, so each test now asserts the Lua's
//! value. The broad proof (150 jokers x 9 programs against the real game) is
//! tests/joker_branch_parity.rs; these are the minimal reproductions.

use balatro_engine::card::{Card, Suit};
use balatro_engine::game::{BlindState, Game};

fn started(seed: &str) -> Game {
    let mut g = Game::new_run(seed);
    g.select_blind();
    g
}

fn boss_game(seed: &str, boss: &str) -> Game {
    let mut g = Game::new_run_forced_boss(seed, Some(boss));
    g.blind_states = [BlindState::Defeated, BlindState::Defeated, BlindState::Upcoming];
    g.boss = boss.into();
    g
}

/// card.lua:4046 - Bootstraps: +2 mult per $5 owned. $40 -> +16 mult.
#[test]
fn bootstraps_scores() {
    let mut with = started("DEV1");
    with.debug_add_joker("j_bootstraps", None);
    with.dollars = 40.0;
    let mut without = started("DEV1");
    without.dollars = 40.0;
    let a = with.play(vec![0, 1]);
    let b = without.play(vec![0, 1]);
    assert_eq!(a.mult, b.mult + 16.0, "Lua: +2 mult per $5 held");
}

/// card.lua:2736 / :3719 - Matador: +$8 when the boss blind ability triggers
/// (here a hand rejected by The Psychic).
#[test]
fn matador_pays_when_the_boss_triggers() {
    let mut g = boss_game("DEV2", "bl_psychic");
    g.select_blind();
    g.debug_add_joker("j_matador", None);
    g.blind.as_mut().unwrap().chips = 1.0e9;
    let d0 = g.dollars;
    let r = g.play(vec![0]);
    assert!(r.debuffed_hand, "the Psychic must reject a 1-card hand");
    assert_eq!(g.dollars, d0 + 8.0, "Lua: +$8 from the debuffed_hand context");
    // a 5-card hand is allowed: the boss did not trigger, nothing is paid
    let d1 = g.dollars;
    let r = g.play(vec![0, 1, 2, 3, 4]);
    assert!(!r.debuffed_hand);
    assert_eq!(g.dollars, d1);
}

/// card.lua:1368-1371 -> :2673 - destroying a face card with The Hanged Man
/// dispatches remove_playing_cards; Caino gains +1 x_mult per face card.
#[test]
fn caino_reacts_to_consumable_destruction() {
    let mut g = started("DEV3");
    g.debug_add_joker("j_caino", None);
    let mut k = Card::new(13, Suit::Spades);
    k.sort_id = 900_001;
    let mut x = Card::new(7, Suit::Hearts);
    x.sort_id = 900_002;
    g.hand = vec![k, x];
    g.debug_add_consumable("c_hanged_man");
    assert!(g.use_consumable(0, vec![0]));
    assert_eq!(g.hand.len(), 1, "the King was destroyed");
    assert_eq!(g.jokers[0].x_mult, 2.0, "Lua: caino_xmult 1 + 1 face card");
}

/// blind.lua:608 - The Wheel flips a card when `random < probabilities.normal / 7`.
/// With the gate wide open (Oops! stacked) the Lua flips every drawn card.
#[test]
fn the_wheel_honours_probabilities_normal() {
    let mut flipped = 0usize;
    let mut drawn = 0usize;
    for i in 0..8 {
        let mut g = boss_game(&format!("DEVW{i}"), "bl_wheel");
        g.prob_normal = 1.0e9;
        g.select_blind();
        flipped += g.hand.iter().filter(|c| c.face_down).count();
        drawn += g.hand.len();
    }
    assert_eq!(flipped, drawn, "every card is face down when the roll cannot fail");
}

/// card.lua:3713 (joker_main) - Stuntman gives +250 chips on every scored hand
/// (config extra.chip_mod = 250, game.lua:512) besides -2 hand size. Fixed in
/// the skip-tag review pass.
#[test]
fn stuntman_gives_chips() {
    let mut with = started("DEV5");
    with.debug_add_joker("j_stuntman", None);
    let mut without = started("DEV5");
    let a = with.play(vec![0, 1]);
    let b = without.play(vec![0, 1]);
    assert_eq!(a.chips, b.chips + 250.0, "Stuntman must add +250 chips (Lua card.lua:3713)");
}
