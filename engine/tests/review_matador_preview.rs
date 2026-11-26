//! Adversarial review of the joker-branch sweep fixes inside the exact score preview.
//!
//! `preview_parity.rs` injects random jokers; Matador / Bull / Bootstraps / dollar payers
//! meet a rejecting boss only by chance there. This test builds the boards the fixes are
//! about (Matador, Bull, Bootstraps, in-play payers, Blueprint / Brainstorm copies, two
//! Stencils, a Negative joker) under EVERY boss blind at several money levels, and requires
//! the exact preview of a third of the selections to be bit-equal to a real `Game::play`
//! on a clone (hand, chips, mult, score, dollars, rejected flag, Ox flag).

use balatro_engine::content;
use balatro_engine::game::{BlindKind, BlindState, Game, State};
use balatro_engine::item_gen::Edition;
use balatro_engine::preview::{PreviewMode, SUBSETS};
use std::collections::HashSet;

fn all_unlocked() -> HashSet<String> {
    let mut s = HashSet::new();
    for table in [
        content::JOKERS,
        content::TAROTS,
        content::PLANETS,
        content::SPECTRALS,
        content::VOUCHERS,
        content::BACKS,
    ] {
        for c in table {
            s.insert(c.key.to_string());
        }
    }
    s
}

const BOARDS: &[&[&str]] = &[
    &["j_matador", "j_bull", "j_bootstraps", "j_business"],
    &["j_bull", "j_bootstraps", "j_matador", "j_ticket", "j_rough_gem"],
    &["j_blueprint", "j_matador", "j_bootstraps", "j_bull"],
    &["j_matador", "j_brainstorm", "j_bull", "j_reserved_parking", "j_bootstraps"],
    &["j_stencil", "j_stencil", "j_matador", "j_bull"],
    &["j_sock_and_buskin", "j_business", "j_hanging_chad", "j_bull", "j_bootstraps", "j_matador"],
];

#[test]
fn matador_bull_bootstraps_preview_equals_real_play_under_every_boss() {
    let bosses: Vec<&str> = content::BLINDS.iter().filter(|b| b.boss).map(|b| b.key).collect();
    let mut checked = 0usize;
    let mut rejected = 0usize;
    let mut rejected_paid = 0usize;
    for (bi, board) in BOARDS.iter().enumerate() {
        for (ki, boss) in bosses.iter().enumerate() {
            for (mi, money) in [0.0_f64, 7.0, 23.0, 120.0].iter().enumerate() {
                let seed = format!("RVP{bi}{ki:02}{mi}");
                let mut g = Game::new_run_deck_staked(&seed, None, all_unlocked(), 1, 0);
                g.blind_on_deck = BlindKind::Boss;
                g.blind_states = [BlindState::Defeated, BlindState::Defeated, BlindState::Select];
                g.boss = boss.to_string();
                for (n, k) in board.iter().enumerate() {
                    let ed = if n == 1 && bi == 4 { Some(Edition::Negative) } else { None };
                    g.debug_add_joker(k, ed);
                }
                g.select_blind();
                assert_eq!(g.state, State::SelectingHand);
                assert!(g.blind.as_ref().unwrap().boss.is_some(), "not a boss blind");
                g.dollars = *money;
                if mi % 2 == 1 {
                    // warm-up play so Eye / Mouth / Arm / Ox have state to react to; keep the
                    // old levels of the hand (Arm needs level > 1): level Pair up first.
                    for h in balatro_engine::hand_eval::HAND_TYPES.iter() {
                        g.levels.level_up(*h, 2);
                    }
                    let first = g.preview_subsets().iter().position(|r| r.valid).unwrap();
                    g.play(SUBSETS[first].to_vec());
                    if g.state != State::SelectingHand {
                        continue;
                    }
                }
                let batch = g.preview_subsets();
                for (ci, row) in batch.iter().enumerate() {
                    if !row.valid || ci % 3 != (ki + mi) % 3 {
                        continue;
                    }
                    let pos = SUBSETS[ci].to_vec();
                    let ex = g.preview_play(&pos, PreviewMode::Exact);
                    let mut real_game = g.clone();
                    let real = real_game.play(pos.clone());
                    let ctx = format!("board {bi} boss {boss} money {money} pos {pos:?} hand {}", real.hand.name());
                    assert!(ex.valid, "{ctx}");
                    assert_eq!(ex.hand, real.hand, "{ctx}: hand");
                    assert_eq!(ex.chips.to_bits(), real.chips.to_bits(), "{ctx}: chips {} vs {}", ex.chips, real.chips);
                    assert_eq!(ex.mult.to_bits(), real.mult.to_bits(), "{ctx}: mult {} vs {}", ex.mult, real.mult);
                    assert_eq!(ex.score.to_bits(), real.score.to_bits(), "{ctx}: score");
                    assert_eq!(ex.dollars.to_bits(), real.dollars.to_bits(), "{ctx}: dollars {} vs {}", ex.dollars, real.dollars);
                    assert_eq!(ex.debuffed_hand, real.debuffed_hand, "{ctx}: rejected");
                    assert_eq!(ex.ox_zeroes_dollars, real.ox_triggered, "{ctx}: ox");
                    checked += 1;
                    if real.debuffed_hand {
                        rejected += 1;
                    }
                    if board.contains(&"j_matador") && real.dollars >= 8.0 {
                        rejected_paid += 1;
                    }
                }
            }
        }
    }
    eprintln!("checked {checked} plays, {rejected} rejected by the boss, {rejected_paid} plays paying >= $8 on Matador boards");
    assert!(checked > 500, "scenario matrix collapsed: {checked}");
    assert!(rejected_paid > 0, "no play paid Matador: the test lost its point");
}
