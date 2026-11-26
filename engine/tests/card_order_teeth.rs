//! Teeth for the card-order solver itself. Own test binary: the ablation switch is a
//! process-wide atomic and must not leak into the other card-order tests.

mod card_order_common;
use balatro_engine::preview::PreviewMode;
use card_order_common::*;

/// With a part of the solver switched off, the same brute-force comparison must find
/// misses, and the feature counts show the boards that exercise each special case
/// (Hanging Chad, Photograph, Raised Fist ties, held-only and played-only gains).
#[test]
fn ablated_solver_is_caught_by_brute_force() {
    let ((boards, sensitive, misses, ..), feats) = run_boards_f(6000, 0x5EED_C0DE, false);
    assert_eq!(misses, 0);
    eprintln!("features among {sensitive}/{boards} sensitive boards: {feats:?}");
    assert!(feats.hc >= 40, "{feats:?}");
    assert!(feats.photo >= 40, "{feats:?}");
    assert!(feats.rf >= 15, "{feats:?}");
    assert!(feats.held_only >= 15, "{feats:?}");
    assert!(feats.played_only >= 200, "{feats:?}");
    for (bit, name) in [
        (1u8, "hanging chad"),
        (2, "photograph"),
        (4, "raised fist"),
        (8, "held search"),
        (16, "played sort"),
    ] {
        balatro_engine::card_order::set_solver_ablation(bit);
        let m = misses_of(3000, 0x5EED_C0DE);
        balatro_engine::card_order::set_solver_ablation(0);
        eprintln!("ablation {name}: {m} misses of 3000 boards");
        assert!(m > 0, "switching off {name} was not noticed");
    }
}

/// Boards the solver gets wrong (against brute force), without the per-board
/// consistency assertions an ablated solver is allowed to break.
fn misses_of(count: usize, seed: u64) -> usize {
    let mut r = Rng(seed);
    let (mut boards, mut misses) = (0usize, 0usize);
    let mut i = 0usize;
    while boards < count {
        i += 1;
        let Some(b) = random_board(&mut r, i, false) else { continue };
        let Some(sol) = b.g.best_card_order(&b.pos) else { continue };
        let (bf, _) = brute(&b.g, &b.pos);
        boards += 1;
        let mut g2 = b.g.clone();
        assert!(g2.apply_card_order(&b.pos, &sol.order));
        let seated = g2.preview_play(&b.pos, PreviewMode::LuckFree);
        if !same_objective(&seated, &bf) {
            misses += 1;
        }
    }
    misses
}
