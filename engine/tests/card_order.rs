//! The card-order solver against brute force (see `card_order_common`).

mod card_order_common;
use balatro_engine::card::{Card, Enhancement, Suit};
use balatro_engine::card_order::CardOrder;
use balatro_engine::deck::{rank_from_letter, suit_from_letter};
use balatro_engine::game::Game;
use balatro_engine::preview::Subset;
use card_order_common::*;

#[test]
fn solver_matches_brute_force_on_random_boards() {
    let (boards, sensitive, misses, one_eval, ties, mean_evals) = run_boards(6000, 0x5EED_C0DE, false);
    eprintln!(
        "card order solver vs brute force: {boards} boards, {sensitive} order-sensitive, {misses} misses, \
         {one_eval} solved with one evaluation, {ties} tie violations, {mean_evals:.2} evaluations per board"
    );
    assert_eq!(misses, 0, "the solver missed the optimum on {misses} boards");
    assert_eq!(ties, 0, "the solver changed an order that was already optimal");
    // teeth: the boards must contain many where order changes the objective
    assert!(sensitive >= 400, "only {sensitive} order-sensitive boards: the test has no teeth");
    // and many that are insensitive and cheap
    assert!(one_eval >= boards / 2, "only {one_eval} one-evaluation boards");
}

/// Rich get Richer: the cap on every chip write commutes with the arrangement (chip additions are non-negative), so the
/// solver's order-insensitive shortcut stays valid; against brute force over every arrangement, on boards whose money is
/// small enough for the cap to bite.
#[test]
fn solver_matches_brute_force_under_the_dollar_cap() {
    let ((boards, sensitive, misses, _one, ties, _m), _f) = run_boards_in(3000, 0xCA9_5EED, false, true);
    eprintln!("dollar cap: {boards} boards, {sensitive} order-sensitive, {misses} misses, {ties} tie violations");
    assert_eq!(misses, 0, "the solver missed the optimum on {misses} capped boards");
    assert_eq!(ties, 0);
    assert!(sensitive >= 150, "only {sensitive} order-sensitive capped boards: the test has no teeth");
}

#[test]
fn solver_matches_brute_force_second_seed() {
    let (boards, sensitive, misses, _one, ties, _m) = run_boards(6000, 0xBAD5_EED5, false);
    eprintln!("second seed: {boards} boards, {sensitive} sensitive, {misses} misses");
    assert_eq!(misses, 0);
    assert_eq!(ties, 0);
    assert!(sensitive >= 400);
}

/// The leak-free rule: with face-down cards on the board, the solver's arrangement
/// must not depend on which cards they are. Replace every face-down card by another
/// random card and the arrangement (as a permutation of slots) must not change.
#[test]
fn face_down_cards_do_not_steer_the_order() {
    let mut r = Rng(0xFACE_D0D0);
    let mut checked = 0usize;
    let mut i = 0usize;
    while checked < 400 {
        i += 1;
        let Some(b) = random_board(&mut r, i, true) else { continue };
        if !b.g.hand.iter().any(|c| c.face_down) {
            continue;
        }
        // a play containing a face-down card keeps its played order by design
        let Some(sol) = b.g.best_card_order(&b.pos) else { continue };
        let mut g2 = b.g.clone();
        for (k, c) in g2.hand.iter_mut().enumerate() {
            if c.face_down {
                let mut nc = random_card(&mut r, 100 + k);
                nc.face_down = true;
                nc.unique_val = c.unique_val;
                nc.sort_id = c.sort_id;
                *c = nc;
            }
        }
        let sol2 = g2.best_card_order(&b.pos).unwrap();
        assert_eq!(sol.order, sol2.order, "board {i}: a hidden card changed the arrangement");
        // the face-down held cards keep their slots: they are not in the held order
        let fd_held: Vec<usize> = (0..b.g.hand.len())
            .filter(|s| b.g.hand[*s].face_down && !b.pos.contains(s))
            .collect();
        assert!(sol.order.held.iter().all(|h| !fd_held.contains(h)));
        checked += 1;
    }
}

/// A single board, spelled out: Photograph + Hanging Chad + Raised Fist hands.
#[test]
fn solver_places_hanging_chad_and_photograph() {
    let mut g = Game::new_run_deck_staked("COHC", None, unlocked(), 1, 0);
    g.joker_slots = 8;
    g.select_blind();
    g.debug_add_joker("j_hanging_chad", None);
    g.debug_add_joker("j_photograph", None);
    let mk = |rank: char, suit: char, enh: Enhancement, i: usize| {
        let mut c = Card::new(rank_from_letter(rank), suit_from_letter(suit));
        c.enhancement = enh;
        c.unique_val = 1.0 - (i as f64 + 1.0) / 1603301.0;
        c.sort_id = 7000 + i as u64;
        c
    };
    // T J Q K A straight: J is Glass (x2), K a Mult card; the 10 sits first.
    g.hand = vec![
        mk('T', 'H', Enhancement::None, 0),
        mk('J', 'S', Enhancement::Glass, 1),
        mk('Q', 'D', Enhancement::None, 2),
        mk('K', 'C', Enhancement::Mult, 3),
        mk('A', 'H', Enhancement::Bonus, 4),
        mk('2', 'H', Enhancement::None, 5),
    ];
    g.blind.as_mut().unwrap().chips = 1e9;
    let pos = vec![0, 1, 2, 3, 4];
    let sol = g.best_card_order(&pos).unwrap();
    assert!(sol.changed, "{:?}", sol.order);
    assert!(sol.preview.score > sol.baseline.score, "{} !> {}", sol.preview.score, sol.baseline.score);
    // brute force agrees
    let (bf, tried) = brute(&g, &pos);
    assert_eq!(tried, 120);
    assert_eq!(bf.score, sol.preview.score);
    // seat it and play it: the real score is the previewed one (no luck on the board)
    let mut g2 = g.clone();
    assert!(g2.apply_card_order(&pos, &sol.order));
    let r = g2.play(pos.clone());
    assert_eq!(r.score, sol.preview.score);
    let mut g3 = g.clone();
    let r3 = g3.play(pos);
    assert_eq!(r3.score, sol.baseline.score);
}

/// Death: the arrangement decides which card is copied; `arrange_death_targets`
/// is the drag that makes the chosen card the right one.
#[test]
fn death_direction_follows_the_arrangement() {
    let mut g = Game::new_run_deck_staked("CODEATH", None, unlocked(), 1, 0);
    g.select_blind();
    let mk = |rank: char, suit: char, enh: Enhancement, i: usize| {
        let mut c = Card::new(rank_from_letter(rank), suit_from_letter(suit));
        c.enhancement = enh;
        c.unique_val = 1.0 - (i as f64 + 1.0) / 1603301.0;
        c.sort_id = 8000 + i as u64;
        c
    };
    g.hand = vec![
        mk('A', 'S', Enhancement::Steel, 0),
        mk('K', 'H', Enhancement::None, 1),
        mk('5', 'D', Enhancement::Glass, 2),
    ];
    // copy the ACE (left) onto the 5 (right): the Ace must be dragged right of it.
    assert!(g.arrange_death_targets(2, 0));
    assert_eq!(g.hand[2].id, 14, "the Ace now sits at the right-hand target slot");
    g.debug_add_consumable("c_death");
    assert!(g.use_consumable(0, vec![0, 2]));
    // the card at the left slot became the Ace (copied from the rightmost = the Ace)
    assert_eq!(g.hand[0].id, 14);
    assert_eq!(g.hand[2].id, 14);
    assert_eq!(g.hand[0].enhancement, Enhancement::Steel);
    assert_eq!(g.hand[0].suit, Suit::Spades);
}

#[test]
fn rearrange_rules() {
    let mut g = Game::new_run_deck_staked("COREARR", None, unlocked(), 1, 0);
    // blind select: no hand on the table
    assert!(!g.can_rearrange_hand());
    g.select_blind();
    assert!(g.can_rearrange_hand());
    let n = g.hand.len();
    let ids: Vec<u64> = g.hand.iter().map(|c| c.sort_id).collect();
    // not a permutation
    assert!(!g.rearrange_hand(&vec![0; n]));
    assert!(!g.rearrange_hand(&(0..n - 1).collect::<Vec<_>>()));
    assert_eq!(g.hand.iter().map(|c| c.sort_id).collect::<Vec<_>>(), ids);
    // reverse, then drag one card
    let rev: Vec<usize> = (0..n).rev().collect();
    assert!(g.rearrange_hand(&rev));
    let mut want = ids.clone();
    want.reverse();
    assert_eq!(g.hand.iter().map(|c| c.sort_id).collect::<Vec<_>>(), want);
    assert!(g.move_hand_card(0, 3));
    let c0 = want.remove(0);
    want.insert(3, c0);
    assert_eq!(g.hand.iter().map(|c| c.sort_id).collect::<Vec<_>>(), want);
    // a play re-sorts nothing by itself, but the DRAW after it does: the arrangement
    // is gone once new cards arrive
    let pos = vec![0usize, 1];
    let before: Vec<u64> = g.hand.iter().map(|c| c.sort_id).collect();
    g.blind.as_mut().unwrap().chips = 1e12;
    g.play(pos);
    let after: Vec<f64> = g.hand.iter().map(|c| c.get_nominal()).collect();
    assert!(after.windows(2).all(|w| w[0] > w[1]), "hand is sorted again after the draw");
    assert_ne!(before, g.hand.iter().map(|c| c.sort_id).collect::<Vec<_>>());
    // an order that is a permutation of the play but moves the held cards is seatable
    let subset = Subset::from_positions(&[1, 3]).unwrap();
    let ord = CardOrder { played: vec![3, 1], held: vec![0, 2, 4, 5, 6, 7].into_iter().rev().collect() };
    assert!(g.card_order_permutation(&subset.to_vec(), &ord).is_some());
    let bad = CardOrder { played: vec![3, 3], held: vec![] };
    assert!(g.card_order_permutation(&subset.to_vec(), &bad).is_none());
}


