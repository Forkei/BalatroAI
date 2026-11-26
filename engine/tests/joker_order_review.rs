//! Regression tests for the review of `joker_order`:
//!
//! * the per-play / per-hand searches may not read face-down cards (hidden
//!   information: the order is visible on the board),
//! * the macro covers round-state-gated jokers (Acrobat, Dusk, Mystic
//!   Summit, Card Sharp, Loyalty Card) and the hybrid trigger knows them,
//! * the hill-climb's greedy seed is live (`Val::NEG` loses to everything),
//! * the per-hand search sees plays beyond the 8 static hand slots.

use balatro_engine::card::Suit;
use balatro_engine::content;
use balatro_engine::game::{Game, State};
use balatro_engine::joker_order::OrderEval;
use std::collections::HashSet;

fn unlocked() -> HashSet<String> {
    content::JOKERS.iter().map(|j| j.key.to_string()).collect()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn board(seed: &str, keys: &[&str]) -> Game {
    let mut g = Game::new_run_deck_staked(seed, None, unlocked(), 1, 0);
    g.joker_slots = keys.len() as i64 + 1;
    g.select_blind();
    assert_eq!(g.state, State::SelectingHand);
    for k in keys {
        g.debug_add_joker(k, None);
    }
    g
}

const SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];

/// Order searches must be identical in two worlds that differ only in the
/// identity of face-down cards.
#[test]
fn face_down_card_identity_cannot_change_the_chosen_order() {
    let keys = ["j_blueprint", "j_cavendish", "j_photograph", "j_joker", "j_baron", "j_raised_fist"];
    let mut r = Rng(0xFACE_D0D0_1234_5678);
    let (mut pairs, mut oracle_differs) = (0usize, 0usize);
    for i in 0..120u64 {
        let base = board(&format!("JORFD{i:04}"), &keys);
        // Slot 0 (playable) and slot 6 (usually held) are hidden.
        let hide = [0usize, 6];
        let mut a = base.clone();
        let mut b = base.clone();
        for &h in &hide {
            for w in [&mut a, &mut b] {
                w.hand[h].face_down = true;
                let id = 2 + r.below(13) as i32;
                w.hand[h].id = id;
                w.hand[h].suit = SUITS[r.below(4)];
            }
        }
        pairs += 1;
        let (ca, cb) = (a.best_joker_order_for_hand().unwrap(), b.best_joker_order_for_hand().unwrap());
        assert_eq!(ca.order, cb.order, "per-hand order leaked a face-down card (seed {i})");
        assert_eq!(ca.play, cb.play);
        assert_eq!(ca.value.to_bits(), cb.value.to_bits());
        assert_eq!(ca.baseline.to_bits(), cb.baseline.to_bits());
        let hidden_slots = ca.play.as_ref().unwrap();
        assert!(!hidden_slots.contains(&0) && !hidden_slots.contains(&6), "tuned for a hidden card");
        // Per-play for a play of visible cards: identical.
        let (pa, pb) = (
            a.best_joker_order_for_play(&[1, 2, 3, 4, 5]).unwrap(),
            b.best_joker_order_for_play(&[1, 2, 3, 4, 5]).unwrap(),
        );
        assert_eq!(pa.order, pb.order);
        assert_eq!(pa.value.to_bits(), pb.value.to_bits());
        // Per-play for a play containing a hidden card: no leak-free answer.
        assert!(a.best_joker_order_for_play(&[0, 1, 2]).is_none());
        // Macro: public deck list only.
        assert_eq!(a.best_joker_order_macro().unwrap().order, b.best_joker_order_macro().unwrap().order);
        // The test has teeth: the ORACLE evaluator does depend on the hidden
        // identity (best brute-force score over all orders differs).
        let best = |g: &Game| {
            let mut ev = OrderEval::new_oracle(g).unwrap();
            let subs = ev.valid_subsets();
            let mut m = 0.0f64;
            for o in g.joker_order_plan().all_permitted_orders() {
                ev.set_order(&o);
                m = m.max(ev.best_subset(&subs).0);
            }
            m
        };
        if best(&a).to_bits() != best(&b).to_bits() {
            oracle_differs += 1;
        }
    }
    assert!(oracle_differs >= 10, "hidden cards never mattered ({oracle_differs}/{pairs}): vacuous test");
}

/// The House: every card of the first hand is face down. No leak-free play
/// exists; the macro still answers.
#[test]
fn fully_hidden_hand_has_no_per_hand_answer_but_the_macro_works() {
    let mut g = board("JORHOUSE", &["j_cavendish", "j_jolly", "j_blueprint"]);
    for c in g.hand.iter_mut() {
        c.face_down = true;
    }
    assert!(g.best_joker_order_for_hand().is_none());
    assert!(g.best_joker_order_for_play(&[0, 1, 2, 3, 4]).is_none());
    assert!(g.best_joker_order_macro().is_some());
}

/// A hidden HELD card must not feed held-card effects either (Baron).
#[test]
fn hidden_held_card_is_ignored_by_held_effects() {
    let mut r = Rng(77);
    for i in 0..30u64 {
        let base = board(&format!("JORHELD{i:03}"), &["j_baron", "j_cavendish", "j_joker"]);
        let mut a = base.clone();
        let mut b = base.clone();
        for w in [&mut a, &mut b] {
            // Slot 7 is held for every <= 5-card play of slots 0..5.
            w.hand[7].face_down = true;
            w.hand[7].id = 2 + r.below(13) as i32;
        }
        a.hand[7].id = 13; // a King: Baron would fire
        b.hand[7].id = 2;
        let (ca, cb) = (a.best_joker_order_for_hand().unwrap(), b.best_joker_order_for_hand().unwrap());
        assert_eq!(ca.order, cb.order);
        assert_eq!(ca.value.to_bits(), cb.value.to_bits());
    }
}

fn best_play_score(g: &Game, order: &[usize]) -> f64 {
    let mut ev = OrderEval::new_oracle(g).unwrap();
    ev.set_order(order);
    let subs = ev.valid_subsets();
    ev.best_subset(&subs).0
}

/// The review's probes: Acrobat on the last hand.
#[test]
fn macro_covers_acrobat_on_the_last_hand() {
    for keys in [["j_acrobat", "j_joker", "j_jolly"], ["j_acrobat", "j_zany", "j_joker"]] {
        let mut g = board("JORACRO", &keys);
        g.hands_left = 1; // the last hand
        let m = g.best_joker_order_macro().unwrap();
        assert!(m.changed, "Acrobat must leave the front: {keys:?} {:?}", m.order);
        let hand = g.best_joker_order_for_hand().unwrap();
        let (sm, sh) = (best_play_score(&g, &m.order), best_play_score(&g, &hand.order));
        assert!(sm >= 0.95 * sh, "macro {sm} vs per-hand {sh} on {keys:?}");
        // And at the default hands_left the macro is the same order.
        let g2 = board("JORACRO", &keys);
        assert_eq!(g2.best_joker_order_macro().unwrap().order, m.order);
        assert!(g.joker_order_gated());
        assert!(!g.joker_order_hand_dependent(), "gated jokers are the macro's job, not a per-hand trigger");
    }
}

#[test]
fn macro_covers_the_other_round_state_gated_jokers() {
    // Loyalty Card (x4 on every 6th hand), Card Sharp (x3 on a repeated hand
    // type), Dusk (last-hand retrigger of a per-card +mult joker) all belong
    // after the additive jokers; Mystic Summit (+15, no discards left) belongs
    // BEFORE a multiplier.
    for key in ["j_loyalty_card", "j_card_sharp"] {
        let g = board("JORGATE", &[key, "j_joker", "j_jolly"]);
        let m = g.best_joker_order_macro().unwrap();
        assert_eq!(m.order, vec![1, 2, 0], "{key} must sit after the additive jokers");
        assert!(g.joker_order_gated());
    }
    let g = board("JORGATE2", &["j_cavendish", "j_mystic_summit"]);
    let m = g.best_joker_order_macro().unwrap();
    assert_eq!(m.order, vec![1, 0], "Mystic Summit's +15 must come before Cavendish");
    assert!(g.joker_order_gated());
    // Dusk: the last-hand retrigger is only worth anything relative to the
    // per-card jokers; the macro must at least not break and stay legal.
    let g = board("JORGATE3", &["j_dusk", "j_scary_face", "j_cavendish"]);
    let m = g.best_joker_order_macro().unwrap();
    assert!(g.joker_order_allowed(&m.order));
    // Boards without a copier or a gated joker do not need per-hand ordering.
    let g = board("JORPLAIN", &["j_joker", "j_cavendish"]);
    assert!(!g.joker_order_hand_dependent() && !g.joker_order_gated());
    let g = board("JORCOPY", &["j_joker", "j_blueprint"]);
    assert!(g.joker_order_hand_dependent());
}

/// A board without gated jokers has exactly one scenario: the macro value is
/// unchanged by the scenario machinery (idempotent re-evaluation).
#[test]
fn gated_scenario_does_not_change_ungated_boards() {
    let g = board("JORUNG", &["j_joker", "j_jolly", "j_cavendish"]);
    let m = g.best_joker_order_macro().unwrap();
    assert_eq!(m.order, vec![0, 1, 2]);
    assert_eq!(g.macro_objective(&[0, 1, 2]).unwrap().to_bits(), m.value.to_bits());
}

/// With a 10-card hand (Painted deck, Juggler...) the per-hand search must
/// see a play that lives in slots >= 8.
#[test]
fn per_hand_search_covers_slots_beyond_eight() {
    let mut g = board("JORBIG", &["j_joker", "j_cavendish"]);
    while g.hand.len() < 10 {
        let c = g.hand[0];
        g.hand.push(c);
    }
    // Slots 0..5: junk; slots 5..10: a straight flush A K Q J 10 of hearts.
    for i in 0..5 {
        g.hand[i].id = 2 + (i as i32) % 3;
        g.hand[i].suit = SUITS[i % 4];
    }
    for (k, id) in [14, 13, 12, 11, 10].into_iter().enumerate() {
        g.hand[5 + k].id = id;
        g.hand[5 + k].suit = Suit::Hearts;
        g.hand[5 + k].face_down = false;
    }
    let ev = OrderEval::new(&g).unwrap();
    assert_eq!(ev.valid_subsets().len(), 637, "C(10,1..=5) subsets");
    let c = g.best_joker_order_for_hand().unwrap();
    assert_eq!(c.play.as_deref(), Some(&[5usize, 6, 7, 8, 9][..]));
    assert_eq!(
        g.preview_play_ordered(&[5, 6, 7, 8, 9], &c.order).score.to_bits(),
        c.value.to_bits()
    );
}
