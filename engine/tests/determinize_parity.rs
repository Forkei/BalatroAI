//! Decisive anti-cheat test for information-set determinization.
//!
//! The one non-negotiable correctness property of the hidden-information
//! search: a determinized world must be a *sample from the agent's information
//! set*, so that (a) the sampled identity of a face-down card matches the
//! pooled info-set distribution the observation exposes, and (b) that
//! distribution is INDEPENDENT of the card's true hidden identity — i.e. no
//! amount of determinizing lets the search recover the true card beyond
//! chance. If (b) failed, MCTS visit counts would encode secret knowledge and
//! poison the trained policy.

use balatro_engine::card::{Card, Suit};
use balatro_engine::game::Game;

/// Bucket a card by its observable identity (suit, rank).
fn bucket(c: &Card) -> (u8, i32) {
    let s = match c.suit {
        Suit::Spades => 0,
        Suit::Hearts => 1,
        Suit::Clubs => 2,
        Suit::Diamonds => 3,
    };
    (s, c.id)
}

/// Build a game whose ONLY hidden information is one face-down hand card.
/// `pool_ranks` are the ranks (all Spades, distinct) that make up the
/// info set; `true_face_down_rank` is which of them is actually the
/// face-down card (the rest form the draw pile). A couple of face-up cards
/// that are NOT in the pool sit alongside it in hand to prove they are left
/// untouched.
fn make_state(pool_ranks: &[i32], true_face_down_rank: i32) -> (Game, usize) {
    let mut g = Game::new_run("TESTSEED");
    // Face-up cards outside the pool (must survive determinization unchanged).
    let up_a = Card::new(7, Suit::Hearts);
    let up_b = Card::new(9, Suit::Clubs);

    let mut face_down = Card::new(true_face_down_rank, Suit::Spades);
    face_down.face_down = true;

    g.hand = vec![up_a, face_down, up_b];
    let fd_slot = 1;

    // Draw pile = the pool minus the true face-down rank.
    g.deck.cards = pool_ranks
        .iter()
        .filter(|&&r| r != true_face_down_rank)
        .map(|&r| Card::new(r, Suit::Spades))
        .collect();
    (g, fd_slot)
}

/// Empirical distribution of the face-down slot's sampled identity over
/// `n` determinizations (seeds `0..n`).
fn sample_face_down(pool_ranks: &[i32], true_rank: i32, n: u64) -> std::collections::HashMap<(u8, i32), u64> {
    let mut counts = std::collections::HashMap::new();
    for seed in 0..n {
        let (mut g, slot) = make_state(pool_ranks, true_rank);
        g.determinize(seed);
        *counts.entry(bucket(&g.hand[slot])).or_insert(0) += 1;
    }
    counts
}

#[test]
fn face_down_identity_matches_info_set_distribution() {
    // Info set: 13 distinct Spades (ranks 2..=14). One is face-down, 12 in the
    // draw pile. Every one of the 13 identities is equally likely to be the
    // sampled face-down card.
    let pool: Vec<i32> = (2..=14).collect();
    let n = 26_000u64;
    let counts = sample_face_down(&pool, 14, n);

    // All 13 identities appear.
    assert_eq!(counts.len(), pool.len(), "some info-set identities never sampled");

    // Chi-square goodness-of-fit against the uniform info-set distribution.
    let expected = n as f64 / pool.len() as f64;
    let chi2: f64 = counts
        .values()
        .map(|&o| {
            let d = o as f64 - expected;
            d * d / expected
        })
        .sum();
    // df = 12; the 0.001 critical value is ~32.9. This run is deterministic
    // (fixed seed sequence), so a generous ceiling is a permanent guarantee.
    assert!(
        chi2 < 40.0,
        "face-down identity distribution deviates from the info set (chi2={chi2:.2})"
    );
}

#[test]
fn sampled_identity_is_independent_of_the_true_hidden_card() {
    // Two states with the SAME info set but a DIFFERENT true face-down card.
    // If the search could recover the truth, these two output distributions
    // would differ. They must be statistically identical.
    let pool: Vec<i32> = (2..=14).collect();
    let n = 26_000u64;

    let dist_true_ace = sample_face_down(&pool, 14, n); // true = Ace
    let dist_true_king = sample_face_down(&pool, 13, n); // true = King

    // Total-variation distance between the two empirical distributions.
    let mut tv = 0.0f64;
    for r in &pool {
        let key = (0u8, *r);
        let a = *dist_true_ace.get(&key).unwrap_or(&0) as f64 / n as f64;
        let b = *dist_true_king.get(&key).unwrap_or(&0) as f64 / n as f64;
        tv += (a - b).abs();
    }
    tv *= 0.5;
    assert!(
        tv < 0.02,
        "face-down distribution leaks the true card (TV distance={tv:.4})"
    );

    // Concretely: the true card is NOT over-represented in its own slot.
    // Under a fair sample it appears ~1/13 of the time; a leak would push it
    // toward 1.
    let ace_when_true_ace = *dist_true_ace.get(&(0, 14)).unwrap_or(&0) as f64 / n as f64;
    assert!(
        (ace_when_true_ace - 1.0 / pool.len() as f64).abs() < 0.02,
        "true card recovered above chance ({ace_when_true_ace:.3} vs {:.3})",
        1.0 / pool.len() as f64
    );
}

#[test]
fn determinize_conserves_the_card_multiset_and_face_up_cards() {
    // The pool of hidden cards must be exactly conserved (no dupes, no losses),
    // and every face-up card must be left byte-for-byte in place.
    let pool: Vec<i32> = (2..=14).collect();
    for seed in 0..64u64 {
        let (mut g, slot) = make_state(&pool, 10);
        let up_before: Vec<(u8, i32)> =
            g.hand.iter().enumerate().filter(|(i, _)| *i != slot).map(|(_, c)| bucket(c)).collect();

        g.determinize(seed);

        // Face-up cards untouched.
        let up_after: Vec<(u8, i32)> =
            g.hand.iter().enumerate().filter(|(i, _)| *i != slot).map(|(_, c)| bucket(c)).collect();
        assert_eq!(up_before, up_after, "face-up hand cards changed (seed {seed})");

        // The face-down slot stays face-down.
        assert!(g.hand[slot].face_down, "slot lost its face-down flag");

        // Conservation: {face-down card} ∪ {draw pile} == the full pool.
        let mut got: Vec<i32> = std::iter::once(g.hand[slot].id)
            .chain(g.deck.cards.iter().map(|c| c.id))
            .collect();
        got.sort_unstable();
        let mut want = pool.clone();
        want.sort_unstable();
        assert_eq!(got, want, "card multiset not conserved (seed {seed})");

        // Draw-pile cards are all face-up.
        assert!(g.deck.cards.iter().all(|c| !c.face_down));
    }
}

#[test]
fn reshuffles_the_draw_pile_even_with_no_face_down_cards() {
    // Even with nothing face-down, the draw-pile ORDER is unobservable, so the
    // search must not replay the one true order across simulations.
    let mut g = Game::new_run("TESTSEED");
    g.hand.clear();
    g.deck.cards = (2..=14).map(|r| Card::new(r, Suit::Spades)).collect();
    let original: Vec<i32> = g.deck.cards.iter().map(|c| c.id).collect();

    let mut distinct_orders = std::collections::HashSet::new();
    for seed in 0..32u64 {
        let mut gg = g.clone();
        gg.determinize(seed);
        let order: Vec<i32> = gg.deck.cards.iter().map(|c| c.id).collect();
        // Same multiset...
        let mut s = order.clone();
        s.sort_unstable();
        let mut o = original.clone();
        o.sort_unstable();
        assert_eq!(s, o, "draw pile multiset changed");
        distinct_orders.insert(order);
    }
    assert!(
        distinct_orders.len() > 20,
        "determinize barely reshuffles the draw pile ({} distinct orders/32)",
        distinct_orders.len()
    );
}
