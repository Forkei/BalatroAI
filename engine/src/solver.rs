//! Hand-play solver primitives: enumerate card subsets, estimate scores.
//!
//! This is the building block for the Phase-0 heuristic baseline and,
//! later, candidate generation for the RL action head and MCTS move
//! ordering. Estimates are deterministic (probabilistic effects like Lucky
//! cards are ignored); exact scoring goes through `scoring::evaluate_play`.

use crate::card::{Card, Edition, Enhancement};
use crate::hand_eval::{evaluate_poker_hand, EvalContext};
use crate::scoring::HandLevels;

/// Deterministic score estimate for playing exactly `subset` (indices into
/// `hand`): base hand chips/mult + card chip bonuses + non-random card
/// effects, ignoring RNG-dependent bonuses (Lucky) and held-card effects.
pub fn estimate_play(
    hand: &[Card],
    subset: &[usize],
    levels: &HandLevels,
    ctx: EvalContext,
) -> f64 {
    let played: Vec<Card> = subset.iter().map(|&i| hand[i].clone()).collect();
    let results = evaluate_poker_hand(&played, ctx);
    let Some(top) = results.top else { return 0.0 };

    let mut scoring: Vec<usize> = results.groups(top)[0].clone();
    for (i, card) in played.iter().enumerate() {
        if card.enhancement == Enhancement::Stone && !scoring.contains(&i) {
            scoring.push(i);
        }
    }
    scoring.sort_unstable();

    let hl = levels.get(top);
    let mut chips = hl.chips;
    let mut mult = hl.mult;
    for &i in &scoring {
        let c = &played[i];
        if c.debuff {
            continue;
        }
        chips += c.get_chip_bonus();
        if c.enhancement == Enhancement::Mult {
            mult += 4.0;
        }
        if c.enhancement == Enhancement::Glass {
            mult *= 2.0;
        }
        match c.edition {
            Some(Edition::Foil) => chips += 50.0,
            Some(Edition::Holo) => mult += 10.0,
            Some(Edition::Polychrome) => mult *= 1.5,
            _ => {}
        }
    }
    (chips * mult).floor()
}

/// Enumerate every subset of size 1..=5 and return the best
/// (subset, estimated score). Ties keep the first-found subset
/// (enumeration order: increasing indices, smaller subsets first via
/// recursion order — deterministic).
pub fn best_play(hand: &[Card], levels: &HandLevels, ctx: EvalContext) -> (Vec<usize>, f64) {
    let n = hand.len();
    let mut best: (Vec<usize>, f64) = (Vec::new(), -1.0);
    let mut idx: Vec<usize> = Vec::with_capacity(5);

    fn rec(
        start: usize,
        n: usize,
        idx: &mut Vec<usize>,
        hand: &[Card],
        levels: &HandLevels,
        ctx: EvalContext,
        best: &mut (Vec<usize>, f64),
    ) {
        if !idx.is_empty() {
            let est = estimate_play(hand, idx, levels, ctx);
            if est > best.1 {
                *best = (idx.clone(), est);
            }
        }
        if idx.len() == 5 {
            return;
        }
        for i in start..n {
            idx.push(i);
            rec(i + 1, n, idx, hand, levels, ctx, best);
            idx.pop();
        }
    }
    rec(0, n, &mut idx, hand, levels, ctx, &mut best);
    best
}

/// Cards not contributing to the best subset, lowest hand positions last —
/// the natural discard candidates.
pub fn non_contributing(hand: &[Card], subset: &[usize]) -> Vec<usize> {
    (0..hand.len()).filter(|i| !subset.contains(i)).collect()
}
