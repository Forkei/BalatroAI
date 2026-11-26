//! Poker-hand evaluation. Line-faithful port of
//! `vendor/balatro_src/functions/misc_functions.lua:376-621`
//! (`evaluate_poker_hand`, `get_flush`, `get_straight`, `get_X_same`,
//! `get_highest`).
//!
//! Cards are referred to by index into the played hand. Group ordering inside
//! results is preserved exactly (it feeds scoring order later).

use crate::card::{Card, Suit};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum HandType {
    FlushFive,
    FlushHouse,
    FiveOfAKind,
    StraightFlush,
    FourOfAKind,
    FullHouse,
    Flush,
    Straight,
    ThreeOfAKind,
    TwoPair,
    Pair,
    HighCard,
}

pub const HAND_TYPES: [HandType; 12] = [
    HandType::FlushFive,
    HandType::FlushHouse,
    HandType::FiveOfAKind,
    HandType::StraightFlush,
    HandType::FourOfAKind,
    HandType::FullHouse,
    HandType::Flush,
    HandType::Straight,
    HandType::ThreeOfAKind,
    HandType::TwoPair,
    HandType::Pair,
    HandType::HighCard,
];

impl HandType {
    pub fn name(self) -> &'static str {
        match self {
            HandType::FlushFive => "Flush Five",
            HandType::FlushHouse => "Flush House",
            HandType::FiveOfAKind => "Five of a Kind",
            HandType::StraightFlush => "Straight Flush",
            HandType::FourOfAKind => "Four of a Kind",
            HandType::FullHouse => "Full House",
            HandType::Flush => "Flush",
            HandType::Straight => "Straight",
            HandType::ThreeOfAKind => "Three of a Kind",
            HandType::TwoPair => "Two Pair",
            HandType::Pair => "Pair",
            HandType::HighCard => "High Card",
        }
    }

    /// Position in [`HAND_TYPES`] (the enum declares the variants in the
    /// same order, so this is the discriminant).
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Joker context that changes hand evaluation.
#[derive(Clone, Copy, Default, Debug)]
pub struct EvalContext {
    pub four_fingers: bool,
    pub shortcut: bool,
    pub smeared: bool,
}

/// The "which hand types does this play contain" bit set the joker branches
/// consume (`next(context.poker_hands[t])`). Bit `h.index()` is set iff the
/// hand type has at least one group — i.e. [`HandResults::contains`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HandKinds(pub u16);

impl HandKinds {
    #[inline]
    pub fn contains(self, hand: HandType) -> bool {
        self.0 & (1 << hand.index()) != 0
    }
}

impl From<&HandResults> for HandKinds {
    fn from(r: &HandResults) -> Self {
        let mut bits = 0u16;
        for h in HAND_TYPES {
            if r.contains(h) {
                bits |= 1 << h.index();
            }
        }
        HandKinds(bits)
    }
}

/// `results` from `evaluate_poker_hand`: per hand type, a list of card-index
/// groups; `top` is the first (best) matched type.
#[derive(Debug, Default)]
pub struct HandResults {
    pub top: Option<HandType>,
    groups: [Vec<Vec<usize>>; 12],
}

impl HandResults {
    pub fn groups(&self, hand: HandType) -> &[Vec<usize>] {
        &self.groups[hand.index()]
    }

    pub fn contains(&self, hand: HandType) -> bool {
        !self.groups[hand.index()].is_empty()
    }

    fn set(&mut self, hand: HandType, groups: Vec<Vec<usize>>) {
        self.groups[hand.index()] = groups;
    }

    fn push(&mut self, hand: HandType, group: Vec<usize>) {
        self.groups[hand.index()].push(group);
    }

    fn mark_top(&mut self, hand: HandType) {
        if self.top.is_none() && self.contains(hand) {
            self.top = Some(hand);
        }
    }
}

/// Stone Cards get a random negative id from the global RNG in the game
/// (card.lua:957-962); ids only ever need to be non-matching and outside
/// 2..14, so a per-index sentinel reproduces the behavior. (The RNG draw a
/// real Stone `get_id` consumes only ever affects other unseeded draws —
/// i.e. other Stone ids — so no seeded stream desyncs.)
fn eval_id(hand: &[Card], i: usize) -> i32 {
    if hand[i].is_stone() && !hand[i].vampired {
        -(100 + i as i32)
    } else {
        hand[i].id
    }
}

/// `get_X_same(num, hand)` — misc_functions.lua:592-611.
fn get_x_same(num: usize, hand: &[Card]) -> Vec<Vec<usize>> {
    let mut vals: Vec<Vec<usize>> = vec![Vec::new(); 15]; // 1-indexed like Lua's 14-slot table
    for i in (0..hand.len()).rev() {
        let mut curr = vec![i];
        for j in 0..hand.len() {
            if eval_id(hand, i) == eval_id(hand, j) && i != j {
                curr.push(j);
            }
        }
        if curr.len() == num {
            let id = eval_id(hand, i);
            if (1..=14).contains(&id) {
                vals[id as usize] = curr;
            }
        }
    }
    let mut ret = Vec::new();
    for v in vals.into_iter().rev() {
        if !v.is_empty() {
            ret.push(v);
        }
    }
    ret
}

/// `get_flush(hand)` — misc_functions.lua:522-546.
fn get_flush(hand: &[Card], ctx: EvalContext) -> Vec<Vec<usize>> {
    let needed = 5 - usize::from(ctx.four_fingers);
    if hand.len() > 5 || hand.len() < needed {
        return Vec::new();
    }
    for suit in [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds] {
        let t: Vec<usize> = (0..hand.len())
            .filter(|&i| hand[i].is_suit_flush_calc(suit, ctx.smeared))
            .collect();
        if t.len() >= needed {
            return vec![t];
        }
    }
    Vec::new()
}

/// `get_straight(hand)` — misc_functions.lua:548-590.
fn get_straight(hand: &[Card], ctx: EvalContext) -> Vec<Vec<usize>> {
    let needed = 5 - usize::from(ctx.four_fingers);
    if hand.len() > 5 || hand.len() < needed {
        return Vec::new();
    }
    let mut ids: Vec<Vec<usize>> = vec![Vec::new(); 15];
    for i in 0..hand.len() {
        let id = eval_id(hand, i);
        if id > 1 && id < 15 {
            ids[id as usize].push(i);
        }
    }

    let mut t: Vec<usize> = Vec::new();
    let mut straight_length = 0usize;
    let mut straight = false;
    let mut skipped_rank = false;
    for j in 1..=14usize {
        let idx = if j == 1 { 14 } else { j };
        if !ids[idx].is_empty() {
            straight_length += 1;
            skipped_rank = false;
            t.extend(ids[idx].iter().copied());
        } else if ctx.shortcut && !skipped_rank && j != 14 {
            skipped_rank = true;
        } else {
            straight_length = 0;
            skipped_rank = false;
            if !straight {
                t.clear();
            }
            if straight {
                break;
            }
        }
        if straight_length >= needed {
            straight = true;
        }
    }
    if !straight {
        return Vec::new();
    }
    vec![t]
}

/// `get_highest(hand)` — misc_functions.lua:613-621.
fn get_highest(hand: &[Card]) -> Vec<Vec<usize>> {
    let mut highest: Option<usize> = None;
    for i in 0..hand.len() {
        if highest.is_none_or(|h| hand[i].get_nominal() > hand[h].get_nominal()) {
            highest = Some(i);
        }
    }
    match highest {
        Some(h) => vec![vec![h]],
        None => Vec::new(),
    }
}

/// `evaluate_poker_hand(hand)` — misc_functions.lua:376-520.
pub fn evaluate_poker_hand(hand: &[Card], ctx: EvalContext) -> HandResults {
    let fives = get_x_same(5, hand);
    let fours = get_x_same(4, hand);
    let threes = get_x_same(3, hand);
    let twos = get_x_same(2, hand);
    let flush = get_flush(hand, ctx);
    let straight = get_straight(hand, ctx);
    let highest = get_highest(hand);

    let mut r = HandResults::default();

    if !fives.is_empty() && !flush.is_empty() {
        r.set(HandType::FlushFive, fives.clone());
        r.mark_top(HandType::FlushFive);
    }

    if !threes.is_empty() && !twos.is_empty() && !flush.is_empty() {
        let mut fh: Vec<usize> = threes[0].clone();
        fh.extend(twos[0].iter().copied());
        r.push(HandType::FlushHouse, fh);
        r.mark_top(HandType::FlushHouse);
    }

    if !fives.is_empty() {
        r.set(HandType::FiveOfAKind, fives.clone());
        r.mark_top(HandType::FiveOfAKind);
    }

    if !flush.is_empty() && !straight.is_empty() {
        // Flush cards first, then straight cards not already present.
        let mut ret: Vec<usize> = flush[0].clone();
        for &v in &straight[0] {
            if !flush[0].contains(&v) {
                ret.push(v);
            }
        }
        r.set(HandType::StraightFlush, vec![ret]);
        r.mark_top(HandType::StraightFlush);
    }

    if !fours.is_empty() {
        r.set(HandType::FourOfAKind, fours.clone());
        r.mark_top(HandType::FourOfAKind);
    }

    if !threes.is_empty() && !twos.is_empty() {
        let mut fh: Vec<usize> = threes[0].clone();
        fh.extend(twos[0].iter().copied());
        r.push(HandType::FullHouse, fh);
        r.mark_top(HandType::FullHouse);
    }

    if !flush.is_empty() {
        r.set(HandType::Flush, flush.clone());
        r.mark_top(HandType::Flush);
    }

    if !straight.is_empty() {
        r.set(HandType::Straight, straight.clone());
        r.mark_top(HandType::Straight);
    }

    if !threes.is_empty() {
        r.set(HandType::ThreeOfAKind, threes.clone());
        r.mark_top(HandType::ThreeOfAKind);
    }

    if twos.len() == 2 || (threes.len() == 1 && twos.len() == 1) {
        let a = &twos[0];
        let b: &Vec<usize> = match twos.get(1) {
            Some(b) => b,
            None => &threes[0],
        };
        let mut tp = a.clone();
        tp.extend(b.iter().copied());
        r.push(HandType::TwoPair, tp);
        r.mark_top(HandType::TwoPair);
    }

    if !twos.is_empty() {
        r.set(HandType::Pair, twos.clone());
        r.mark_top(HandType::Pair);
    }

    if !highest.is_empty() {
        r.set(HandType::HighCard, highest);
        r.mark_top(HandType::HighCard);
    }

    // Downgrade fills (misc_functions.lua:507-517): copy up to the first
    // 4/3/2 *groups* of the better hand's result list. Quirk preserved: a
    // Five of a Kind leaves a 5-card group inside "Four of a Kind" etc.
    if r.contains(HandType::FiveOfAKind) {
        let g: Vec<_> = r.groups(HandType::FiveOfAKind).iter().take(4).cloned().collect();
        r.set(HandType::FourOfAKind, g);
    }
    if r.contains(HandType::FourOfAKind) {
        let g: Vec<_> = r.groups(HandType::FourOfAKind).iter().take(3).cloned().collect();
        r.set(HandType::ThreeOfAKind, g);
    }
    if r.contains(HandType::ThreeOfAKind) {
        let g: Vec<_> = r.groups(HandType::ThreeOfAKind).iter().take(2).cloned().collect();
        r.set(HandType::Pair, g);
    }

    r
}
