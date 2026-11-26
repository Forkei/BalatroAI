//! Allocation-free poker-hand evaluator for plays of 1..=5 cards.
//!
//! `hand_eval::evaluate_poker_hand` (the line-faithful port of
//! misc_functions.lua:376-621) allocates ~40-70 small `Vec`s per call. The
//! score preview evaluates hundreds of candidate plays per observation, so
//! this module re-implements the SAME algorithm on fixed arrays. It is used
//! only by `preview.rs`; `Game::play` keeps the original evaluator.
//!
//! Equivalence is enforced by `tests/hand_fast_diff.rs`: hand type, the
//! `contains` set AND the full group lists (content and order, for every
//! hand type) are compared against `evaluate_poker_hand` on the 3,019-row
//! LuaJIT fixture plus millions of random hands over every `EvalContext`
//! flag combination.
//!
//! Capacity argument (why fixed arrays suffice for <= 5 cards): any
//! x-of-a-kind class has >= 2 members, so a 5-card hand holds at most two
//! groups of any one size (two pairs); every group is a set of distinct
//! card indices, so it has at most 5 entries. The Straight scan can only
//! list a rank twice (the ace at j=1 and j=14) with 7+ cards.

use crate::card::{Card, Suit};
use crate::hand_eval::{EvalContext, HandKinds, HandType};

/// One group of card indices (indices into the evaluated play).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Group {
    pub len: u8,
    pub idx: [u8; 5],
}

impl Group {
    #[inline]
    fn from_mask(mask: u8) -> Group {
        let mut g = Group::default();
        let mut m = mask;
        while m != 0 {
            let i = m.trailing_zeros() as u8;
            g.idx[g.len as usize] = i;
            g.len += 1;
            m &= m - 1;
        }
        g
    }

    /// Indices as `usize`, in stored order.
    pub fn to_vec(&self) -> Vec<usize> {
        self.idx[..self.len as usize].iter().map(|&i| i as usize).collect()
    }

    /// Bit i set for every index i in the group.
    #[inline]
    pub fn mask(&self) -> u8 {
        let mut m = 0u8;
        for &i in &self.idx[..self.len as usize] {
            m |= 1 << i;
        }
        m
    }
}

/// Up to two groups for one hand type (`results[hand]` in the Lua).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Groups {
    pub n: u8,
    pub g: [Group; 2],
}

impl Groups {
    #[inline]
    fn one(g: Group) -> Groups {
        let mut s = Groups::default();
        s.n = 1;
        s.g[0] = g;
        s
    }
    #[inline]
    fn push(&mut self, g: Group) {
        self.g[self.n as usize] = g;
        self.n += 1;
    }
    #[inline]
    fn take(&self, k: u8) -> Groups {
        let mut s = *self;
        if s.n > k {
            s.n = k;
            for i in k as usize..2 {
                s.g[i] = Group::default();
            }
        }
        s
    }
    pub fn as_slice(&self) -> &[Group] {
        &self.g[..self.n as usize]
    }
}

/// Result of [`fast_eval`]: the top hand type and every type's groups.
#[derive(Clone, Copy, Debug)]
pub struct FastHand {
    pub top: HandType,
    groups: [Groups; 12],
}

impl FastHand {
    /// Groups of `hand` (the `results[hand]` list), empty when not contained.
    #[inline]
    pub fn groups(&self, hand: HandType) -> &[Group] {
        self.groups[hand.index()].as_slice()
    }

    #[inline]
    pub fn contains(&self, hand: HandType) -> bool {
        self.groups[hand.index()].n > 0
    }

    /// First group of the top hand type — the scoring cards
    /// (`results[top][1]`), as a bit mask over play indices.
    #[inline]
    pub fn top_mask(&self) -> u8 {
        self.groups[self.top.index()].g[0].mask()
    }

    /// Group list of the top hand type, first group (stored order).
    #[inline]
    pub fn top_group(&self) -> &Group {
        &self.groups[self.top.index()].g[0]
    }

    pub fn kinds(&self) -> HandKinds {
        let mut bits = 0u16;
        for (i, g) in self.groups.iter().enumerate() {
            if g.n > 0 {
                bits |= 1 << i;
            }
        }
        HandKinds(bits)
    }
}

/// `get_X_same` for all four sizes at once: `out[k-2]` = groups of exactly
/// `k` same-id cards, ordered by descending id, each group ascending by
/// index (misc_functions.lua:592-611).
#[inline]
fn x_same(hand: &[Card]) -> [Groups; 4] {
    let n = hand.len();
    let mut ids = [0i32; 5];
    for i in 0..n {
        // hand_eval::eval_id: Stone ids are unique non-matching sentinels.
        ids[i] = if hand[i].is_stone() && !hand[i].vampired {
            -(100 + i as i32)
        } else {
            hand[i].id
        };
    }
    // Classes: (id, member mask) for the first occurrence of each id.
    let mut cls_id = [0i32; 5];
    let mut cls_mask = [0u8; 5];
    let mut cls_n = 0usize;
    for i in 0..n {
        let mut found = false;
        for c in 0..cls_n {
            if cls_id[c] == ids[i] {
                cls_mask[c] |= 1 << i;
                found = true;
                break;
            }
        }
        if !found {
            cls_id[cls_n] = ids[i];
            cls_mask[cls_n] = 1 << i;
            cls_n += 1;
        }
    }
    let mut out = [Groups::default(); 4];
    // Collect eligible classes (1..=14 ids, 2..=5 members), sort by id desc
    // (<= 2 per size, so an insertion step suffices).
    for size in 2u32..=5 {
        let slot = &mut out[(size - 2) as usize];
        let mut first: Option<(i32, u8)> = None;
        for c in 0..cls_n {
            if cls_mask[c].count_ones() == size && (1..=14).contains(&cls_id[c]) {
                match first {
                    None => first = Some((cls_id[c], cls_mask[c])),
                    Some((fid, fmask)) => {
                        // second group: order by descending id
                        if cls_id[c] > fid {
                            slot.push(Group::from_mask(cls_mask[c]));
                            slot.push(Group::from_mask(fmask));
                        } else {
                            slot.push(Group::from_mask(fmask));
                            slot.push(Group::from_mask(cls_mask[c]));
                        }
                        first = None;
                        // mark done (a size has at most 2 classes in <=5 cards)
                        break;
                    }
                }
            }
        }
        if let Some((_, m)) = first {
            slot.push(Group::from_mask(m));
        }
    }
    out
}

/// `get_flush` (misc_functions.lua:522-546): all cards of the first suit
/// (Spades, Hearts, Clubs, Diamonds) reaching the threshold.
#[inline]
fn flush(hand: &[Card], ctx: EvalContext) -> Option<Group> {
    let needed = 5 - usize::from(ctx.four_fingers);
    if hand.len() > 5 || hand.len() < needed {
        return None;
    }
    for suit in [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds] {
        let mut mask = 0u8;
        let mut cnt = 0usize;
        for (i, c) in hand.iter().enumerate() {
            if c.is_suit_flush_calc(suit, ctx.smeared) {
                mask |= 1 << i;
                cnt += 1;
            }
        }
        if cnt >= needed {
            return Some(Group::from_mask(mask));
        }
    }
    None
}

/// `get_straight` (misc_functions.lua:548-590), including the ace being
/// scanned at both j=1 and j=14.
#[inline]
fn straight(hand: &[Card], ctx: EvalContext) -> Option<Group> {
    let needed = 5 - usize::from(ctx.four_fingers);
    if hand.len() > 5 || hand.len() < needed {
        return None;
    }
    // Per-rank member masks (ranks 2..=14).
    let mut rank = [0u8; 15];
    for (i, c) in hand.iter().enumerate() {
        let id = if c.is_stone() && !c.vampired { -(100 + i as i32) } else { c.id };
        if id > 1 && id < 15 {
            rank[id as usize] |= 1 << i;
        }
    }
    // `t` can list a card at most twice (ace at j=1 and j=14), which needs
    // 7+ cards; a plain u16 bit set of "indices pushed so far" plus an
    // ordered buffer keeps order exactly like the Lua list.
    let mut t = [0u8; 10];
    let mut tn = 0usize;
    let mut straight_length = 0usize;
    let mut is_straight = false;
    let mut skipped_rank = false;
    for j in 1..=14usize {
        let idx = if j == 1 { 14 } else { j };
        if rank[idx] != 0 {
            straight_length += 1;
            skipped_rank = false;
            let mut m = rank[idx];
            while m != 0 {
                t[tn] = m.trailing_zeros() as u8;
                tn += 1;
                m &= m - 1;
            }
        } else if ctx.shortcut && !skipped_rank && j != 14 {
            skipped_rank = true;
        } else {
            straight_length = 0;
            skipped_rank = false;
            if !is_straight {
                tn = 0;
            }
            if is_straight {
                break;
            }
        }
        if straight_length >= needed {
            is_straight = true;
        }
    }
    if !is_straight {
        return None;
    }
    assert!(tn <= 5, "straight group exceeds 5 cards (needs >5-card hand)");
    let mut g = Group::default();
    g.len = tn as u8;
    g.idx[..tn].copy_from_slice(&t[..tn]);
    Some(g)
}

/// `get_highest`: first card with the strictly highest `get_nominal`.
#[inline]
fn highest(hand: &[Card]) -> usize {
    let mut best = 0usize;
    let mut best_nom = hand[0].get_nominal();
    for i in 1..hand.len() {
        let nom = hand[i].get_nominal();
        if nom > best_nom {
            best = i;
            best_nom = nom;
        }
    }
    best
}

#[inline]
fn concat(a: &Group, b: &Group) -> Group {
    let mut g = *a;
    for &i in &b.idx[..b.len as usize] {
        g.idx[g.len as usize] = i;
        g.len += 1;
    }
    g
}

/// Allocation-free `evaluate_poker_hand` for `1..=5` cards. Panics outside
/// that range (callers are plays, which are capped at 5).
pub fn fast_eval(hand: &[Card], ctx: EvalContext) -> FastHand {
    assert!((1..=5).contains(&hand.len()), "fast_eval needs 1..=5 cards");
    let xs = x_same(hand);
    let (twos, threes, fours, fives) = (xs[0], xs[1], xs[2], xs[3]);
    let fl = flush(hand, ctx);
    let st = straight(hand, ctx);

    let mut g = [Groups::default(); 12];
    let mut top: Option<HandType> = None;
    macro_rules! mark {
        ($h:expr) => {
            if top.is_none() && g[$h.index()].n > 0 {
                top = Some($h);
            }
        };
    }

    if fives.n > 0 && fl.is_some() {
        g[HandType::FlushFive.index()] = fives;
        mark!(HandType::FlushFive);
    }
    if threes.n > 0 && twos.n > 0 && fl.is_some() {
        g[HandType::FlushHouse.index()] = Groups::one(concat(&threes.g[0], &twos.g[0]));
        mark!(HandType::FlushHouse);
    }
    if fives.n > 0 {
        g[HandType::FiveOfAKind.index()] = fives;
        mark!(HandType::FiveOfAKind);
    }
    if let (Some(f), Some(s)) = (fl, st) {
        // Flush cards first, then straight cards not already present.
        let mut ret = f;
        let fm = f.mask();
        for &i in &s.idx[..s.len as usize] {
            if fm & (1 << i) == 0 {
                ret.idx[ret.len as usize] = i;
                ret.len += 1;
            }
        }
        g[HandType::StraightFlush.index()] = Groups::one(ret);
        mark!(HandType::StraightFlush);
    }
    if fours.n > 0 {
        g[HandType::FourOfAKind.index()] = fours;
        mark!(HandType::FourOfAKind);
    }
    if threes.n > 0 && twos.n > 0 {
        g[HandType::FullHouse.index()] = Groups::one(concat(&threes.g[0], &twos.g[0]));
        mark!(HandType::FullHouse);
    }
    if let Some(f) = fl {
        g[HandType::Flush.index()] = Groups::one(f);
        mark!(HandType::Flush);
    }
    if let Some(s) = st {
        g[HandType::Straight.index()] = Groups::one(s);
        mark!(HandType::Straight);
    }
    if threes.n > 0 {
        g[HandType::ThreeOfAKind.index()] = threes;
        mark!(HandType::ThreeOfAKind);
    }
    if twos.n == 2 || (threes.n == 1 && twos.n == 1) {
        let a = twos.g[0];
        let b = if twos.n >= 2 { twos.g[1] } else { threes.g[0] };
        g[HandType::TwoPair.index()] = Groups::one(concat(&a, &b));
        mark!(HandType::TwoPair);
    }
    if twos.n > 0 {
        g[HandType::Pair.index()] = twos;
        mark!(HandType::Pair);
    }
    {
        let h = highest(hand) as u8;
        let mut grp = Group::default();
        grp.len = 1;
        grp.idx[0] = h;
        g[HandType::HighCard.index()] = Groups::one(grp);
        mark!(HandType::HighCard);
    }

    // Downgrade fills (misc_functions.lua:507-517).
    if g[HandType::FiveOfAKind.index()].n > 0 {
        g[HandType::FourOfAKind.index()] = g[HandType::FiveOfAKind.index()].take(4);
    }
    if g[HandType::FourOfAKind.index()].n > 0 {
        g[HandType::ThreeOfAKind.index()] = g[HandType::FourOfAKind.index()].take(3);
    }
    if g[HandType::ThreeOfAKind.index()].n > 0 {
        g[HandType::Pair.index()] = g[HandType::ThreeOfAKind.index()].take(2);
    }

    FastHand { top: top.expect("non-empty hand always classifies"), groups: g }
}
