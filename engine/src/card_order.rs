//! Hand-card ORDER: the drag a human does, and the best arrangement for a play.
//!
//! # 1. What position does in the real game (ground truth: `vendor/balatro_src`)
//!
//! `G.hand.cards` is kept sorted by screen position: `CardArea:align_cards`
//! (cardarea.lua:448-545) lays the cards out by array index and then
//! `table.sort`s the array by `T.x + T.w/2`. A card being dragged keeps the x
//! the cursor gives it (`states.drag.is`), so after a drop the array holds the
//! arrangement the player made. Nothing else keeps the order: the hand is
//! re-sorted by the active sort mode (`G.hand:sort()`, default `'desc'` =
//! `get_nominal()` descending, a strict total order thanks to `unique_val`)
//! whenever cards are drawn into it, so an arrangement lasts for one play /
//! discard / consumable use, and survives a play only when nothing is drawn
//! (empty deck). The re-sort sites in the Lua are exactly: `draw_card(..,
//! sort = true)` for deck-to-hand draws (state_events.lua:372/374, one sort per
//! drawn card, common_events.lua:418), `CardArea:change_size` mid-blind
//! (cardarea.lua:104), Certificate's new card (card.lua:2476) and the two sort
//! buttons (button_callbacks.lua:36-46). New cards that enter the hand through
//! `G.hand:emplace` (Familiar / Grim / Incantation / Cryptid / DNA copies) are
//! appended on the right and NOT sorted until the next draw. The engine
//! already follows all of this (`deck::sort_hand_desc` at the draw sites, plain
//! `push` for created cards); [`Game::rearrange_hand`] is the missing drag.
//!
//! Everything that depends on the position of a hand card:
//!
//! | what | Lua | rule |
//! |------|-----|------|
//! | played-card order | state_events.lua:392/463 (highlighted sorted by `T.x`), :600 (`scoring_hand` sorted by `T.x`) | played cards enter `G.play` left to right and score left to right; kickers never score, so only the order of the SCORING cards (and Stone cards) matters |
//! | per-card scoring | state_events.lua:670-777 | per card: Red-seal and joker retriggers, then per repetition the card's own chips / mult / x_mult / edition, then each joker's `individual` effect; mult is a running value, so `+mult` and `xmult` do not commute |
//! | Hanging Chad | card.lua:3352 | retriggers `scoring_hand[1]`, the LEFTMOST scoring card (a Stone or debuffed card counts) |
//! | Photograph | card.lua:3094-3098 | x2 on the first FACE card of `scoring_hand` in scoring order |
//! | held-card order | state_events.lua:784-872 | `G.hand.cards` left to right: Steel x1.5, then per joker Baron x1.5 / Shoot the Moon +13 / Raised Fist; Red-seal and Mime retriggers |
//! | Raised Fist | card.lua:3321-3326 | the lowest-ranked held card, and among equal ranks the LAST in hand order (`>=`), carries the +2*rank (so its own retriggers repeat it) |
//! | Death | card.lua:1112-1117 | copies the RIGHTMOST highlighted card (`T.x` compare) onto the other |
//! | random picks over hand cards | misc_functions.lua:253-268 / :206-217 | `pseudorandom_element` and `pseudoshuffle` sort by `sort_id` first: Familiar / Grim / Incantation / Immolate / The Hook / Cerulean Bell / Ouija / Sigil are order independent |
//! | draws consumed per card | state_events.lua:951-969 (Glass), Lucky / Bloodstone / 8 Ball ... | one draw per qualifying card in scoring order: the order decides WHICH card a draw lands on (which Glass card breaks, which Heart procs) |
//! | discards | state_events.lua:392-441 | highlighted sorted by `T.x`: Faceless / Green Joker fire on the LAST card, everything else per card; the discard pile order is erased by `pseudoshuffle`'s sort_id sort, so discard order never matters |
//! | end of round | state_events.lua:171-232 | Gold Card / Blue Seal per held card: sums and identical creations, order independent |
//!
//! # 2. What this module adds
//!
//! * [`Game::rearrange_hand`] / [`Game::move_hand_card`]: the drag (legal when a
//!   hand is on the table: `SelectingHand`, or an open Arcana / Spectral pack
//!   that dealt one).
//! * [`CardOrder`]: an arrangement of one play (the order of the played cards
//!   and of the held cards) and [`Game::apply_card_order`], which seats it
//!   without moving any card out of the slots it occupies (the played cards
//!   keep their slot SET, so the positions handed to `play` stay valid).
//! * [`Game::arrange_death_targets`]: the drag a human does to choose which of
//!   two cards Death copies.
//! * The exact best-arrangement solver (section 3 of this module's second half).

use crate::game::{Game, State};

/// One arrangement of a play: the hand slots the play occupies are unchanged,
/// only WHICH card sits in which slot.
///
/// * `played[k]` = the current hand index of the card that should become the
///   k-th played card (scoring order, left to right); a permutation of the
///   play's positions.
/// * `held[k]` = the current hand index of the card that should become the
///   k-th held card; a permutation of the held cards that take part (the face
///   down held cards are left where they are and are not listed).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CardOrder {
    pub played: Vec<usize>,
    pub held: Vec<usize>,
}

impl CardOrder {
    /// The arrangement that changes nothing for a play at `positions` (any
    /// order) over a hand of `hand_len` cards, listing every held card.
    pub fn identity(positions: &[usize], hand_len: usize) -> CardOrder {
        let mut played = positions.to_vec();
        played.sort_unstable();
        let held = (0..hand_len).filter(|i| !played.contains(i)).collect();
        CardOrder { played, held }
    }
}

impl Game {
    /// Can the player drag hand cards right now? A hand has to be on the table:
    /// the selecting-hand state, or an Arcana / Spectral pack that dealt one
    /// (`G.hand` is the pack's target area then; the cards are draggable like
    /// any hand card). Not during shop, blind select, round-end or game over.
    pub fn can_rearrange_hand(&self) -> bool {
        if self.hand.is_empty() {
            return false;
        }
        match self.state {
            State::SelectingHand => true,
            State::PackOpen => self
                .pack
                .as_ref()
                .is_some_and(|p| p.hand_dealt && matches!(p.kind, "Arcana" | "Spectral")),
            _ => false,
        }
    }

    /// Seat the hand in a new arrangement: `perm[k]` is the CURRENT index of the
    /// card that ends up at index `k`. This is the outcome of any sequence of
    /// drags (`align_cards` + `table.sort` by `T.x`). Returns `false` (and
    /// changes nothing) when no drag is possible or `perm` is not a
    /// permutation of `0..hand.len()`.
    ///
    /// The arrangement lasts until the engine next re-sorts the hand (every
    /// draw into it, see the module docs), exactly like the real game.
    pub fn rearrange_hand(&mut self, perm: &[usize]) -> bool {
        let n = self.hand.len();
        if !self.can_rearrange_hand() || perm.len() != n {
            return false;
        }
        let mut seen = vec![false; n];
        for &p in perm {
            if p >= n || seen[p] {
                return false;
            }
            seen[p] = true;
        }
        if perm.iter().enumerate().all(|(k, &p)| k == p) {
            return true;
        }
        let old = std::mem::take(&mut self.hand);
        self.hand = perm.iter().map(|&p| old[p]).collect();
        true
    }

    /// One drag: the card at index `from` is dropped so that it ends at index
    /// `to` (the cards in between shift by one). `false` when no drag is possible
    /// or an index is out of range.
    pub fn move_hand_card(&mut self, from: usize, to: usize) -> bool {
        let n = self.hand.len();
        if !self.can_rearrange_hand() || from >= n || to >= n {
            return false;
        }
        if from != to {
            let c = self.hand.remove(from);
            self.hand.insert(to, c);
        }
        true
    }

    /// The permutation (for [`Game::rearrange_hand`]) that seats `order` for a
    /// play at `positions`: the play's slots keep their set, the card order
    /// inside them becomes `order.played`; the listed held cards are re-seated
    /// among the slots they occupy in `order.held` order; unlisted cards stay.
    /// `None` when `order` does not describe a rearrangement of this play.
    pub fn card_order_permutation(&self, positions: &[usize], order: &CardOrder) -> Option<Vec<usize>> {
        let n = self.hand.len();
        let mut play: Vec<usize> = positions.to_vec();
        play.sort_unstable();
        if play.is_empty() || play.windows(2).any(|w| w[0] == w[1]) || play.iter().any(|&p| p >= n) {
            return None;
        }
        if !is_perm_of(&order.played, &play) {
            return None;
        }
        // Held slots that take part: the slots of the listed held cards.
        let mut held_slots: Vec<usize> = order.held.clone();
        held_slots.sort_unstable();
        if held_slots.windows(2).any(|w| w[0] == w[1])
            || held_slots.iter().any(|&h| h >= n || play.contains(&h))
        {
            return None;
        }
        let mut perm: Vec<usize> = (0..n).collect();
        for (k, &slot) in play.iter().enumerate() {
            perm[slot] = order.played[k];
        }
        for (k, &slot) in held_slots.iter().enumerate() {
            perm[slot] = order.held[k];
        }
        Some(perm)
    }

    /// Seat `order` for a play at `positions` (see
    /// [`Game::card_order_permutation`]). The positions stay valid: the play
    /// still occupies the same slots. `false` and no change when the order is
    /// malformed or no drag is possible.
    pub fn apply_card_order(&mut self, positions: &[usize], order: &CardOrder) -> bool {
        match self.card_order_permutation(positions, order) {
            Some(p) => self.rearrange_hand(&p),
            None => false,
        }
    }

    /// The drag a human does before using Death: seat the card currently at
    /// hand index `source` at the RIGHT of the two selected cards, so that the
    /// game copies it onto the one at `dest` (card.lua:1112-1117 takes the
    /// rightmost highlighted card). When `source` already has the larger index
    /// nothing moves; otherwise the two cards trade places. Either way the two
    /// selected INDICES stay the same set (`{dest, source}`), and the card that
    /// sits at the larger of them is the former `source` card. Returns `false`
    /// (no change) for equal / out-of-range indices or when the drag is not
    /// possible.
    pub fn arrange_death_targets(&mut self, dest: usize, source: usize) -> bool {
        let n = self.hand.len();
        if dest >= n || source >= n || dest == source {
            return false;
        }
        if source > dest {
            return true;
        }
        if !self.can_rearrange_hand() {
            return false;
        }
        self.hand.swap(dest, source);
        true
    }
}

fn is_perm_of(a: &[usize], sorted: &[usize]) -> bool {
    if a.len() != sorted.len() {
        return false;
    }
    let mut b = a.to_vec();
    b.sort_unstable();
    b == sorted
}

// ===========================================================================
// 3. The best-arrangement solver
// ===========================================================================
//
// Goal: for a chosen set of cards to play, the arrangement (played order and held
// order) that is best by the exact luck-free preview: an order under which the play
// clears the blind beats one under which it does not, then a higher score, then
// more dollars, then the unarranged order.
//
// ## Structure (why it is cheap)
//
// A play is scored in phases: the `before` hooks, then the scoring cards one by one,
// then the held cards one by one, then the jokers. Chips are only ever ADDED, so the
// final score is `floor(chips * mult)` where the chips total and the dollars total
// do not depend on card order (given the position effects below); only the running
// MULT does. Every card's whole step (all repetitions, its own bonus / edition and
// every joker's per-card effect) is an affine map on the running mult,
// `m -> a*m + b` with `a >= 1`, `b >= 0`. Everything after the per-card phases is
// monotone in mult. So the best order of the per-card phases is the order that
// maximises the composition of those maps, and by the adjacent-exchange argument
// that is: purely additive maps first, then by decreasing `b / (a - 1)`; maps that
// share the ratio (the same fixed point) commute. Played and held phases are
// independent (a held step does not read the played order and the held composition
// is monotone in its input).
//
// Position-specific effects are the only thing that makes a card's own map depend on
// where it sits; they are enumerated as CONFIGURATIONS, each with its own measured
// maps:
// * Hanging Chad: the leftmost scoring card gets +1 retrigger (choose which);
// * Photograph: the first face card in scoring order gets x2 (choose which; a face
//   card that is also first wins both);
// * Raised Fist: the +2*rank lands on the LAST of the lowest-ranked held cards
//   (choose which of the tied cards is last).
// Inside one configuration the maps are fixed, the played order is found by trying
// the (at most 5!) feasible orders by composition, the held order by the ratio sort
// (or, with a Raised Fist tie, by trying which cards go before the pinned card).
//
// The per-card maps are MEASURED, not derived: `preview::score_core::<true>` records
// each card's step in situ (see `preview::Step`), so a joker that is added to the
// engine later is covered without touching this module, as long as its per-card
// effect is card-local. A board is order-insensitive when every pair of maps
// commutes and no position-specific joker is live: those cost one traced evaluation.
// Anything else costs one traced evaluation per configuration plus one evaluation
// per candidate, each candidate decided by the exact preview, never by the model.
//
// Proof of exactness: `tests/card_order.rs` compares the solver with brute force over
// every played and held order on thousands of random boards with random jokers
// (zero misses), and `tests/card_order_parity.rs` proves the preview equals the real
// game under any arrangement.
//
// Hidden information: a human cannot see a face-down card, so the solver may not
// either. Face-down held cards are left out of every evaluation and stay in their
// slots; a play that contains a face-down card keeps its played order.

use crate::card::{Card, Enhancement};
use crate::jokers::{Joker, JokerKind};
use crate::preview::{
    rows_for_hand, PlayPreview, Prep, Scratch, Selectability, Step, Subset, N_SUBSETS, SUBSETS,
};
use crate::rng::BalatroRng;

/// The arrangement search covers hands of up to this many cards (the masks are `u32`
/// over hand slots). A bigger hand is played in the arrangement it already has: the
/// preview is then exact for THAT arrangement (the same pass the play scores), the
/// search simply does not run. Hands that big are the naneinf piles of identical held
/// cards, where order cannot matter.
pub const SEARCH_MAX_HAND: usize = 32;

/// `best_held` with a Raised Fist tie tries every split of the free held cards before /
/// after the pinned card, `2^free` candidates, each with two sorts. Up to this many free
/// cards the enumeration is exact; beyond it the plain exchange sort with the pinned card
/// moved behind its tie set is used (a valid arrangement, scored by the same exact
/// preview, only possibly not the best). Measured: at 14 free cards one observation took
/// 2 s (every one of the 637 subsets pays it), at 8 about 1/64 of that.
pub const HELD_ENUM_MAX: usize = 8;

static ABLATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// TEST SUPPORT (teeth): switch parts of the solver off so that tests can show the
/// brute-force comparison notices each of them. Bit 1: ignore Hanging Chad, 2:
/// ignore Photograph, 4: ignore Raised Fist, 8: never reorder the held cards, 16:
/// never reorder the scoring cards by their maps. 0 (the default) is the real solver.
#[doc(hidden)]
pub fn set_solver_ablation(bits: u8) {
    ABLATE.store(bits, std::sync::atomic::Ordering::Relaxed);
}

static SOLVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SEARCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REASONS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Why searches ran: [none, hanging chad, photograph, raised fist ties, played maps out of order, held maps out of order].
pub fn solver_reasons() -> [u64; 6] {
    std::array::from_fn(|i| REASONS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// Diagnostics: (plays solved, plays that needed the search, scoring passes run)
/// since the process started (or the last [`reset_solver_counters`]).
pub fn solver_counters() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (SOLVES.load(Relaxed), SEARCHES.load(Relaxed), PASSES.load(Relaxed))
}

pub fn reset_solver_counters() {
    use std::sync::atomic::Ordering::Relaxed;
    SOLVES.store(0, Relaxed);
    SEARCHES.store(0, Relaxed);
    PASSES.store(0, Relaxed);
}

/// Result of [`Game::best_card_order`].
#[derive(Clone, Debug)]
pub struct BestCardOrder {
    /// The arrangement to seat before playing (apply with
    /// [`Game::apply_card_order`]).
    pub order: CardOrder,
    /// Luck-free preview of the play under `order`, `scoring_mask` in hand slots.
    pub preview: PlayPreview,
    /// The same play in the unarranged order.
    pub baseline: PlayPreview,
    /// `order` differs from the unarranged order.
    pub changed: bool,
    /// Scoring passes the search ran (1 for an order-insensitive board).
    pub evals: u32,
}

/// Which position-specific jokers act on the board, copies resolved.
#[derive(Clone, Copy, Debug, Default)]
struct Flags {
    hc: bool,
    photo: bool,
    rf: bool,
}

fn live_flags(jokers: &[Joker]) -> Flags {
    use crate::jokers_wave2::Kind as K2;
    use crate::jokers_wave6a::Kind as K6;
    use crate::jokers_wave7::Kind as K7;
    let mut f = Flags::default();
    for idx in 0..jokers.len() {
        let mut cur = idx;
        let mut depth = 0usize;
        let kind = loop {
            if jokers[cur].debuff {
                break None;
            }
            let target = match jokers[cur].kind {
                JokerKind::Blueprint => cur + 1,
                JokerKind::Brainstorm => 0,
                k => break Some(k),
            };
            if target >= jokers.len() || target == cur {
                break None;
            }
            depth += 1;
            if depth > jokers.len() + 1 {
                break None;
            }
            cur = target;
        };
        match kind {
            Some(JokerKind::W7(K7::HangingChad)) => f.hc = true,
            Some(JokerKind::W2(K2::Photograph)) => f.photo = true,
            Some(JokerKind::W6A(K6::RaisedFist)) => f.rf = true,
            _ => {}
        }
    }
    f
}

/// Two held cards of the same rank that the held-card effects cannot tell apart
/// (every held effect in the engine reads rank, enhancement, seal, edition and debuff):
/// which of them Raised Fist picks is then irrelevant.
fn held_equivalent(a: &Card, b: &Card) -> bool {
    a.id == b.id
        && a.enhancement == b.enhancement
        && a.seal == b.seal
        && a.edition == b.edition
        && a.debuff == b.debuff
        && a.vampired == b.vampired
        && a.perma_bonus == b.perma_bonus
}

/// `Card:is_face()` (card.lua:964-970).
fn is_face_card(c: &Card, pareidolia: bool) -> bool {
    !c.debuff && (pareidolia || (!(c.is_stone() && !c.vampired) && matches!(c.id, 11..=13)))
}

/// Exact lexicographic objective of the order search: clears the blind, then
/// score, then dollars. NaN scores rank last. `true` only for a STRICT improvement.
fn strictly_better(a: &PlayPreview, b: &PlayPreview) -> bool {
    if a.clears_blind != b.clears_blind {
        return a.clears_blind;
    }
    let key = |x: f64| if x.is_nan() { f64::NEG_INFINITY } else { x };
    let (sa, sb) = (key(a.score), key(b.score));
    if sa != sb {
        return sa > sb;
    }
    key(a.dollars) > key(b.dollars)
}

/// Maps in the domain the exchange argument covers (a >= 1, b >= 0, finite).
fn well_formed(p: &Step) -> bool {
    p.a.is_finite() && p.b.is_finite() && p.a >= 1.0 && p.b >= 0.0
}

/// `p` strictly before `q` improves the composition (additive-heavy first).
fn goes_before(p: &Step, q: &Step) -> bool {
    p.b * (q.a - 1.0) > q.b * (p.a - 1.0) * (1.0 + 1e-12)
}

fn compose<'a>(m0: f64, maps: impl IntoIterator<Item = &'a Step>) -> f64 {
    let mut m = m0;
    for s in maps {
        m = s.a * m + s.b;
    }
    m
}

/// Sort the non-identity entries of `ids` (with their maps) by the exchange rule,
/// leaving the identity entries where they are; stable among equals. Returns the
/// new id order.
fn sorted_in_place(ids: &[usize], maps: &[Step]) -> Vec<usize> {
    let slots: Vec<usize> = (0..ids.len()).filter(|&k| !maps[k].is_identity()).collect();
    let mut active: Vec<usize> = slots.clone();
    // insertion sort: stable and tolerant of the (tolerance-based) comparator
    for i in 1..active.len() {
        let mut j = i;
        while j > 0 && goes_before(&maps[active[j]], &maps[active[j - 1]]) {
            active.swap(j, j - 1);
            j -= 1;
        }
    }
    let mut out = ids.to_vec();
    for (slot, &k) in slots.iter().zip(active.iter()) {
        out[*slot] = ids[k];
    }
    out
}

/// All permutations of `0..n` in lexicographic order, identity first (n <= 5).
fn for_each_perm(n: usize, mut f: impl FnMut(&[usize])) {
    let mut a: Vec<usize> = (0..n).collect();
    loop {
        f(&a);
        let mut i = n.saturating_sub(1);
        while i >= 1 && a[i - 1] >= a[i] {
            i -= 1;
        }
        if i == 0 {
            break;
        }
        let mut j = n - 1;
        while a[j] <= a[i - 1] {
            j -= 1;
        }
        a.swap(i - 1, j);
        a[i..].reverse();
    }
}

/// The search state for one board: shared preparation, scratch and buffers.
pub(crate) struct OrderSolver {
    prep: Prep,
    sc: Scratch,
    rng: BalatroRng,
    flags: Flags,
    pareidolia: bool,
    buf: Vec<Card>,
    /// Scoring passes run (diagnostics).
    pub(crate) evals: u64,
}

/// One solved play.
pub(crate) struct Solved {
    /// `None` = the unarranged order is best.
    pub order: Option<CardOrder>,
    pub preview: PlayPreview,
    pub baseline: PlayPreview,
    pub evals: u32,
}

/// Raw per-play layout the evaluator needs.
struct Layout {
    /// Hand slots of the held cards, ascending.
    held: Vec<usize>,
}

impl OrderSolver {
    pub(crate) fn new(g: &Game) -> OrderSolver {
        let prep = Prep::new(g, None);
        let sc = Scratch::new(&prep.levels);
        let mut flags = live_flags(&prep.jokers);
        let ab = ABLATE.load(std::sync::atomic::Ordering::Relaxed);
        flags.hc &= ab & 1 == 0;
        flags.photo &= ab & 2 == 0;
        flags.rf &= ab & 4 == 0;
        let pareidolia = prep.globals.pareidolia;
        OrderSolver {
            prep,
            sc,
            rng: BalatroRng::new_preview(),
            flags,
            pareidolia,
            buf: Vec::with_capacity(32),
            evals: 0,
        }
    }

    /// Score one arrangement: `played_order` lists the played hand slots in scoring
    /// order, `held_vis` the visible held slots in held order (the face-down held
    /// cards stay in their own slots and take no part). `drop_fd` leaves the
    /// face-down held cards out of the evaluation (the leak-free search); the
    /// reporting pass keeps them in.
    fn eval<const TRACED: bool>(
        &mut self,
        hand: &[Card],
        lay: &Layout,
        played_order: &[usize],
        held_vis: &[usize],
        drop_fd: bool,
    ) -> PlayPreview {
        let n = played_order.len();
        self.buf.clear();
        for &p in played_order {
            self.buf.push(hand[p]);
        }
        let mut drop = 0u32;
        let mut next = 0usize;
        for (j, &slot) in lay.held.iter().enumerate() {
            if hand[slot].face_down {
                if drop_fd {
                    drop |= 1 << (n + j);
                }
                self.buf.push(hand[slot]);
            } else {
                self.buf.push(hand[held_vis[next]]);
                next += 1;
            }
        }
        debug_assert_eq!(next, held_vis.len());
        let mut sub = Subset { len: n as u8, idx: [0; 5] };
        for i in 0..n {
            sub.idx[i] = i as u8;
        }
        self.evals += 1;
        let mut pv = if TRACED {
            self.prep.run_on_traced(&self.buf, &mut self.sc, &mut self.rng, &sub, drop)
        } else {
            self.prep.run_on(&self.buf, &mut self.sc, &mut self.rng, &sub, drop)
        };
        // scoring_mask: synthetic slot i -> the hand slot the card came from
        let mut mask = 0u32;
        for i in 0..n {
            if pv.scoring_mask & (1 << i) != 0 {
                mask |= 1 << played_order[i];
            }
        }
        pv.scoring_mask = mask;
        pv
    }

    /// Solve one play of `hand` (positions in `sub`).
    ///
    /// The unarranged play is scored once with the trace on (the same cost as a plain
    /// preview plus a few stores). When that single pass shows that no order can change
    /// the objective, that is the whole cost and nothing is allocated; otherwise the
    /// search runs ([`OrderSolver::search`]).
    pub(crate) fn solve(&mut self, hand: &[Card], sub: &Subset) -> Solved {
        let n = sub.len as usize;
        let evals0 = self.evals;
        let mut fd_mask = 0u32; // face-down HELD cards, as hand slots
        let mut played_fd = false;
        for (slot, c) in hand.iter().enumerate().take(32) {
            if c.face_down {
                if sub.mask() & (1 << slot) != 0 {
                    played_fd = true;
                } else {
                    fd_mask |= 1 << slot;
                }
            }
        }
        self.evals += 1;
        let base = self.prep.run_on_traced(hand, &mut self.sc, &mut self.rng, sub, fd_mask);
        let reason = if base.debuffed_hand || !base.valid || hand.len() > SEARCH_MAX_HAND {
            0
        } else {
            self.order_may_matter(hand, sub, n, played_fd, fd_mask)
        };
        if reason == 0 {
            let (preview, baseline) = if fd_mask != 0 {
                // report with the face-down cards back in (flags for the observation)
                self.evals += 1;
                let pv = self.prep.run_on(hand, &mut self.sc, &mut self.rng, sub, 0);
                (pv, pv)
            } else {
                (base, base)
            };
            SOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            PASSES.fetch_add(self.evals - evals0, std::sync::atomic::Ordering::Relaxed);
            return Solved { order: None, preview, baseline, evals: (self.evals - evals0) as u32 };
        }
        SEARCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        REASONS[reason as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let solved = self.search(hand, sub, base, fd_mask, played_fd, evals0);
        SOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PASSES.fetch_add(solved.evals as u64, std::sync::atomic::Ordering::Relaxed);
        solved
    }

    /// Allocation-free test on the borrowed trace of the unarranged pass: can ANY
    /// arrangement of this play change the objective? (False positives only cost a
    /// search; a false negative would be a miss, so every condition is conservative.)
    fn order_may_matter(&self, hand: &[Card], sub: &Subset, n: usize, played_fd: bool, fd_mask: u32) -> u8 {
        let tr = &self.sc.trace;
        let ab = ABLATE.load(std::sync::atomic::Ordering::Relaxed);
        let sbits = tr.scoring_bits;
        let ns = sbits.count_ones() as usize;
        // played cards
        if !played_fd && ns >= 2 {
            if self.flags.hc {
                return 1;
            }
            if self.flags.photo {
                // is any scoring card a face card?
                for i in 0..n {
                    if sbits & (1 << i) != 0 && is_face_card(&hand[sub.idx[i] as usize], self.pareidolia) {
                        return 2;
                    }
                }
            }
            if ab & 16 == 0 {
                // already in the exchange order? (no adjacent pair that a swap improves)
                let mut prev: Option<Step> = None;
                for i in 0..n {
                    if sbits & (1 << i) == 0 {
                        continue;
                    }
                    let s = tr.play[i].filter(|s| s.active).unwrap_or(Step::ID);
                    if s.is_identity() {
                        continue;
                    }
                    if !well_formed(&s) || prev.as_ref().is_some_and(|p| goes_before(&s, p)) {
                        return 4;
                    }
                    prev = Some(s);
                }
            }
        }
        // held cards (the visible ones; a DNA copy appended after them is not movable)
        if ab & 8 == 0 {
            let vis = hand
                .iter()
                .enumerate()
                .take(32)
                .filter(|(s, _)| sub.mask() & (1 << s) == 0 && fd_mask & (1 << s) == 0)
                .count();
            if vis >= 2 {
                if self.flags.rf {
                    // two or more cards share the lowest rank?
                    let mut min_id = i32::MAX;
                    let mut count = 0usize;
                    let mut rep: Option<&Card> = None;
                    let mut distinct = false;
                    for (s, c) in hand.iter().enumerate().take(32) {
                        if sub.mask() & (1 << s) != 0 || fd_mask & (1 << s) != 0 || c.enhancement == Enhancement::Stone {
                            continue;
                        }
                        if c.id < min_id {
                            min_id = c.id;
                            count = 1;
                            rep = Some(c);
                            distinct = false;
                        } else if c.id == min_id {
                            count += 1;
                            if !held_equivalent(rep.unwrap(), c) {
                                distinct = true;
                            }
                        }
                    }
                    if count >= 2 && distinct {
                        return 3;
                    }
                }
                let mut prev: Option<Step> = None;
                for j in 0..vis.min(tr.held.len()) {
                    let s = if tr.held[j].active { tr.held[j] } else { Step::ID };
                    if s.is_identity() {
                        continue;
                    }
                    if !well_formed(&s) || prev.as_ref().is_some_and(|p| goes_before(&s, p)) {
                        return 5;
                    }
                    prev = Some(s);
                }
            }
        }
        0
    }

    /// The search proper. `base` is the traced unarranged pass.
    fn search(
        &mut self,
        hand: &[Card],
        sub: &Subset,
        base: PlayPreview,
        fd_mask: u32,
        played_fd: bool,
        evals0: u64,
    ) -> Solved {
        let n = sub.len as usize;
        let played0: Vec<usize> = sub.idx[..n].iter().map(|&i| i as usize).collect();
        let held_slots: Vec<usize> =
            (0..hand.len().min(32)).filter(|s| sub.mask() & (1 << s) == 0).collect();
        let lay = Layout { held: held_slots };
        let held_vis0: Vec<usize> =
            lay.held.iter().copied().filter(|&s| !hand[s].face_down).collect();
        let any_held_fd = fd_mask != 0;

        let identity = CardOrder { played: played0.clone(), held: held_vis0.clone() };
        let mut best = base;
        let mut best_order = identity.clone();

        macro_rules! finish {
            () => {{
                let unchanged = best_order == identity;
                let (preview, baseline) = if any_held_fd {
                    // Reporting pass: face-down held cards back in.
                    let pv = self.eval::<false>(hand, &lay, &best_order.played, &best_order.held, false);
                    let bl = if unchanged {
                        pv
                    } else {
                        self.eval::<false>(hand, &lay, &played0, &held_vis0, false)
                    };
                    (pv, bl)
                } else {
                    (best, base)
                };
                return Solved {
                    order: if unchanged { None } else { Some(best_order) },
                    preview,
                    baseline,
                    evals: (self.evals - evals0) as u32,
                };
            }};
        }

        // ---- what the traced pass says ----
        let tr = self.sc.trace.clone();
        let sbits = tr.scoring_bits;
        let s_idx: Vec<usize> = (0..n).filter(|&i| sbits & (1 << i) != 0).collect();
        let pmap = |i: usize| tr.play[i].filter(|s| s.active).unwrap_or(Step::ID);
        let ns = s_idx.len();

        // Raised Fist tie set among the visible held cards (the last of them in held
        // order carries the +2*rank).
        let ties: Vec<usize> = if self.flags.rf {
            let min_id = held_vis0
                .iter()
                .filter(|&&s| hand[s].enhancement != Enhancement::Stone)
                .map(|&s| hand[s].id)
                .min();
            match min_id {
                Some(m) => held_vis0
                    .iter()
                    .copied()
                    .filter(|&s| hand[s].enhancement != Enhancement::Stone && hand[s].id == m)
                    .collect(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        // Raised Fist with tied lowest ranks: the +2*rank lands on the LAST tied card.
        // `rf_pinned`: a tie exists, so the arrangement must keep the carrier last among
        // them; `rf_distinct`: the tied cards also differ in a way a held effect sees, so
        // WHICH card carries it matters (otherwise the carrier is interchangeable).
        let rf_pinned = ties.len() >= 2;
        let rf_distinct =
            rf_pinned && ties.iter().any(|&t| !held_equivalent(&hand[ties[0]], &hand[t]));
        let faces: Vec<usize> = s_idx
            .iter()
            .map(|&i| played0[i])
            .filter(|&p| is_face_card(&hand[p], self.pareidolia))
            .collect();
        let hc_cfg = self.flags.hc && ns >= 2 && !played_fd;
        let ph_cfg = self.flags.photo && ns >= 2 && !faces.is_empty() && !played_fd;

        let pm_base: Vec<Step> = s_idx.iter().map(|&i| pmap(i)).collect();
        let hm_base: Vec<Step> = (0..held_vis0.len())
            .map(|j| tr.held.get(j).copied().filter(|s| s.active).unwrap_or(Step::ID))
            .collect();
        // "no order can do better": every adjacent pair of non-identity maps is already in
        // the exchange order (ties and commuting maps count as in order)
        let commuting = |maps: &[Step]| -> bool {
            let v: Vec<&Step> = maps.iter().filter(|m| !m.is_identity()).collect();
            v.iter().all(|m| well_formed(m)) && v.windows(2).all(|w| !goes_before(w[1], w[0]))
        };
        let ab = ABLATE.load(std::sync::atomic::Ordering::Relaxed);
        let p_sens = !played_fd
            && ns >= 2
            && (hc_cfg || ph_cfg || (ab & 16 == 0 && !commuting(&pm_base)));
        let h_sens = ab & 8 == 0 && held_vis0.len() >= 2 && (rf_distinct || !commuting(&hm_base));
        if !p_sens && !h_sens {
            finish!();
        }

        // ---- configurations ----
        // (hc target, photograph target) over the played cards, as hand slots.
        let mut pcfgs: Vec<(Option<usize>, Option<usize>)> = Vec::new();
        if p_sens {
            let xs: Vec<Option<usize>> = if hc_cfg {
                s_idx.iter().map(|&i| Some(played0[i])).collect()
            } else {
                vec![None]
            };
            for x in xs {
                if ph_cfg {
                    match x {
                        Some(xc) if faces.contains(&xc) => pcfgs.push((x, Some(xc))),
                        _ => {
                            for &y in &faces {
                                pcfgs.push((x, Some(y)));
                            }
                        }
                    }
                } else {
                    pcfgs.push((x, None));
                }
            }
        } else {
            pcfgs.push((None, None));
        }
        let zcfgs: Vec<Option<usize>> = if h_sens && rf_distinct {
            ties.iter().map(|&z| Some(z)).collect()
        } else if h_sens && rf_pinned {
            vec![ties.last().copied()]
        } else {
            vec![None]
        };

        for &(x, y) in &pcfgs {
            for &z in &zcfgs {
                // representative arrangement of this configuration
                let rep_played = if x.is_none() && y.is_none() {
                    played0.clone()
                } else {
                    let mut v: Vec<usize> = Vec::with_capacity(n);
                    if let Some(x) = x {
                        v.push(x);
                    }
                    if let Some(y) = y
                        && Some(y) != x
                    {
                        v.push(y);
                    }
                    let in_s = |p: usize| s_idx.iter().any(|&i| played0[i] == p);
                    for &p in &played0 {
                        if in_s(p) && !v.contains(&p) {
                            v.push(p);
                        }
                    }
                    for &p in &played0 {
                        if !in_s(p) {
                            v.push(p);
                        }
                    }
                    v
                };
                let rep_held = match z {
                    None => held_vis0.clone(),
                    Some(z) => {
                        let mut v: Vec<usize> =
                            held_vis0.iter().copied().filter(|&h| h != z).collect();
                        match v.iter().rposition(|h| ties.contains(h)) {
                            Some(k) => v.insert(k + 1, z),
                            None => v.push(z),
                        }
                        v
                    }
                };
                // measure the maps under this configuration
                let (rep_pv, rtr) = if rep_played == played0 && rep_held == held_vis0 {
                    (base, tr.clone())
                } else {
                    let pv = self.eval::<true>(hand, &lay, &rep_played, &rep_held, true);
                    (pv, self.sc.trace.clone())
                };
                if strictly_better(&rep_pv, &best) {
                    best = rep_pv;
                    best_order = CardOrder { played: rep_played.clone(), held: rep_held.clone() };
                }
                if rep_pv.debuffed_hand || rtr.scoring_bits != tr_bits_of(&rep_played, &played0, sbits) {
                    continue; // the representative changed what scores: not comparable
                }
                // ---- played order for this configuration ----
                let mut cand_played = rep_played.clone();
                if p_sens {
                    let slots: Vec<usize> = (0..n)
                        .filter(|&k| s_idx.iter().any(|&i| played0[i] == rep_played[k]))
                        .collect();
                    let ids: Vec<usize> = slots.iter().map(|&k| rep_played[k]).collect();
                    let maps: Vec<Step> = slots
                        .iter()
                        .map(|&k| rtr.play[k].filter(|s| s.active).unwrap_or(Step::ID))
                        .collect();
                    let new_ids = if maps.iter().all(well_formed) {
                        if x.is_none() && y.is_none() {
                            sorted_in_place(&ids, &maps)
                        } else {
                            best_constrained(&ids, &maps, x, y, &faces)
                        }
                    } else {
                        // out of the exchange argument's domain: try every order
                        best_constrained(&ids, &maps, None, None, &[])
                    };
                    for (&slot, &id) in slots.iter().zip(new_ids.iter()) {
                        cand_played[slot] = id;
                    }
                }
                // ---- held order for this configuration ----
                let mut cand_held = rep_held.clone();
                if h_sens && rtr.held.len() >= rep_held.len() {
                    let hmaps: Vec<Step> = (0..rep_held.len())
                        .map(|j| if rtr.held[j].active { rtr.held[j] } else { Step::ID })
                        .collect();
                    if hmaps.iter().all(well_formed) {
                        cand_held = best_held(&rep_held, &hmaps, z, &ties);
                    }
                }
                if cand_played == rep_played && cand_held == rep_held {
                    continue;
                }
                let pv = self.eval::<false>(hand, &lay, &cand_played, &cand_held, true);
                if strictly_better(&pv, &best) {
                    best = pv;
                    best_order = CardOrder { played: cand_played, held: cand_held };
                }
            }
        }
        finish!();
    }
}

// The scoring bits are indexed by play position, so they are comparable between two
// arrangements only as a set of CARDS. (`sbits` belongs to the unarranged order.)
fn tr_bits_of(rep_played: &[usize], played0: &[usize], sbits: u8) -> u8 {
    let mut out = 0u8;
    for (k, p) in rep_played.iter().enumerate() {
        let i = played0.iter().position(|q| q == p).unwrap();
        if sbits & (1 << i) != 0 {
            out |= 1 << k;
        }
    }
    out
}

/// Best order of `ids` (scoring cards, hand slots) under the constraints of one
/// configuration: `x` first if given; if `y` is given, `y` precedes every other
/// face card. Tries every feasible order (identity first, so ties keep the given
/// order) and maximises the composition of the maps.
fn best_constrained(
    ids: &[usize],
    maps: &[Step],
    x: Option<usize>,
    y: Option<usize>,
    faces: &[usize],
) -> Vec<usize> {
    let n = ids.len();
    let mut best_val = f64::NEG_INFINITY;
    let mut best: Vec<usize> = ids.to_vec();
    for_each_perm(n, |p| {
        if let Some(x) = x
            && ids[p[0]] != x
        {
            return;
        }
        if let Some(y) = y {
            // y must come before every other face card
            let pos_y = p.iter().position(|&k| ids[k] == y).unwrap();
            for (pos, &k) in p.iter().enumerate() {
                if ids[k] != y && faces.contains(&ids[k]) && pos < pos_y {
                    return;
                }
            }
        }
        let v = compose(1.0, p.iter().map(|&k| &maps[k]));
        if best_val == f64::NEG_INFINITY || v > best_val * (1.0 + 1e-12) {
            best_val = v;
            best = p.iter().map(|&k| ids[k]).collect();
        }
    });
    best
}

/// Best held order: the exchange sort, with the Raised Fist card `z` pinned after
/// every other card of its tie set `ties`.
fn best_held(rep: &[usize], maps: &[Step], z: Option<usize>, ties: &[usize]) -> Vec<usize> {
    let Some(z) = z else {
        return sorted_in_place(rep, maps);
    };
    // Identity cards go first (they satisfy "before z" for free); z always takes
    // part so that the constraint is explicit.
    let mut front: Vec<usize> = Vec::new();
    let mut act: Vec<(usize, Step)> = Vec::new();
    for (k, &id) in rep.iter().enumerate() {
        if id != z && maps[k].is_identity() {
            front.push(id);
        } else {
            act.push((id, maps[k]));
        }
    }
    let zi = act.iter().position(|(id, _)| *id == z).unwrap();
    // cards that must precede z
    let must: Vec<usize> =
        (0..act.len()).filter(|&i| i != zi && ties.contains(&act[i].0)).collect();
    let free: Vec<usize> = (0..act.len()).filter(|&i| i != zi && !must.contains(&i)).collect();
    if free.len() > HELD_ENUM_MAX {
        // beyond the enumeration: the plain sort with z moved behind its tie set
        let ids: Vec<usize> = act.iter().map(|a| a.0).collect();
        let ms: Vec<Step> = act.iter().map(|a| a.1).collect();
        let mut v = sorted_in_place(&ids, &ms);
        v.retain(|&i| i != z);
        let last = v.iter().rposition(|i| ties.contains(i)).map(|k| k + 1).unwrap_or(0);
        v.insert(last, z);
        let mut out = front;
        out.extend(v);
        return out;
    }
    let sort_idx = |idx: &mut Vec<usize>| {
        for i in 1..idx.len() {
            let mut j = i;
            while j > 0 && goes_before(&act[idx[j]].1, &act[idx[j - 1]].1) {
                idx.swap(j, j - 1);
                j -= 1;
            }
        }
    };
    let mut best_val = f64::NEG_INFINITY;
    let mut best_seq: Vec<usize> = Vec::new();
    for mask in 0u32..(1u32 << free.len()) {
        let mut before: Vec<usize> = must.clone();
        let mut after: Vec<usize> = Vec::new();
        for (b, &f) in free.iter().enumerate() {
            if mask & (1 << b) != 0 {
                before.push(f);
            } else {
                after.push(f);
            }
        }
        sort_idx(&mut before);
        sort_idx(&mut after);
        let v = compose(
            1.0,
            before
                .iter()
                .map(|&i| &act[i].1)
                .chain(std::iter::once(&act[zi].1))
                .chain(after.iter().map(|&i| &act[i].1)),
        );
        if best_val == f64::NEG_INFINITY || v > best_val * (1.0 + 1e-12) {
            best_val = v;
            best_seq = before
                .iter()
                .copied()
                .chain(std::iter::once(zi))
                .chain(after.iter().copied())
                .collect();
        }
    }
    let mut out = front;
    out.extend(best_seq.into_iter().map(|i| act[i].0));
    out
}

impl Game {
    /// The best arrangement of one play, by the exact luck-free preview (see the
    /// module docs, section 3). `positions` are hand slots, any order. `None` when
    /// the selection is not playable under the environment's rules (state, size,
    /// forced cards) or no hand is on the table.
    pub fn best_card_order(&self, positions: &[usize]) -> Option<BestCardOrder> {
        let sub = Subset::from_positions(positions)?;
        let sel = Selectability::new(self)?;
        if !sel.allows(&sub) {
            return None;
        }
        let mut solver = OrderSolver::new(self);
        let s = solver.solve(&self.hand, &sub);
        let changed = s.order.is_some();
        let order = s
            .order
            .unwrap_or_else(|| CardOrder { played: sub.to_vec(), held: self.visible_held(&sub) });
        Some(BestCardOrder {
            order,
            preview: s.preview,
            baseline: s.baseline,
            changed,
            evals: s.evals,
        })
    }

    /// The visible (not face-down) held slots of a play, ascending.
    fn visible_held(&self, sub: &Subset) -> Vec<usize> {
        (0..self.hand.len().min(32))
            .filter(|s| sub.mask() & (1 << s) == 0 && !self.hand[*s].face_down)
            .collect()
    }

    /// Luck-free previews of `subsets`, each under its own best arrangement (what
    /// the play WILL score once `auto_card_order` seats it). Same contract and
    /// output shape as [`Game::preview_subset_list`]; rows the environment would
    /// not let the player select are `PlayPreview::default()`.
    pub fn preview_subset_list_best_order(&self, subsets: &[Subset], out: &mut Vec<PlayPreview>) {
        out.clear();
        let Some(sel) = Selectability::new(self) else {
            out.resize(subsets.len(), PlayPreview::default());
            return;
        };
        let mut solver = OrderSolver::new(self);
        for sub in subsets {
            if !sel.allows(sub) {
                out.push(PlayPreview::default());
                continue;
            }
            out.push(solver.solve(&self.hand, sub).preview);
        }
    }

    /// [`Game::preview_subsets_into`] under the best arrangement of every subset.
    pub fn preview_subsets_best_order_into(&self, out: &mut Vec<PlayPreview>) {
        let n = rows_for_hand(self.hand.len());
        self.preview_subset_list_best_order(&SUBSETS[..n], out);
        out.resize(N_SUBSETS, PlayPreview::default());
    }
}
