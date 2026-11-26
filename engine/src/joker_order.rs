//! Joker ordering: when slot order matters, which slots may be touched, and
//! how to pick the best order from the exact luck-free preview.
//!
//! In the real game a player may drag jokers into any order at any time, for
//! free (`G.jokers` rearrange: pure array reorder, no RNG, no triggers). Slot
//! order is worth ~16 win-rate points for the current best net (see
//! the development log 1.2b), so the environment can either leave
//! ordering as a learned action or have the ENGINE choose it. This module is
//! the engine side: objectives, searches, and `Game::apply_joker_order`. It
//! adds code only; `Game::play` and the scoring path are untouched.
//!
//! # 1. Everything joker POSITION touches (ground truth: `vendor/balatro_src`)
//!
//! Scoring order (state_events.lua `evaluate_play`; engine: `scoring.rs` /
//! `preview::score_core`). The running state is only `(chips, mult)`; chips
//! are only ever ADDED, so the only non-commutative pair is `+mult` vs
//! `xmult` (and `+mult` vs a retrigger that repeats an earlier `+mult`).
//!
//! | phase (source)                                  | how slot order enters |
//! |--------------------------------------------------|-----------------------|
//! | `before` (:628-638)                              | jokers run left to right, each may mutate the PLAYED CARDS (Midas Mask turns scored faces to Gold, Vampire eats enhancements, DNA copies `full_hand[1]`) and its own scaling state. Two card-mutating jokers (Midas then Vampire) are order dependent. Space Joker level-up happens here. |
//! | per scored card, retriggers (:678)               | every joker's retrigger counts are summed: order independent. |
//! | per scored card, `individual` (:695)             | for each repetition of each card the jokers apply in slot order: a per-card `+mult` joker and a per-card `xmult` joker (Photograph, Triboulet, Idol, Ancient) are order dependent, interleaved with the card's own bonus/edition. |
//! | held cards (:802-869)                            | per held card: card's own `h_x_mult` (Steel) first, then jokers in slot order (Baron xmult, Shoot the Moon / Raised Fist +mult). Order dependent between +mult and xmult jokers; Mime retriggers are summed. |
//! | joker edition + `joker_main` + `other_joker` (:870-940) | per joker in slot order: Foil +chips / Holo +mult BEFORE the joker's own effect, Polychrome x1.5 AFTER it and after the `other_joker` pass. Baseball Card's x1.5 lands right after each UNCOMMON joker's turn, so it is positional relative to that joker, not to Baseball's own slot. This is the main order lever (add before multiply). |
//! | `after` (:1068)                                  | state only (Ice Cream, Seltzer): order independent. |
//!
//! Position-dependent copy semantics (card.lua:2304-2335, mirrored in
//! `jokers::calculate_joker_at`):
//! * **Blueprint** copies the joker immediately to its RIGHT (`cards[i+1]`),
//!   resolving chains (Blueprint -> Blueprint -> X). Last slot copies nothing.
//! * **Brainstorm** copies the LEFTMOST joker (`cards[1]`); nothing when it
//!   is itself leftmost.
//! * A copy runs the target's branch on the TARGET's own state, in the
//!   copier's slot (so a copied xmult is applied at the copier's turn),
//!   except branches gated `not context.blueprint` (scaling triggers,
//!   Madness/Dagger/Chicot, end-of-round, destroying_card...).
//! * The copied joker must be non-debuffed, and each hop re-checks debuff.
//!
//! Non-scoring positional effects (these decide what the macro may NOT
//! change):
//!
//! | effect | source | rule |
//! |--------|--------|------|
//! | **Ceremonial Dagger** destroys the joker to its RIGHT whenever a blind is selected and adds 2x its sell value to its own mult | card.lua:2561-2570 (`setting_blind`, `not context.blueprint`; engine `game.rs` `dispatch_setting_blind` `slice_right`) | PINNED. The Dagger and its current right neighbour are glued into one atomic block (the block may move, its inside may not), a Dagger in the last slot is pinned last (a joker placed behind it would be sacrificed), eternal neighbours are glued too (conservative). |
//! | Blueprint / Brainstorm copying a joker with a NON-SCORING branch (Riff-raff, Marble, Burglar, Cartomancer, Certificate, Hallucination, Mail-In Rebate, Diet Cola, Luchador, Perkeo, DNA, Space Joker, 8 Ball, Hiker, any `dollars`-paying joker...) | card.lua `calculate_joker` (blueprint passes the whole context) | The copy changes money / creation / levels / retriggers, not the score: the search keeps, for EVERY copier, the side-effect class of its copy target unchanged ([`copy_side_effect`], verified by `tests/joker_order_rules.rs`). Scoring-only targets may be swapped freely. The class is resolved structurally (debuffs ignored: a debuff can lift). |
//! | Amber Acorn flips and **shuffles** `G.jokers` three times with the `aajk` stream | blind.lua:190-205, engine `select_blind` | NOT constrained, but any order applied before `select_blind` is destroyed when the boss is Amber Acorn: re-apply after the blind is selected (the per-hand / per-play methods do this naturally). |
//! | Crimson Heart debuffs one random joker per hand | blind.lua:588-597 | The per-hand / per-play methods read the live `debuff` flags (the pick is already made when a hand is in view). The macro IGNORES transient debuffs (it keeps only the persistent `perishable && perish_tally == 0` one): the pick moves every hand. |
//! | random picks: Madness, Ankh, Hex, Wheel of Fortune, Ectoplasm, Invisible Joker, Crimson Heart, Perkeo | `pseudorandom_element` sorts by `sort_id` (creation order) before picking | Independent of slot order in the real game. NOTE the sim currently indexes `jokers` in SLOT order for several of these (known fidelity bug, being fixed separately): until then a reorder can change WHICH joker such a pick hits in the sim. The macro does not special-case it; run the env macro only after that fix. |
//! | end-of-round dollars (`calculate_dollar_bonus`), sell values, Joker Stencil, Swashbuckler, Abstract, joker count | card.lua / state_events.lua | sums / counts over the whole board: order independent. |
//! | **Bull / Bootstraps vs in-play dollar payers** (Business Card, Golden Ticket, Reserved Parking, Rough Gem, To Do List, Matador, Lucky / Gold-seal cards) | card.lua:4037 / :4046 read `G.GAME.dollars + G.GAME.dollar_buffer`; `ease_dollars` fills the buffer during the play | POSITIONAL, scoring-visible: a payer to the LEFT of Bull / Bootstraps (or any payer earlier in the card sequence) raises their bonus, a payer to the right does not. Not constrained: the per-play search uses the exact preview, which models the buffer (`score_core` hook 4 / `evaluate_play_boss`), and the macro scores it through the same path. |
//! | RNG draws inside scoring (Misprint, Lucky cards, Bloodstone...) | | draws are consumed in dispatch order, so a reorder permutes WHICH joker gets which draw. Expectation-neutral, and the luck-free preview never reads the real stream. |
//! | shop / pack / sell / buy hooks | button_callbacks.lua | slot order sets the iteration order of the hooks. Most results commute (Campfire, Flash, Red Card, Hologram... only add to their own counters), but NOT all: two creation hooks of one trigger compete for the same free consumable slot (Seance vs Superposition on an Ace straight flush: the first in slot order takes the free slot). The search does not model that: it ranks orders by score only (dollars break ties) and keeps a pair in its current relative order unless the score gains, so such a pair is only flipped when scoring wants it. Boards with two creation jokers of one trigger are rare; this is a known unguarded degree of freedom. |
//!
//! Round-state-gated scoring (what the macro objective must cover): Acrobat
//! (x3, `hands_left == 0`), Dusk (retrigger, `hands_left == 0`), Mystic
//! Summit (+15 mult at `discards_left == 0`), Card Sharp (x3 when the hand
//! type was already played this round) and Loyalty Card (x4 on every 6th
//! hand) change between hands, so an order that is right now can be wrong on
//! the last hand. See [`is_state_gated`] and the macro's "gates on" scenario
//! (last hand, no discards, repeated hand type, Loyalty about to fire; weight
//! 1 / hands per round), which is what keeps these jokers right between joker-
//! set changes; [`Game::joker_order_hand_dependent`] is the hybrid's per-hand
//! re-order trigger (copy jokers only).
//!
//! Hidden information: face-down hand cards (The Wheel / House / Mark / Fish)
//! are invisible to a human, so an order chosen from their identity would
//! leak them (the order is visible on the board). The per-play and per-hand
//! searches therefore run on a LEAK-FREE evaluator: no candidate play
//! contains a face-down card, face-down HELD cards are left out of the
//! held-card effects, [`Game::best_joker_order_for_play`] returns `None` for a
//! play that contains one (use the macro, which reads the public deck list),
//! and [`Game::best_joker_order_for_hand`] returns `None` when every
//! candidate play contains one (The House's first hand). The oracle
//! evaluator ([`OrderEval::new_oracle`]) sees them and exists for ceilings
//! and studies only.
//!
//! What the macro may touch, in one line: any permutation that keeps every
//! Dagger block intact and a Dagger-last pinned, and keeps every copier's
//! copy target inside the same side-effect class. Everything else is free.
//!
//! # 2. Objectives
//!
//! * (a) per play: [`Game::best_joker_order_for_play`] maximizes the exact
//!   luck-free preview score of one given play (tie-break: dollars, then the
//!   fewest inversions from the current order).
//! * (b) per hand state: [`Game::best_joker_order_for_hand`] maximizes the
//!   best play available in the current hand (alternating search over
//!   (order, play), see the method).
//! * (c) no hand in view: [`Game::best_joker_order_macro`] maximizes
//!   `sum_T w_T * mean_v ln(1 + score(T, v))` over reference hands of every
//!   hand type `T` (see [`macro_reference_hands`]), built only from public
//!   information: the jokers, hand levels, played-hand counters and the full
//!   deck list (all visible to a human in the deck view). `w_T` is the
//!   number of times the run played `T` plus a prior; a log-sum is
//!   scale-free (a x2 on a Pair counts like a x2 on a Flush) and the score
//!   of the order is the geometric-mean score over the plays the run
//!   actually makes.
//!
//! # 3. Search
//!
//! Units: every joker is a unit, except Dagger blocks (above). Units equal
//! in effect (same kind and state, e.g. two plain Jokers) are interchangeable
//! and enumerated once (multiset permutations). Up to
//! [`EXHAUSTIVE_LIMIT`] (= 6! = 720) distinct unit permutations are searched
//! exhaustively; beyond that a seeded hill-climb runs instead: two seeds
//! (the current order, and a greedy left-to-right construction that fixes, slot
//! by slot, the unit whose placement scores best with the rest left in current
//! order), each improved by best-improvement steps over the relocate (one unit
//! moved to any slot) and swap neighbourhoods, up to 40 rounds, exact preview
//! as the evaluator. Its gap against exhaustive search is measured in
//! `examples/joker_order_study.rs`.
//!
//! # 4. Measured quality and cost (22k harvested states, the development log section 2)
//!
//! Loss against the brute-force ceiling over every permitted order (best
//! available play, log2 score; mean / share of states >5% worse): purchase
//! order 0.182 / 23.7%; macro 0.037 / 6.7% (0.0002 bits and 0.0% on boards
//! without copy jokers, 24.9% with); per-hand (leak-free) 0.0043 / 0.8%; macro
//! + per-hand while a Blueprint/Brainstorm is owned 0.0039 / 0.7%. Per-call
//! CPU at 5 jokers: per-play ~50 us, per-hand ~0.3 ms, macro ~1 ms; from 6
//! jokers use the hill-climb (`*_with(120)`), which matched exhaustive search on
//! every study board and is 3-22x cheaper there. Amortized over a bot run the
//! hybrid costs ~90 us (natural runs) to ~170 us (copier-enriched mix) of CPU
//! per env step, most of it the macro at joker-set changes.
//!
//! # 5. Limits
//!
//! * The per-hand method (b) ranks every play of the first
//!   [`MAX_ORDER_SLOTS`] (12) hand slots (the preview's 218-row table up to
//!   8 cards, an enumeration beyond); hands over 12 cards are only partly
//!   covered, the per-play method (a) takes arbitrary positions.
//! * Matador's `debuffed_hand` branch and its `joker_main` payout are modeled
//!   (joker-branch sweep: `JokerContext::DebuffedHand`, `blind_triggered`), so
//!   its [`SIDE_EFFECT_COPY_KEYS`] entry is probed like the others.
//! * Do not wire an automatic order into the environment before the sim's
//!   slot-order random picks are made creation-order (see the table above).

use crate::card::{Card, Suit};
use crate::game::{Game, State};
use crate::hand_eval::{HandType, HAND_TYPES};
use crate::hand_fast::fast_eval;
use crate::jokers::{Joker, JokerKind};
use crate::preview::{base_subsets, PlayPreview, Prep, Scratch, Selectability, Subset, BASE_SLOTS};
use crate::rng::BalatroRng;

/// Largest number of distinct unit permutations searched exhaustively
/// (6! = 720). Beyond it the search is a seeded hill-climb.
pub const EXHAUSTIVE_LIMIT: usize = 720;

/// Joker keys whose branch has an effect OTHER than adding to chips / mult /
/// xmult / retrigger counts when reached through a Blueprint or Brainstorm:
/// dollars, consumable / card / joker creation, hand-level changes, card
/// mutation, scaling state, boss disabling, tags, hand / discard / hand-size
/// changes. Swapping a copier between two targets of different class (or
/// from a class member to a scoring-only joker) is NOT score-neutral in the
/// non-score outcomes, so the order search forbids it.
///
/// The list is conservative (a superset is safe). `tests/joker_order_rules.rs`
/// probes every implemented joker through a Blueprint copy in every context
/// the engine dispatches and fails if a joker that shows such an effect is
/// missing here.
pub const SIDE_EFFECT_COPY_KEYS: &[&str] = &[
    "j_8_ball",
    "j_burglar",
    "j_burnt",
    "j_business",
    "j_cartomancer",
    "j_certificate",
    "j_diet_cola",
    "j_dna",
    "j_faceless",
    "j_hallucination",
    "j_hiker",
    "j_luchador",
    "j_mail",
    "j_marble",
    // Dollars on `debuffed_hand` (card.lua:2735) and in `joker_main` (:3719).
    "j_matador",
    "j_perkeo",
    "j_reserved_parking",
    "j_riff_raff",
    "j_rough_gem",
    "j_seance",
    "j_space",
    "j_superposition",
    "j_ticket",
    "j_todo_list",
    "j_vagabond",
];

/// True for the copy jokers.
#[inline]
pub fn is_copier(kind: JokerKind) -> bool {
    matches!(kind, JokerKind::Blueprint | JokerKind::Brainstorm)
}

/// Side-effect class of a joker as a COPY TARGET: 0 = scoring-only (copying
/// it changes only chips / mult), `i + 1` = the kind at index `i` of
/// [`SIDE_EFFECT_COPY_KEYS`].
pub fn copy_side_effect(kind: JokerKind) -> u32 {
    let key = kind.key();
    SIDE_EFFECT_COPY_KEYS
        .iter()
        .position(|k| *k == key)
        .map_or(0, |i| i as u32 + 1)
}

/// `order` is a permutation of `0..n`.
pub fn is_permutation(order: &[usize], n: usize) -> bool {
    if order.len() != n || n > 64 {
        return false;
    }
    let mut seen = 0u64;
    for &o in order {
        if o >= n || seen & (1 << o) != 0 {
            return false;
        }
        seen |= 1 << o;
    }
    true
}

/// Inverse permutation: `inv[order[k]] = k`.
pub fn invert_order(order: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; order.len()];
    for (k, &o) in order.iter().enumerate() {
        inv[o] = k;
    }
    inv
}

/// Number of pairs in the wrong relative order versus the identity.
fn inversions(order: &[usize]) -> usize {
    let mut n = 0;
    for i in 0..order.len() {
        for j in i + 1..order.len() {
            if order[i] > order[j] {
                n += 1;
            }
        }
    }
    n
}

/// Structural copy-target resolution at new slot `pos` of `order` over
/// `jokers` (debuffs ignored): the final non-copier joker (index into
/// `jokers`) whose branch the slot executes, or `None`.
fn resolve_structural(jokers: &[Joker], order: &[usize], pos: usize) -> Option<usize> {
    let mut cur = pos;
    let mut depth = 0usize;
    loop {
        let j = &jokers[order[cur]];
        let target = match j.kind {
            JokerKind::Blueprint => cur + 1,
            JokerKind::Brainstorm => 0,
            _ => return Some(order[cur]),
        };
        if target >= order.len() || target == cur {
            return None;
        }
        depth += 1;
        if depth > order.len() + 1 {
            return None;
        }
        cur = target;
    }
}

/// Field-by-field equality of two jokers as far as scoring and every
/// dispatch can observe (kind, edition, stickers, debuff, all state slots).
fn same_joker(a: &Joker, b: &Joker) -> bool {
    a.kind == b.kind
        && a.edition == b.edition
        && a.eternal == b.eternal
        && a.perishable == b.perishable
        && a.rental == b.rental
        && a.perish_tally == b.perish_tally
        && a.debuff == b.debuff
        && a.mult.to_bits() == b.mult.to_bits()
        && a.t_mult.to_bits() == b.t_mult.to_bits()
        && a.t_chips.to_bits() == b.t_chips.to_bits()
        && a.x_mult.to_bits() == b.x_mult.to_bits()
        && a.chips.to_bits() == b.chips.to_bits()
        && a.extra.to_bits() == b.extra.to_bits()
        && a.hand_type == b.hand_type
        && a.hands_played_at_create == b.hands_played_at_create
        && a.to_do_hand == b.to_do_hand
        && a.invis_rounds == b.invis_rounds
        && a.pinned == b.pinned
}

// ---------------------------------------------------------------------------
// Search plan: units, pins, copy-class constraint.
// ---------------------------------------------------------------------------

/// What the order search may permute for one board.
#[derive(Clone, Debug)]
pub struct OrderPlan {
    n: usize,
    /// Atomic blocks of current slots (each ascending and contiguous).
    units: Vec<Vec<usize>>,
    /// Unit that must stay last (a Dagger with nothing to its right).
    tail: Option<usize>,
    /// Unit 0 is the leading run of PINNED jokers (challenge On a Knife's Edge; plus the Dagger
    /// glue of its last member): the joker area keeps pinned jokers leftmost whatever is dragged
    /// (cardarea.lua:528), so that unit must stay first and is never permuted.
    head: bool,
    /// Interchangeability class per unit.
    ucls: Vec<u32>,
    /// Copiers whose target class must not change: (copier slot, class).
    copy_guard: Vec<(usize, u32)>,
    jokers: Vec<Joker>,
}

impl OrderPlan {
    /// Build the plan for the jokers as seated now. `ignore_transient_debuff`
    /// is the macro's convention (see the module docs).
    pub fn new(jokers: &[Joker]) -> OrderPlan {
        let n = jokers.len();
        // Dagger glue.
        let is_dagger = |j: &Joker| j.kind.key() == "j_ceremonial";
        let mut units: Vec<Vec<usize>> = Vec::new();
        let mut i = 0;
        let lead = jokers.iter().take_while(|j| j.pinned).count();
        while i < n {
            let mut u = vec![i];
            if i == 0 && lead > 0 {
                u = (0..lead).collect();
            }
            while is_dagger(&jokers[*u.last().unwrap()]) && u.last().unwrap() + 1 < n {
                u.push(u.last().unwrap() + 1);
            }
            i = *u.last().unwrap() + 1;
            units.push(u);
        }
        let head = lead > 0;
        let tail = if n > 0 && is_dagger(&jokers[n - 1]) && !(head && units.len() == 1) {
            Some(units.len() - 1)
        } else {
            None
        };
        // Interchangeability classes: same joker sequence.
        let mut ucls = vec![0u32; units.len()];
        let mut reps: Vec<usize> = Vec::new();
        for (ui, u) in units.iter().enumerate() {
            let found = reps.iter().position(|&r| {
                units[r].len() == u.len()
                    && units[r].iter().zip(u).all(|(&a, &b)| same_joker(&jokers[a], &jokers[b]))
            });
            match found {
                Some(c) => ucls[ui] = c as u32,
                None => {
                    ucls[ui] = reps.len() as u32;
                    reps.push(ui);
                }
            }
        }
        // Copier guards (classes in the identity order).
        let identity: Vec<usize> = (0..n).collect();
        let mut copy_guard = Vec::new();
        for c in 0..n {
            if is_copier(jokers[c].kind) {
                let cls = resolve_structural(jokers, &identity, c)
                    .map_or(0, |t| copy_side_effect(jokers[t].kind));
                copy_guard.push((c, cls));
            }
        }
        OrderPlan { n, units, tail, head, ucls, copy_guard, jokers: jokers.to_vec() }
    }

    /// Number of atomic units.
    pub fn unit_count(&self) -> usize {
        self.units.len()
    }

    /// Whether a unit is pinned last.
    pub fn has_tail_pin(&self) -> bool {
        self.tail.is_some()
    }

    /// Number of Dagger blocks with more than one joker (glued).
    pub fn glued_blocks(&self) -> usize {
        self.units.iter().filter(|u| u.len() > 1).count()
    }

    /// Distinct unit permutations (what an exhaustive search would visit).
    pub fn distinct_orders(&self) -> u128 {
        let free: Vec<usize> = (0..self.units.len())
            .filter(|&u| Some(u) != self.tail && !(self.head && u == 0))
            .collect();
        let mut num: u128 = 1;
        for k in 2..=free.len() as u128 {
            num *= k;
        }
        let mut counts = std::collections::BTreeMap::new();
        for &u in &free {
            *counts.entry(self.ucls[u]).or_insert(0u128) += 1;
        }
        for (_, c) in counts {
            for k in 2..=c {
                num /= k;
            }
        }
        num
    }

    /// Does `order` respect every copy-class guard? (Dagger pins are
    /// structural: the search only ever builds orders from whole units.)
    pub fn allows(&self, order: &[usize]) -> bool {
        if self.copy_guard.is_empty() {
            return true;
        }
        let mut inv_buf = [0usize; 32];
        let inv: &[usize] = if order.len() <= 32 {
            for (k, &o) in order.iter().enumerate() {
                inv_buf[o] = k;
            }
            &inv_buf[..order.len()]
        } else {
            return self.allows_slow(order);
        };
        for &(c, cls) in &self.copy_guard {
            let now = resolve_structural(&self.jokers, order, inv[c])
                .map_or(0, |t| copy_side_effect(self.jokers[t].kind));
            if now != cls {
                return false;
            }
        }
        true
    }

    fn allows_slow(&self, order: &[usize]) -> bool {
        let inv = invert_order(order);
        self.copy_guard.iter().all(|&(c, cls)| {
            resolve_structural(&self.jokers, order, inv[c])
                .map_or(0, |t| copy_side_effect(self.jokers[t].kind))
                == cls
        })
    }

    fn expand(&self, unit_seq: &[usize], out: &mut Vec<usize>) {
        out.clear();
        for &u in unit_seq {
            out.extend_from_slice(&self.units[u]);
        }
    }
}

// ---------------------------------------------------------------------------
// Objective values and the generic search.
// ---------------------------------------------------------------------------

/// Objective value: primary (score or weighted log-score) and a secondary
/// tie-break (dollars; 0 for the macro).
#[derive(Clone, Copy, Debug)]
struct Val(f64, f64);

impl Val {
    const NEG: Val = Val(f64::NEG_INFINITY, 0.0);

    /// `self` strictly better than `o` (relative 1e-12 tolerance on the
    /// primary, then dollars).
    fn beats(&self, o: &Val) -> bool {
        // `Val::NEG` (a refused / not-yet-seen candidate) loses to every
        // finite value; the relative tolerance below would be NaN against it.
        if o.0 == f64::NEG_INFINITY {
            return self.0 > f64::NEG_INFINITY;
        }
        let tol = 1e-12 * o.0.abs().max(1.0);
        if self.0 > o.0 + tol {
            return true;
        }
        if self.0 < o.0 - tol {
            return false;
        }
        self.1 > o.1 + 1e-9
    }

    fn ties(&self, o: &Val) -> bool {
        !self.beats(o) && !o.beats(self)
    }
}

/// Result of one order search.
#[derive(Clone, Debug)]
pub struct OrderChoice {
    /// `order[k]` = CURRENT slot of the joker that should sit at slot `k`.
    pub order: Vec<usize>,
    /// Objective under `order` (score for the play / hand methods, weighted
    /// mean log-score for the macro).
    pub value: f64,
    /// Objective under the current order.
    pub baseline: f64,
    /// Different from the identity.
    pub changed: bool,
    /// `move_joker` calls `apply_joker_order` needs.
    pub moves: usize,
    /// Preview evaluations spent.
    pub evals: u64,
    /// The search was exhaustive over distinct unit permutations.
    pub exhaustive: bool,
    /// (hand method only) the play (hand positions) the order was tuned for.
    pub play: Option<Vec<usize>>,
}

fn next_permutation(a: &mut [u32]) -> bool {
    let n = a.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

/// Search the best order for `obj`. `obj(order)` scores a complete order.
fn search_best<O: FnMut(&[usize]) -> Val>(
    plan: &OrderPlan,
    obj: &mut O,
    limit: usize,
) -> (Vec<usize>, Val, Val, u64, bool) {
    let n = plan.n;
    let identity: Vec<usize> = (0..n).collect();
    let id_val = obj(&identity);
    let mut evals = 1u64;
    let mut best = identity.clone();
    let mut best_val = id_val;
    let mut best_inv = 0usize;
    let consider = |cand: &[usize], v: Val, best: &mut Vec<usize>, bv: &mut Val, bi: &mut usize| {
        if v.beats(bv) {
            *best = cand.to_vec();
            *bv = v;
            *bi = inversions(cand);
        } else if v.ties(bv) {
            let inv = inversions(cand);
            if inv < *bi {
                *best = cand.to_vec();
                *bv = v;
                *bi = inv;
            }
        }
    };

    let free: Vec<usize> = (0..plan.units.len())
        .filter(|&u| Some(u) != plan.tail && !(plan.head && u == 0))
        .collect();
    let distinct = plan.distinct_orders();
    let exhaustive = distinct <= limit as u128;
    let mut order_buf: Vec<usize> = Vec::with_capacity(n);

    if exhaustive {
        // Multiset permutations over unit classes (class ids are dense:
        // `OrderPlan::new` numbers them 0..K in order of first appearance).
        let kmax = plan.ucls.iter().copied().max().map_or(0, |m| m as usize + 1);
        let mut by_class: Vec<Vec<usize>> = vec![Vec::new(); kmax];
        for &u in &free {
            by_class[plan.ucls[u] as usize].push(u);
        }
        let mut arr: Vec<u32> = free.iter().map(|&u| plan.ucls[u]).collect();
        arr.sort_unstable();
        let mut seq: Vec<usize> = Vec::with_capacity(plan.units.len());
        let mut next: Vec<usize> = vec![0; kmax];
        loop {
            // Class sequence -> unit sequence (units of a class in index order).
            next.iter_mut().for_each(|x| *x = 0);
            seq.clear();
            for &c in &arr {
                let k = &mut next[c as usize];
                seq.push(by_class[c as usize][*k]);
                *k += 1;
            }
            if plan.head {
                seq.insert(0, 0);
            }
            if let Some(t) = plan.tail {
                seq.push(t);
            }
            plan.expand(&seq, &mut order_buf);
            if order_buf != identity && plan.allows(&order_buf) {
                let v = obj(&order_buf);
                evals += 1;
                consider(&order_buf, v, &mut best, &mut best_val, &mut best_inv);
            }
            if !next_permutation(&mut arr) {
                break;
            }
        }
        return (best, best_val, id_val, evals, true);
    }

    // ---- reduced search: seeded hill climb over unit sequences ----
    let mut try_seq = |seq: &[usize], evals: &mut u64, buf: &mut Vec<usize>| -> Val {
        plan.expand(seq, buf);
        if !plan.allows(buf) {
            return Val::NEG;
        }
        *evals += 1;
        obj(buf)
    };
    let tail_vec: Vec<usize> = plan.tail.into_iter().collect();
    let with_tail = |free_seq: &[usize]| -> Vec<usize> {
        let mut s: Vec<usize> = if plan.head { vec![0] } else { Vec::new() };
        s.extend_from_slice(free_seq);
        s.extend_from_slice(&tail_vec);
        s
    };
    // Seeds: identity, and a greedy left-to-right construction.
    let id_free: Vec<usize> = free.clone();
    let mut seeds: Vec<Vec<usize>> = vec![id_free.clone()];
    {
        let mut remaining = id_free.clone();
        let mut prefix: Vec<usize> = Vec::new();
        while !remaining.is_empty() {
            let mut pick = 0usize;
            let mut pick_val = Val::NEG;
            for (ri, &u) in remaining.iter().enumerate() {
                let mut seq = prefix.clone();
                seq.push(u);
                seq.extend(remaining.iter().enumerate().filter(|(i, _)| *i != ri).map(|(_, &x)| x));
                let v = try_seq(&with_tail(&seq), &mut evals, &mut order_buf);
                if v.beats(&pick_val) {
                    pick_val = v;
                    pick = ri;
                }
            }
            prefix.push(remaining.remove(pick));
        }
        seeds.push(prefix);
    }
    for seed in seeds {
        let mut cur = seed;
        let mut cur_val = try_seq(&with_tail(&cur), &mut evals, &mut order_buf);
        for _round in 0..40 {
            let mut improved = false;
            let m = cur.len();
            let mut cand_best: Option<(Vec<usize>, Val)> = None;
            // relocate i -> j
            for i in 0..m {
                for j in 0..m {
                    if i == j {
                        continue;
                    }
                    let mut s = cur.clone();
                    let u = s.remove(i);
                    s.insert(j, u);
                    let v = try_seq(&with_tail(&s), &mut evals, &mut order_buf);
                    if v.beats(&cur_val)
                        && cand_best.as_ref().is_none_or(|(_, bv)| v.beats(bv))
                    {
                        cand_best = Some((s, v));
                    }
                }
            }
            // swap i <-> j
            for i in 0..m {
                for j in i + 1..m {
                    let mut s = cur.clone();
                    s.swap(i, j);
                    let v = try_seq(&with_tail(&s), &mut evals, &mut order_buf);
                    if v.beats(&cur_val)
                        && cand_best.as_ref().is_none_or(|(_, bv)| v.beats(bv))
                    {
                        cand_best = Some((s, v));
                    }
                }
            }
            if let Some((s, v)) = cand_best {
                cur = s;
                cur_val = v;
                improved = true;
            }
            if !improved {
                break;
            }
        }
        plan.expand(&with_tail(&cur), &mut order_buf);
        if plan.allows(&order_buf) {
            let ob = order_buf.clone();
            consider(&ob, cur_val, &mut best, &mut best_val, &mut best_inv);
        }
    }
    (best, best_val, id_val, evals, false)
}

// ---------------------------------------------------------------------------
// Exact evaluators.
// ---------------------------------------------------------------------------

/// Reusable exact evaluator for one hand-selection state: previews of any
/// subset under any joker order, with no per-call allocation and no clone of
/// the `Game`. Built once per state; the per-evaluation cost is one
/// `set_order` plus one scoring pass per subset.
pub struct OrderEval {
    prep: Prep,
    base: Vec<Joker>,
    sc: Scratch,
    rng: BalatroRng,
    sel: Option<Selectability>,
    hand: Vec<Card>,
    /// Hand slots whose card the evaluator may not look at (face-down).
    hidden: u32,
    evals: u64,
}

/// Hand slots the per-hand subset enumeration covers (C(12, <=5) = 1585
/// subsets at most). Hands larger than that are rare (hand size > 12).
pub const MAX_ORDER_SLOTS: usize = 12;

/// All plays (1..=5 ascending slots) of the first `slots` hand slots, size
/// then lexicographic, the order of the original 218-row table ([`base_subsets`]) for `slots == 8`.
fn combos(slots: usize) -> Vec<Subset> {
    let mut out = Vec::new();
    for size in 1..=5usize.min(slots) {
        let mut c: Vec<usize> = (0..size).collect();
        loop {
            out.push(Subset::from_positions(&c).unwrap());
            let mut k = size;
            let mut advanced = false;
            while k > 0 {
                k -= 1;
                if c[k] < slots - size + k {
                    c[k] += 1;
                    for m in k + 1..size {
                        c[m] = c[m - 1] + 1;
                    }
                    advanced = true;
                    break;
                }
            }
            if !advanced {
                break;
            }
        }
    }
    out
}

impl OrderEval {
    /// LEAK-FREE evaluator: built from public information only. Face-down
    /// cards (The Wheel / House / Mark / Fish) are invisible to a human, so
    /// no play containing one is a candidate (`run` returns an invalid
    /// preview, `valid_subsets` omits it) and face-down HELD cards are left
    /// out of the held-card effects. An order chosen with this evaluator is
    /// therefore the same whatever the hidden cards are. `None` outside
    /// `State::SelectingHand` (no plays exist).
    pub fn new(g: &Game) -> Option<OrderEval> {
        Self::build(g, true)
    }

    /// ORACLE evaluator: sees the identity of face-down cards, i.e. scores
    /// exactly what `Game::play` would. For studies, ceilings and tests; an
    /// order picked with it leaks the hidden cards.
    pub fn new_oracle(g: &Game) -> Option<OrderEval> {
        Self::build(g, false)
    }

    fn build(g: &Game, leak_free: bool) -> Option<OrderEval> {
        let sel = Selectability::new(g)?;
        let prep = Prep::new(g, None);
        let sc = Scratch::new(&prep.levels);
        let base = prep.jokers.clone();
        let mut hidden = 0u32;
        if leak_free {
            for (i, c) in g.hand.iter().enumerate().take(32) {
                if c.face_down {
                    hidden |= 1 << i;
                }
            }
        }
        Some(OrderEval {
            prep,
            base,
            sc,
            rng: BalatroRng::new_preview(),
            sel: Some(sel),
            hand: g.hand.clone(),
            hidden,
            evals: 0,
        })
    }

    /// Bit mask of the hand slots this evaluator is not allowed to read.
    pub fn hidden_slots(&self) -> u32 {
        self.hidden
    }

    /// Is this play a candidate (selectable and made of visible cards only)?
    pub fn allows(&self, sub: &Subset) -> bool {
        sub.mask() & self.hidden == 0 && self.sel.as_ref().is_some_and(|s| s.allows(sub))
    }

    /// Seat the jokers in `order` for the following [`OrderEval::run`] calls.
    #[inline]
    pub fn set_order(&mut self, order: &[usize]) {
        self.prep.set_order(&self.base, order);
    }

    /// Preview one subset under the order set last (default preview when the
    /// environment would not let the player select it).
    #[inline]
    pub fn run(&mut self, sub: &Subset) -> PlayPreview {
        self.evals += 1;
        if self.allows(sub) {
            self.prep.run_on(&self.hand, &mut self.sc, &mut self.rng, sub, self.hidden)
        } else {
            PlayPreview::default()
        }
    }

    /// The candidate plays: selectable and free of hidden cards. Hands of up
    /// to 8 cards use the static 218-row table (its order); bigger hands
    /// enumerate every play of the first [`MAX_ORDER_SLOTS`] slots.
    pub fn valid_subsets(&self) -> Vec<Subset> {
        if self.hand.len() <= BASE_SLOTS {
            base_subsets().iter().filter(|s| self.allows(s)).copied().collect()
        } else {
            combos(self.hand.len().min(MAX_ORDER_SLOTS))
                .into_iter()
                .filter(|s| self.allows(s))
                .collect()
        }
    }

    /// Previews computed so far.
    pub fn eval_count(&self) -> u64 {
        self.evals
    }

    /// Best `(score, subset index)` over `subs` under the current order
    /// (lowest index on ties).
    pub fn best_subset(&mut self, subs: &[Subset]) -> (f64, usize) {
        let mut best = (f64::NEG_INFINITY, 0usize);
        for (i, s) in subs.iter().enumerate() {
            let p = self.run(s);
            if p.valid && p.score > best.0 {
                best = (p.score, i);
            }
        }
        best
    }

    /// Exhaustive (all `n!`) order search for ONE play, no pruning, no
    /// constraints: the reference used to validate the constrained search.
    /// Returns `(best score, best order)`.
    pub fn brute_force_play(&mut self, sub: &Subset) -> (f64, Vec<usize>) {
        let n = self.base.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut best = (f64::NEG_INFINITY, (0..n).collect::<Vec<_>>());
        loop {
            let o: Vec<usize> = order.iter().map(|&x| x as usize).collect();
            self.set_order(&o);
            let p = self.run(sub);
            if p.score > best.0 {
                best = (p.score, o);
            }
            if !next_permutation(&mut order) {
                break;
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------
// Reference hands for the hand-independent objective.
// ---------------------------------------------------------------------------

/// Pseudo-count prior over hand types (how often a typical run plays each),
/// added to the run's own played counters. Index = `HandType::index()`.
fn prior(h: HandType) -> f64 {
    match h {
        HandType::FlushFive => 0.02,
        HandType::FlushHouse => 0.02,
        HandType::FiveOfAKind => 0.02,
        HandType::StraightFlush => 0.05,
        HandType::FourOfAKind => 0.3,
        HandType::FullHouse => 1.0,
        HandType::Flush => 1.5,
        HandType::Straight => 1.0,
        HandType::ThreeOfAKind => 1.5,
        HandType::TwoPair => 2.0,
        HandType::Pair => 3.0,
        HandType::HighCard => 0.8,
    }
}
const PRIOR_MASS: f64 = 3.0;
/// Variants (rank anchors) per hand type.
const VARIANTS: usize = 3;
/// Held cards in the reference hand.
const REF_HELD: usize = 3;

/// One reference play: the played cards first, then the held cards.
#[derive(Clone, Debug)]
pub struct RefHand {
    pub hand_type: HandType,
    pub hand: Vec<Card>,
    pub played: usize,
    pub weight: f64,
}

fn pick_q(len: usize, v: usize) -> usize {
    (((v as f64 + 0.5) / VARIANTS as f64) * len as f64) as usize % len.max(1)
}

/// Reference hands for the hand-independent objective: for each hand type
/// that the CURRENT DECK can form, up to three plays whose rank anchors sit at
/// the low / middle / high end of what the deck offers, built from the real
/// cards (so enhancements, editions and seals of the deck show up), played as
/// exactly the scoring cards, with three held cards spread over the rest of
/// the deck. Weights: `played(T) + 3 * prior(T)/sum(prior)`, split over the
/// variants that could be built.
///
/// Public information only: deck list, hand levels, played counters.
pub fn macro_reference_hands(g: &Game) -> Vec<RefHand> {
    let ctx = g.eval_ctx();
    let mut pool: Vec<Card> = g
        .deck
        .cards
        .iter()
        .chain(g.hand.iter())
        .chain(g.discard_pile.iter())
        .copied()
        .filter(|c| !c.is_stone())
        .collect();
    for c in pool.iter_mut() {
        c.debuff = false;
        c.perma_debuff = false;
        c.face_down = false;
        c.forced_selection = false;
        c.played_this_ante = false;
        c.lucky_trigger = false;
    }
    let suit_ix = |s: Suit| match s {
        Suit::Spades => 0,
        Suit::Hearts => 1,
        Suit::Clubs => 2,
        Suit::Diamonds => 3,
    };
    pool.sort_by_key(|c| (c.id, suit_ix(c.suit), c.sort_id));
    if pool.len() < 8 {
        return Vec::new();
    }
    let by_rank: Vec<Vec<Card>> =
        (0..=14).map(|r| pool.iter().filter(|c| c.id == r).copied().collect()).collect();
    let ranks_with = |k: usize| -> Vec<i32> {
        (2..=14).filter(|&r| by_rank[r as usize].len() >= k).collect()
    };
    let prior_sum: f64 = HAND_TYPES.iter().map(|&h| prior(h)).sum();
    let two_cards = |rank: i32, v: usize| -> Option<Vec<Card>> {
        let g = &by_rank[rank as usize];
        let a = *g.get(v % g.len().max(1))?;
        let b = g.iter().find(|c| c.suit != a.suit).or_else(|| g.iter().find(|c| c.sort_id != a.sort_id))?;
        Some(vec![a, *b])
    };
    let take = |rank: i32, k: usize, v: usize| -> Option<Vec<Card>> {
        let g = &by_rank[rank as usize];
        if g.len() < k {
            return None;
        }
        if k == 2 {
            return two_cards(rank, v);
        }
        let start = v % (g.len() - k + 1);
        Some(g[start..start + k].to_vec())
    };
    let windows: Vec<[i32; 5]> = (1..=10)
        .map(|s| {
            let mut w = [0i32; 5];
            for (k, slot) in w.iter_mut().enumerate() {
                let r = s + k as i32;
                *slot = if r == 1 { 14 } else { r };
            }
            w
        })
        .collect();

    let mut out: Vec<RefHand> = Vec::new();
    for &ty in HAND_TYPES.iter() {
        let mut built: Vec<Vec<Card>> = Vec::new();
        for v in 0..VARIANTS {
            let played: Option<Vec<Card>> = match ty {
                HandType::HighCard => {
                    let rs = ranks_with(1);
                    (!rs.is_empty()).then(|| vec![by_rank[rs[pick_q(rs.len(), v)] as usize][0]])
                }
                HandType::Pair => {
                    let rs = ranks_with(2);
                    (!rs.is_empty()).then(|| two_cards(rs[pick_q(rs.len(), v)], v)).flatten()
                }
                HandType::ThreeOfAKind => {
                    let rs = ranks_with(3);
                    (!rs.is_empty()).then(|| take(rs[pick_q(rs.len(), v)], 3, v)).flatten()
                }
                HandType::FourOfAKind => {
                    let rs = ranks_with(4);
                    (!rs.is_empty()).then(|| take(rs[pick_q(rs.len(), v)], 4, v)).flatten()
                }
                HandType::FiveOfAKind => {
                    let rs = ranks_with(5);
                    (!rs.is_empty()).then(|| take(rs[pick_q(rs.len(), v)], 5, v)).flatten()
                }
                HandType::TwoPair => {
                    let rs = ranks_with(2);
                    if rs.len() < 2 {
                        None
                    } else {
                        let a = pick_q(rs.len(), v);
                        let b = (a + (rs.len() / 2).max(1)) % rs.len();
                        match (two_cards(rs[a], v), two_cards(rs[b], v)) {
                            (Some(mut x), Some(y)) if a != b => {
                                x.extend(y);
                                Some(x)
                            }
                            _ => None,
                        }
                    }
                }
                HandType::FullHouse => {
                    let r3 = ranks_with(3);
                    let r2 = ranks_with(2);
                    if r3.is_empty() {
                        None
                    } else {
                        let a = r3[pick_q(r3.len(), v)];
                        let others: Vec<i32> = r2.iter().copied().filter(|&r| r != a).collect();
                        if others.is_empty() {
                            None
                        } else {
                            let b = others[pick_q(others.len(), v)];
                            match (take(a, 3, v), two_cards(b, v)) {
                                (Some(mut x), Some(y)) => {
                                    x.extend(y);
                                    Some(x)
                                }
                                _ => None,
                            }
                        }
                    }
                }
                HandType::Straight | HandType::StraightFlush => {
                    let want_flush = ty == HandType::StraightFlush;
                    let mut cands: Vec<Vec<Card>> = Vec::new();
                    for w in &windows {
                        if w.iter().any(|&r| by_rank[r as usize].is_empty()) {
                            continue;
                        }
                        if want_flush {
                            for suit in [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds] {
                                let cs: Vec<Option<Card>> = w
                                    .iter()
                                    .map(|&r| by_rank[r as usize].iter().find(|c| c.suit == suit).copied())
                                    .collect();
                                if cs.iter().all(|c| c.is_some()) {
                                    cands.push(cs.into_iter().map(|c| c.unwrap()).collect());
                                }
                            }
                        } else {
                            // Rotate the per-rank pick so the suits are mixed.
                            let cs: Vec<Card> = w
                                .iter()
                                .enumerate()
                                .map(|(k, &r)| {
                                    let g = &by_rank[r as usize];
                                    g[(k + v) % g.len()]
                                })
                                .collect();
                            cands.push(cs);
                        }
                    }
                    (!cands.is_empty()).then(|| cands[pick_q(cands.len(), v)].clone())
                }
                HandType::Flush => {
                    let mut best: Option<Vec<Card>> = None;
                    let mut suits = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds]
                        .map(|s| (s, pool.iter().filter(|c| c.suit == s).copied().collect::<Vec<_>>()));
                    suits.sort_by_key(|(_, cs)| std::cmp::Reverse(cs.len()));
                    let (_, cs) = &suits[0];
                    if cs.len() >= 5 {
                        let m = cs.len();
                        let sh = pick_q(m, v);
                        let idx: Vec<usize> =
                            (0..5).map(|k| (sh + k * (m / 5).max(1)) % m).collect();
                        let mut uniq = idx.clone();
                        uniq.sort_unstable();
                        uniq.dedup();
                        if uniq.len() == 5 {
                            best = Some(idx.iter().map(|&i| cs[i]).collect());
                        }
                    }
                    best
                }
                HandType::FlushFive | HandType::FlushHouse => None,
            };
            let Some(played) = played else { continue };
            // Verify the built play is exactly this hand type, scoring every card.
            let fh = fast_eval(&played, ctx);
            if fh.top != ty || fh.top_mask().count_ones() as usize != played.len() {
                continue;
            }
            built.push(played);
        }
        if built.is_empty() {
            continue;
        }
        let w = (g.levels.get(ty).played as f64 + PRIOR_MASS * prior(ty) / prior_sum)
            / built.len() as f64;
        for (vi, played) in built.into_iter().enumerate() {
            // Held cards: spread over the rest of the pool.
            let rest: Vec<Card> = pool
                .iter()
                .filter(|c| !played.iter().any(|p| p.sort_id == c.sort_id && p.id == c.id && p.suit == c.suit))
                .copied()
                .collect();
            let mut hand = played.clone();
            if rest.len() >= REF_HELD {
                for k in 0..REF_HELD {
                    let idx = ((k as f64 + 0.5) / REF_HELD as f64 * rest.len() as f64) as usize;
                    hand.push(rest[(idx + vi) % rest.len()]);
                }
            }
            out.push(RefHand { hand_type: ty, played: played.len(), hand, weight: w });
        }
    }
    out
}

/// Jokers whose scoring effect is switched on or off by ROUND state rather
/// than by the cards played: Acrobat (x3 on the last hand), Dusk (retrigger
/// on the last hand), Mystic Summit (+15 mult with no discards left), Card
/// Sharp (x3 when the hand type was already played this round) and Loyalty
/// Card (x4 on every 6th hand). A hand-independent order must be good both
/// when such a joker is off and when it is on.
pub fn is_state_gated(kind: JokerKind) -> bool {
    matches!(
        kind.key(),
        "j_acrobat" | "j_dusk" | "j_mystic_summit" | "j_card_sharp" | "j_loyalty_card"
    )
}

/// One evaluation scenario of the macro objective: a prepared board state
/// (round counters, jokers) and its weight.
struct MacroScenario {
    prep: Prep,
    base: Vec<Joker>,
    sc: Scratch,
    weight: f64,
}

/// Evaluator of the hand-independent objective for one board.
///
/// Scenarios: the neutral mid-round state (always), plus, when the board owns
/// a round-state-gated joker ([`is_state_gated`]), a "gates on" state: last
/// hand of the round (`hands_left == 0`), no discards left, every hand type
/// already played once this round, Loyalty Card about to fire. Its weight is
/// `1 / hands per round` (the last hand is one of H), so an order that only
/// pays off on the final hand is still preferred when it costs nothing else.
struct MacroEval {
    scenarios: Vec<MacroScenario>,
    refs: Vec<(RefHand, Subset)>,
    rng: BalatroRng,
    evals: u64,
}

impl MacroEval {
    fn new(g: &Game) -> Option<MacroEval> {
        let refs: Vec<(RefHand, Subset)> = macro_reference_hands(g)
            .into_iter()
            .filter_map(|r| {
                let pos: Vec<usize> = (0..r.played).collect();
                Subset::from_positions(&pos).map(|s| (r, s))
            })
            .collect();
        if refs.is_empty() {
            return None;
        }
        let mut prep = Prep::new(g, None);
        // A neutral mid-round blind: no boss, a typical hands/discards
        // budget, persistent debuffs only.
        prep.boss = None;
        prep.tooth = false;
        prep.hook = false;
        prep.has_blind = false;
        prep.hands_left = g.round_resets_hands.saturating_sub(1).max(1);
        prep.discards_left = g.round_resets_discards;
        for j in prep.jokers.iter_mut() {
            j.debuff = j.perishable && j.perish_tally == 0;
        }
        let gated = g.jokers.iter().any(|j| is_state_gated(j.kind));
        let mut scenarios = Vec::with_capacity(2);
        if gated {
            let mut on = Prep::new(g, None);
            on.boss = None;
            on.tooth = false;
            on.hook = false;
            on.has_blind = false;
            on.hands_left = 0;
            on.discards_left = 0;
            for h in HAND_TYPES.iter() {
                on.levels.get_mut(*h).played_this_round = 1;
            }
            for j in on.jokers.iter_mut() {
                j.debuff = j.perishable && j.perish_tally == 0;
                if j.kind.key() == "j_loyalty_card" {
                    // n = total - at_create must be 5 (mod 6): fires this hand.
                    j.hands_played_at_create = (g.hands_played_total + 1) % 6;
                }
            }
            let w_on = 1.0 / g.round_resets_hands.max(1) as f64;
            let base = on.jokers.clone();
            let sc = Scratch::new(&on.levels);
            scenarios.push(MacroScenario { prep: on, base, sc, weight: w_on });
            if w_on < 1.0 {
                let base = prep.jokers.clone();
                let sc = Scratch::new(&prep.levels);
                scenarios.insert(0, MacroScenario { prep, base, sc, weight: 1.0 - w_on });
            }
        } else {
            let base = prep.jokers.clone();
            let sc = Scratch::new(&prep.levels);
            scenarios.push(MacroScenario { prep, base, sc, weight: 1.0 });
        }
        Some(MacroEval { scenarios, refs, rng: BalatroRng::new_preview(), evals: 0 })
    }

    fn value(&mut self, order: &[usize]) -> f64 {
        let mut grand = 0.0;
        for sc in self.scenarios.iter_mut() {
            sc.prep.set_order(&sc.base, order);
            let mut total = 0.0;
            let mut wsum = 0.0;
            for (r, sub) in &self.refs {
                let p = sc.prep.run_on(&r.hand, &mut sc.sc, &mut self.rng, sub, 0);
                total += r.weight * p.score.max(1.0).ln();
                wsum += r.weight;
            }
            grand += sc.weight * total / wsum;
        }
        self.evals += 1;
        grand
    }
}

// ---------------------------------------------------------------------------
// Game API.
// ---------------------------------------------------------------------------

impl Game {
    /// The search plan (pins, glue, copy guards) for the jokers as seated now.
    pub fn joker_order_plan(&self) -> OrderPlan {
        OrderPlan::new(&self.jokers)
    }

    /// Re-seat the jokers: `order[k]` is the CURRENT slot of the joker that
    /// ends at slot `k` (a permutation of `0..jokers.len()`). Implemented as
    /// a sequence of [`Game::move_joker`] calls (the game's own reorder:
    /// `joker_meta` and every parallel structure move in lockstep, no RNG, no
    /// triggers); at most `n - 1` moves. Returns false (no change) when
    /// `order` is not a permutation or the game is over.
    pub fn apply_joker_order(&mut self, order: &[usize]) -> bool {
        if self.state == State::GameOver || !is_permutation(order, self.jokers.len()) {
            return false;
        }
        // The joker area keeps pinned jokers leftmost whatever is dragged (cardarea.lua:528):
        // an order that moves them is not an arrangement the game can hold.
        let lead = self.jokers.iter().take_while(|j| j.pinned).count();
        if order[..lead].iter().enumerate().any(|(k, &o)| k != o) {
            return false;
        }
        // cur[s] = original index of the joker now at slot s.
        let mut cur: Vec<usize> = (0..order.len()).collect();
        for k in 0..order.len() {
            let want = order[k];
            let p = cur.iter().position(|&x| x == want).unwrap();
            if p != k {
                let ok = self.move_joker(p, k);
                debug_assert!(ok);
                let x = cur.remove(p);
                cur.insert(k, x);
            }
        }
        true
    }

    /// `move_joker` calls `apply_joker_order(order)` would make.
    pub fn moves_for_order(&self, order: &[usize]) -> usize {
        let mut cur: Vec<usize> = (0..order.len()).collect();
        let mut moves = 0;
        for k in 0..order.len() {
            let p = cur.iter().position(|&x| x == order[k]).unwrap_or(k);
            if p != k {
                moves += 1;
                let x = cur.remove(p);
                cur.insert(k, x);
            }
        }
        moves
    }

    fn finish_choice(
        &self,
        order: Vec<usize>,
        value: Val,
        baseline: Val,
        evals: u64,
        exhaustive: bool,
        play: Option<Vec<usize>>,
    ) -> OrderChoice {
        let changed = order.iter().enumerate().any(|(k, &o)| k != o);
        let moves = if changed { self.moves_for_order(&order) } else { 0 };
        OrderChoice {
            order,
            value: value.0,
            baseline: baseline.0,
            changed,
            moves,
            evals,
            exhaustive,
            play,
        }
    }

    /// (a) Best order for one given play (hand positions). `None` when the
    /// state has no selectable play, the positions are not a valid play, or
    /// the play contains a face-down card (its identity is hidden from a
    /// human, so no leak-free per-play optimum exists: use the macro).
    pub fn best_joker_order_for_play(&self, positions: &[usize]) -> Option<OrderChoice> {
        self.best_joker_order_for_play_with(positions, EXHAUSTIVE_LIMIT)
    }

    /// [`Game::best_joker_order_for_play`] with an explicit exhaustive-search
    /// limit (distinct unit permutations); `0` forces the hill-climb.
    pub fn best_joker_order_for_play_with(
        &self,
        positions: &[usize],
        limit: usize,
    ) -> Option<OrderChoice> {
        let sub = Subset::from_positions(positions)?;
        let mut ev = OrderEval::new(self)?;
        if !ev.allows(&sub) {
            return None;
        }
        let n = self.jokers.len();
        let identity: Vec<usize> = (0..n).collect();
        if n < 2 {
            ev.set_order(&identity);
            let p = ev.run(&sub);
            let v = Val(p.score, p.dollars);
            return Some(self.finish_choice(identity, v, v, 1, true, Some(sub.to_vec())));
        }
        let plan = self.joker_order_plan();
        let (order, v, base, evals, exh) = search_best(
            &plan,
            &mut |o: &[usize]| {
                ev.set_order(o);
                let p = ev.run(&sub);
                Val(p.score, p.dollars)
            },
            limit,
        );
        Some(self.finish_choice(order, v, base, evals, exh, Some(sub.to_vec())))
    }

    /// (b) Best order for the current hand state without a chosen play: the
    /// order that maximizes the best play available. Alternating search: the
    /// top `K` plays under the current order get their per-play optimum; the
    /// winning order then re-ranks all plays and the next `K` unseen top
    /// plays are tried, until nothing improves (at most 4 rounds). Returns the
    /// play the order was tuned for in `play`. Leak-free: plays containing a
    /// face-down card are not candidates and face-down held cards are ignored.
    /// `None` outside a hand or when every candidate play is hidden.
    pub fn best_joker_order_for_hand(&self) -> Option<OrderChoice> {
        self.best_joker_order_for_hand_with(EXHAUSTIVE_LIMIT)
    }

    /// [`Game::best_joker_order_for_hand`] with an explicit exhaustive-search
    /// limit; `0` forces the hill-climb for every per-play search.
    pub fn best_joker_order_for_hand_with(&self, limit: usize) -> Option<OrderChoice> {
        const K: usize = 4;
        let mut ev = OrderEval::new(self)?;
        let n = self.jokers.len();
        let identity: Vec<usize> = (0..n).collect();
        let subs = ev.valid_subsets();
        if subs.is_empty() {
            return None;
        }
        ev.set_order(&identity);
        let mut scored: Vec<(f64, usize)> = subs
            .iter()
            .enumerate()
            .map(|(i, s)| (ev.run(s).score, i))
            .collect();
        let base_best = scored.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max);
        let base_first = scored.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(b.1.cmp(&a.1))).unwrap().1;
        if n < 2 {
            return Some(self.finish_choice(
                identity,
                Val(base_best, 0.0),
                Val(base_best, 0.0),
                subs.len() as u64,
                true,
                Some(subs[base_first].to_vec()),
            ));
        }
        let plan = self.joker_order_plan();
        let mut tried: std::collections::HashSet<usize> = Default::default();
        let mut best: (Vec<usize>, Val, usize) = (identity.clone(), Val(base_best, 0.0), base_first);
        let mut evals = subs.len() as u64;
        let mut exhaustive = true;
        let mut cur_order = identity.clone();
        let base_val = Val(base_best, 0.0);
        // `scored` already holds the ranking under the identity order.
        let mut ranked_for: Vec<usize> = identity.clone();
        for _round in 0..4 {
            // Rank all plays under the incumbent order, take K unseen.
            if ranked_for != cur_order {
                ev.set_order(&cur_order);
                scored.clear();
                for (i, s) in subs.iter().enumerate() {
                    scored.push((ev.run(s).score, i));
                }
                evals += subs.len() as u64;
                ranked_for = cur_order.clone();
            }
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            let todo: Vec<usize> =
                scored.iter().map(|x| x.1).filter(|i| !tried.contains(i)).take(K).collect();
            if todo.is_empty() {
                break;
            }
            let mut improved = false;
            for si in todo {
                tried.insert(si);
                let sub = subs[si];
                let (order, v, _b, e, exh) = search_best(
                    &plan,
                    &mut |o: &[usize]| {
                        ev.set_order(o);
                        let p = ev.run(&sub);
                        Val(p.score, p.dollars)
                    },
                    limit,
                );
                evals += e;
                exhaustive &= exh;
                if v.beats(&best.1)
                    || (v.ties(&best.1) && inversions(&order) < inversions(&best.0))
                {
                    best = (order.clone(), v, si);
                    cur_order = order;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        let (order, v, si) = best;
        Some(self.finish_choice(order, v, base_val, evals, exhaustive, Some(subs[si].to_vec())))
    }

    /// (c) Hand-independent order for a board with no hand in view (shop,
    /// blind select, or any state): maximizes the weighted mean log-score
    /// over [`macro_reference_hands`]. `None` when the deck cannot build any
    /// reference hand. Works in every state, including `SelectingHand`.
    pub fn best_joker_order_macro(&self) -> Option<OrderChoice> {
        self.best_joker_order_macro_with(EXHAUSTIVE_LIMIT)
    }

    /// [`Game::best_joker_order_macro`] with an explicit exhaustive-search
    /// limit; `0` forces the hill-climb.
    pub fn best_joker_order_macro_with(&self, limit: usize) -> Option<OrderChoice> {
        let n = self.jokers.len();
        let mut me = MacroEval::new(self)?;
        let identity: Vec<usize> = (0..n).collect();
        if n < 2 {
            let v = Val(me.value(&identity), 0.0);
            return Some(self.finish_choice(identity, v, v, 1, true, None));
        }
        let plan = self.joker_order_plan();
        let (order, v, base, evals, exh) =
            search_best(&plan, &mut |o: &[usize]| Val(me.value(o), 0.0), limit);
        Some(self.finish_choice(order, v, base, evals, exh, None))
    }

    /// The reference-hand objective value of an arbitrary order (testing /
    /// study).
    pub fn macro_objective(&self, order: &[usize]) -> Option<f64> {
        if !is_permutation(order, self.jokers.len()) {
            return None;
        }
        let mut me = MacroEval::new(self)?;
        Some(me.value(order))
    }

    /// Must the order be re-chosen per hand (not only at joker-set changes)?
    /// True when the board owns a copy joker: the best copy target depends on
    /// the hand about to be played, which no hand-independent order can know.
    /// This is the trigger of the recommended hybrid policy. Round-state-gated
    /// jokers ([`is_state_gated`]) do NOT trigger it: the macro objective
    /// carries a "gates on" scenario for them, which matched the per-hand
    /// optimum on every gated board without a copier in the study (and
    /// [`Game::joker_order_gated`] reports them for callers that want to
    /// re-order on those boards anyway).
    pub fn joker_order_hand_dependent(&self) -> bool {
        self.jokers.iter().any(|j| is_copier(j.kind))
    }

    /// The board owns a round-state-gated joker ([`is_state_gated`]).
    pub fn joker_order_gated(&self) -> bool {
        self.jokers.iter().any(|j| is_state_gated(j.kind))
    }

    /// Is `order` allowed by the pins / copy guards of this board?
    pub fn joker_order_allowed(&self, order: &[usize]) -> bool {
        self.joker_order_plan().permits(order)
    }
}

impl OrderPlan {
    /// Does `order` (a permutation of the board) respect every constraint:
    /// Dagger blocks contiguous and in order, a trailing Dagger last, every
    /// copier's side-effect class preserved?
    pub fn permits(&self, order: &[usize]) -> bool {
        if !is_permutation(order, self.n) {
            return false;
        }
        let inv = invert_order(order);
        for u in &self.units {
            for w in u.windows(2) {
                if inv[w[1]] != inv[w[0]] + 1 {
                    return false;
                }
            }
        }
        if let Some(t) = self.tail {
            let last = *self.units[t].last().unwrap();
            if inv[last] != self.n - 1 {
                return false;
            }
        }
        if self.head && inv[self.units[0][0]] != 0 {
            return false;
        }
        self.allows(order)
    }

    /// Every permitted order (lexicographic, `n <= 9`), identity included.
    /// For brute-force references and the study.
    pub fn all_permitted_orders(&self) -> Vec<Vec<usize>> {
        assert!(self.n <= 9, "n! enumeration limited to 9 jokers");
        let mut a: Vec<u32> = (0..self.n as u32).collect();
        let mut out = Vec::new();
        loop {
            let o: Vec<usize> = a.iter().map(|&x| x as usize).collect();
            if self.permits(&o) {
                out.push(o);
            }
            if !next_permutation(&mut a) {
                break;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_permutation_counts_multiset() {
        let mut a = vec![0u32, 0, 1, 2];
        let mut n = 1;
        while next_permutation(&mut a) {
            n += 1;
        }
        assert_eq!(n, 12); // 4!/2!
    }

    #[test]
    fn neg_loses_to_every_finite_value() {
        // The greedy seed of the hill-climb starts from Val::NEG: it must be
        // beaten by any real candidate (review finding: it never was).
        assert!(Val(5.0, 0.0).beats(&Val::NEG));
        assert!(Val(-3.0, 0.0).beats(&Val::NEG));
        assert!(Val(0.0, 0.0).beats(&Val::NEG));
        assert!(!Val::NEG.beats(&Val::NEG));
        assert!(!Val::NEG.beats(&Val(1.0, 0.0)));
        assert!(Val(1.0, 1.0).beats(&Val(1.0, 0.0)));
    }

    #[test]
    fn combos_match_the_static_table() {
        let c = combos(BASE_SLOTS);
        assert_eq!(c.len(), base_subsets().len());
        assert!(c.iter().zip(base_subsets().iter()).all(|(a, b)| a == b));
        assert_eq!(combos(10).len(), 10 + 45 + 120 + 210 + 252);
    }

    #[test]
    fn permutation_helpers() {
        assert!(is_permutation(&[2, 0, 1], 3));
        assert!(!is_permutation(&[2, 2, 1], 3));
        assert!(!is_permutation(&[0, 1], 3));
        assert_eq!(invert_order(&[2, 0, 1]), vec![1, 2, 0]);
        assert_eq!(inversions(&[2, 0, 1]), 2);
    }
}
