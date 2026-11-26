//! In-round tactician: a FAIR solver for "which cards to play / discard now".
//!
//! Within one blind the decision problem is short and stochastic, and its model
//! is exact and cheap: the engine steps in microseconds, the composition of the
//! unseen cards is public, only their ORDER (and the identity of face-down hand
//! cards) is hidden. This module searches that problem without ever reading the
//! hidden part. It exists to measure how much win rate is left in in-round play
//! (docs/TACTICS.md) and, if the answer is "a lot", to serve as an environment
//! component. Everything here is OFF unless a caller asks for it.
//!
//! # Fairness (what the solver reads, and what it never reads)
//!
//! The ONLY way the solver looks at the real [`Game`] is through
//! [`sample_world`], which clones it and replaces the hidden information:
//!
//! * the unseen pool = draw pile + face-down hand cards (exactly the multiset
//!   the observation's deck-elimination fold pools together, see
//!   `determinize.rs`);
//! * the pool is first put into a CANONICAL order (sorted by `sort_id`, the
//!   creation counter, whose SET over the pool is public knowledge), then
//!   shuffled with the solver's private SplitMix64 stream. The result is a
//!   function of (public information, solver seed) only: two states that differ
//!   only in the true draw order / face-down identities give bit-identical
//!   worlds. (`Game::determinize` itself shuffles the pool in its stored order,
//!   so the same seed yields different worlds for different true orders; fine
//!   for MCTS statistics, not for a decision that must be invariant.)
//! * the clone's RNG is re-seeded from the solver seed (`reseed_for_
//!   determinization`), so Lucky / Bloodstone / The Hook / The Wheel ... are
//!   simulated with the solver's randomness, never the game's;
//! * every root preview (candidate generation, MaxPlay, shortcuts) is computed
//!   on sampled worlds, never on the real hand: a face-down card is scored by
//!   its sampled identity (averaged over several worlds when a face-down card is
//!   in hand), never by the real one.
//!
//! The solver never mutates the real game and never touches its RNG: every
//! simulated action runs on a clone.
//!
//! What a world still shares with the real game (all public): hand cards that
//! are face up, discards, jokers, levels, money, blind, boss, hands/discards
//! left, deck composition. Inside a world the rollout policy sees the world's
//! identities (standard determinization / "perfect information Monte Carlo");
//! that can only make the solver slightly optimistic about information
//! gathering, it cannot leak the real hidden cards.
//!
//! # Variants ([`TacticianKind`])
//!
//! * `MaxPlay`: always play the play with the highest exact luck-free preview
//!   score (mean over sampled worlds when a face-down card is in hand); never
//!   discard.
//! * `Lookahead1`: for each root candidate, in each of K worlds apply it ONCE,
//!   then look at the best previewed score of the redrawn hand and project it
//!   over the remaining hands (`chips + hands_left * best`); rank by the
//!   objective. No rollouts.
//! * `Rollout`: for each root candidate, in each of K worlds apply it, then
//!   continue with the deterministic base policy to the end of the round
//!   (RoundEval or GameOver, never a shop) and score the outcome with the
//!   objective; sequential halving spends the budget on the candidates that
//!   survive. Common random numbers: all candidates see the same K worlds.
//!
//! # Root candidate generator
//!
//! Computed on the table of exact luck-free previews of every subset of the
//! first [`MAX_SLOTS`] (12) hand slots, averaged over the preview worlds:
//!
//! * PLAYS: legal plays are grouped by the cards that SCORE (a Pair with three
//!   different kickers is one play with different filler). Groups are ranked by
//!   previewed score; for each group the "full" variant (plays the most
//!   low-value non-scoring cards, up to 5 cards: same score, the junk is cycled
//!   for free) and the "bare" variant (fewest cards) are candidates: the top 3
//!   groups, then the best group of each hand type that is available, then the
//!   next groups, up to `max_play_cands`. Illegal plays (forced cards, Psychic) are excluded by the
//!   preview's own selectability rules.
//! * DISCARDS (only with discards left, only in `Scope::Hand`): complement of
//!   the scoring cards of each of the top 3 plays restricted to <= 5 cards (lowest-value cards
//!   first), the lowest-k cards outside the best play for k = 1..=5, "keep the
//!   suit" for every suit with >= 3 cards, "keep the window" for the three best
//!   5-rank straight windows with >= 3 distinct ranks present, "keep the sets"
//!   (all pairs / trips) and "keep the best set". Forced (Cerulean Bell) cards
//!   are always included, sets are deduplicated by mask and capped at
//!   `max_discard_cands` in priority order.
//!
//! # Ties
//!
//! Many plays tie exactly (a Pair scores the same with or without three dead
//! kickers). Playing the dead cards too costs nothing and cycles them for fresh
//! cards, which is worth a lot over a round, so among exactly equal
//! (score, dollars) the solver prefers the play that throws away the most
//! low-value non-scoring cards ("dump filler"). (An earlier build tied on the
//! FEWEST cards: it lost 8 win-rate points against the net; docs/TACTICS.md.)
//!
//! # Base (rollout) policy
//!
//! Previews every legal play of the current hand. Play the best play when it
//! clears the blind, when no discard is left, or when it is on pace
//! (`best >= pace_mult * (required - chips) / hands_left`). Otherwise discard.
//! Keep-sets considered: the best play's scoring cards, the biggest suit group,
//! the best 5-rank straight window, all pairs / trips (the rest, lowest value
//! first and at most 5 cards, is thrown away); with `base_samples >= 1` the
//! keep-set with the best mean previewed score after random redraws from the
//! unseen pool wins, with `base_samples = 0` the fixed rules (a made hand of Two
//! Pair or better; else a 4-card flush; else a 4-of-5 straight window; else the
//! best play). A hand whose best play already uses every card is played.
//!
//! # Discard candidates, stage A
//!
//! The root discard family above is large (rank groups, top-j cards, kickers,
//! lowest-k, suits, windows, sets: up to ~60 sets). Before any rollout it is
//! ranked by the mean best previewed score after ONE redraw (`stage_a_samples`
//! common random permutations of the unseen pool shared by all sets) and the
//! best `max_discard_cands` go on to the rollouts.
//!
//! # Objective ([`Objective`])
//!
//! `P(clear)` dominates; the weights below it are tie-breakers expressed in
//! "probability of clearing" units: progress toward the requirement when the
//! round is lost, hands and discards left, `ln(1 + excess/required)` and money
//! when it is won. All weights are public fields.

use crate::card::{Card, Edition, Enhancement, Seal};
use crate::game::{Game, State};
use crate::hand_eval::HandType;
use crate::preview::{base_subsets, PlayPreview, Subset};

/// Hand slots enumerated by the solver's own previews (hands beyond 12 cards
/// never occur in the natural game; slots >= 12 are never selected).
pub const MAX_SLOTS: usize = 12;
/// Hand slots a DISCARD candidate may name (the env's MAX_HAND).
const MAX_DISCARD_SLOTS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TacticianKind {
    /// The rollout policy on its own (diagnostic: how good is the base policy
    /// before any search?).
    Heuristic,
    MaxPlay,
    Lookahead1,
    Rollout,
}

/// Which decisions the solver may take over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Only the SUBSET of a play (candidates are plays).
    Plays,
    /// Play-or-discard AND the subset.
    Hand,
}

/// A concrete in-round action (hand slot positions, ascending).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    Play(Vec<usize>),
    Discard(Vec<usize>),
}

impl Choice {
    pub fn positions(&self) -> &[usize] {
        match self {
            Choice::Play(p) | Choice::Discard(p) => p,
        }
    }
    pub fn is_play(&self) -> bool {
        matches!(self, Choice::Play(_))
    }
}

/// Weights of the root objective (see module docs). `value = 1 + ...` when the
/// round is cleared, `w_progress * min(1, chips/required) + ...` otherwise.
#[derive(Clone, Copy, Debug)]
pub struct Objective {
    pub w_progress: f64,
    pub w_hands: f64,
    pub w_discards: f64,
    pub w_excess: f64,
    pub w_money: f64,
}

impl Default for Objective {
    fn default() -> Self {
        Objective {
            w_progress: 0.05,
            w_hands: 0.004,
            w_discards: 0.0005,
            w_excess: 0.002,
            w_money: 0.0005,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Outcome {
    cleared: bool,
    hands_left: u32,
    discards_left: u32,
    excess: f64,
    progress: f64,
    money: f64,
}

impl Objective {
    fn value(&self, o: &Outcome) -> f64 {
        if o.cleared {
            1.0 + self.w_hands * o.hands_left as f64
                + self.w_discards * o.discards_left as f64
                + self.w_excess * o.excess
                + self.w_money * o.money
        } else {
            self.w_progress * o.progress + self.w_money * o.money
        }
    }
}

#[derive(Clone, Debug)]
pub struct TacticsConfig {
    pub kind: TacticianKind,
    /// Determinized worlds per decision (Lookahead1 / Rollout; MaxPlay uses up to
    /// min(k, 6) of them only when a face-down card is in hand).
    pub k_worlds: usize,
    pub max_play_cands: usize,
    pub max_discard_cands: usize,
    pub objective: Objective,
    /// Sequential halving over the candidates (Rollout / Lookahead1).
    pub halving: bool,
    /// Play the best play at once when its luck-free preview clears the blind in
    /// every sampled world (no luck, no Hook, no face-down card played).
    pub shortcut_clear: bool,
    /// Inside rollouts re-seat Blueprint / Brainstorm per hand like the env's
    /// `auto_order` does (only matters on boards that own a copier).
    pub reorder_copiers: bool,
    /// Only leave the top-ranked candidate (the best play) when another one beats
    /// its estimated value by more than this margin (noise guard).
    pub margin: f64,
    /// Base policy: play instead of discarding when the best play scores at
    /// least `pace_mult * (required - chips) / hands_left`.
    pub pace_mult: f64,
    /// Base policy: when it discards, choose among the keep-sets by the mean best
    /// previewed score after `base_samples` random redraws from the unseen pool
    /// each (0 = the fixed flush / straight / best-play rules).
    pub base_samples: usize,
    /// Discard candidates are ranked by the mean best previewed score after one
    /// redraw over this many common random samples before the rollouts; 0 =
    /// keep the generator's first `max_discard_cands`.
    pub stage_a_samples: usize,
}

impl Default for TacticsConfig {
    fn default() -> Self {
        TacticsConfig {
            kind: TacticianKind::Rollout,
            k_worlds: 16,
            max_play_cands: 10,
            max_discard_cands: 6,
            objective: Objective::default(),
            halving: true,
            shortcut_clear: true,
            reorder_copiers: true,
            margin: 0.0,
            pace_mult: 1.0,
            base_samples: 1,
            stage_a_samples: 6,
        }
    }
}

/// What [`Tactician::decide`] returns.
#[derive(Clone, Debug)]
pub struct Decision {
    pub choice: Choice,
    pub n_candidates: usize,
    /// Simulated candidate x world evaluations (rollouts / lookahead steps).
    pub n_sims: usize,
    /// Decided without search: best play clears the blind for sure.
    pub shortcut: bool,
    pub value: f64,
}

// ---------------------------------------------------------------------------
// Private RNG + world sampling
// ---------------------------------------------------------------------------

/// SplitMix64: the solver's private stream (never the game's RNG).
#[derive(Clone)]
struct Rng64(u64);

impl Rng64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

fn mix(seed: u64, i: u64) -> u64 {
    let mut r = Rng64(seed ^ i.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    r.next()
}

/// Total order on pool cards that does not depend on where a card currently
/// sits (draw pile position or face-down slot).
fn canon_key(c: &Card) -> (u64, i32, u8, u8, u8, u8, u64) {
    let ed = match c.edition {
        None => 0u8,
        Some(Edition::Foil) => 1,
        Some(Edition::Holo) => 2,
        Some(Edition::Polychrome) => 3,
        Some(Edition::Negative) => 4,
    };
    let seal = match c.seal {
        None => 0u8,
        Some(Seal::Gold) => 1,
        Some(Seal::Red) => 2,
        Some(Seal::Blue) => 3,
        Some(Seal::Purple) => 4,
    };
    (
        c.sort_id,
        c.id,
        c.suit as u8,
        c.enhancement as u8,
        ed,
        seal,
        c.perma_bonus.to_bits(),
    )
}

/// Sample one determinized world of `g` (see the module docs: the result is a
/// function of the PUBLIC information and `seed` only). `g` is not modified.
pub fn sample_world(g: &Game, seed: u64) -> Game {
    let mut w = g.clone();
    let face_down: Vec<usize> = (0..w.hand.len()).filter(|&i| w.hand[i].face_down).collect();
    let mut pool: Vec<Card> = Vec::with_capacity(w.deck.cards.len() + face_down.len());
    pool.extend(w.deck.cards.iter().cloned());
    for &i in &face_down {
        pool.push(w.hand[i]);
    }
    for c in &mut pool {
        c.face_down = false;
        c.forced_selection = false;
    }
    // Canonical order first: the pool's SET is public, its stored order is not.
    pool.sort_by_key(canon_key);
    let mut rng = Rng64::new_seeded(seed);
    rng.shuffle(&mut pool);
    let mut it = pool.into_iter();
    for &i in &face_down {
        let mut c = it.next().expect("pool covers the face-down slots");
        c.face_down = true;
        c.forced_selection = w.hand[i].forced_selection;
        w.hand[i] = c;
    }
    w.deck.cards = it.collect();
    w.rng.reseed_for_determinization(seed);
    w
}

impl Rng64 {
    fn new_seeded(seed: u64) -> Rng64 {
        Rng64(seed ^ 0xA076_1D64_78BD_642F)
    }
}

// ---------------------------------------------------------------------------
// Subset tables
// ---------------------------------------------------------------------------

fn build_subsets_n(n: usize) -> Vec<Subset> {
    let mut out = Vec::new();
    for size in 1..=5usize.min(n) {
        let mut c: Vec<usize> = (0..size).collect();
        loop {
            out.push(Subset::from_positions(&c).expect("valid combination"));
            let mut k = size;
            let mut advanced = false;
            while k > 0 {
                k -= 1;
                if c[k] < n - size + k {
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

/// Reusable buffers (kept inside the [`Tactician`], so repeated decisions do
/// not allocate).
#[derive(Clone, Default)]
struct Scratch {
    /// Subset lists by hand size (index n = slots 0..n), built lazily.
    subs: Vec<Option<Vec<Subset>>>,
    prev: Vec<PlayPreview>,
}

impl Scratch {
    fn ensure(&mut self, n: usize) {
        if self.subs.len() <= MAX_SLOTS {
            self.subs.resize(MAX_SLOTS + 1, None);
        }
        if self.subs[n].is_none() {
            self.subs[n] = Some(if n == 8 { base_subsets().to_vec() } else { build_subsets_n(n) });
        }
    }
}

fn slots_of(g: &Game) -> usize {
    g.hand.len().min(MAX_SLOTS)
}

// ---------------------------------------------------------------------------
// Card heuristics (rank / suit multiplicities)
// ---------------------------------------------------------------------------

/// How much a card is worth KEEPING (low = dump first).
fn keep_value(c: &Card) -> f64 {
    let mut v = if c.enhancement == Enhancement::Stone { 16.0 } else { c.id as f64 };
    if c.enhancement != Enhancement::None && c.enhancement != Enhancement::Stone {
        v += 10.0;
    }
    if c.edition.is_some() || c.seal.is_some() {
        v += 10.0;
    }
    if c.perma_bonus > 0.0 {
        v += 5.0;
    }
    if c.debuff {
        v -= 3.0;
    }
    v
}

/// Tie-break value of a play: the more low-value NON-scoring cards it throws
/// away, the better (they are cycled for free; module docs, "Ties").
fn dump_value(hand: &[Card], s: &Subset, scoring_mask: u32) -> f64 {
    let mut v = 0.0;
    for &i in &s.idx[..s.len as usize] {
        let i = i as usize;
        if scoring_mask & (1 << i) == 0 && i < hand.len() {
            v += 30.0 - keep_value(&hand[i]);
        }
    }
    v
}

fn forced_mask(hand: &[Card]) -> u32 {
    hand.iter()
        .take(MAX_DISCARD_SLOTS)
        .enumerate()
        .filter(|(_, c)| c.forced_selection)
        .fold(0u32, |m, (i, _)| m | (1 << i))
}

/// Discard set = `exclude`-complement ordered by ascending keep value, capped
/// at 5, with forced cards included. `None` when empty.
fn dump_set(hand: &[Card], keep_mask: u32) -> Option<Vec<usize>> {
    let n = hand.len().min(MAX_DISCARD_SLOTS);
    let forced = forced_mask(hand);
    let mut others: Vec<usize> = (0..n).filter(|&i| keep_mask & (1 << i) == 0 && forced & (1 << i) == 0).collect();
    others.sort_by(|&a, &b| {
        keep_value(&hand[a]).partial_cmp(&keep_value(&hand[b])).unwrap().then(a.cmp(&b))
    });
    let mut out: Vec<usize> = (0..n).filter(|&i| forced & (1 << i) != 0).collect();
    let room = 5usize.saturating_sub(out.len());
    out.extend(others.into_iter().take(room));
    if out.is_empty() {
        return None;
    }
    out.truncate(5);
    out.sort_unstable();
    Some(out)
}

/// Lowest-k cards outside `exclude_mask` (plus forced cards).
fn lowest_k(hand: &[Card], exclude_mask: u32, k: usize) -> Option<Vec<usize>> {
    let n = hand.len().min(MAX_DISCARD_SLOTS);
    let forced = forced_mask(hand);
    let mut others: Vec<usize> = (0..n).filter(|&i| exclude_mask & (1 << i) == 0 && forced & (1 << i) == 0).collect();
    others.sort_by(|&a, &b| {
        keep_value(&hand[a]).partial_cmp(&keep_value(&hand[b])).unwrap().then(a.cmp(&b))
    });
    let mut out: Vec<usize> = (0..n).filter(|&i| forced & (1 << i) != 0).collect();
    let room = k.min(5).saturating_sub(out.len());
    out.extend(others.into_iter().take(room));
    if out.is_empty() {
        return None;
    }
    out.truncate(5);
    out.sort_unstable();
    Some(out)
}

/// Positions per suit (Wild cards count for every suit, Stone for none).
fn suit_groups(hand: &[Card]) -> [Vec<usize>; 4] {
    let mut g: [Vec<usize>; 4] = Default::default();
    for (i, c) in hand.iter().enumerate().take(MAX_DISCARD_SLOTS) {
        if c.enhancement == Enhancement::Stone {
            continue;
        }
        for (s, grp) in g.iter_mut().enumerate() {
            let suit = [
                crate::card::Suit::Spades,
                crate::card::Suit::Hearts,
                crate::card::Suit::Clubs,
                crate::card::Suit::Diamonds,
            ][s];
            if c.suit == suit || c.enhancement == Enhancement::Wild {
                grp.push(i);
            }
        }
    }
    g
}

/// Positions per rank 1..=14 (Ace appears at 14 and, for the low window, 1).
fn rank_groups(hand: &[Card]) -> [Vec<usize>; 15] {
    let mut g: [Vec<usize>; 15] = Default::default();
    for (i, c) in hand.iter().enumerate().take(MAX_DISCARD_SLOTS) {
        if c.enhancement == Enhancement::Stone {
            continue;
        }
        g[c.id as usize].push(i);
    }
    g
}

fn mask_of(pos: &[usize]) -> u32 {
    pos.iter().fold(0u32, |m, &i| m | (1 << i))
}

/// Cards to keep for the best straight window: (distinct ranks present, lowest
/// rank of the window, keep mask). Windows lo = 1 (A-5) ..= 10 (T-A).
fn straight_windows(hand: &[Card]) -> Vec<(usize, usize, u32)> {
    let rg = rank_groups(hand);
    let mut out = Vec::new();
    for lo in 1..=10usize {
        let mut cnt = 0usize;
        let mut mask = 0u32;
        for r in lo..lo + 5 {
            let rr = if r == 1 { 14 } else { r };
            if let Some(&best) = rg[rr].iter().max_by(|&&a, &&b| {
                keep_value(&hand[a]).partial_cmp(&keep_value(&hand[b])).unwrap().then(b.cmp(&a))
            }) {
                cnt += 1;
                mask |= 1 << best;
            }
        }
        if cnt >= 3 {
            out.push((cnt, lo, mask));
        }
    }
    out.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    out
}

/// The base policy's draw: which cards to throw away given the best play.
/// `None` when nothing sensible can be discarded.
fn base_discard(hand: &[Card], keep_play: u32, best_type: HandType) -> Option<Vec<usize>> {
    let made = (best_type as usize) <= (HandType::TwoPair as usize); // enum order: stronger first
    let mut keep = keep_play;
    if !made {
        let sg = suit_groups(hand);
        if let Some(grp) = sg.iter().find(|g| g.len() == 4) {
            keep = mask_of(grp);
        } else if let Some(&(cnt, _, m)) = straight_windows(hand).first()
            && cnt >= 4
        {
            keep = m;
        }
    }
    dump_set(hand, keep)
}

// ---------------------------------------------------------------------------
// The tactician
// ---------------------------------------------------------------------------

/// Root preview table (mean over the preview worlds).
struct Table {
    subs: Vec<Subset>,
    score: Vec<f64>,
    dollars: Vec<f64>,
    valid: Vec<bool>,
    hand: Vec<HandType>,
    safe_clear: Vec<bool>,
    /// Tie-break: how much junk (non-scoring, low keep-value cards of world 0)
    /// the play cycles (module docs, "Ties").
    dump: Vec<f64>,
    /// Scoring-card mask of each play (world 0).
    smask: Vec<u32>,
}

#[derive(Clone)]
pub struct Tactician {
    pub cfg: TacticsConfig,
    sc: Scratch,
    /// Private stream for the base policy's sampled redraws (reseeded per decision).
    brng: Rng64,
}

fn apply_choice(g: &mut Game, c: &Choice) {
    match c {
        Choice::Play(p) => {
            g.play(p.clone());
        }
        Choice::Discard(p) => g.discard(p.clone()),
    }
}

fn outcome_of(g: &Game, dollars0: f64, req: f64) -> Outcome {
    let cleared = g.state == State::RoundEval;
    Outcome {
        cleared,
        hands_left: g.hands_left,
        discards_left: g.discards_left,
        excess: if cleared && req > 0.0 { (1.0 + (g.chips - req).max(0.0) / req).ln() } else { 0.0 },
        progress: if req > 0.0 { (g.chips / req).clamp(0.0, 1.0) } else { 1.0 },
        money: g.dollars - dollars0,
    }
}

impl Tactician {
    pub fn new(cfg: TacticsConfig) -> Tactician {
        Tactician { cfg, sc: Scratch::default(), brng: Rng64::new_seeded(1) }
    }

    fn has_face_down(g: &Game) -> bool {
        g.hand.iter().any(|c| c.face_down)
    }

    /// Exact luck-free previews of the first `MAX_SLOTS` slots, averaged over
    /// `worlds`.
    fn table(&mut self, worlds: &[Game]) -> Table {
        let n = slots_of(&worlds[0]);
        self.sc.ensure(n);
        let subs = self.sc.subs[n].clone().unwrap();
        let m = subs.len();
        let mut t = Table {
            subs,
            score: vec![0.0; m],
            dollars: vec![0.0; m],
            valid: vec![false; m],
            hand: vec![HandType::HighCard; m],
            safe_clear: vec![true; m],
            dump: vec![0.0; m],
            smask: vec![0; m],
        };
        for (wi, w) in worlds.iter().enumerate() {
            w.preview_subset_list(&t.subs, &mut self.sc.prev);
            for (i, p) in self.sc.prev.iter().enumerate() {
                if wi == 0 {
                    t.valid[i] = p.valid;
                    t.hand[i] = p.hand;
                    t.smask[i] = p.scoring_mask & t.subs[i].mask();
                    if p.valid {
                        t.dump[i] = dump_value(&worlds[0].hand, &t.subs[i], p.scoring_mask);
                    }
                }
                t.score[i] += p.score;
                t.dollars[i] += p.dollars - p.tooth_cost;
                if !(p.valid && p.clears_blind && !p.luck_dependent && !p.pre_scoring_random && !p.played_face_down)
                {
                    t.safe_clear[i] = false;
                }
            }
        }
        let k = worlds.len() as f64;
        for i in 0..m {
            t.score[i] /= k;
            t.dollars[i] /= k;
        }
        t
    }

    fn best_index(t: &Table, only: impl Fn(usize) -> bool) -> Option<usize> {
        let mut best: Option<usize> = None;
        for i in 0..t.subs.len() {
            if !t.valid[i] || !only(i) {
                continue;
            }
            best = match best {
                None => Some(i),
                Some(b) => {
                    let key = |j: usize| (t.score[j], t.dollars[j], t.dump[j]);
                    if key(i) > key(b) { Some(i) } else { Some(b) }
                }
            };
        }
        best
    }

    /// Root candidates (module docs). `w0` is world 0 (hand cards for the
    /// discard families), `t` its preview table.
    fn candidates(&mut self, w0: &Game, t: &Table, scope: Scope) -> Vec<Choice> {
        let cfg = self.cfg.clone();
        let cfg = &cfg;
        let mut out: Vec<Choice> = Vec::new();
        let mut seen_play = std::collections::HashSet::<u32>::new();
        let hand = &w0.hand;
        // Group the legal plays by the cards that SCORE (a pair with three
        // different kickers is one play with different filler): per group the
        // "full" variant (throws the most junk) and the "bare" one (fewest cards).
        struct Grp {
            smask: u32,
            full: usize,
            bare: usize,
        }
        let mut groups: Vec<Grp> = Vec::new();
        {
            let mut idx: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            for i in 0..t.subs.len() {
                if !t.valid[i] {
                    continue;
                }
                let key = t.smask[i];
                match idx.get(&key) {
                    None => {
                        idx.insert(key, groups.len());
                        groups.push(Grp { smask: key, full: i, bare: i });
                    }
                    Some(&gi) => {
                        let g = &mut groups[gi];
                        let fk = |j: usize| (t.score[j], t.dollars[j], t.dump[j]);
                        if fk(i) > fk(g.full) {
                            g.full = i;
                        }
                        let bk = |j: usize| (t.score[j], t.dollars[j], -(t.subs[j].len as f64));
                        if bk(i) > bk(g.bare) {
                            g.bare = i;
                        }
                    }
                }
            }
        }
        groups.sort_by(|a, b| {
            let (x, y) = (a.full, b.full);
            t.score[y]
                .partial_cmp(&t.score[x])
                .unwrap()
                .then(t.dollars[y].partial_cmp(&t.dollars[x]).unwrap())
                .then(t.dump[y].partial_cmp(&t.dump[x]).unwrap())
                .then(x.cmp(&y))
        });
        let mut push_play = |i: usize, out: &mut Vec<Choice>| {
            if out.len() < cfg.max_play_cands && seen_play.insert(t.subs[i].mask()) {
                out.push(Choice::Play(t.subs[i].to_vec()));
            }
        };
        for g in groups.iter().take(3) {
            push_play(g.full, &mut out);
            push_play(g.bare, &mut out);
        }
        // best play of each hand type (the group order is by score, so the first
        // group of a type is its best)
        for ht in crate::hand_eval::HAND_TYPES {
            if let Some(g) = groups.iter().find(|g| t.hand[g.full] == ht) {
                push_play(g.full, &mut out);
            }
        }
        for g in groups.iter().skip(3) {
            push_play(g.full, &mut out);
            push_play(g.bare, &mut out);
        }
        if scope == Scope::Plays || w0.discards_left == 0 || w0.deck.cards.is_empty() {
            return out;
        }
        // ---- discards
        let mut ds: Vec<Vec<usize>> = Vec::new();
        let keep_of = |gi: usize| {
            let g = &groups[gi];
            if g.smask != 0 { g.smask } else { t.subs[g.full].mask() }
        };
        let best_mask = if groups.is_empty() { 0 } else { keep_of(0) };
        if let Some(d) = dump_set(hand, best_mask) {
            ds.push(d);
        }
        for k in 1..=5usize {
            if let Some(d) = lowest_k(hand, best_mask, k) {
                ds.push(d);
            }
        }
        for gi in 1..groups.len().min(3) {
            if let Some(d) = dump_set(hand, keep_of(gi)) {
                ds.push(d);
            }
        }
        let sg = suit_groups(hand);
        let mut suits: Vec<&Vec<usize>> = sg.iter().filter(|g| g.len() >= 3).collect();
        suits.sort_by_key(|g| std::cmp::Reverse(g.len()));
        for grp in suits {
            let mut keep: Vec<usize> = grp.clone();
            keep.sort_by(|&a, &b| keep_value(&hand[b]).partial_cmp(&keep_value(&hand[a])).unwrap());
            keep.truncate(5);
            if let Some(d) = dump_set(hand, mask_of(&keep)) {
                ds.push(d);
            }
        }
        for &(_, _, m) in straight_windows(hand).iter().take(3) {
            if let Some(d) = dump_set(hand, m) {
                ds.push(d);
            }
        }
        let rg = rank_groups(hand);
        let mut set_keep = 0u32;
        let mut best_set: Option<(usize, usize)> = None; // (multiplicity, rank)
        for r in 2..=14usize {
            if rg[r].len() >= 2 {
                set_keep |= mask_of(&rg[r]);
                if best_set.is_none_or(|(m, rr)| (rg[r].len(), r) > (m, rr)) {
                    best_set = Some((rg[r].len(), r));
                }
            }
        }
        if set_keep != 0
            && let Some(d) = dump_set(hand, set_keep)
        {
            ds.push(d);
        }
        if let Some((_, r)) = best_set
            && let Some(d) = dump_set(hand, mask_of(&rg[r]))
        {
            ds.push(d);
        }
        // each rank group on its own, the best play + its highest kickers, the top-j cards
        for r in 2..=14usize {
            if rg[r].len() >= 2
                && let Some(d) = dump_set(hand, mask_of(&rg[r]))
            {
                ds.push(d);
            }
        }
        {
            let mut by_val: Vec<usize> = (0..hand.len().min(MAX_DISCARD_SLOTS)).collect();
            by_val.sort_by(|&a, &b| keep_value(&hand[b]).partial_cmp(&keep_value(&hand[a])).unwrap().then(a.cmp(&b)));
            for j in 1..=4usize {
                let top: Vec<usize> = by_val.iter().take(j).cloned().collect();
                if let Some(d) = dump_set(hand, mask_of(&top)) {
                    ds.push(d);
                }
                let extra: Vec<usize> = by_val.iter().filter(|&&i| best_mask & (1 << i) == 0).take(j).cloned().collect();
                if let Some(d) = dump_set(hand, best_mask | mask_of(&extra)) {
                    ds.push(d);
                }
            }
        }
        let mut seen_d = std::collections::HashSet::<u32>::new();
        let hi = 5usize.min(hand.len());
        let mut family: Vec<Vec<usize>> = Vec::new();
        for d in ds {
            if !d.is_empty() && d.len() <= hi && seen_d.insert(mask_of(&d)) {
                family.push(d);
            }
        }
        if cfg.stage_a_samples > 0 && family.len() > cfg.max_discard_cands {
            family = self.rank_discards(w0, family, cfg.max_discard_cands, cfg.stage_a_samples);
        }
        for d in family.into_iter().take(cfg.max_discard_cands) {
            out.push(Choice::Discard(d));
        }
        out
    }

    /// Stage A of the discard search: rank the discard family by the mean best
    /// previewed score of the hand after ONE redraw (common random numbers: the
    /// same `samples` random permutations of the unseen pool for every discard
    /// set, set `d` takes the first `|d|` cards of each) and keep the best `keep`.
    /// Ties keep the generator's priority order.
    fn rank_discards(&mut self, w0: &Game, family: Vec<Vec<usize>>, keep: usize, samples: usize) -> Vec<Vec<usize>> {
        let pool_n = w0.deck.cards.len();
        let hand = w0.hand.clone();
        let mut tmp = w0.clone();
        let perms: Vec<Vec<usize>> = (0..samples)
            .map(|_| {
                let mut idx: Vec<usize> = (0..pool_n).collect();
                for i in (1..pool_n).rev() {
                    let j = self.brng.below(i + 1);
                    idx.swap(i, j);
                }
                idx
            })
            .collect();
        let mut scored: Vec<(f64, usize)> = Vec::with_capacity(family.len());
        for (fi, d) in family.iter().enumerate() {
            let mut total = 0.0;
            for perm in &perms {
                let r = d.len().min(pool_n);
                let mut nh: Vec<Card> = hand.iter().enumerate().filter(|(i, _)| !d.contains(i)).map(|(_, c)| *c).collect();
                for &j in perm.iter().take(r) {
                    let mut c = w0.deck.cards[j];
                    c.face_down = false;
                    nh.push(c);
                }
                for c in &mut nh {
                    c.forced_selection = false;
                }
                let n = nh.len().min(MAX_SLOTS);
                self.sc.ensure(n);
                let subs = self.sc.subs[n].take().unwrap();
                tmp.hand = nh;
                tmp.preview_subset_list(&subs, &mut self.sc.prev);
                self.sc.subs[n] = Some(subs);
                total += self.sc.prev.iter().filter(|p| p.valid).map(|p| p.score).fold(0.0f64, f64::max);
            }
            scored.push((total / samples as f64, fi));
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        scored.truncate(keep);
        scored.into_iter().map(|(_, i)| family[i].clone()).collect()
    }

    /// The candidate set the solver would search for this state (used to
    /// measure whether another agent's action is inside it).
    pub fn candidate_set(&mut self, g: &Game, seed: u64, scope: Scope) -> Vec<Choice> {
        if g.state != State::SelectingHand || g.hand.is_empty() || g.blind.is_none() {
            return Vec::new();
        }
        self.brng = Rng64::new_seeded(seed ^ 0x5851_F42D_4C95_7F2D);
        let np = self.preview_worlds(g);
        let worlds: Vec<Game> = (0..np).map(|i| sample_world(g, mix(seed, i as u64))).collect();
        let t = self.table(&worlds);
        self.candidates(&worlds[0], &t, scope)
    }

    fn preview_worlds(&self, g: &Game) -> usize {
        if Self::has_face_down(g) { self.cfg.k_worlds.clamp(1, 6) } else { 1 }
    }

    /// Decide. `None` when the state is not a hand-selection state or no legal
    /// candidate exists (the caller keeps its own action then).
    ///
    /// Never reads the true draw order / face-down identities and never mutates
    /// `g`; deterministic in (public state, `seed`, config).
    pub fn decide(&mut self, g: &Game, seed: u64, scope: Scope) -> Option<Decision> {
        if g.state != State::SelectingHand || g.hand.is_empty() || g.blind.is_none() {
            return None;
        }
        let cfg = self.cfg.clone();
        self.brng = Rng64::new_seeded(seed ^ 0x5851_F42D_4C95_7F2D);
        let k = cfg.k_worlds.max(1);
        let np = self.preview_worlds(g);
        let mut worlds: Vec<Game> = (0..np).map(|i| sample_world(g, mix(seed, i as u64))).collect();
        let t = self.table(&worlds);

        // ---- Heuristic: the base policy, no search
        if cfg.kind == TacticianKind::Heuristic {
            let mut w = worlds[0].clone();
            let c = self.base_choice(&mut w);
            let c = match (&c, scope) {
                (Choice::Discard(_), Scope::Plays) => Choice::Play(t.subs[Self::best_index(&t, |_| true)?].to_vec()),
                _ => c,
            };
            return Some(Decision { choice: c, n_candidates: 1, n_sims: 0, shortcut: false, value: 0.0 });
        }
        // ---- MaxPlay
        if cfg.kind == TacticianKind::MaxPlay {
            let i = Self::best_index(&t, |_| true)?;
            return Some(Decision {
                choice: Choice::Play(t.subs[i].to_vec()),
                n_candidates: 1,
                n_sims: 0,
                shortcut: false,
                value: t.score[i],
            });
        }
        // ---- shortcut: a play that clears for sure
        if cfg.shortcut_clear {
            if let Some(i) = Self::best_index(&t, |i| t.safe_clear[i]) {
                return Some(Decision {
                    choice: Choice::Play(t.subs[i].to_vec()),
                    n_candidates: 1,
                    n_sims: 0,
                    shortcut: true,
                    value: 1.0,
                });
            }
        }
        let cands = self.candidates(&worlds[0], &t, scope);
        if cands.is_empty() {
            return None;
        }
        if cands.len() == 1 {
            return Some(Decision {
                choice: cands[0].clone(),
                n_candidates: 1,
                n_sims: 0,
                shortcut: false,
                value: 0.0,
            });
        }
        while worlds.len() < k {
            let i = worlds.len();
            worlds.push(sample_world(g, mix(seed, i as u64)));
        }
        let req = g.blind.as_ref().unwrap().chips;
        let dollars0 = g.dollars;
        let nc = cands.len();
        let mut sum = vec![0.0f64; nc];
        let mut cnt = vec![0usize; nc];
        let mut alive: Vec<usize> = (0..nc).collect();
        // sequential halving schedule: cumulative worlds per stage
        let stages: Vec<(usize, usize)> = if cfg.halving && nc > 2 && k >= 4 {
            vec![
                (k.div_ceil(4), nc.div_ceil(2)),
                (k.div_ceil(2), nc.div_ceil(4).max(2)),
                (k, 0),
            ]
        } else {
            vec![(k, 0)]
        };
        let mut done = 0usize;
        let mut sims = 0usize;
        for (upto, keep) in stages {
            for w in done..upto.min(k) {
                for &c in &alive {
                    let v = match cfg.kind {
                        TacticianKind::Rollout => {
                            let o = self.rollout(&worlds[w], &cands[c], req, dollars0);
                            cfg.objective.value(&o)
                        }
                        _ => {
                            let o = self.lookahead(&worlds[w], &cands[c], req, dollars0);
                            cfg.objective.value(&o)
                        }
                    };
                    sum[c] += v;
                    cnt[c] += 1;
                    sims += 1;
                }
            }
            done = upto.min(k);
            if keep > 0 && alive.len() > keep {
                alive.sort_by(|&a, &b| {
                    (sum[b] / cnt[b] as f64)
                        .partial_cmp(&(sum[a] / cnt[a] as f64))
                        .unwrap()
                        .then(a.cmp(&b))
                });
                alive.truncate(keep);
            }
        }
        let mut best = alive[0];
        for &c in &alive {
            let (vb, vc) = (sum[best] / cnt[best] as f64, sum[c] / cnt[c] as f64);
            if vc > vb + 1e-12 || ((vc - vb).abs() <= 1e-12 && c < best) {
                best = c;
            }
        }
        if cfg.margin > 0.0 && best != 0 && alive.contains(&0) && cnt[0] == cnt[best] {
            if sum[best] / (cnt[best] as f64) - sum[0] / (cnt[0] as f64) <= cfg.margin {
                best = 0;
            }
        }
        Some(Decision {
            choice: cands[best].clone(),
            n_candidates: nc,
            n_sims: sims,
            shortcut: false,
            value: sum[best] / cnt[best] as f64,
        })
    }

    /// Candidate then the base policy to the end of the round.
    fn rollout(&mut self, world: &Game, first: &Choice, req: f64, dollars0: f64) -> Outcome {
        let mut g = world.clone();
        apply_choice(&mut g, first);
        let mut guard = 0;
        // (an empty hand with hands left cannot happen in the real game's flow; end the rollout there)
        while g.state == State::SelectingHand && !g.hand.is_empty() && guard < 40 {
            self.base_step(&mut g);
            guard += 1;
        }
        outcome_of(&g, dollars0, req)
    }

    /// One redraw, then the best previewed play projected over the remaining
    /// hands.
    fn lookahead(&mut self, world: &Game, first: &Choice, req: f64, dollars0: f64) -> Outcome {
        let mut g = world.clone();
        apply_choice(&mut g, first);
        if g.state != State::SelectingHand || g.hand.is_empty() {
            return outcome_of(&g, dollars0, req);
        }
        let n = slots_of(&g);
        self.sc.ensure(n);
        let subs = self.sc.subs[n].take().unwrap();
        g.preview_subset_list(&subs, &mut self.sc.prev);
        self.sc.subs[n] = Some(subs);
        let best = self.sc.prev.iter().filter(|p| p.valid).map(|p| p.score).fold(0.0f64, f64::max);
        let h = g.hands_left;
        let have = g.chips;
        let money = g.dollars - dollars0;
        if have >= req {
            return outcome_of(&g, dollars0, req);
        }
        if best <= 0.0 {
            return Outcome { cleared: false, hands_left: h, discards_left: g.discards_left, excess: 0.0,
                progress: (have / req).clamp(0.0, 1.0), money };
        }
        let need = ((req - have) / best).ceil();
        if need <= h as f64 {
            let used = need as u32;
            Outcome {
                cleared: true,
                hands_left: h - used,
                discards_left: g.discards_left,
                excess: 0.0,
                progress: 1.0,
                money,
            }
        } else {
            Outcome {
                cleared: false,
                hands_left: h,
                discards_left: g.discards_left,
                excess: 0.0,
                progress: ((have + h as f64 * best) / req).clamp(0.0, 1.0),
                money,
            }
        }
    }

    /// The deterministic rollout policy (module docs), one action.
    fn base_step(&mut self, g: &mut Game) {
        match self.base_choice(g) {
            Choice::Play(p) => {
                g.play(p);
            }
            Choice::Discard(p) => g.discard(p),
        }
    }

    /// Base-policy discard by sampled redraws: candidate keep-sets (the best
    /// play's scoring cards, the biggest suit group, the best straight window,
    /// all pairs / trips); each is scored by the mean best previewed score of
    /// the hand after a random redraw from the unseen pool (never the pool's
    /// stored order).
    fn sampled_discard(&mut self, g: &mut Game, keep_play: u32) -> Option<Vec<usize>> {
        let hand = g.hand.clone();
        let mut keeps: Vec<u32> = vec![keep_play];
        let sg = suit_groups(&hand);
        if let Some(grp) = sg.iter().filter(|x| x.len() >= 3).max_by_key(|x| x.len()) {
            let mut k: Vec<usize> = grp.clone();
            k.sort_by(|&a, &b| keep_value(&hand[b]).partial_cmp(&keep_value(&hand[a])).unwrap());
            k.truncate(5);
            keeps.push(mask_of(&k));
        }
        if let Some(&(_, _, m)) = straight_windows(&hand).first() {
            keeps.push(m);
        }
        let rg = rank_groups(&hand);
        let mut set_keep = 0u32;
        for r in 2..=14usize {
            if rg[r].len() >= 2 {
                set_keep |= mask_of(&rg[r]);
            }
        }
        if set_keep != 0 {
            keeps.push(set_keep);
        }
        let mut seen = std::collections::HashSet::<u32>::new();
        let mut sets: Vec<Vec<usize>> = Vec::new();
        for k in keeps {
            if let Some(d) = dump_set(&hand, k)
                && seen.insert(mask_of(&d))
            {
                sets.push(d);
            }
        }
        if sets.len() <= 1 {
            return sets.into_iter().next();
        }
        let m = self.cfg.base_samples.max(1);
        let pool_n = g.deck.cards.len();
        let mut best: Option<(f64, usize)> = None;
        for (si, d) in sets.iter().enumerate() {
            let mut total = 0.0;
            for _ in 0..m {
                // r distinct random cards from the unseen pool
                let r = d.len().min(pool_n);
                let mut idx: Vec<usize> = (0..pool_n).collect();
                for i in 0..r {
                    let j = i + self.brng.below(pool_n - i);
                    idx.swap(i, j);
                }
                let mut nh: Vec<Card> = hand.iter().enumerate().filter(|(i, _)| !d.contains(i)).map(|(_, c)| *c).collect();
                for &j in idx.iter().take(r) {
                    let mut c = g.deck.cards[j];
                    c.face_down = false;
                    nh.push(c);
                }
                for c in &mut nh {
                    c.forced_selection = false;
                }
                let n = nh.len().min(MAX_SLOTS);
                self.sc.ensure(n);
                let subs = self.sc.subs[n].take().unwrap();
                let saved = std::mem::replace(&mut g.hand, nh);
                g.preview_subset_list(&subs, &mut self.sc.prev);
                g.hand = saved;
                self.sc.subs[n] = Some(subs);
                total += self.sc.prev.iter().filter(|p| p.valid).map(|p| p.score).fold(0.0f64, f64::max);
            }
            let v = total / m as f64;
            if best.is_none_or(|(bv, _)| v > bv) {
                best = Some((v, si));
            }
        }
        best.map(|(_, i)| sets[i].clone())
    }

    /// What the base policy would do in `g` (re-seats copiers in `g` first when
    /// configured, so callers pass a clone).
    fn base_choice(&mut self, g: &mut Game) -> Choice {
        if self.cfg.reorder_copiers && g.joker_order_hand_dependent() {
            if let Some(c) = g.best_joker_order_for_hand_with(120) {
                if c.changed {
                    g.apply_joker_order(&c.order);
                }
            }
        }
        let n = slots_of(g);
        self.sc.ensure(n);
        let subs = self.sc.subs[n].take().unwrap();
        g.preview_subset_list(&subs, &mut self.sc.prev);
        let mut bi: Option<usize> = None;
        for (i, p) in self.sc.prev.iter().enumerate() {
            if !p.valid {
                continue;
            }
            bi = match bi {
                None => Some(i),
                Some(b) => {
                    let q = &self.sc.prev[b];
                    let better = if p.score != q.score {
                        p.score > q.score
                    } else if p.dollars - p.tooth_cost != q.dollars - q.tooth_cost {
                        p.dollars - p.tooth_cost > q.dollars - q.tooth_cost
                    } else {
                        dump_value(&g.hand, &subs[i], p.scoring_mask) > dump_value(&g.hand, &subs[b], q.scoring_mask)
                    };
                    if better { Some(i) } else { Some(b) }
                }
            };
        }
        let Some(bi) = bi else {
            // No legal-by-the-rules play inside the enumerated slots: play the
            // leading cards (this only happens for a forced card beyond slot 12).
            self.sc.subs[n] = Some(subs);
            return Choice::Play((0..g.hand.len().min(5)).collect());
        };
        let best = subs[bi];
        let p = self.sc.prev[bi];
        self.sc.subs[n] = Some(subs);
        let req = g.blind.as_ref().map(|b| b.chips).unwrap_or(0.0);
        let need = (req - g.chips).max(0.0);
        let pace = need / g.hands_left.max(1) as f64;
        let mut discard: Option<Vec<usize>> = None;
        if g.discards_left > 0 && !g.deck.cards.is_empty() && g.chips + p.score < req && p.score < (pace * self.cfg.pace_mult).max(f64::MIN_POSITIVE) {
            let scoring = p.scoring_mask & best.mask();
            let keep = if scoring != 0 { scoring } else { best.mask() };
            discard = if self.cfg.base_samples > 0 {
                self.sampled_discard(g, keep)
            } else {
                base_discard(&g.hand, keep, p.hand)
            };
        }
        match discard {
            Some(d) if d.len() <= 5.min(g.hand.len()) => Choice::Discard(d),
            _ => Choice::Play(best.to_vec()),
        }
    }
}

#[cfg(test)]
mod unit {
    use super::*;

    #[test]
    fn subsets_n_matches_the_static_table() {
        assert_eq!(build_subsets_n(8), base_subsets().to_vec());
        assert_eq!(build_subsets_n(12).len(), 12 + 66 + 220 + 495 + 792);
    }
}
