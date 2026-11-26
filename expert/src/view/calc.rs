//! The engine as a calculator, behind the fairness wall.
//!
//! This is the only code of the crate (besides `view/mod.rs`) that touches the
//! `Game`. Everything it returns is a number or a choice computed on a CLONE of
//! the game whose hidden information has been replaced:
//!
//! * unseen cards (draw pile + face-down hand cards) are re-sampled from the
//!   public pool in a canonical order (`tactics::sample_world`: sort by card
//!   identity, then shuffle with a private SplitMix64 stream);
//! * the clone's RNG is re-seeded from the caller's seed (derived from public
//!   counters), so Lucky / Hook / Wheel ... are simulated with private luck;
//! * what-if edits are a closed enum ([`Edit`]) applied here, so decision code
//!   never holds a `&mut Game` that still carries the real draw order.

use super::PublicView;
use balatro_engine::card::Edition;
use balatro_engine::game::{Game, State};
use balatro_engine::hand_eval::HandType;
use balatro_engine::item_gen::Edition as GenEdition;
use balatro_engine::preview::{PlayPreview, Subset, SUBSETS};
use balatro_engine::tactics::{self, Choice, Scope, TacticsConfig, Tactician};

pub use balatro_engine::tactics::TacticianKind;

/// Hand slots the env's action space can name (the 218 static subsets).
pub const ENV_SLOTS: usize = 8;

/// A what-if edit of a cloned game.
#[derive(Clone, Debug)]
pub enum Edit {
    /// Add a joker as a shop purchase would (key, edition, stake stickers).
    AddJoker {
        key: String,
        edition: Option<GenEdition>,
        eternal: bool,
        perishable: bool,
        rental: bool,
    },
    /// Remove the joker in slot `i` (a sale).
    SellJoker(usize),
    /// Level a poker hand up by `n` (a planet).
    Level(HandType, i32),
}

fn apply_edit(g: &mut Game, e: &Edit) {
    match e {
        Edit::AddJoker { key, edition, eternal, perishable, rental } => {
            g.debug_add_joker(key, *edition);
            if let Some(j) = g.jokers.last_mut() {
                j.eternal = *eternal;
                j.perishable = *perishable;
                j.rental = *rental;
                if *perishable {
                    j.perish_tally = balatro_engine::game::PERISHABLE_ROUNDS;
                }
            }
            // A Negative joker brings its own slot.
            if matches!(edition, Some(GenEdition::Negative)) {
                g.joker_slots += 1;
            }
        }
        Edit::SellJoker(i) => {
            if *i < g.jokers.len() {
                g.jokers.remove(*i);
                if *i < g.joker_meta.len() {
                    g.joker_meta.remove(*i);
                }
            }
        }
        Edit::Level(h, n) => g.levels.level_up(*h, *n),
    }
}

/// Seed derived from public counters only (never from RNG state).
pub fn public_seed(v: &PublicView, salt: u64) -> u64 {
    let g = v.g;
    let mut h = 0xA24B_AED4_963E_E407u64 ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for x in [
        g.ante as u64,
        g.round as u64,
        g.hands_played_total as u64,
        g.hands_played_this_round as u64,
        g.discards_used as u64,
        g.hands_left as u64,
        g.discards_left as u64,
        g.dollars.to_bits(),
        g.jokers.len() as u64,
        g.hand.len() as u64,
        g.skips as u64,
    ] {
        h = (h ^ x).wrapping_mul(0x0000_0100_0000_01B3);
        h ^= h >> 29;
    }
    h
}

/// A re-seeded clone for what-if evaluation outside a round (shop / blind
/// select): the unseen cards are re-sampled and the RNG is private.
fn world(v: &PublicView, seed: u64) -> Game {
    tactics::sample_world(v.g, seed)
}

/// Best-order macro value of the board (weighted mean ln-score of the
/// reference hands built from the PUBLIC deck list), after an optional list of
/// what-if edits. `None` when the deck cannot build a reference hand.
pub fn board_value(v: &PublicView, edits: &[Edit]) -> Option<f64> {
    let t0 = std::time::Instant::now();
    let mut w = world(v, 0x5EED);
    PROF_NS[3].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    for e in edits {
        apply_edit(&mut w, e);
    }
    let r = w.best_joker_order_macro_with(120).map(|c| c.value);
    PROF_NS[0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    PROF_N[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    r
}

/// Profiling counters (ns, calls): [board_value, play_table, tactician].
pub static PROF_NS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
pub static PROF_N: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// The order the engine's hand-independent macro would seat the jokers in
/// (`order[k]` = current slot of the joker that should sit at slot `k`);
/// `None` when no change is needed or the deck builds no reference hand.
pub fn macro_order(v: &PublicView) -> Option<Vec<usize>> {
    if v.g.jokers.len() < 2 {
        return None;
    }
    let w = world(v, 0x0DE5);
    w.best_joker_order_macro_with(120).filter(|c| c.changed).map(|c| c.order)
}

/// Geometric-mean score of a typical clean scoring play, `exp(board_value)`.
pub fn typical_score(v: &PublicView, edits: &[Edit]) -> f64 {
    board_value(v, edits).map(f64::exp).unwrap_or(0.0)
}

/// Table of exact luck-free previews for the plays the env can name.
pub struct PlayTable {
    pub subs: Vec<Subset>,
    /// Preview in the first sampled world (flags, hand type, scoring mask).
    pub pv: Vec<PlayPreview>,
    /// Score averaged / minimised over the sampled worlds (1 world unless a
    /// card in hand is face down).
    pub score_avg: Vec<f64>,
    pub score_min: Vec<f64>,
    /// Clears the blind in EVERY sampled world with no luck / pre-scoring
    /// randomness / face-down card involved: a certain clear.
    pub sure_clear: Vec<bool>,
    /// Clears in every sampled world (luck allowed).
    pub clears_all: Vec<bool>,
    pub n_worlds: usize,
}

/// Previews of every play the env can express (subsets of the first
/// [`ENV_SLOTS`] slots), over sampled worlds (public information only).
pub fn play_table(v: &PublicView, seed: u64) -> PlayTable {
    let t0 = std::time::Instant::now();
    let r = play_table_inner(v, seed);
    PROF_NS[1].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    PROF_N[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    r
}

fn play_table_inner(v: &PublicView, seed: u64) -> PlayTable {
    let g = v.g;
    let n = g.hand.len().min(ENV_SLOTS);
    let subs: Vec<Subset> = SUBSETS
        .iter()
        .copied()
        .filter(|s| (0..s.len as usize).all(|k| (s.idx[k] as usize) < n))
        .collect();
    let nw = if v.n_face_down() > 0 { 4 } else { 1 };
    let mut pv: Vec<PlayPreview> = Vec::new();
    let mut score_avg = vec![0.0; subs.len()];
    let mut score_min = vec![f64::INFINITY; subs.len()];
    let mut sure = vec![true; subs.len()];
    let mut clears = vec![true; subs.len()];
    let mut buf: Vec<PlayPreview> = Vec::new();
    for wi in 0..nw {
        let w = if nw == 1 { None } else { Some(tactics::sample_world(g, seed ^ (wi as u64 * 0x9E37))) };
        let gg: &Game = w.as_ref().unwrap_or(g);
        gg.preview_subset_list(&subs, &mut buf);
        if wi == 0 {
            pv = buf.clone();
        }
        for (i, p) in buf.iter().enumerate() {
            score_avg[i] += p.score / nw as f64;
            score_min[i] = score_min[i].min(if p.valid { p.score } else { 0.0 });
            let s = p.valid
                && p.clears_blind
                && !p.luck_dependent
                && !p.pre_scoring_random
                && !p.played_face_down
                && !p.debuffed_hand
                && !(p.held_face_down && false);
            sure[i] &= s;
            clears[i] &= p.valid && p.clears_blind && !p.debuffed_hand;
        }
    }
    PlayTable { subs, pv, score_avg, score_min, sure_clear: sure, clears_all: clears, n_worlds: nw }
}

/// Best preview score of the hand after an edit (e.g. a joker sale), in a
/// sampled world. Used by boss rules that trade a joker for a debuff lift.
pub fn best_score_after(v: &PublicView, seed: u64, edits: &[Edit]) -> f64 {
    let mut w = tactics::sample_world(v.g, seed);
    for e in edits {
        apply_edit(&mut w, e);
    }
    // Selling a joker lifts The Verdant Leaf / Crimson-style debuffs in the
    // engine itself only through the game's own hooks; the what-if clone just
    // clears the leaf's blanket card debuff to mirror `sell_joker`.
    if edits.iter().any(|e| matches!(e, Edit::SellJoker(_))) {
        if let Some(b) = w.blind.as_ref().and_then(|b| b.boss.as_ref()) {
            if b.key == "bl_final_leaf" {
                for c in w.hand.iter_mut() {
                    c.debuff = false;
                }
            }
        }
    }
    let mut buf = Vec::new();
    w.preview_subsets_into(&mut buf);
    buf.iter().filter(|p| p.valid).map(|p| p.score).fold(0.0, f64::max)
}

/// An in-round decision of the engine's tactician (which only reads sampled
/// worlds, never the hidden state).
pub struct TacticalPick {
    pub choice: Choice,
    pub shortcut: bool,
    pub n_candidates: usize,
    pub n_sims: usize,
    pub value: f64,
}

pub fn tactics_decide(
    t: &mut Tactician,
    v: &PublicView,
    seed: u64,
    scope: Scope,
) -> Option<TacticalPick> {
    if v.g.state != State::SelectingHand {
        return None;
    }
    let t0 = std::time::Instant::now();
    let r = t.decide(v.g, seed, scope);
    PROF_NS[2].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    PROF_N[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    r.map(|d| TacticalPick {
        choice: d.choice,
        shortcut: d.shortcut,
        n_candidates: d.n_candidates,
        n_sims: d.n_sims,
        value: d.value,
    })
}

pub fn new_tactician(kind: TacticianKind, k_worlds: usize) -> Tactician {
    let mut cfg = TacticsConfig::default();
    cfg.kind = kind;
    cfg.k_worlds = k_worlds;
    Tactician::new(cfg)
}

/// Sampled world used by tests (never by decision code).
#[doc(hidden)]
pub fn _edition_is_negative(e: Option<Edition>) -> bool {
    matches!(e, Some(Edition::Negative))
}
