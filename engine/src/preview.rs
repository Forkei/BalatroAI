//! Exact, leak-free score preview.
//!
//! The RL agent should not have to rediscover Balatro's scoring from a
//! win/loss signal: a human reads "Flush: 35 chips x 4 mult, +jokers" off the
//! screen. This module computes, for any candidate play, what the engine
//! WOULD score with the current jokers, hand levels, boss blind and held
//! cards — exactly as `Game::play` would, minus anything random.
//!
//! # Leak-freedom
//!
//! A preview must not consume or reveal the real RNG stream (it would tell
//! the agent whether a Lucky card is going to hit). [`Game::preview_play`]
//! and [`Game::preview_subsets`] take `&self`, work on copies of the jokers /
//! levels / boss / hand, and score with a stateless preview RNG
//! (`BalatroRng::new_preview`) that answers every draw with a constant.
//!
//! # Conventions (what the luck-free preview does with each random effect)
//!
//! Every PRNG call reachable from `evaluate_play` Hooks 1-4 (the part that
//! decides chips / mult / dollars), and how the luck-free mode resolves it:
//!
//! | effect (stream)                    | draw shape            | luck-free resolution                       |
//! |------------------------------------|-----------------------|--------------------------------------------|
//! | Lucky card +20 mult (`lucky_mult`) | `random < p/5`        | does not trigger (triggers iff p >= 1)     |
//! | Lucky card +$20 (`lucky_money`)    | `random < p/15`       | does not trigger (iff p >= 1)              |
//! | Bloodstone x1.5 (`bloodstone`)     | `random < p/2`        | does not trigger (iff p >= 1)              |
//! | Business Card +$2 (`business`)     | `random < p/2`        | does not trigger (iff p >= 1)              |
//! | Reserved Parking +$1 (`parking`)   | `random < p/2`        | does not trigger (iff p >= 1)              |
//! | Space Joker level-up (`space`)     | `random < p/4`        | does not trigger (iff p >= 1)              |
//! | 8 Ball Tarot (`8ball`)             | `random < p/4`        | does not trigger (consumable only)         |
//! | Misprint +0..23 mult (`misprint`)  | `randint(0, 23)`      | +11.5 mult, the exact expectation          |
//!
//! `p` is `G.GAME.probabilities.normal` (1, doubled by each Oops! All 6s), so
//! "iff p >= 1" means: an event that is CERTAIN in the real game is still
//! applied (the preview draw is the largest value the real generator can
//! return, `1 - 2^-52`).
//!
//! Reachable from `Game::play` but irrelevant to the previewed score and
//! therefore not simulated: Glass Card break (`glass`, Hook 5 — after the
//! score is fixed), destruction / `remove_playing_cards` / `after`
//! (Seltzer, Ice Cream, Glass Joker scaling...) hooks, joker-created
//! consumables (8 Ball, Seance, Sixth Sense...). The effects they have on
//! LATER plays are not part of a single play's preview.
//!
//! Effects a luck-dependent trigger would have on the SAME hand (Lucky Cat
//! growing when a Lucky card hits, Lucky Cat then multiplying in joker_main)
//! follow automatically: the trigger does not happen, so neither does the
//! growth.
//!
//! Random events BEFORE scoring in the real `Game::play`:
//! * **The Hook** (`press_play`): two random held cards are discarded
//!   (stream `hook`), which can change held-card effects (Steel, Mime,
//!   Baron, Raised Fist, Blackboard...) and fire discard jokers. The
//!   luck-free preview ignores it (scores with the full remaining hand) and
//!   sets `pre_scoring_random`.
//! * The Tooth (-$1 per played card) is deterministic and IS applied to the
//!   dollars jokers read (Bull, Bootstraps...); the cost is reported in
//!   `tooth_cost`. The Ox zeroing dollars is reported in `ox_zeroes_dollars`.
//!
//! A preview whose `luck_dependent` / `pre_scoring_random` flags are false is
//! bit-equal to the real play (proved in `tests/preview_parity.rs`).
//! `luck_dependent` = at least one draw was requested during scoring, i.e.
//! the real result may differ from the luck-free number.
//!
//! # Hidden information
//!
//! Face-down cards (The Wheel / House / Mark / Fish...) can be played, but
//! their identity is hidden from a human. The preview scores the real card
//! (it is a simulator-side number), so `played_face_down` /
//! `held_hidden_matters` tell the observation builder to mask those previews:
//! a play that contains a face-down card is masked (its score would encode
//! the card); a face-down card that stays in hand only masks the preview when
//! the board has an effect that reads held cards ([`held_sensitive`], decided
//! from public information, so the mask itself reveals nothing). A hidden
//! card that cannot change the score (no held-card joker, no Steel in the
//! deck) leaves every play that does not contain it fully visible.
//! `held_face_down` keeps the raw fact for the strict (pre-window) rule.
//!
//! # Exact mode
//!
//! [`PreviewMode::Exact`] clones the REAL rng, replays `press_play` (so The
//! Hook's draw is consumed in order) and scores with real draws. It exists to
//! prove the machinery bit-equal to `Game::play`; it must not be fed to an
//! agent (it reveals luck).

use crate::card::{Card, Edition, Enhancement, Seal};
use crate::game::{get_blind_amount, BlindState, Game, State};
use crate::hand_eval::{EvalContext, HandType, HAND_TYPES};
use crate::hand_fast::fast_eval;
use crate::jokers::{
    calculate_joker_at, CardArea, HandInfo, Joker, JokerContext, JokerGlobals,
};
use crate::rng::BalatroRng;
use crate::scoring::{
    apply_individual_effect, hand_index, mod_chips, mod_mult, BossState, HandLevels,
};

// ---------------------------------------------------------------------------
// The static subset table.
// ---------------------------------------------------------------------------

/// Hand slots the ORIGINAL static table covered (the 218-row table). Rows over
/// these slots come first in [`SUBSETS`], in their original order, so a hand of
/// at most `BASE_SLOTS` cards sees exactly the table it always saw.
pub const BASE_SLOTS: usize = 8;
/// Rows of the original table: non-empty subsets of size 1..=5 of 8 slots,
/// 8+28+56+70+56.
pub const N_SUBSETS_BASE: usize = 218;
/// Hand slots covered by the static table = the policy's play / discard
/// WINDOW: a hand card at slot >= `SUBSET_SLOTS` is visible but cannot be
/// played or discarded by an `a_sub` action. The ONE constant to change to
/// resize the window; every table below is generated from it.
pub const SUBSET_SLOTS: usize = 10;

/// Rows of the nested table: [`N_SUBSETS_BASE`] rows over slots 0..8, then for
/// each further slot `w` (8, 9, ...) the rows that CONTAIN slot `w`, i.e. the
/// subsets of size 1..=5 whose largest slot is `w` (`sum_{k<=4} C(w, k)` rows:
/// 163 for slot 8, 256 for slot 9). 637 rows for 10 slots.
pub const N_SUBSETS: usize = rows_for_slots(SUBSET_SLOTS);

const fn binom(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let mut r = 1usize;
    let mut i = 0;
    while i < k {
        r = r * (n - i) / (i + 1);
        i += 1;
    }
    r
}

/// Rows of the nested table that only use hand slots `0..slots` (a prefix of
/// [`SUBSETS`]): a hand of `n` cards addresses the first
/// `rows_for_slots(n)` rows, the rest are never selectable.
pub const fn rows_for_slots(slots: usize) -> usize {
    if slots <= BASE_SLOTS {
        return N_SUBSETS_BASE;
    }
    let mut n = N_SUBSETS_BASE;
    let mut w = BASE_SLOTS;
    while w < slots {
        // subsets of size 1..=5 with largest slot w: choose the other
        // size-1 slots from 0..w
        let mut k = 0;
        while k <= 4 {
            n += binom(w, k);
            k += 1;
        }
        w += 1;
    }
    n
}

/// Prefix length of [`SUBSETS`] a hand of `hand_len` cards can address
/// (clamped to the window).
#[inline]
pub const fn rows_for_hand(hand_len: usize) -> usize {
    if hand_len >= SUBSET_SLOTS {
        N_SUBSETS
    } else {
        rows_for_slots(hand_len)
    }
}

/// A candidate play: 1..=5 strictly ascending hand-slot indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subset {
    pub len: u8,
    pub idx: [u8; 5],
}

impl Subset {
    /// Build from hand positions (any order; stored ascending, like the game
    /// sorts highlighted cards). `None` for 0 or >5 positions, a position
    /// >= 32, or a duplicate.
    pub fn from_positions(pos: &[usize]) -> Option<Subset> {
        if pos.is_empty() || pos.len() > 5 || pos.iter().any(|&p| p >= 32) {
            return None;
        }
        let mut idx = [0u8; 5];
        for (i, &p) in pos.iter().enumerate() {
            idx[i] = p as u8;
        }
        idx[..pos.len()].sort_unstable();
        for i in 1..pos.len() {
            if idx[i] == idx[i - 1] {
                return None;
            }
        }
        Some(Subset { len: pos.len() as u8, idx })
    }

    /// Slot indices as `usize`.
    pub fn to_vec(&self) -> Vec<usize> {
        self.idx[..self.len as usize].iter().map(|&i| i as usize).collect()
    }

    /// Bit i set for every slot i in the subset.
    #[inline]
    pub fn mask(&self) -> u32 {
        let mut m = 0u32;
        for &i in &self.idx[..self.len as usize] {
            m |= 1 << i;
        }
        m
    }
}

/// Append to `out` (from `n`) every subset of size 1..=5 of slots `0..slots`
/// (size ascending, lexicographic within a size); with `must_contain_last`
/// only those whose largest slot is `slots - 1`.
const fn push_combos(
    out: &mut [Subset; N_SUBSETS],
    mut n: usize,
    slots: usize,
    must_contain_last: bool,
) -> usize {
    let mut size = 1usize;
    while size <= 5 {
        let mut c = [0u8; 5];
        let mut i = 0;
        while i < size {
            c[i] = i as u8;
            i += 1;
        }
        loop {
            if !must_contain_last || c[size - 1] as usize == slots - 1 {
                out[n] = Subset { len: size as u8, idx: c };
                n += 1;
            }
            // Next combination in lexicographic order.
            let mut k = size;
            let mut advanced = false;
            while k > 0 {
                k -= 1;
                if (c[k] as usize) < slots - size + k {
                    c[k] += 1;
                    let mut m = k + 1;
                    while m < size {
                        c[m] = c[m - 1] + 1;
                        m += 1;
                    }
                    advanced = true;
                    break;
                }
            }
            if !advanced {
                break;
            }
        }
        size += 1;
    }
    n
}

const fn build_subsets() -> [Subset; N_SUBSETS] {
    let mut out = [Subset { len: 0, idx: [0; 5] }; N_SUBSETS];
    let mut n = push_combos(&mut out, 0, BASE_SLOTS, false);
    assert!(n == N_SUBSETS_BASE);
    let mut w = BASE_SLOTS + 1;
    while w <= SUBSET_SLOTS {
        n = push_combos(&mut out, n, w, true);
        assert!(n == rows_for_slots(w));
        w += 1;
    }
    assert!(n == N_SUBSETS);
    out
}

/// The nested static subset table, in the policy's order: the 218 rows over
/// slots 0..8 first (for size in 1..=5, the combinations of `0..8` of that
/// size in lexicographic order; first row `[0]`, row 217 `[3,4,5,6,7]`), then
/// the rows containing slot 8 (same size / lexicographic order), then the rows
/// containing slot 9. Every prefix `SUBSETS[..rows_for_slots(w)]` is exactly
/// the set of subsets of the first `w` slots.
pub const SUBSETS: [Subset; N_SUBSETS] = build_subsets();

/// The original 218-row table (a prefix of [`SUBSETS`]).
pub fn base_subsets() -> &'static [Subset] {
    &SUBSETS[..N_SUBSETS_BASE]
}

// ---------------------------------------------------------------------------
// Public result types.
// ---------------------------------------------------------------------------

/// How draws are resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewMode {
    /// Agent-facing: stateless preview RNG, see the module docs.
    LuckFree,
    /// Test/diagnostic: clone the real rng, replay `press_play`, score with
    /// real draws — bit-equal to `Game::play`. Reveals luck; never feed it
    /// to an agent.
    Exact,
}

/// Preview of one candidate play.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayPreview {
    /// The selection is playable under the environment's selection rules
    /// (state, bounds, forced cards, Psychic steering). All other fields are
    /// meaningless (zeroed) when false.
    pub valid: bool,
    /// Detected poker hand.
    pub hand: HandType,
    /// Final chips / mult as the game shows them (after Plasma balancing).
    pub chips: f64,
    pub mult: f64,
    /// `floor(chips * mult)` — what is added to the round score; 0 when the
    /// boss rejects the hand.
    pub score: f64,
    /// Dollars the play itself pays (Gold seals, Lucky money, jokers).
    pub dollars: f64,
    /// The boss rejects the play ("Not Allowed!": Eye repeat, Mouth
    /// mismatch, Psychic < 5 cards): it scores 0.
    pub debuffed_hand: bool,
    /// Bit i set when hand slot i's card scores (scoring cards + Stones),
    /// computed before the boss gate like the game does.
    pub scoring_mask: u32,
    /// `round score so far + score >= blind chips`.
    pub clears_blind: bool,
    /// The Tooth: dollars this play costs (the dollar read by jokers is
    /// already reduced by it).
    pub tooth_cost: f64,
    /// The Ox fired: the player's dollars are set to 0 before this play's
    /// dollars land.
    pub ox_zeroes_dollars: bool,
    /// At least one RNG draw was requested while scoring: the real score may
    /// differ from this luck-free number (see the module docs).
    pub luck_dependent: bool,
    /// The Hook is active and has held cards to discard at random before
    /// scoring: held-card effects may differ in the real play.
    pub pre_scoring_random: bool,
    /// A played card is face down (identity hidden from a human).
    pub played_face_down: bool,
    /// Some held card is face down (could matter through held effects).
    pub held_face_down: bool,
    /// `held_face_down` AND a held card's identity could change the score:
    /// the board has a held-card effect (a joker that reads held cards, or a
    /// Steel card anywhere in the deck). Only a hidden card in that state
    /// must withhold the preview; see the module docs, "Hidden information".
    pub held_hidden_matters: bool,
}

impl Default for PlayPreview {
    fn default() -> Self {
        PlayPreview {
            valid: false,
            hand: HandType::HighCard,
            chips: 0.0,
            mult: 0.0,
            score: 0.0,
            dollars: 0.0,
            debuffed_hand: false,
            scoring_mask: 0,
            clears_blind: false,
            tooth_cost: 0.0,
            ox_zeroes_dollars: false,
            luck_dependent: false,
            pre_scoring_random: false,
            played_face_down: false,
            held_face_down: false,
            held_hidden_matters: false,
        }
    }
}

/// Chip requirements of the current ante's three blinds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlindRequirements {
    /// Small, Big, Boss — `get_blind_amount(ante) * blind mult * ante_scaling`
    /// exactly as `select_blind` computes it.
    pub chips: [f64; 3],
    /// False while the ante's boss has not legitimately been shown to the
    /// player yet (Shop / RoundEval right after a boss falls): `chips[2]`
    /// is then the generic base x2 requirement, not the boss's.
    pub boss_known: bool,
}

impl Game {
    /// Chip requirement of the Small / Big / Boss blind of the current ante
    /// (`self.ante`), valid in every state. The boss identity is only used
    /// when the game has already shown it to the player: BlindSelect and
    /// SelectingHand always; Shop / PackOpen / RoundEval only while the ante
    /// still has a blind behind it (a blind defeated or skipped this ante).
    /// Right after a boss falls (the next ante's boss is drawn inside
    /// `cash_out`, and shown only at the next blind-select screen) the boss
    /// entry is the base x2 requirement and `boss_known` is false.
    pub fn blind_requirements(&self) -> BlindRequirements {
        let base = get_blind_amount(self.ante, self.scaling);
        let scale = self.ante_scaling as f64;
        let boss_known = match self.state {
            State::BlindSelect | State::SelectingHand | State::GameOver => true,
            State::Shop | State::PackOpen | State::RoundEval => {
                !(self.blind_states[2] == BlindState::Defeated
                    || self.blind_states.iter().all(|&s| s == BlindState::Upcoming))
            }
        };
        let boss_mult = if boss_known {
            crate::content::BLINDS
                .iter()
                .find(|b| b.key == self.boss)
                .map(|p| p.mult)
                .unwrap_or(2.0)
        } else {
            2.0
        };
        BlindRequirements {
            chips: [base * 1.0 * scale, base * 1.5 * scale, base * boss_mult * scale],
            boss_known,
        }
    }

    /// Preview one play (hand positions, any order).
    pub fn preview_play(&self, positions: &[usize], mode: PreviewMode) -> PlayPreview {
        let Some(sub) = Subset::from_positions(positions) else {
            return PlayPreview::default();
        };
        match mode {
            PreviewMode::LuckFree => {
                let mut out = Vec::with_capacity(1);
                self.preview_subset_list(&[sub], &mut out);
                out[0]
            }
            PreviewMode::Exact => self.preview_exact(&sub),
        }
    }

    /// Luck-free previews of the static subsets ([`SUBSETS`] order, one entry
    /// per row, [`N_SUBSETS`] of them; rows that reach past the hand are
    /// `PlayPreview::default()`).
    pub fn preview_subsets(&self) -> Vec<PlayPreview> {
        let mut out = Vec::with_capacity(N_SUBSETS);
        self.preview_subsets_into(&mut out);
        out
    }

    /// Luck-free previews of `subsets` as if the jokers were seated in
    /// `order` (`order[k]` = current slot of the joker that would sit at slot
    /// `k`; must be a permutation of `0..jokers.len()`, otherwise every
    /// entry is `PlayPreview::default()`). Nothing is cloned or mutated on the
    /// game: it is the preview of `apply_joker_order(order)` without
    /// performing it. Everything the order cannot change (selection rules,
    /// hand, boss, levels) is evaluated exactly as in
    /// [`Game::preview_subset_list`].
    pub fn preview_subset_list_ordered(
        &self,
        order: &[usize],
        subsets: &[Subset],
        out: &mut Vec<PlayPreview>,
    ) {
        out.clear();
        let valid_order = crate::joker_order::is_permutation(order, self.jokers.len());
        let sel = Selectability::new(self);
        let (Some(sel), true) = (sel, valid_order) else {
            out.resize(subsets.len(), PlayPreview::default());
            return;
        };
        let mut prep = Prep::new(self, None);
        let base = prep.jokers.clone();
        prep.set_order(&base, order);
        let mut sc = Scratch::new(&prep.levels);
        let mut rng = BalatroRng::new_preview();
        for sub in subsets {
            if !sel.allows(sub) {
                out.push(PlayPreview::default());
                continue;
            }
            out.push(prep.run(self, &mut sc, &mut rng, sub));
        }
    }

    /// One play (hand positions, any order) previewed under a joker order;
    /// see [`Game::preview_subset_list_ordered`].
    pub fn preview_play_ordered(&self, positions: &[usize], order: &[usize]) -> PlayPreview {
        let Some(sub) = Subset::from_positions(positions) else {
            return PlayPreview::default();
        };
        let mut out = Vec::with_capacity(1);
        self.preview_subset_list_ordered(order, &[sub], &mut out);
        out[0]
    }

    /// Same, into a caller-owned buffer (cleared first; no allocation once
    /// warm). Only the prefix of [`SUBSETS`] the hand can reach
    /// ([`rows_for_hand`]) is evaluated; the remaining rows (which
    /// `Selectability` would reject anyway: they name a slot past the hand)
    /// are written as defaults, so the result is the same as scoring the whole
    /// table.
    pub fn preview_subsets_into(&self, out: &mut Vec<PlayPreview>) {
        let n = rows_for_hand(self.hand.len());
        self.preview_subset_list(&SUBSETS[..n], out);
        out.resize(N_SUBSETS, PlayPreview::default());
    }

    /// Luck-free previews of an arbitrary list of subsets (e.g. hands larger
    /// than 8 cards). `out` is cleared and gets one entry per subset.
    pub fn preview_subset_list(&self, subsets: &[Subset], out: &mut Vec<PlayPreview>) {
        out.clear();
        let Some(sel) = Selectability::new(self) else {
            out.resize(subsets.len(), PlayPreview::default());
            return;
        };
        let prep = Prep::new(self, None);
        let mut sc = Scratch::new(&prep.levels);
        let mut rng = BalatroRng::new_preview();
        for sub in subsets {
            if !sel.allows(sub) {
                out.push(PlayPreview::default());
                continue;
            }
            out.push(prep.run(self, &mut sc, &mut rng, sub));
        }
    }

    /// Exact mode: replay the real prologue (`press_play` included) on a
    /// clone and score with the cloned real rng.
    fn preview_exact(&self, sub: &Subset) -> PlayPreview {
        let Some(sel) = Selectability::new(self) else {
            return PlayPreview::default();
        };
        if !sel.allows(sub) {
            return PlayPreview::default();
        }
        let mut g = self.clone();
        let mut pos = sub.to_vec();
        let mut played = g.play_prologue(&mut pos);
        let pre_scoring_random = self.hook_active() && self.hand.len() > sub.len as usize;
        let prep = Prep::new(&g, Some(&played));
        let mut sc = Scratch::new(&prep.levels);
        sc.jokers.extend_from_slice(&prep.jokers);
        sc.held.extend_from_slice(&g.hand);
        sc.boss = prep.boss.as_ref().map(|b| b.clone_light());
        let mut rng = g.rng.clone();
        let digest0 = rng.digest();
        let tooth_cost = if self.tooth_active() { sub.len as f64 } else { 0.0 };
        let held_face_down = self.hand.iter().enumerate().any(|(i, c)| {
            c.face_down && (sub.mask() & (1 << i)) == 0
        });
        let played_face_down = sub.idx[..sub.len as usize]
            .iter()
            .any(|&i| self.hand[i as usize].face_down);
        let core = score_core::<false>(
            &prep,
            &mut sc,
            &mut rng,
            &mut played,
            prep.globals.dollars,
        );
        let drew = rng.digest() != digest0;
        let mut out = prep.finish(core, sub, tooth_cost);
        out.luck_dependent = drew;
        out.pre_scoring_random = pre_scoring_random;
        out.played_face_down = played_face_down;
        out.held_face_down = held_face_down;
        out.held_hidden_matters = held_face_down && prep.held_sensitive;
        out
    }

    fn hook_active(&self) -> bool {
        self.blind
            .as_ref()
            .and_then(|b| b.boss.as_ref())
            .is_some_and(|b| !b.disabled && b.name == "The Hook")
    }

    fn tooth_active(&self) -> bool {
        self.blind
            .as_ref()
            .and_then(|b| b.boss.as_ref())
            .is_some_and(|b| !b.disabled && b.name == "The Tooth")
    }
}

// ---------------------------------------------------------------------------
// Which subsets the environment would let the player select.
// ---------------------------------------------------------------------------

/// Mirror of `engine-py/src/core.rs` `masks()` / `check_subset` for the play
/// action: size within `[lo, hi]` (`lo = max(1, forced)`, raised to the
/// Psychic's 5 when the hand can satisfy it, `hi = min(5, hand)`), every
/// slot inside the hand, all `forced_selection` cards (Cerulean Bell)
/// included (the Psychic steer only while `Game::psychic_steer`). Face-down and debuffed cards are selectable.
pub(crate) struct Selectability {
    hand_n: usize,
    lo: usize,
    hi: usize,
    forced: u32,
}

impl Selectability {
    pub(crate) fn new(g: &Game) -> Option<Selectability> {
        if g.state != State::SelectingHand || g.hand.is_empty() || g.blind.is_none() {
            return None;
        }
        let hand_n = g.hand.len().min(32);
        let mut forced = 0u32;
        for i in 0..hand_n {
            if g.hand[i].forced_selection {
                forced |= 1 << i;
            }
        }
        let forced_n = forced.count_ones() as usize;
        let mut lo = 1usize.max(forced_n);
        let hi = 5.min(hand_n);
        if g.psychic_steer
            && let Some(b) = g.blind.as_ref().and_then(|bl| bl.boss.as_ref())
            && !b.disabled
            && let Some(n) = b.h_size_ge
            && hand_n >= n
        {
            lo = lo.max(n);
        }
        Some(Selectability { hand_n, lo: lo.min(hi), hi, forced })
    }

    #[inline]
    pub(crate) fn allows(&self, s: &Subset) -> bool {
        let n = s.len as usize;
        if n < self.lo || n > self.hi {
            return false;
        }
        if s.idx[..n].iter().any(|&i| i as usize >= self.hand_n) {
            return false;
        }
        s.mask() & self.forced == self.forced
    }
}

// ---------------------------------------------------------------------------
// Joker reactivity: which jokers can possibly answer a hot dispatch context.
// ---------------------------------------------------------------------------

/// Bit set for [`reaction_mask`].
pub const REACTS_REP_HAND: u8 = 1;
pub const REACTS_IND_HAND: u8 = 2;
pub const REACTS_OTHER_JOKER: u8 = 4;
pub const REACTS_REP_PLAY: u8 = 8;
pub const REACTS_BEFORE: u8 = 16;
pub const REACTS_IND_PLAY: u8 = 32;

/// For a joker KIND, the bit set of per-card / per-hand contexts it can
/// react to (return an effect, mutate itself, or draw RNG):
/// * held-card repetition: Mime;
/// * held-card individual: Shoot the Moon, Baron, Reserved Parking, Raised
///   Fist;
/// * other-joker: Baseball Card;
/// * play-card repetition: Sock and Buskin, Dusk, Seltzer, Hack, Hanging
///   Chad;
/// * before: Ride the Bus, Green Joker, Spare Trousers, Square, Runner,
///   Space, DNA, Obelisk (+ Vampire / Midas Mask, dispatched directly);
/// * play-card individual: the per-scored-card jokers (suit / rank / face
///   triggers, Photograph, Hiker, Lucky Cat, 8 Ball, Idol, Ancient, ...).
/// Compiled from an audit of every `calculate` arm for these contexts and
/// enforced by `tests/preview_react_fuzz.rs`, which hammers every joker
/// kind with randomized contexts and asserts that kinds NOT listed here
/// never return an effect, never change state and never draw.
pub fn reaction_mask(kind: crate::jokers::JokerKind) -> u8 {
    use crate::jokers::JokerKind as K;
    match kind {
        K::Mime => REACTS_REP_HAND,
        K::BaseballCard => REACTS_OTHER_JOKER,
        K::SockAndBuskin | K::Dusk | K::Seltzer | K::Hack => REACTS_REP_PLAY,
        K::RideTheBus | K::GreenJoker => REACTS_BEFORE,
        K::ScaryFace
        | K::SmileyFace
        | K::Scholar
        | K::EvenSteven
        | K::OddTodd
        | K::GreedyJoker
        | K::LustyJoker
        | K::WrathfulJoker
        | K::GluttonousJoker => REACTS_IND_PLAY,
        K::W2(crate::jokers_wave2::Kind::SpareTrousers) => REACTS_BEFORE,
        K::W2(
            crate::jokers_wave2::Kind::WeeJoker
            | crate::jokers_wave2::Kind::Photograph
            | crate::jokers_wave2::Kind::GoldenTicket
            | crate::jokers_wave2::Kind::WalkieTalkie
            | crate::jokers_wave2::Kind::BusinessCard
            | crate::jokers_wave2::Kind::Fibonacci
            | crate::jokers_wave2::Kind::RoughGem
            | crate::jokers_wave2::Kind::OnyxAgate
            | crate::jokers_wave2::Kind::Arrowhead
            | crate::jokers_wave2::Kind::Bloodstone,
        ) => REACTS_IND_PLAY,
        K::W3(crate::jokers_wave3::Kind::Triboulet) => REACTS_IND_PLAY,
        K::W6A(crate::jokers_wave6a::Kind::TheIdol | crate::jokers_wave6a::Kind::AncientJoker) => {
            REACTS_IND_PLAY
        }
        K::W6B(
            crate::jokers_wave6b::Kind::SquareJoker
            | crate::jokers_wave6b::Kind::Runner
            | crate::jokers_wave6b::Kind::SpaceJoker
            | crate::jokers_wave6b::Kind::Dna
            | crate::jokers_wave6b::Kind::Obelisk
            | crate::jokers_wave6b::Kind::Vampire
            | crate::jokers_wave6b::Kind::MidasMask,
        ) => REACTS_BEFORE,
        K::W6B(
            crate::jokers_wave6b::Kind::Hiker
            | crate::jokers_wave6b::Kind::LuckyCat
            | crate::jokers_wave6b::Kind::EightBall,
        ) => REACTS_IND_PLAY,
        K::W2(crate::jokers_wave2::Kind::ShootTheMoon | crate::jokers_wave2::Kind::Baron) => {
            REACTS_IND_HAND
        }
        K::W5(crate::jokers_wave5::Kind::ReservedParking) => REACTS_IND_HAND,
        K::W6A(crate::jokers_wave6a::Kind::RaisedFist) => REACTS_IND_HAND,
        K::W7(crate::jokers_wave7::Kind::HangingChad) => REACTS_REP_PLAY,
        _ => 0,
    }
}

static NO_DISPATCH_SKIPPING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Benchmark/diagnostic knob: when set, every joker is dispatched in every
/// context (no reaction-mask skipping). Results are identical either way
/// (proved by `preview_parity` / `preview_react_fuzz`); only speed differs.
#[doc(hidden)]
pub fn set_dispatch_skipping_disabled(disabled: bool) {
    NO_DISPATCH_SKIPPING.store(disabled, std::sync::atomic::Ordering::Relaxed);
}

/// Per joker SLOT: the reaction mask of the joker that actually answers a
/// dispatch for that slot (Blueprint / Brainstorm chains resolved exactly
/// like `calculate_joker_at`; a debuffed or dangling chain answers nothing).
fn slot_reaction_masks(jokers: &[Joker]) -> Vec<u8> {
    let mut out = Vec::with_capacity(jokers.len());
    slot_reaction_masks_into(jokers, &mut out);
    out
}

/// How many extra passes the Mimes on the board (Blueprint / Brainstorm
/// copies resolved) add to a held card's end-of-round effect (Gold dollars,
/// Blue Seal planets): the count of slots answering the held-card repetition
/// context (card.lua:2879 / :3387; each Mime has `extra = 1`).
pub fn mime_retriggers(jokers: &[Joker]) -> usize {
    slot_reaction_masks(jokers).iter().filter(|m| **m & REACTS_REP_HAND != 0).count()
}

/// Allocation-free form of [`slot_reaction_masks`] (`out` is cleared first).
pub(crate) fn slot_reaction_masks_into(jokers: &[Joker], out: &mut Vec<u8>) {
    use crate::jokers::JokerKind as K;
    out.clear();
    for idx in 0..jokers.len() {
        let mut cur = idx;
        let mut depth = 0usize;
        let mask = loop {
            if jokers[cur].debuff {
                break 0;
            }
            let target = match jokers[cur].kind {
                K::Blueprint => cur + 1,
                K::Brainstorm => 0,
                _ => break reaction_mask(jokers[cur].kind),
            };
            if target >= jokers.len() || target == cur {
                break 0;
            }
            depth += 1;
            if depth > jokers.len() + 1 {
                break 0;
            }
            cur = target;
        };
        out.push(mask);
    }
}

// ---------------------------------------------------------------------------
// Subset-independent preparation + per-subset scratch.
// ---------------------------------------------------------------------------

/// Everything about the state that does not depend on which cards are
/// played, computed once per batch.
pub(crate) struct Prep {
    ctx: EvalContext,
    pub(crate) jokers: Vec<Joker>,
    /// `slot_reaction_masks(&jokers)`.
    react: Vec<u8>,
    /// Some slot can answer the other-joker context at all.
    any_other_joker: bool,
    pub(crate) levels: HandLevels,
    /// Per-hand-type `played` / `visible` as of the pre-play state.
    base_counts: [u32; 12],
    base_visible: [bool; 12],
    pub(crate) boss: Option<BossState>,
    most_played: HandType,
    plasma: bool,
    /// Base `JokerGlobals` (post-prologue values: hands_left already
    /// decremented, pre-increment played counters).
    pub(crate) globals: JokerGlobals,
    pub(crate) discards_left: u32,
    pub(crate) hands_left: u32,
    next_card_index: u64,
    pub(crate) tooth: bool,
    blind_chips: f64,
    pub(crate) has_blind: bool,
    round_chips: f64,
    pub(crate) hook: bool,
    /// A held card's hidden identity could change a previewed score
    /// ([`held_sensitive`]).
    held_sensitive: bool,
}

pub(crate) struct Scratch {
    jokers: Vec<Joker>,
    held: Vec<Card>,
    levels: HandLevels,
    boss: Option<BossState>,
    /// Filled by `score_core::<true>` only (the card-order solver).
    pub(crate) trace: Trace,
}

impl Scratch {
    pub(crate) fn new(levels: &HandLevels) -> Scratch {
        Scratch {
            jokers: Vec::with_capacity(8),
            held: Vec::with_capacity(16),
            levels: levels.clone(),
            boss: None,
            trace: Trace::default(),
        }
    }
}

struct CoreOut {
    hand: HandType,
    chips: f64,
    mult: f64,
    score: f64,
    dollars: f64,
    debuffed: bool,
    ox: bool,
    /// Bit i = play index i scores.
    scoring_bits: u8,
}

/// What one scoring or held card did to the running totals in a traced run
/// (`score_core::<true>`): the card's whole step (every repetition, the card's
/// own effects and every joker's `individual` effect) as an affine map on the
/// running mult, `mult -> a * mult + b`, plus the chips and dollars it added.
/// Used by the card-order solver (`card_order.rs`): the final score is
/// `G(chips, mult, dollars)` with `G` monotone in mult, chips and dollars do not
/// depend on order, so only the composition order of the maps matters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Step {
    pub a: f64,
    pub b: f64,
    pub chips: f64,
    pub dollars: f64,
    /// The card was processed at all (a debuffed scoring card is skipped).
    pub active: bool,
}

impl Step {
    pub(crate) const ID: Step = Step { a: 1.0, b: 0.0, chips: 0.0, dollars: 0.0, active: false };

    #[inline]
    fn add(&mut self, v: f64) {
        self.b += v;
    }

    #[inline]
    fn mul(&mut self, x: f64) {
        self.a *= x;
        self.b *= x;
    }

    /// Does the step leave the running mult unchanged?
    #[inline]
    pub(crate) fn is_identity(&self) -> bool {
        self.a == 1.0 && self.b == 0.0
    }
}

/// The per-card steps of one traced scoring pass.
#[derive(Clone, Debug, Default)]
pub(crate) struct Trace {
    /// By play index (the order the cards were scored in).
    pub play: [Option<Step>; 5],
    /// By held index at the time the held loop ran (a DNA copy, appended by
    /// the `before` hook, is the last entry).
    pub held: Vec<Step>,
    /// Bit i = play index i scores.
    pub scoring_bits: u8,
    /// The hand type the pass detected.
    pub hand: Option<HandType>,
}

impl Prep {
    /// `after` = `Some(played)` when `g` has already run `play_prologue`
    /// (exact mode); `None` derives the post-prologue values from the
    /// pre-play state (luck-free mode: `g.hand` still holds the cards).
    pub(crate) fn new(g: &Game, after: Option<&[Card]>) -> Prep {
        let mut jokers: Vec<Joker> = g.jokers.clone();
        // Card:update mirror for Swashbuckler (Game::refresh_swashbuckler).
        let n = g.joker_meta.len().min(jokers.len());
        if jokers[..n].iter().any(|j| j.kind.key() == "j_swashbuckler") {
            let total: f64 = (0..n).map(|i| g.joker_sell_value(i)).sum();
            for i in 0..n {
                if jokers[i].kind.key() == "j_swashbuckler" {
                    jokers[i].mult = total - g.joker_sell_value(i);
                }
            }
        }
        let mut globals = match after {
            // The tallies span deck + hand + discard + played, i.e. the same
            // card set whether or not the played cards have left the hand.
            Some(played) => g.joker_globals(played),
            None => g.joker_globals(&[]),
        };
        let hands_left = match after {
            Some(_) => {
                globals.hands_played_this_round = g.hands_played_this_round - 1;
                globals.hands_played_total = g.hands_played_total - 1;
                g.hands_left
            }
            None => g.hands_left.saturating_sub(1),
        };
        let (boss, blind_chips, has_blind) = match g.blind.as_ref() {
            Some(b) => (b.boss.as_ref().map(|x| x.clone_light()), b.chips, true),
            None => (None, f64::INFINITY, false),
        };
        let react = if NO_DISPATCH_SKIPPING.load(std::sync::atomic::Ordering::Relaxed) {
            vec![0xFF; jokers.len()]
        } else {
            slot_reaction_masks(&jokers)
        };
        let mut base_counts = [0u32; 12];
        let mut base_visible = [false; 12];
        for (i, &h) in HAND_TYPES.iter().enumerate() {
            base_counts[i] = g.levels.get(h).played;
            base_visible[i] = g.levels.get(h).visible;
        }
        Prep {
            base_counts,
            base_visible,
            ctx: g.eval_ctx(),
            any_other_joker: react.iter().any(|m| m & REACTS_OTHER_JOKER != 0),
            react,
            jokers,
            levels: g.levels.clone(),
            tooth: g.tooth_active(),
            hook: g.hook_active(),
            boss,
            most_played: g.most_played,
            plasma: g.deck_id == 13,
            globals,
            discards_left: g.discards_left,
            hands_left,
            next_card_index: g.next_card_index,
            blind_chips,
            has_blind,
            round_chips: g.chips,
            held_sensitive: held_sensitive(g),
        }
    }

    /// Re-seat the jokers in a new slot order: `order[k]` is the slot of
    /// `base` (the unpermuted joker list this `Prep` was built from) that
    /// ends up at slot `k`. Recomputes the per-slot reaction masks (copy
    /// chains depend on slot order) without allocating once warm. `order`
    /// must be a permutation of `0..base.len()` (not checked here).
    pub(crate) fn set_order(&mut self, base: &[Joker], order: &[usize]) {
        debug_assert_eq!(base.len(), order.len());
        self.jokers.clear();
        self.jokers.extend(order.iter().map(|&o| base[o]));
        if NO_DISPATCH_SKIPPING.load(std::sync::atomic::Ordering::Relaxed) {
            self.react.clear();
            self.react.resize(self.jokers.len(), 0xFF);
        } else {
            slot_reaction_masks_into(&self.jokers, &mut self.react);
        }
        self.any_other_joker = self.react.iter().any(|m| m & REACTS_OTHER_JOKER != 0);
    }

    /// Score one subset of `g.hand` (luck-free path).
    fn run(&self, g: &Game, sc: &mut Scratch, rng: &mut BalatroRng, sub: &Subset) -> PlayPreview {
        self.run_on(&g.hand, sc, rng, sub, 0)
    }

    /// Score one subset of an arbitrary `hand` (luck-free path). The hand
    /// need not be `g.hand`: the joker-order macro scores synthetic
    /// reference hands against the live jokers / levels. `drop_held` is a
    /// bit mask of hand slots left out of the held cards altogether (the
    /// leak-free order search drops face-down cards: a human cannot see them).
    pub(crate) fn run_on(
        &self,
        hand: &[Card],
        sc: &mut Scratch,
        rng: &mut BalatroRng,
        sub: &Subset,
        drop_held: u32,
    ) -> PlayPreview {
        self.run_on_gen::<false>(hand, sc, rng, sub, drop_held)
    }

    /// [`Prep::run_on`] that also records the per-card steps of the pass in
    /// `sc.trace` (see [`Step`]); the returned preview is bit-identical.
    pub(crate) fn run_on_traced(
        &self,
        hand: &[Card],
        sc: &mut Scratch,
        rng: &mut BalatroRng,
        sub: &Subset,
        drop_held: u32,
    ) -> PlayPreview {
        self.run_on_gen::<true>(hand, sc, rng, sub, drop_held)
    }

    #[inline(always)]
    fn run_on_gen<const TR: bool>(
        &self,
        hand: &[Card],
        sc: &mut Scratch,
        rng: &mut BalatroRng,
        sub: &Subset,
        drop_held: u32,
    ) -> PlayPreview {
        let n = sub.len as usize;
        let mask = sub.mask();
        let mut played: [Card; 5] = std::array::from_fn(|i| hand[sub.idx[i.min(n - 1)] as usize]);
        let mut played_face_down = false;
        for c in played[..n].iter_mut() {
            played_face_down |= c.face_down;
            // play_prologue: state_events.lua:481 + play-area emplace.
            c.played_this_ante = true;
            c.face_down = false;
        }
        sc.jokers.clear();
        sc.jokers.extend_from_slice(&self.jokers);
        sc.held.clear();
        let mut held_face_down = false;
        for (slot, c) in hand.iter().enumerate() {
            if slot < 32 && (mask | drop_held) & (1 << slot) != 0 {
                continue;
            }
            held_face_down |= c.face_down;
            sc.held.push(*c);
        }
        // `sc.levels` mirrors `self.levels` between subsets: a scoring pass
        // only ever writes the entry of the hand type it detects (played
        // counters, Arm / Space Joker level changes), restored below.
        sc.boss = self.boss.as_ref().map(|b| b.clone_light());
        // The Tooth (blind.lua:497-507) charges before scoring.
        let tooth_cost = if self.tooth { n as f64 } else { 0.0 };
        rng_reset(rng);
        let core = score_core::<TR>(
            self,
            sc,
            rng,
            &mut played[..n],
            self.globals.dollars - tooth_cost,
        );
        sc.levels.set_entry(core.hand, self.levels.entry(core.hand));
        let mut out = self.finish(core, sub, tooth_cost);
        out.luck_dependent = rng.preview_draws() > 0;
        out.pre_scoring_random = self.hook && !sc.held.is_empty();
        out.played_face_down = played_face_down;
        out.held_face_down = held_face_down;
        out.held_hidden_matters = held_face_down && self.held_sensitive;
        out
    }

    fn finish(&self, core: CoreOut, sub: &Subset, tooth_cost: f64) -> PlayPreview {
        let (mut chips, mut mult, mut score) = (core.chips, core.mult, core.score);
        if self.plasma {
            // Back:trigger_effect{final_scoring_step} (game.rs play()).
            let bal = ((chips + mult) / 2.0).floor();
            chips = bal;
            mult = bal;
            score = (bal * bal).floor();
        }
        // Map play-index bits to hand slots.
        let mut scoring_mask = 0u32;
        for i in 0..sub.len as usize {
            if core.scoring_bits & (1 << i) != 0 {
                scoring_mask |= 1 << sub.idx[i];
            }
        }
        PlayPreview {
            valid: true,
            hand: core.hand,
            chips,
            mult,
            score,
            dollars: core.dollars,
            debuffed_hand: core.debuffed,
            scoring_mask,
            clears_blind: self.has_blind
                && crate::game::round_cleared(self.round_chips + score, self.blind_chips),
            tooth_cost,
            ox_zeroes_dollars: core.ox,
            luck_dependent: false,
            pre_scoring_random: false,
            played_face_down: false,
            held_face_down: false,
            held_hidden_matters: false,
        }
    }
}

/// Could the hidden identity of a held face-down card change a previewed
/// score? Decided from PUBLIC information only (so it cannot leak which card
/// is face down):
/// * a joker that reads held cards answers (Mime, Shoot the Moon, Baron,
///   Reserved Parking, Raised Fist, Blackboard, also through a Blueprint /
///   Brainstorm copy: a copier needs the original on the board, and the
///   reaction masks resolve the chain), or
/// * the deck (draw pile + hand + discard pile: the full deck a player can
///   look up, whatever the hidden card turns out to be) holds a Steel card,
///   the only held-in-hand enhancement ("x1.5 while held"; a Red seal only
///   re-triggers a held effect that already exists).
/// Everything else a held card can be (rank, suit, edition, other
/// enhancements and seals) is inert while it stays in hand.
pub(crate) fn held_sensitive(g: &Game) -> bool {
    let react = slot_reaction_masks(&g.jokers);
    if react.iter().any(|m| m & (REACTS_IND_HAND | REACTS_REP_HAND) != 0) {
        return true;
    }
    if g.jokers.iter().any(|j| !j.debuff && j.kind.key() == "j_blackboard") {
        return true;
    }
    g.deck
        .cards
        .iter()
        .chain(g.hand.iter())
        .chain(g.discard_pile.iter())
        .any(|c| c.enhancement == Enhancement::Steel)
}

/// Reset the per-subset draw counter of a preview rng.
#[inline]
fn rng_reset(rng: &mut BalatroRng) {
    rng.reset_preview_draws();
}

impl BossState {
    /// Copy of the boss state without the `key` string (never read while
    /// scoring) — avoids a heap allocation per previewed subset.
    pub(crate) fn clone_light(&self) -> BossState {
        BossState {
            key: String::new(),
            name: self.name,
            disabled: self.disabled,
            triggered: self.triggered,
            debuff_suit: self.debuff_suit,
            debuff_face: self.debuff_face,
            h_size_ge: self.h_size_ge,
            eye_hands: self.eye_hands,
            mouth_only: self.mouth_only,
            hands_sub: self.hands_sub,
            discards_sub: self.discards_sub,
            prepped: self.prepped,
        }
    }
}

// ---------------------------------------------------------------------------
// The scoring core: evaluate_play_boss Hooks 0-4 (everything that decides
// chips / mult / dollars), on copies, with the fast evaluator.
// ---------------------------------------------------------------------------

/// Port of `scoring::evaluate_play_boss` up to and including Hook 4 (joker
/// editions + joker_main + joker-on-joker). Hook 5 (destroying cards, Glass
/// roll, remove_playing_cards) and Hook 6 (`after`) run after the score is
/// fixed and cannot change chips / mult / dollars, so they are not run.
/// Every line mirrors the corresponding block in scoring.rs; any change
/// there must be mirrored here (guarded by `tests/preview_parity.rs`).
fn score_core<const TR: bool>(
    prep: &Prep,
    sc: &mut Scratch,
    rng: &mut BalatroRng,
    play: &mut [Card],
    dollars_now: f64,
) -> CoreOut {
    let base = &prep.globals;
    let Scratch { jokers, held, levels, boss, trace: tr } = sc;
    let mut boss = boss.as_mut();
    let ctx = prep.ctx;
    let prob_normal = prep.globals.prob_normal;

    let fh = fast_eval(play, ctx);
    let text = fh.top;
    let kinds = fh.kinds();

    levels.get_mut(text).played += 1;
    levels.get_mut(text).played_this_round += 1;
    levels.get_mut(text).visible = true;

    // Scoring hand (state_events.lua:580-600), ascending, as a bit mask.
    let sbits: u8 = if prep.globals.splash {
        ((1u16 << play.len()) - 1) as u8
    } else {
        let mut m = fh.top_mask();
        for (i, c) in play.iter().enumerate() {
            if c.enhancement == Enhancement::Stone {
                m |= 1 << i;
            }
        }
        m
    };
    let mut scoring_buf = [0usize; 5];
    let mut ns = 0usize;
    {
        let mut m = sbits;
        while m != 0 {
            scoring_buf[ns] = m.trailing_zeros() as usize;
            ns += 1;
            m &= m - 1;
        }
    }
    let scoring = &scoring_buf[..ns];
    let scoring_bits_out = sbits;
    if TR {
        tr.play = [None; 5];
        tr.held.clear();
        tr.scoring_bits = sbits;
        tr.hand = Some(text);
    }

    // Post-increment per-type counts: only `text` differs from the base.
    let mut hand_played_counts = prep.base_counts;
    let mut hand_visible = prep.base_visible;
    hand_played_counts[text.index()] = levels.get(text).played;
    hand_visible[text.index()] = true;

    let mut globals = JokerGlobals {
        dollars: dollars_now,
        joker_count: jokers.len(),
        discards_left: prep.discards_left,
        hands_left: prep.hands_left,
        scoring_hand_played: levels.get(text).played,
        scoring_played_this_round: levels.get(text).played_this_round,
        smeared: ctx.smeared,
        hand_played_counts,
        hand_visible,
        ..*base
    };

    let mut next_card_index = prep.next_card_index;

    macro_rules! hinfo {
        () => {
            HandInfo {
                full_hand: &*play,
                scoring,
                text,
                results: &kinds,
                held: &held[..],
            }
        };
    }

    // Blind:debuff_hand (blind.lua:519-570).
    let mut ox_triggered = false;
    if let Some(b) = boss.as_deref_mut()
        && !b.disabled
    {
        b.triggered = false;
        let mut reject = false;
        if let Some(n) = b.h_size_ge
            && play.len() < n
        {
            b.triggered = true;
            reject = true;
        }
        if !reject && b.name == "The Eye" {
            if b.eye_hands[hand_index(text)] {
                b.triggered = true;
                reject = true;
            } else {
                b.eye_hands[hand_index(text)] = true;
            }
        }
        if !reject && b.name == "The Mouth" {
            match b.mouth_only {
                Some(only) if only != text => {
                    b.triggered = true;
                    reject = true;
                }
                Some(_) => {}
                None => b.mouth_only = Some(text),
            }
        }
        if !reject {
            if b.name == "The Arm" {
                b.triggered = false;
                if levels.get(text).level > 1 {
                    b.triggered = true;
                    levels.level_up(text, -1);
                }
            }
            if b.name == "The Ox" {
                b.triggered = false;
                if text == prep.most_played {
                    b.triggered = true;
                    ox_triggered = true;
                    // `instant`: G.GAME.dollars is 0 while the jokers score.
                    if !cfg!(feature = "legacy_sweep_fixes") {
                        if globals.dollars != 0.0 {
                            crate::fix_trace("FIX:ox_zeroes_dollars");
                        }
                        globals.dollars = 0.0;
                    }
                }
            }
        }
        if reject {
            // `debuffed_hand` dispatch (state_events.lua:1017-1027): Matador.
            globals.blind_triggered = b.triggered;
            let mut reject_dollars = 0.0;
            for j in 0..jokers.len() {
                let eval = calculate_joker_at(jokers, j, &JokerContext::DebuffedHand, &globals, rng);
                if let Some(e) = eval {
                    reject_dollars += e.dollars;
                }
            }
            return CoreOut {
                hand: text,
                chips: 0.0,
                mult: 0.0,
                score: 0.0,
                dollars: reject_dollars,
                debuffed: true,
                ox: false,
                scoring_bits: scoring_bits_out,
            };
        }
    }

    // Hook 1: 'before' (state_events.lua:628-638).
    for j in 0..jokers.len() {
        if prep.react[j] & REACTS_BEFORE == 0 {
            continue;
        }
        if !jokers[j].debuff {
            match jokers[j].kind.key() {
                "j_vampire" => {
                    crate::jokers_wave6b::vampire_before(&mut jokers[j], play, scoring);
                    continue;
                }
                "j_midas_mask" => {
                    crate::jokers_wave6b::midas_before(play, scoring, globals.pareidolia);
                    continue;
                }
                _ => {}
            }
        }
        let eff = calculate_joker_at(
            jokers,
            j,
            &JokerContext::Before { hand: &hinfo!() },
            &globals,
            rng,
        );
        if let Some(e) = eff {
            if e.level_up {
                levels.level_up(text, 1);
            }
            if e.copy_first_played {
                next_card_index += 1;
                let mut c = play[0];
                c.sort_id = next_card_index;
                c.unique_val = 1.0 - next_card_index as f64 / 1603301.0;
                c.face_down = false;
                c.lucky_trigger = false;
                held.push(c);
                for v in 0..jokers.len() {
                    calculate_joker_at(
                        jokers,
                        v,
                        &JokerContext::PlayingCardAdded { count: 1 },
                        &globals,
                        rng,
                    );
                }
            }
            if e.create_consumable.is_some() {
                globals.consumable_pending += 1;
            }
        }
    }

    // Challenge `chips_dollar_cap` (scoring.rs `dollar_chip_cap`): the dollars the scoring starts with, after
    // The Tooth (the caller passes `dollars_now` net of it) and The Ox (0).
    let chip_cap = crate::scoring::dollar_chip_cap(globals.dollar_cap, dollars_now, ox_triggered);
    let hl = *levels.get(text);
    let mut mult = mod_mult(hl.mult);
    let mut chips = mod_chips(hl.chips, chip_cap);
    let mut dollars = 0.0;
    // `G.GAME.blind.triggered` set by a debuffed scoring card (state_events.lua:655-656): ANY blind, boss or not, disabled or not
    // (Double or Nothing's permanently debuffed cards under Matador).
    let mut debuffed_scoring = false;

    // Blind:modify_hand — The Flint.
    if let Some(b) = boss.as_deref_mut()
        && !b.disabled
        && b.name == "The Flint"
    {
        b.triggered = true;
        mult = mod_mult((mult * 0.5 + 0.5).floor().max(1.0));
        chips = mod_chips((chips * 0.5 + 0.5).floor().max(0.0), chip_cap);
    }

    // Hook 2: per scoring card.
    for &i in scoring {
        if play[i].debuff {
            debuffed_scoring = true;
            if let Some(b) = boss.as_deref_mut() {
                b.triggered = true;
            }
            continue;
        }
        let mut reps = if play[i].seal == Some(Seal::Red) { 2usize } else { 1 };
        let mut step = Step::ID;
        step.active = true;
        for j in 0..jokers.len() {
            if prep.react[j] & REACTS_REP_PLAY == 0 {
                continue;
            }
            let eval = calculate_joker_at(
                jokers,
                j,
                &JokerContext::Repetition {
                    hand: &hinfo!(),
                    area: CardArea::Play,
                    other_card: &play[i],
                    card_has_effects: false,
                    is_first_scoring: i == scoring[0],
                },
                &globals,
                rng,
            );
            if let Some(e) = eval {
                reps += e.repetitions as usize;
            }
        }
        for _ in 0..reps {
            let c = play[i].get_chip_bonus();
            if c > 0.0 {
                chips = mod_chips(chips + c, chip_cap);
                if TR {
                    step.chips += c;
                }
            }
            let m = play[i].get_chip_mult(rng, prob_normal);
            if m > 0.0 {
                mult = mod_mult(mult + m);
                if TR {
                    step.add(m);
                }
            }
            let d = play[i].get_p_dollars(rng, prob_normal);
            if d > 0.0 {
                dollars += d;
                if TR {
                    step.dollars += d;
                }
            }
            let x = play[i].get_chip_x_mult();
            if x > 0.0 {
                mult = mod_mult(mult * x);
                if TR {
                    step.mul(x);
                }
            }
            if let Some(ed) = play[i].edition {
                match ed {
                    Edition::Foil => {
                        chips = mod_chips(chips + 50.0, chip_cap);
                        if TR {
                            step.chips += 50.0;
                        }
                    }
                    Edition::Holo => {
                        mult += 10.0;
                        if TR {
                            step.add(10.0);
                        }
                    }
                    Edition::Polychrome => {
                        mult = mod_mult(mult * 1.5);
                        if TR {
                            step.mul(1.5);
                        }
                    }
                    Edition::Negative => {}
                }
            }
            for j in 0..jokers.len() {
                if prep.react[j] & REACTS_IND_PLAY == 0 {
                    continue;
                }
                let eval = calculate_joker_at(
                    jokers,
                    j,
                    &JokerContext::Individual {
                        hand: &hinfo!(),
                        area: CardArea::Play,
                        other_card: &play[i],
                    },
                    &globals,
                    rng,
                );
                if let Some(e) = eval {
                    apply_individual_effect(&e, &mut chips, &mut mult, &mut dollars, chip_cap);
                    if TR {
                        step.chips += e.chips;
                        if e.mult != 0.0 {
                            step.add(e.mult);
                        }
                        step.dollars += e.p_dollars + e.dollars;
                        if e.x_mult != 0.0 {
                            step.mul(e.x_mult);
                        }
                    }
                    if e.perma_bonus_add != 0.0 {
                        play[i].perma_bonus += e.perma_bonus_add;
                    }
                    if e.create_consumable.is_some() {
                        globals.consumable_pending += 1;
                    }
                }
            }
            play[i].lucky_trigger = false;
        }
        if TR {
            tr.play[i] = Some(step);
        }
    }

    // Hook 3: held cards. The original collects the per-joker effects, then
    // applies hx and the effects in order; dispatch never reads chips / mult
    // / dollars, so applying each effect as it is produced (after hx, in
    // joker order) is the same sequence of float operations.
    if TR {
        tr.held.clear();
        tr.held.resize(held.len(), Step::ID);
    }
    for hi in 0..held.len() {
        let mut reps = 1usize;
        let mut j = 0usize;
        let mut hstep = Step::ID;
        hstep.active = true;
        while j < reps {
            let hx = held[hi].get_chip_h_x_mult();
            if hx > 0.0 {
                mult = mod_mult(mult * hx);
                if TR {
                    hstep.mul(hx);
                }
            }
            let mut any_effect = false;
            for k in 0..jokers.len() {
                if prep.react[k] & REACTS_IND_HAND == 0 {
                    continue;
                }
                let eval = calculate_joker_at(
                    jokers,
                    k,
                    &JokerContext::Individual {
                        hand: &hinfo!(),
                        area: CardArea::Hand,
                        other_card: &held[hi],
                    },
                    &globals,
                    rng,
                );
                if let Some(e) = eval {
                    any_effect = true;
                    if e.dollars != 0.0 {
                        dollars += e.dollars;
                        if TR {
                            hstep.dollars += e.dollars;
                        }
                    }
                    if e.h_mult != 0.0 {
                        mult = mod_mult(mult + e.h_mult);
                        if TR {
                            hstep.add(e.h_mult);
                        }
                    }
                    if e.x_mult != 0.0 {
                        mult = mod_mult(mult * e.x_mult);
                        if TR {
                            hstep.mul(e.x_mult);
                        }
                    }
                }
            }
            if j == 0 {
                if held[hi].seal == Some(Seal::Red) && !held[hi].debuff && (hx > 0.0 || any_effect)
                {
                    reps += 1;
                }
                for k in 0..jokers.len() {
                    if prep.react[k] & REACTS_REP_HAND == 0 {
                        continue;
                    }
                    let eval = calculate_joker_at(
                        jokers,
                        k,
                        &JokerContext::Repetition {
                            hand: &hinfo!(),
                            area: CardArea::Hand,
                            other_card: &held[hi],
                            card_has_effects: hx > 0.0 || any_effect,
                            is_first_scoring: false,
                        },
                        &globals,
                        rng,
                    );
                    if let Some(e) = eval {
                        reps += e.repetitions as usize;
                    }
                }
            }
            j += 1;
        }
        if TR {
            tr.held[hi] = hstep;
        }
    }

    // `G.GAME.blind.triggered` as joker_main reads it (Matador); see scoring.rs.
    globals.blind_triggered =
        boss.as_deref().map(|b| b.triggered && !b.disabled).unwrap_or(false) || (debuffed_scoring && !cfg!(feature = "legacy_matador_debuff"));

    // Hook 4: joker editions + joker_main + joker-on-joker.
    let base_dollars = globals.dollars;
    for i in 0..jokers.len() {
        // Bull / Bootstraps read `G.GAME.dollars + dollar_buffer` (see scoring.rs).
        if !cfg!(feature = "legacy_sweep_fixes") {
            globals.dollars = base_dollars + dollars;
        }
        let ed = if jokers[i].debuff { None } else { jokers[i].edition };
        match ed {
            Some(Edition::Foil) => chips = mod_chips(chips + 50.0, chip_cap),
            Some(Edition::Holo) => mult = mod_mult(mult + 10.0),
            _ => {}
        }
        let eval = calculate_joker_at(
            jokers,
            i,
            &JokerContext::JokerMain { hand: &hinfo!() },
            &globals,
            rng,
        );
        if let Some(e) = eval {
            if e.mult_mod != 0.0 {
                mult = mod_mult(mult + e.mult_mod);
            }
            if e.chip_mod != 0.0 {
                chips = mod_chips(chips + e.chip_mod, chip_cap);
            }
            if e.x_mult_mod != 0.0 {
                mult = mod_mult(mult * e.x_mult_mod);
            }
            if e.dollars != 0.0 {
                dollars += e.dollars;
            }
            if e.create_consumable.is_some() {
                globals.consumable_pending += 1;
            }
        }
        if prep.any_other_joker {
            let other = jokers[i];
            for v in 0..jokers.len() {
                if prep.react[v] & REACTS_OTHER_JOKER == 0 {
                    continue;
                }
                let eval = calculate_joker_at(
                    jokers,
                    v,
                    &JokerContext::OtherJoker { other: &other, other_idx: i },
                    &globals,
                    rng,
                );
                if let Some(e) = eval {
                    if e.mult_mod != 0.0 {
                        mult = mod_mult(mult + e.mult_mod);
                    }
                    if e.chip_mod != 0.0 {
                        chips = mod_chips(chips + e.chip_mod, chip_cap);
                    }
                    if e.x_mult_mod != 0.0 {
                        mult = mod_mult(mult * e.x_mult_mod);
                    }
                }
            }
        }
        if ed == Some(Edition::Polychrome) {
            mult = mod_mult(mult * 1.5);
        }
    }
    // Observatory: held Planet cards of the scoring hand's type (see
    // scoring.rs, the consumable half of the joker loop).
    for _ in 0..globals.observatory[text.index()] {
        mult = mod_mult(mult * 1.5);
    }

    CoreOut {
        hand: text,
        chips,
        mult,
        score: (chips * mult).floor(),
        dollars,
        debuffed: false,
        ox: ox_triggered,
        scoring_bits: scoring_bits_out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(size: usize) -> Vec<Vec<usize>> {
        base_subsets().iter().filter(|s| s.len as usize == size).map(|s| s.to_vec()).collect()
    }

    /// The original 218-row table, rebuilt independently (itertools-style
    /// combinations), must be the prefix of the nested table, row for row.
    fn lex_combos(slots: usize) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        for size in 1..=5usize {
            let mut c: Vec<usize> = (0..size).collect();
            loop {
                out.push(c.clone());
                let mut k = size;
                let mut adv = false;
                while k > 0 {
                    k -= 1;
                    if c[k] < slots - size + k {
                        c[k] += 1;
                        for m in k + 1..size {
                            c[m] = c[m - 1] + 1;
                        }
                        adv = true;
                        break;
                    }
                }
                if !adv {
                    break;
                }
            }
        }
        out
    }

    #[test]
    fn subset_table_shape() {
        assert_eq!(N_SUBSETS_BASE, 218);
        assert_eq!(SUBSET_SLOTS, 10);
        assert_eq!(SUBSETS.len(), 637);
        assert_eq!(rows_for_slots(8), 218);
        assert_eq!(rows_for_slots(9), 381);
        assert_eq!(rows_for_slots(10), 637);
        assert_eq!(rows_for_hand(0), 218);
        assert_eq!(rows_for_hand(8), 218);
        assert_eq!(rows_for_hand(9), 381);
        assert_eq!(rows_for_hand(10), 637);
        assert_eq!(rows_for_hand(16), 637);
        assert_eq!(SUBSETS[0].to_vec(), vec![0]);
        assert_eq!(SUBSETS[1].to_vec(), vec![1]);
        assert_eq!(SUBSETS[7].to_vec(), vec![7]);
        assert_eq!(SUBSETS[8].to_vec(), vec![0, 1]);
        assert_eq!(SUBSETS[9].to_vec(), vec![0, 2]);
        assert_eq!(SUBSETS[217].to_vec(), vec![3, 4, 5, 6, 7]);
        assert_eq!(rows(1).len(), 8);
        assert_eq!(rows(2).len(), 28);
        assert_eq!(rows(3).len(), 56);
        assert_eq!(rows(4).len(), 70);
        assert_eq!(rows(5).len(), 56);
        assert_eq!(rows(2).last().unwrap(), &vec![6, 7]);
        assert_eq!(rows(3)[0], vec![0, 1, 2]);
        assert_eq!(rows(5)[0], vec![0, 1, 2, 3, 4]);
        assert_eq!(rows(5)[1], vec![0, 1, 2, 3, 5]);
        // first row that names slot 8 / slot 9
        assert_eq!(SUBSETS[218].to_vec(), vec![8]);
        assert_eq!(SUBSETS[219].to_vec(), vec![0, 8]);
        assert_eq!(SUBSETS[381].to_vec(), vec![9]);
        assert_eq!(SUBSETS[382].to_vec(), vec![0, 9]);
        assert_eq!(SUBSETS[636].to_vec(), vec![5, 6, 7, 8, 9]);
    }

    #[test]
    fn nested_table_is_exactly_the_old_table_then_the_new_slots() {
        // base prefix == the original lexicographic 218-row table
        let old = lex_combos(8);
        assert_eq!(old.len(), 218);
        for (i, v) in old.iter().enumerate() {
            assert_eq!(&SUBSETS[i].to_vec(), v, "row {i}");
        }
        // every prefix over w slots is exactly the set of subsets of 0..w, no
        // duplicates; rows beyond the base contain their newest slot, sizes
        // ascend and rows are lexicographic inside a (slot, size) block
        for w in [8usize, 9, 10] {
            let want: std::collections::BTreeSet<Vec<usize>> = lex_combos(w).into_iter().collect();
            let got: std::collections::BTreeSet<Vec<usize>> =
                SUBSETS[..rows_for_slots(w)].iter().map(|s| s.to_vec()).collect();
            assert_eq!(rows_for_slots(w), want.len(), "w={w}");
            assert_eq!(got, want, "w={w}");
        }
        for w in [9usize, 10] {
            let block = &SUBSETS[rows_for_slots(w - 1)..rows_for_slots(w)];
            assert_eq!(block.len(), if w == 9 { 163 } else { 256 });
            assert!(block.iter().all(|s| s.idx[s.len as usize - 1] as usize == w - 1));
            for p in block.windows(2) {
                let (a, b) = (p[0].to_vec(), p[1].to_vec());
                assert!(a.len() < b.len() || (a.len() == b.len() && a < b), "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn subset_table_is_lexicographic_and_complete() {
        // Inside the base block: sizes ascending; within a size strictly
        // lexicographically increasing; every combination exactly once.
        let mut seen = std::collections::HashSet::new();
        for w in base_subsets().windows(2) {
            let (a, b) = (w[0].to_vec(), w[1].to_vec());
            if a.len() == b.len() {
                assert!(a < b, "{a:?} !< {b:?}");
            } else {
                assert_eq!(a.len() + 1, b.len());
            }
        }
        for s in &SUBSETS {
            let v = s.to_vec();
            assert!(v.windows(2).all(|w| w[0] < w[1]));
            assert!(v.iter().all(|&i| i < SUBSET_SLOTS));
            assert!(seen.insert(v));
        }
        assert_eq!(seen.len(), N_SUBSETS);
    }
}
