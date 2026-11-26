//! BUILD GOALS (docs/BUILD_GOALS.md): a per-episode objective "win by playing hand type z",
//! told to the net (`g_build` observation columns) and enforced by the action mask, never by
//! the reward.
//!
//! * **Goal codes.** 0 = none; `k` in 1..=12 = `HAND_TYPES[k - 1]` (Flush Five ... High Card),
//!   so every hand type can be a goal. Names: [`BUILD_NAMES`].
//! * **Draws.** The start goal is drawn from the episode seed with its own salt
//!   ([`SALT_BUILD`], the same `mix_choice` as the stake / deck / goal-ante mixes, which use other
//!   salts): a pure function of the seed, so it is independent of the thread count, of the other
//!   per-episode draws and of the vector env's own streams (seed plan, rungs, wall starts). With
//!   `build_goal_switch` p, the first Blind Select of every ante a >= 2 redraws the goal from the
//!   mix with probability p ([`switch_draw`], again a pure function of (seed, a)).
//! * **Mask** ([`EnvCore::build_mask`]), in the hand-selection state while a goal z != none is
//!   active and not suspended, over the window subsets the play mask already allows:
//!   - a subset is "of type z" when none of its cards is face down (a hidden card's identity must
//!     not leak through the mask), the game would score it as z (`hand_fast::fast_eval` with the
//!     run's Four Fingers / Shortcut / Smeared Joker context, the evaluator `Game::play` uses) and
//!     the boss does not reject it (`BossState::would_debuff_hand`: The Psychic's five cards);
//!   - some subset of type z: only those plays are legal (mode [`BM_ONLY`]);
//!   - none, and a discard is legal: no play is legal (mode [`BM_NO_PLAY`]; discards, consumables,
//!     sells, reach stay as they are);
//!   - none, and no discard: every play is legal as without a goal (mode [`BM_FREE`]).
//!   The goal is suspended (mode [`BM_FREE`]) while The Eye or The Mouth is the active,
//!   non-disabled boss: they restrict hand types themselves (The Eye rejects every repeat of a
//!   type, so a goal would make every play after the first a rejected one).
//!   No deadlock: in [`BM_NO_PLAY`] a discard is legal by construction; the other modes leave at
//!   least one play legal whenever one was legal without a goal.

use crate::core::{fnv1a, mix_choice, EnvCore, Masks};
use crate::spec::*;
use balatro_engine::card::Card;
use balatro_engine::game::State;
use balatro_engine::hand_eval::{HandType, HAND_TYPES};
use balatro_engine::hand_fast::fast_eval;
use balatro_engine::preview::{rows_for_hand, SUBSETS};

/// Goal names, indexed by goal code (0 = none, k = `HAND_TYPES[k - 1]`).
pub const BUILD_NAMES: [&str; 13] = [
    "none",
    "flush_five",
    "flush_house",
    "five_of_a_kind",
    "straight_flush",
    "four_of_a_kind",
    "full_house",
    "flush",
    "straight",
    "three_of_a_kind",
    "two_pair",
    "pair",
    "high_card",
];

/// Salt of the start-goal draw (and, mixed with the ante, of a switch's redraw).
pub const SALT_BUILD: u64 = 0x4255_494C_4400_0004;
/// Salt of the per-ante "switch or not" coin.
pub const SALT_BUILD_SWITCH: u64 = 0x4255_494C_4400_0005;

/// Words of the window-subset bit set (`N_SUB` = 637 rows).
pub const SUB_WORDS: usize = N_SUB.div_ceil(64);

/// No restriction (no goal, goal none, suspended, or no goal play and no discard).
pub const BM_FREE: u8 = 0;
/// Only the plays whose bit is set in [`BuildMask::sub`].
pub const BM_ONLY: u8 = 1;
/// No play at all (no play of the goal type exists and a discard is legal).
pub const BM_NO_PLAY: u8 = 2;

/// The goal code of a name (case-insensitive; spaces and dashes read as underscores).
pub fn build_code(name: &str) -> Option<u8> {
    let n = name.trim().to_lowercase().replace([' ', '-'], "_");
    BUILD_NAMES.iter().position(|&b| b == n).map(|i| i as u8)
}

/// The name of a goal code ("none" for 0, "?" outside 0..=12).
pub fn build_name(code: u8) -> &'static str {
    BUILD_NAMES.get(code as usize).copied().unwrap_or("?")
}

/// The hand type of a goal code (None for 0).
#[inline]
pub fn build_hand(code: u8) -> Option<HandType> {
    (1..=12).contains(&code).then(|| HAND_TYPES[code as usize - 1])
}

/// Env config of the feature (`build_goal` / `build_goal_mix` / `build_goal_switch`).
#[derive(Clone, Debug, PartialEq)]
pub struct BuildCfg {
    /// The goal of every episode when there is no mix.
    pub fixed: u8,
    /// `(code, relative weight)` pairs, every code once, sorted by code; drawn per episode.
    pub mix: Option<Vec<(u8, f64)>>,
    /// Probability of a redraw at the first Blind Select of every ante >= 2 (needs a mix).
    pub switch: f64,
}

impl BuildCfg {
    pub fn validate(&self) -> Result<(), String> {
        if self.fixed as usize >= BUILD_NAMES.len() {
            return Err(format!("build goal code {} out of range", self.fixed));
        }
        if let Some(m) = &self.mix {
            if m.is_empty() || m.iter().any(|&(c, w)| c as usize >= BUILD_NAMES.len() || !(w >= 0.0) || !w.is_finite()) {
                return Err("build_goal_mix: known goal names with finite weights >= 0".into());
            }
            if m.iter().map(|x| x.1).sum::<f64>() <= 0.0 {
                return Err("build_goal_mix: the weights are all zero".into());
            }
        }
        if !(0.0..=1.0).contains(&self.switch) {
            return Err("build_goal_switch must be a probability in [0, 1]".into());
        }
        if self.switch > 0.0 && self.mix.is_none() {
            return Err("build_goal_switch redraws from build_goal_mix: give a mix".into());
        }
        Ok(())
    }
}

/// Per-episode bookkeeping (part of `EnvCore`, so clones, snapshots and restores carry it).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildState {
    /// The goal now (code).
    pub cur: u8,
    /// The goal the episode started with.
    pub start: u8,
    /// Highest ante whose first Blind Select has been handled (0 = none yet).
    pub ante_seen: i32,
    /// The current state is the first Blind Select of an ante and no action was taken there yet
    /// (where `evalkit --build-goal auto` picks a goal; set at reset for ante 1).
    pub point: bool,
    /// Redraws that changed the goal this episode (switches, or `set_build`).
    pub switches: u32,
    /// Plays made this episode (counted while the feature is configured).
    pub plays: u32,
    /// Plays whose scored hand type was the goal active at that moment (goal != none).
    pub goal_plays: u32,
    /// Plays per scored hand type (`HAND_TYPES` order).
    pub type_plays: [u32; 12],
    /// Some goal other than none was active at some point of the episode.
    pub ever: bool,
    /// A PLAIN game (the trainer's episode means, progress.csv, seed pool): the start goal is none
    /// and no redraw at antes 2..=G (G = the goal ante) gives a goal, decided at reset from the
    /// seed alone ([`plain_schedule`]). Never "start none and the goal never changed": that keeps
    /// a none-start game only while it has not reached the ante of its first switch, so it keeps
    /// short (lost) games more often than long ones and biases the win rate down.
    pub plain: bool,
}

/// The build part of the masks (window-subset space, like the policy's `a_sub`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildMask {
    pub mode: u8,
    /// The goal hand type (`HandType::index`) when `mode != BM_FREE`.
    pub hand: u8,
    /// [`BM_ONLY`]: bit r set = window subset `SUBSETS[r]` is a legal play.
    pub sub: [u64; SUB_WORDS],
}

impl Default for BuildMask {
    fn default() -> Self {
        BuildMask { mode: BM_FREE, hand: 0, sub: [0; SUB_WORDS] }
    }
}

impl BuildMask {
    /// Does the build part allow window subset `r` as a play?
    #[inline]
    pub fn allows(&self, r: usize) -> bool {
        match self.mode {
            BM_FREE => true,
            BM_ONLY => r < N_SUB && self.sub[r / 64] >> (r % 64) & 1 == 1,
            _ => false,
        }
    }

    /// The `play_sub_mask` row (u8 0/1 per window subset).
    pub fn write_into(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), N_SUB);
        match self.mode {
            BM_FREE => out.fill(1),
            BM_NO_PLAY => out.fill(0),
            _ => {
                for (r, o) in out.iter_mut().enumerate() {
                    *o = (self.sub[r / 64] >> (r % 64) & 1) as u8;
                }
            }
        }
    }

    /// Number of allowed subsets in [`BM_ONLY`] mode.
    pub fn count(&self) -> usize {
        self.sub.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Uniform [0, 1) as a pure function of `(seed, salt)` (FNV-1a + one splitmix64 step, the
/// `mix_choice` construction).
pub fn seed_unit(seed: &str, salt: u64) -> f64 {
    let mut x = (fnv1a(seed) ^ salt).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

#[inline]
fn ante_salt(ante: i32) -> u64 {
    (ante as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
}

fn mix_draw(seed: &str, salt: u64, mix: &[(u8, f64)]) -> u8 {
    let w: Vec<f64> = mix.iter().map(|m| m.1).collect();
    mix[mix_choice(seed, salt, &w)].0
}

/// The goal an episode with this seed starts with.
pub fn draw_start(cfg: &BuildCfg, seed: &str) -> u8 {
    match &cfg.mix {
        Some(m) => mix_draw(seed, SALT_BUILD, m),
        None => cfg.fixed,
    }
}

/// The redraw at the first Blind Select of ante `ante` (>= 2), or None (no switch there).
pub fn switch_draw(cfg: &BuildCfg, seed: &str, ante: i32) -> Option<u8> {
    let m = cfg.mix.as_ref()?;
    if ante < 2 || cfg.switch <= 0.0 {
        return None;
    }
    if seed_unit(seed, SALT_BUILD_SWITCH ^ ante_salt(ante)) >= cfg.switch {
        return None;
    }
    Some(mix_draw(seed, SALT_BUILD ^ ante_salt(ante), m))
}

/// Is an episode with this seed a plain game: start goal none and no redraw to a goal at the first
/// Blind Select of antes 2..=`last_ante`? A pure function of (seed, config), never of how the
/// episode goes, so the plain games are an unbiased sample of the none-start games up to the win.
pub fn plain_schedule(cfg: &BuildCfg, seed: &str, last_ante: i32) -> bool {
    draw_start(cfg, seed) == 0 && (2..=last_ante).all(|a| matches!(switch_draw(cfg, seed, a), None | Some(0)))
}

impl EnvCore {
    /// Start-of-episode bookkeeping (called by `reset`; no-op without the key).
    pub(crate) fn build_reset(&mut self) {
        self.bs = BuildState::default();
        // A challenge episode carries no build goal (the real game's challenge has none).
        if self.challenge.is_some() {
            return;
        }
        let Some(cfg) = &self.config.build else { return };
        let g = draw_start(cfg, &self.seed);
        self.bs.cur = g;
        self.bs.start = g;
        self.bs.ever = g != 0;
        self.bs.plain = plain_schedule(cfg, &self.seed, self.goal_ante());
        self.build_arrival();
    }

    /// After a step: count the play, then handle a first arrival at an ante's Blind Select.
    pub(crate) fn build_after_step(&mut self, last_play: Option<&crate::core::LastPlay>) {
        // The per-type counters also run for `reward_type_play` (they feed `finished_type_plays`); the
        // goal bookkeeping below only with the build keys.
        if self.config.build.is_none() && self.config.reward.type_play.is_none() {
            return;
        }
        if let Some(lp) = last_play {
            if let Some(t) = HAND_TYPES.iter().position(|h| h.name() == lp.hand_name) {
                self.bs.plays += 1;
                self.bs.type_plays[t] += 1;
                if self.bs.cur as usize == t + 1 {
                    self.bs.goal_plays += 1;
                }
            }
        }
        if self.config.build.is_none() {
            return;
        }
        self.bs.point = false;
        self.build_arrival();
    }

    /// The first Blind Select of an ante (above every ante handled before): mark the decision
    /// point and, from ante 2, maybe switch the goal.
    fn build_arrival(&mut self) {
        let g = &self.game;
        if g.state != State::BlindSelect || g.ante <= self.bs.ante_seen {
            return;
        }
        let ante = g.ante;
        self.bs.ante_seen = ante;
        self.bs.point = true;
        let Some(cfg) = &self.config.build else { return };
        if let Some(z) = switch_draw(cfg, &self.seed, ante) {
            self.set_build(z);
        }
    }

    /// Make `code` the current goal (a switch, or `evalkit --build-goal auto`). The caller
    /// refreshes the masks it caches.
    pub fn set_build(&mut self, code: u8) {
        if code != self.bs.cur {
            self.bs.switches += 1;
            self.bs.cur = code;
        }
        self.bs.ever |= code != 0;
    }

    /// The boss (active, not disabled) suspends the goal: The Eye, The Mouth.
    pub fn build_suspended(&self) -> bool {
        self.game
            .blind
            .as_ref()
            .and_then(|b| b.boss.as_ref())
            .is_some_and(|b| !b.disabled && (b.name == "The Eye" || b.name == "The Mouth"))
    }

    /// Are these REAL hand positions a play of hand type `z` the boss does not reject, with no
    /// face-down card among them?
    pub fn play_is_type(&self, pos: &[usize], z: HandType) -> bool {
        let g = &self.game;
        let n = pos.len();
        if n == 0 || n > 5 || pos.iter().any(|&p| p >= g.hand.len() || g.hand[p].face_down) {
            return false;
        }
        let mut buf: [Card; 5] = [g.hand[pos[0]]; 5];
        for (k, &p) in pos.iter().enumerate() {
            buf[k] = g.hand[p];
        }
        let top = fast_eval(&buf[..n], g.eval_ctx()).top;
        if top != z {
            return false;
        }
        let rejected = g
            .blind
            .as_ref()
            .and_then(|b| b.boss.as_ref())
            .is_some_and(|b| !b.disabled && b.would_debuff_hand(n, top));
        !rejected
    }

    /// The build part of the masks for the hand-selection state; `m` = the masks without it
    /// (card legality, forced cards, play bounds, discard). See the module docs.
    pub(crate) fn build_mask(&self, m: &Masks) -> BuildMask {
        let Some(z) = build_hand(self.bs.cur) else { return BuildMask::default() };
        if self.config.build.is_none() || self.game.state != State::SelectingHand || self.build_suspended() {
            return BuildMask::default();
        }
        let mut bm = BuildMask { mode: BM_ONLY, hand: z.index() as u8, sub: [0; SUB_WORDS] };
        let perm = self.hand_perm();
        let hand_n = self.game.hand.len().min(self.hand_cap());
        // forced cards, in window slots; one outside the window makes every window subset illegal
        let mut forced_win = 0u32;
        let mut far_forced = false;
        for i in 0..hand_n {
            if m.card_forced_at(i) {
                let k = perm.unmap(i);
                if k < HAND_WINDOW {
                    forced_win |= 1 << k;
                } else {
                    far_forced = true;
                }
            }
        }
        let [lo, hi] = m.select_bounds[0];
        let mut any = false;
        if m.action_type[A_PLAY] && !far_forced {
            let rows = rows_for_hand(hand_n.min(HAND_WINDOW));
            let mut real = [0usize; 5];
            for (r, s) in SUBSETS[..rows].iter().enumerate() {
                let n = s.len as usize;
                if (n as i32) < lo || (n as i32) > hi || s.mask() & forced_win != forced_win {
                    continue;
                }
                let mut ok = true;
                for (k, &slot) in s.idx[..n].iter().enumerate() {
                    let p = perm.map(slot as usize);
                    if p >= hand_n || !m.card_at(p) {
                        ok = false;
                        break;
                    }
                    real[k] = p;
                }
                if ok && self.play_is_type(&real[..n], z) {
                    bm.sub[r / 64] |= 1 << (r % 64);
                    any = true;
                }
            }
        }
        if any {
            bm
        } else if m.action_type[A_DISCARD] {
            BuildMask { mode: BM_NO_PLAY, ..bm }
        } else {
            BuildMask::default()
        }
    }
}
