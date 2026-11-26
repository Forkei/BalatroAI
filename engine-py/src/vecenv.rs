//! Pure-Rust vectorised env core (no PyO3): per-env slots, auto-reset with the
//! hard-seed curriculum + reverse-curriculum rungs, and the lean packed-array
//! stepping path. `lib.rs` wraps it for Python (dict API and array API); the
//! integration tests drive it directly.
//!
//! Invariant: `Slot::masks == Slot::core.masks()` at every point where control
//! returns to the caller. The vec env is the ONLY writer of its envs, and every
//! mutation path (`step_slot`, `reset_slot`) ends by refreshing `masks`
//! (re-deriving them from scratch after any reset / rung build / error), so the
//! pre-step masks used for validation are never rebuilt.

use crate::core::{self, Action, EnvConfig, EnvCore, Masks, StepOut};
use crate::packed::*;
use crate::spec::*;
use crate::subsets;
use rayon::prelude::*;
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Reverse-curriculum rungs
// ---------------------------------------------------------------------------

/// Reverse-curriculum rung: a constructed START STATE (docs/GOLD_WALL_FINDINGS
/// "Reverse-curriculum result"). Applied after a (auto-)reset with some
/// probability; changes only the start state, never scoring/RNG. `Hand` rungs
/// (R0/R1) seed a SelectingHand engine; `Shop` rungs (R2) seed an
/// acquire-a-piece shop.
#[derive(Clone)]
pub enum RungKind {
    Hand,
    Shop,
    Start,
}

#[derive(Clone)]
pub struct Rung {
    pub id: i32,
    pub kind: RungKind,
    pub jokers: Vec<String>,
    // Deck-adaptive seed: if joker_pool is non-empty, sample `n_jokers` of them
    // per episode (seeded by the reset seed) instead of the fixed `jokers` -- so
    // the agent learns to build whatever the RNG affords, not one memorized
    // engine (docs/FROMSCRATCH_BRIDGE_DESIGN.md).
    pub joker_pool: Vec<String>,
    pub n_jokers: usize,
    pub hand: Vec<(i32, String, String)>,
    pub consumables: Vec<String>,
    pub levels: Vec<(String, i32)>,
    pub deck: Vec<(i32, String, String)>,
    pub shop_jokers: Vec<String>,
    pub ante: Option<i32>,
    pub win_ante: Option<i32>,
    pub wall: Option<f64>,
    pub dollars: f64,
    pub boss: String,
}

/// An explicit goal (`goal_ante` / `goal_ante_mix`) below the ante a rung starts at can never fire: the
/// ante is already past it, so the episode could not terminate and no win bonus would ever be paid.
/// Rejected when the curriculum is set. A config without a goal key accepts every rung (the goal then
/// follows the rung's own horizon, as before goals existed).
pub fn check_rungs_against_goal(cfg: &EnvConfig, rungs: &[Rung]) -> Result<(), String> {
    let lowest = match (&cfg.goal_mix, cfg.goal_ante) {
        (Some(m), _) => m.iter().map(|&(a, _)| a).min(),
        (None, g) => g,
    };
    let Some(lowest) = lowest else { return Ok(()) };
    for r in rungs {
        // (start ante, the engine's win ante under this rung): a goal equal to the engine's win ante is
        // detected through `Game::won`, which fires whatever the start ante, so that goal stays valid.
        let (start, engine_win) = match r.kind {
            RungKind::Start => (Some(r.ante.unwrap_or(8)), r.win_ante.unwrap_or(10)),
            RungKind::Shop => (Some(r.ante.unwrap_or(9)), 8),
            RungKind::Hand => (r.ante, 8),
        };
        if let Some(a) = start {
            if lowest < a && lowest != engine_win {
                return Err(format!(
                    "rung {} starts at ante {a}, above the configured goal ante {lowest}: the goal could                      never be reached (raise the goal / the mix's lowest ante, or lower the rung's ante)",
                    r.id
                ));
            }
        }
    }
    Ok(())
}

/// Pick the rung index for a uniform draw `r` against cumulative probs, or
/// None (normal reset) when `r` lands in the leftover mass.
pub fn pick_rung(cum: &[f64], r: f64) -> Option<usize> {
    for (i, &c) in cum.iter().enumerate() {
        if r < c {
            return Some(i);
        }
    }
    None
}

/// Deterministically sample `n` distinct jokers from `pool`, seeded by the
/// episode's reset seed (+ salt) so each episode gets a fresh generic loadout
/// while staying reproducible and per-env independent.
fn sample_jokers(pool: &[String], n: usize, seed_str: &str, salt: u64) -> Vec<String> {
    if pool.is_empty() {
        return Vec::new();
    }
    let mut h: u64 = 0xcbf29ce484222325 ^ salt;
    for b in seed_str.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let mut idx: Vec<usize> = (0..pool.len()).collect();
    let mut x = h | 1;
    let take = n.min(pool.len());
    for i in 0..take {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let j = i + (x as usize) % (pool.len() - i);
        idx.swap(i, j);
    }
    idx[..take].iter().map(|&i| pool[i].clone()).collect()
}

/// The effective joker loadout for this episode: the fixed `jokers` (guaranteed
/// core, e.g. an x-mult + a copier for a reliable foothold) followed by a fresh
/// per-episode sample of `n_jokers` from `joker_pool` (deck-adaptive variety).
fn effective_jokers(e: &EnvCore, rung: &Rung) -> Vec<String> {
    let mut out = rung.jokers.clone();
    if !rung.joker_pool.is_empty() {
        out.extend(sample_jokers(&rung.joker_pool, rung.n_jokers, &e.seed, rung.id as u64));
    }
    out
}

/// Apply a rung's start-state injection to a freshly reset env (BlindSelect).
pub fn apply_rung(e: &mut EnvCore, rung: &Rung) {
    let jokers = effective_jokers(e, rung);
    match rung.kind {
        RungKind::Hand => {
            // Advance into SelectingHand (all machinery live), then overwrite.
            e.game.select_blind();
            let _ = e.build_hand_rung(
                &jokers,
                &rung.hand,
                &rung.consumables,
                &rung.levels,
                rung.ante,
                rung.wall,
                rung.id,
            );
        }
        RungKind::Shop => {
            let _ = e.build_shop_rung(
                &jokers,
                &rung.deck,
                &rung.shop_jokers,
                rung.ante.unwrap_or(9),
                rung.dollars,
                &rung.boss,
                rung.id,
            );
        }
        RungKind::Start => {
            // Multi-ante: seed a normal BlindSelect at `ante` with the run's
            // full small/big/boss progression ahead, horizon = `win_ante`.
            let _ = e.build_start_rung(
                &jokers,
                &rung.deck,
                &rung.consumables,
                &rung.levels,
                rung.ante.unwrap_or(8),
                rung.win_ante.unwrap_or(10),
                rung.dollars,
                &rung.boss,
                rung.id,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Slots
// ---------------------------------------------------------------------------

/// One env + the masks it last exported + (if it finished on the last step)
/// the seed it played and the seed it was reset to.
pub struct Slot {
    pub core: EnvCore,
    pub masks: Masks,
    pub fin: Option<(String, String)>,
    /// Scratch for the dict API: this step's result.
    pub last: Option<Result<StepRes, String>>,
    /// Per-slot phase timers in ns (only advanced when `VecCore::profile`):
    /// `[decode, engine step, auto-reset, obs+mask write]`. Owned by whichever
    /// worker handles the slot, so no atomics.
    pub prof: [u64; 4],
    /// What-if hold mode (`whatif.rs`); default off = the behaviour above.
    pub wi: crate::whatif::LaneHold,
    /// Wall-start state (`wallstart.rs`); inert without the `wall_starts` key.
    pub ws: crate::wallstart::LaneWall,
    /// Build goals: plays per scored hand type of the last episode this lane finished
    /// (`HAND_TYPES` order; all 0 without the keys). Read by `finished_type_plays`.
    pub build_fin: [u32; 12],
}

/// Indices into [`Slot::prof`].
pub const PH_DECODE: usize = 0;
pub const PH_STEP: usize = 1;
pub const PH_RESET: usize = 2;
pub const PH_WRITE: usize = 3;

/// Where the next auto-reset seed of an env comes from, decided sequentially
/// (so the curriculum rotation / RNG stay race-free) but only materialised as a
/// String for envs that actually reset.
#[derive(Clone, Copy, Debug)]
pub enum SeedPlan {
    Auto(u64),
    Curr(usize),
}

/// Immutable per-step context shared by the parallel workers.
pub struct Ctx<'a> {
    pub profile: bool,
    pub rungs: &'a [Rung],
    pub curr_seeds: &'a [String],
    pub plan: &'a [SeedPlan],
    pub rung_pick: &'a [Option<usize>],
    /// The wall-start ring (read-only during the pass), when configured.
    pub wall: Option<&'a crate::wallstart::WallStarts>,
}

impl Ctx<'_> {
    fn seed_of(&self, p: SeedPlan) -> String {
        match p {
            SeedPlan::Auto(n) => core::seed_from_int(n),
            SeedPlan::Curr(i) => self.curr_seeds[i].clone(),
        }
    }
}

/// Result of stepping one slot (obs of the post-(auto-)reset state is built by
/// the caller from `slot.core`).
pub struct StepRes {
    pub out: StepOut,
    /// ante / won / rung of the game BEFORE any auto-reset.
    pub final_ante: i32,
    pub final_won: bool,
    pub final_rung: i32,
    /// goal ante / goal reached of the episode that just ended (or is running).
    pub final_goal: i32,
    pub final_goal_reached: bool,
    /// Wall starts: the ante the episode that just ended (or is running) was restored at
    /// (0 = a full game), and its stake.
    pub final_restart: i32,
    pub final_stake: i32,
    /// The challenge (index into `CHALLENGES`) of the episode that just ended (or is running), -1 = a
    /// plain episode.
    pub final_challenge: i32,
    /// Build goals (0 without the keys): goal at the start / end of the episode, goal changes,
    /// plays, plays of the goal active when they were made, plain game (`BuildState::plain`).
    pub final_build: [i32; 6],
    pub reset: bool,
}

/// The build-goal `final_*` values of the episode a slot is playing (see [`StepRes::final_build`]).
pub fn build_finals(core: &EnvCore) -> [i32; 6] {
    let b = &core.bs;
    [b.start as i32, b.cur as i32, b.switches as i32, b.plays as i32, b.goal_plays as i32, b.plain as i32]
}

/// Step one slot with auto-reset. Pre-step masks come from `slot.masks`.
pub fn step_slot(
    slot: &mut Slot,
    a: &Action,
    plan: SeedPlan,
    rung: Option<usize>,
    ctx: &Ctx<'_>,
) -> Result<StepRes, String> {
    slot.fin = None;
    if let Some(r) = crate::whatif::held_step(slot) {
        return Ok(r); // held lane whose game ended: no step (whatif.rs)
    }
    let t0 = ctx.profile.then(std::time::Instant::now);
    let (out, post) = match slot.core.step_masked(a, Some(&slot.masks)) {
        Ok(x) => x,
        Err(e) => {
            // Rejected action: the game may have been touched on the engine-
            // reject path; never trust the cache after an error.
            slot.masks = slot.core.masks();
            return Err(e);
        }
    };
    if let Some(t) = t0 {
        slot.prof[PH_STEP] += t.elapsed().as_nanos() as u64;
    }
    let t1 = ctx.profile.then(std::time::Instant::now);
    let held = crate::whatif::hold_on_end(slot, &out);
    let (final_restart, final_stake) = (slot.ws.origin, slot.core.game.stake as i32);
    let final_challenge = slot.core.challenge.map_or(-1, |c| c as i32);
    let e = &mut slot.core;
    let (final_ante, final_won, final_rung) = (e.game.ante, e.game.won, e.last_rung);
    let (final_goal, final_goal_reached) = (e.goal_ante(), e.goal_reached);
    let final_build = build_finals(e);
    let reset = (out.terminated || out.truncated) && !held;
    if reset {
        slot.build_fin = slot.core.bs.type_plays;
        let e = &mut slot.core;
        let played = e.seed.clone();
        // Wall starts: a planned restore replaces the new game (the seed plan entry is still
        // consumed, so every other lane's seed stream is unchanged).
        // A challenge episode is never a wall start and never a rung (the real game runs a challenge
        // from its own start): when the NEXT seed is a challenge, the restore is skipped and the
        // rung is not applied.
        let next_is_challenge =
            ctx.wall.is_some() && slot.core.config.challenge_for(&ctx.seed_of(plan)).is_some();
        if !next_is_challenge && ctx.wall.is_some_and(|w| crate::wallstart::restore_on_reset(slot, w)) {
            slot.fin = Some((played, slot.core.seed.clone()));
        } else {
            let e = &mut slot.core;
            let next = ctx.seed_of(plan);
            e.reset(&next);
            if let (Some(i), None) = (rung, e.challenge) {
                apply_rung(e, &ctx.rungs[i]);
            }
            slot.masks = e.masks();
            slot.fin = Some((played, next));
            crate::wallstart::on_full_reset(slot);
        }
    } else {
        slot.masks = post;
        if let Some(w) = ctx.wall {
            crate::wallstart::after_step(slot, w);
        }
    }
    if let (Some(t), true) = (t1, reset) {
        slot.prof[PH_RESET] += t.elapsed().as_nanos() as u64;
    }
    Ok(StepRes {
        out,
        final_ante,
        final_won,
        final_rung,
        final_goal,
        final_goal_reached,
        final_restart,
        final_stake,
        final_challenge,
        final_build,
        reset,
    })
}

/// Reset one slot to `seed` (+ optional rung) and refresh its masks.
pub fn reset_slot(slot: &mut Slot, seed: &str, rung: Option<usize>, ctx: &Ctx<'_>) {
    slot.fin = None;
    slot.wi.done = None;
    slot.core.reset(seed);
    if let (Some(i), None) = (rung, slot.core.challenge) {
        apply_rung(&mut slot.core, &ctx.rungs[i]);
    }
    slot.masks = slot.core.masks();
    slot.ws.pending = None;
    slot.ws.restored_id = None;
    crate::wallstart::on_full_reset(slot);
}

// ---------------------------------------------------------------------------
// Array-API plumbing
// ---------------------------------------------------------------------------

/// Action arrays of one `step_arrays` call (read-only views, C-contiguous).
pub struct ActionsIn<'a> {
    pub a_type: &'a [i64],
    pub a_sub: &'a [i64],
    pub a_ptr: &'a [i64],
    /// `[N * MAX_TGT]` row-major.
    pub a_tgt: &'a [i64],
    pub a_ntgt: &'a [i64],
}

/// Raw pointers to the persistent output buffers (one row/element per env).
///
/// SAFETY contract (upheld by `lib.rs` and the Rust tests): every pointer is
/// valid for `n` rows of its family, the families do not overlap each other (or
/// any input slice), and nothing else reads/writes them while a step runs. The
/// parallel region writes row `i` from exactly one worker.
#[derive(Clone, Copy)]
pub struct OutPtrs {
    pub n: usize,
    pub obs_f: *mut f32,
    pub obs_i: *mut i64,
    pub mask_b: *mut u8,
    pub mask_i: *mut i32,
    pub reward: *mut f32,
    pub terminated: *mut u8,
    pub truncated: *mut u8,
    pub blind_cleared: *mut u8,
    pub fallback: *mut u8,
    pub final_ante: *mut i32,
    pub final_won: *mut u8,
    pub final_rung: *mut i32,
    pub final_goal: *mut i32,
    pub final_goal_reached: *mut u8,
    pub final_restart: *mut i32,
    pub final_stake: *mut i32,
    pub final_challenge: *mut i32,
    /// Build goals: `final_build`, `final_build_end`, `final_build_switches`, `final_plays`,
    /// `final_build_plays`, `final_build_plain` (the order of [`StepRes::final_build`]).
    pub final_build: [*mut i32; 6],
    pub build_point: *mut u8,
}

unsafe impl Send for OutPtrs {}
unsafe impl Sync for OutPtrs {}

/// Rust-owned output buffers (tests / default buffers).
pub struct OutBufs {
    pub n: usize,
    pub obs_f: Vec<f32>,
    pub obs_i: Vec<i64>,
    pub mask_b: Vec<u8>,
    pub mask_i: Vec<i32>,
    pub reward: Vec<f32>,
    pub terminated: Vec<u8>,
    pub truncated: Vec<u8>,
    pub blind_cleared: Vec<u8>,
    pub fallback: Vec<u8>,
    pub final_ante: Vec<i32>,
    pub final_won: Vec<u8>,
    pub final_rung: Vec<i32>,
    pub final_goal: Vec<i32>,
    pub final_goal_reached: Vec<u8>,
    pub final_restart: Vec<i32>,
    pub final_stake: Vec<i32>,
    pub final_challenge: Vec<i32>,
    pub final_build: [Vec<i32>; 6],
    pub build_point: Vec<u8>,
}

impl OutBufs {
    pub fn new(n: usize) -> Self {
        OutBufs {
            n,
            obs_f: vec![0.0; n * OBS_F],
            obs_i: vec![0; n * OBS_I],
            mask_b: vec![0; n * MASK_B],
            mask_i: vec![0; n * MASK_I],
            reward: vec![0.0; n],
            terminated: vec![0; n],
            truncated: vec![0; n],
            blind_cleared: vec![0; n],
            fallback: vec![0; n],
            final_ante: vec![0; n],
            final_won: vec![0; n],
            final_rung: vec![0; n],
            final_goal: vec![0; n],
            final_goal_reached: vec![0; n],
            final_restart: vec![0; n],
            final_stake: vec![0; n],
            final_challenge: vec![-1; n],
            final_build: std::array::from_fn(|_| vec![0; n]),
            build_point: vec![0; n],
        }
    }
    /// Pointers valid while `self` is borrowed mutably (do not touch `self`
    /// until the call using them returns).
    pub fn ptrs(&mut self) -> OutPtrs {
        OutPtrs {
            n: self.n,
            obs_f: self.obs_f.as_mut_ptr(),
            obs_i: self.obs_i.as_mut_ptr(),
            mask_b: self.mask_b.as_mut_ptr(),
            mask_i: self.mask_i.as_mut_ptr(),
            reward: self.reward.as_mut_ptr(),
            terminated: self.terminated.as_mut_ptr(),
            truncated: self.truncated.as_mut_ptr(),
            blind_cleared: self.blind_cleared.as_mut_ptr(),
            fallback: self.fallback.as_mut_ptr(),
            final_ante: self.final_ante.as_mut_ptr(),
            final_won: self.final_won.as_mut_ptr(),
            final_rung: self.final_rung.as_mut_ptr(),
            final_goal: self.final_goal.as_mut_ptr(),
            final_goal_reached: self.final_goal_reached.as_mut_ptr(),
            final_restart: self.final_restart.as_mut_ptr(),
            final_stake: self.final_stake.as_mut_ptr(),
            final_challenge: self.final_challenge.as_mut_ptr(),
            final_build: {
                let [a, b, c, d, e, f] = &mut self.final_build;
                [a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr(), e.as_mut_ptr(), f.as_mut_ptr()]
            },
            build_point: self.build_point.as_mut_ptr(),
        }
    }
}

impl OutPtrs {
    /// Write env `i`'s current obs/masks and NEUTRAL per-env outputs (reward 0,
    /// no flags, final_* = current values). Used by reset and by rows whose
    /// action was rejected, so the buffers always describe the env's real state.
    ///
    /// SAFETY: `i < n`, and no other worker touches row `i`.
    pub(crate) unsafe fn write_neutral(&self, i: usize, slot: &Slot) {
        self.write_obs_masks(i, slot);
        *self.reward.add(i) = 0.0;
        *self.terminated.add(i) = 0;
        *self.truncated.add(i) = 0;
        *self.blind_cleared.add(i) = 0;
        *self.fallback.add(i) = 0;
        *self.final_ante.add(i) = slot.core.game.ante;
        *self.final_won.add(i) = slot.core.game.won as u8;
        *self.final_rung.add(i) = slot.core.last_rung;
        *self.final_goal.add(i) = slot.core.goal_ante();
        *self.final_goal_reached.add(i) = slot.core.goal_reached as u8;
        *self.final_restart.add(i) = slot.ws.origin;
        *self.final_stake.add(i) = slot.core.game.stake as i32;
        *self.final_challenge.add(i) = slot.core.challenge.map_or(-1, |c| c as i32);
        self.write_build(i, slot, build_finals(&slot.core));
    }

    /// The build-goal outputs of env `i`: `fin` (the `final_build*` values) and the decision point
    /// of the lane's current state.
    ///
    /// SAFETY: `i < n`, and no other worker touches row `i`.
    pub(crate) unsafe fn write_build(&self, i: usize, slot: &Slot, fin: [i32; 6]) {
        for (p, v) in self.final_build.iter().zip(fin) {
            *p.add(i) = v;
        }
        *self.build_point.add(i) = slot.core.bs.point as u8;
    }

    /// Write env `i`'s observation + masks rows.
    ///
    /// SAFETY: `i < n`, and no other worker touches row `i`.
    pub(crate) unsafe fn write_obs_masks(&self, i: usize, slot: &Slot) {
        let f = std::slice::from_raw_parts_mut(self.obs_f.add(i * OBS_F), OBS_F);
        let ids = std::slice::from_raw_parts_mut(self.obs_i.add(i * OBS_I), OBS_I);
        slot.core.obs_into(f, ids);
        let b = std::slice::from_raw_parts_mut(self.mask_b.add(i * MASK_B), MASK_B);
        let mi = std::slice::from_raw_parts_mut(self.mask_i.add(i * MASK_I), MASK_I);
        // the policy sees the masks in window slots (Cerulean Bell: the forced
        // card is brought inside the window, `core::HandPerm`); `slot.masks`
        // itself stays in real positions for validation.
        slot.masks.obs_space(slot.core.hand_perm()).write_into(b, mi);
    }
}

/// Why an action array was rejected before anything was stepped.
#[derive(Debug)]
pub enum ActionError {
    /// Reserved action type 16 (maps to `IllegalActionError`).
    Reserved(String),
    /// Malformed encoding (maps to `ValueError`).
    Value(String),
}

/// Why a step failed after the parallel pass.
#[derive(Debug)]
pub enum StepError {
    /// Lowest-index env whose action the engine rejected (`IllegalActionError`).
    Illegal { env: usize, msg: String },
}

/// Validate the encoded action arrays (sequentially, before any env steps, as
/// the dict path decodes the whole batch first). Only fields the action type
/// actually uses are checked.
pub fn validate_actions(act: &ActionsIn<'_>, n: usize) -> Result<(), ActionError> {
    for i in 0..n {
        let t = act.a_type[i];
        if t < 0 {
            continue; // fallback row
        }
        let need_ptr = |what: &str| -> Result<(), ActionError> {
            if act.a_ptr[i] < 0 {
                return Err(ActionError::Value(format!(
                    "env {i}: {what} requires a_ptr >= 0, got {}",
                    act.a_ptr[i]
                )));
            }
            Ok(())
        };
        match t as usize {
            A_SELECT_BLIND | A_SKIP_BLIND | A_REROLL | A_SKIP_PACK | A_CASH_OUT | A_END_SHOP
            | A_REROLL_BOSS => {}
            A_PLAY | A_DISCARD => {
                if act.a_sub[i] < 0 || act.a_sub[i] as usize >= subsets::N_SUBSETS {
                    return Err(ActionError::Value(format!(
                        "env {i}: a_sub {} outside 0..{}",
                        act.a_sub[i],
                        subsets::N_SUBSETS
                    )));
                }
            }
            A_SELL_JOKER | A_SELL_CONSUMABLE | A_BUY | A_BUY_AND_USE | A_OPEN_PACK => {
                need_ptr("index action")?
            }
            A_MOVE_JOKER => {
                need_ptr("move_joker")?;
                if act.a_tgt[i * MAX_TGT] < 0 {
                    return Err(ActionError::Value(format!(
                        "env {i}: move_joker requires a_tgt[0] >= 0"
                    )));
                }
            }
            A_USE_CONSUMABLE | A_PICK_PACK_CARD => {
                need_ptr("targeted action")?;
                let nt = act.a_ntgt[i];
                if !(0..=MAX_TGT as i64).contains(&nt) {
                    return Err(ActionError::Value(format!(
                        "env {i}: a_ntgt {nt} outside 0..={MAX_TGT}"
                    )));
                }
                for k in 0..nt as usize {
                    if act.a_tgt[i * MAX_TGT + k] < 0 {
                        return Err(ActionError::Value(format!(
                            "env {i}: negative target in a_tgt"
                        )));
                    }
                }
            }
            A_REACH => {
                // two window-space slots: [outside, window]
                for k in 0..2 {
                    if act.a_tgt[i * MAX_TGT + k] < 0 {
                        return Err(ActionError::Value(format!(
                            "env {i}: reach requires a_tgt[0] and a_tgt[1] >= 0"
                        )));
                    }
                }
            }
            A_REARRANGE_HAND => {
                return Err(ActionError::Reserved(
                    "action type 16 (rearrange_hand) is reserved and always masked".into(),
                ))
            }
            other => {
                return Err(ActionError::Value(format!(
                    "env {i}: unknown action type {other}"
                )))
            }
        }
    }
    Ok(())
}

/// Encode an engine action (REAL hand positions, e.g. from `legal_actions()`)
/// as the array API's `(a_type, a_sub, a_ptr, a_tgt, a_ntgt)` in the state of
/// `core`: hand indices become WINDOW slots (the inverse of [`decode_row`];
/// differs from the real positions only while a Cerulean Bell card sits
/// outside the window). `None` when the array encoding cannot express it
/// (a subset reaching past the window, more than `MAX_TGT` targets).
pub fn encode_row(core: &EnvCore, a: &Action) -> Option<(i64, i64, i64, [i64; 3], i64)> {
    let perm = core.hand_perm();
    let t = a.type_index() as i64;
    Some(match a {
        Action::Play(c) | Action::Discard(c) => {
            let win: Vec<usize> = perm.window_sorted(c);
            (t, subsets::index_of(&win)? as i64, -1, [-1; 3], 0)
        }
        Action::SellJoker(i)
        | Action::SellConsumable(i)
        | Action::Buy(i)
        | Action::BuyAndUse(i)
        | Action::OpenPack(i) => (t, -1, *i as i64, [-1; 3], 0),
        Action::MoveJoker(i, j) => (t, -1, *i as i64, [*j as i64, -1, -1], 1),
        Action::UseConsumable(i, tg) | Action::PickPackCard(i, tg) => {
            if tg.len() > MAX_TGT {
                return None;
            }
            let mut a3 = [-1i64; 3];
            for (k, &x) in tg.iter().enumerate() {
                a3[k] = perm.unmap(x) as i64;
            }
            (t, -1, *i as i64, a3, tg.len() as i64)
        }
        Action::Reach(p, s) => (t, -1, -1, [*p as i64, *s as i64, -1], 2),
        _ => (t, -1, -1, [-1; 3], 0),
    })
}

/// Decode row `i` of validated action arrays into an engine action; the
/// semantics of `policy.actions_to_dicts` (+ `fill_fallbacks`). Returns the
/// action and whether it came from the fallback rule (first legal action).
pub fn decode_row(core: &EnvCore, act: &ActionsIn<'_>, i: usize) -> Result<(Action, bool), String> {
    let t = act.a_type[i];
    if t < 0 {
        // The fallback rule only needs the first legal action: do not
        // enumerate (and allocate) the other few hundred.
        let legal = core.legal_actions_upto(1);
        let first = legal
            .into_iter()
            .next()
            .ok_or_else(|| format!("env {i}: no legal action for fallback"))?;
        return Ok((first, true));
    }
    let ptr = act.a_ptr[i].max(0) as usize;
    let tg = |k: usize| act.a_tgt[i * MAX_TGT + k].max(0) as usize;
    let a = match t as usize {
        A_SELECT_BLIND => Action::SelectBlind,
        A_SKIP_BLIND => Action::SkipBlind,
        A_PLAY => Action::Play(subsets::table()[act.a_sub[i] as usize].to_vec()),
        A_DISCARD => Action::Discard(subsets::table()[act.a_sub[i] as usize].to_vec()),
        A_SELL_JOKER => Action::SellJoker(ptr),
        A_SELL_CONSUMABLE => Action::SellConsumable(ptr),
        A_USE_CONSUMABLE => {
            let n = act.a_ntgt[i] as usize;
            let mut targets: Vec<usize> = (0..n).map(tg).collect();
            // The Death's click order is kept (honoured with `ordered_targets`:
            // the last target is copied onto the first); every other target
            // set is sent ascending.
            let is_death = core
                .game
                .consumables
                .get(ptr)
                .is_some_and(|c| c.key == "c_death");
            if n > 0 && !is_death {
                targets.sort_unstable();
            }
            Action::UseConsumable(ptr, targets)
        }
        A_MOVE_JOKER => Action::MoveJoker(ptr, tg(0)),
        A_BUY => Action::Buy(ptr),
        A_BUY_AND_USE => Action::BuyAndUse(ptr),
        A_REROLL => Action::Reroll,
        A_OPEN_PACK => Action::OpenPack(ptr),
        A_PICK_PACK_CARD => {
            let n = act.a_ntgt[i] as usize;
            let mut targets: Vec<usize> = (0..n).map(tg).collect();
            let is_death = core
                .game
                .pack
                .as_ref()
                .and_then(|p| p.cards.get(ptr))
                .is_some_and(|it| it.card.center_key == "c_death");
            if n > 0 && !is_death {
                targets.sort_unstable();
            }
            Action::PickPackCard(ptr, targets)
        }
        A_SKIP_PACK => Action::SkipPack,
        A_CASH_OUT => Action::CashOut,
        A_END_SHOP => Action::EndShop,
        A_REROLL_BOSS => Action::RerollBoss,
        A_REACH => Action::Reach(tg(0), tg(1)),
        _ => unreachable!("validated"),
    };
    // `a_sub` rows and hand targets are WINDOW slots: translate to the real
    // hand positions of this state (identity unless a Cerulean Bell card sits
    // outside the window).
    Ok((core.action_from_window(a), false))
}

// ---------------------------------------------------------------------------
// VecCore
// ---------------------------------------------------------------------------

pub struct VecCore {
    pub slots: Vec<Slot>,
    pub auto_seed: u64,
    // Reverse-curriculum rungs + cumulative selection probabilities. On each
    // (auto-)reset a rung is sampled: draw r~U[0,1); pick the first rung whose
    // cumulative prob exceeds r, else (r >= total) a NORMAL reset (no
    // injection). Empty => plain resets everywhere (unchanged behaviour).
    pub rungs: Vec<Rung>,
    pub rung_cum: Vec<f64>,
    // Curriculum: a pool of "hard" seeds to over-sample on auto-reset. With
    // probability `curr_prob` an auto-reset draws the next pool seed (rotating)
    // instead of the auto counter. Empty pool / prob 0 => plain random seeds
    // (unchanged behaviour). Selection is sequential (before the parallel step)
    // so the rotating index and RNG stay race-free.
    pub curr_seeds: Vec<String>,
    pub curr_prob: f64,
    pub curr_idx: usize,
    pub curr_rng: u64,
    /// Wall starts (`wallstart.rs`): the snapshot ring, from the config's `wall_starts` key.
    /// `None` = every reset is a new game (unchanged behaviour).
    pub wall: Option<crate::wallstart::WallStarts>,
    pool: Option<rayon::ThreadPool>,
    plan: Vec<SeedPlan>,
    rung_pick: Vec<Option<usize>>,
    /// Collect per-phase timers (see [`Slot::prof`], [`ProfStats`]).
    pub profile: bool,
    pub prof_plan_ns: u64,
    pub prof_wall_ns: u64,
    pub prof_steps: u64,
}

/// Aggregated phase timers (sum over envs, i.e. CPU-ns, except plan/wall).
#[derive(Debug, Clone, Default)]
pub struct ProfStats {
    pub env_steps: u64,
    pub plan_ns: u64,
    pub wall_ns: u64,
    pub decode_ns: u64,
    pub step_ns: u64,
    pub reset_ns: u64,
    pub write_ns: u64,
}

impl VecCore {
    pub fn new(n: usize, cfg: EnvConfig, threads: Option<usize>) -> Result<VecCore, String> {
        if n == 0 {
            return Err("n must be >= 1".into());
        }
        let pool = match threads {
            None => None,
            Some(0) => return Err("threads must be >= 1".into()),
            Some(t) => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .thread_name(|i| format!("balatro-env-{i}"))
                    .build()
                    .map_err(|e| format!("could not build the rayon pool: {e}"))?,
            ),
        };
        let wall = match &cfg.wall_starts {
            Some(w) => {
                w.validate()?;
                Some(crate::wallstart::WallStarts::new(w.clone()))
            }
            None => None,
        };
        let slots = (0..n)
            .map(|_| {
                let core = EnvCore::new(cfg.clone());
                let masks = core.masks();
                let mut s = Slot {
                    core,
                    masks,
                    fin: None,
                    last: None,
                    prof: [0; 4],
                    wi: Default::default(),
                    ws: Default::default(),
                    build_fin: [0; 12],
                };
                crate::wallstart::on_full_reset(&mut s);
                s
            })
            .collect();
        Ok(VecCore {
            wall,
            slots,
            auto_seed: 0,
            rungs: Vec::new(),
            rung_cum: Vec::new(),
            curr_seeds: Vec::new(),
            curr_prob: 0.0,
            curr_idx: 0,
            curr_rng: 0x9E3779B97F4A7C15,
            pool,
            plan: Vec::with_capacity(n),
            rung_pick: Vec::with_capacity(n),
            profile: false,
            prof_plan_ns: 0,
            prof_wall_ns: 0,
            prof_steps: 0,
        })
    }

    pub fn n(&self) -> usize {
        self.slots.len()
    }

    /// xorshift64* uniform draw in [0, 1) (advances `curr_rng`).
    fn draw(&mut self) -> f64 {
        let mut x = self.curr_rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.curr_rng = x;
        ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Draw `n` rung choices sequentially (advancing `curr_rng`), so the RNG
    /// stays race-free before the parallel (auto-)reset. None entries (normal
    /// reset) when no curriculum is set or the draw lands in the leftover mass.
    fn sample_rungs(&mut self, n: usize) {
        self.rung_pick.clear();
        for _ in 0..n {
            if self.rungs.is_empty() {
                self.rung_pick.push(None);
                continue;
            }
            let r = self.draw();
            let p = pick_rung(&self.rung_cum, r);
            self.rung_pick.push(p);
        }
    }

    /// Sequential pre-pass of a step: the next auto-reset seed plan per env
    /// (ALWAYS consumed for every env, exactly as the original dict path did,
    /// so seed streams are unchanged) and the rung choices.
    pub fn plan_step(&mut self) {
        let n = self.slots.len();
        self.plan.clear();
        for _ in 0..n {
            let r = self.draw();
            if !self.curr_seeds.is_empty() && r < self.curr_prob {
                let i = self.curr_idx % self.curr_seeds.len();
                self.curr_idx += 1;
                self.plan.push(SeedPlan::Curr(i));
            } else {
                self.plan.push(SeedPlan::Auto(self.auto_seed));
                self.auto_seed += 1;
            }
        }
        self.sample_rungs(n);
        // wall starts: own stream, drawn after (and independently of) the streams above
        if let Some(w) = &mut self.wall {
            w.plan(&mut self.slots);
        }
    }

    /// After the parallel pass of a step: the snapshots the lanes took go into the wall-start
    /// ring (in lane order), restores are counted. No-op without the `wall_starts` key.
    pub fn wall_commit(&mut self) {
        if let Some(w) = &mut self.wall {
            w.commit(&mut self.slots);
        }
    }

    /// Parallel for-each over slots (dedicated pool if configured). The
    /// closure gets the env index, the slot, its seed plan + rung pick and the
    /// shared context.
    pub fn par_slots<F>(&mut self, f: F)
    where
        F: Fn(usize, &mut Slot, SeedPlan, Option<usize>, &Ctx<'_>) + Sync + Send,
    {
        let VecCore {
            slots,
            rungs,
            curr_seeds,
            plan,
            rung_pick,
            pool,
            profile,
            wall,
            ..
        } = self;
        let ctx = Ctx {
            profile: *profile,
            rungs,
            curr_seeds,
            plan,
            rung_pick,
            wall: wall.as_ref(),
        };
        let mut run = || {
            slots.par_iter_mut().enumerate().for_each(|(i, s)| {
                let p = ctx.plan.get(i).copied().unwrap_or(SeedPlan::Auto(0));
                let r = ctx.rung_pick.get(i).copied().flatten();
                f(i, s, p, r, &ctx)
            })
        };
        match pool {
            Some(p) => p.install(run),
            None => run(),
        }
    }

    /// Reset every env to `seeds[i]` (+ sampled rung), refreshing masks.
    /// Rungs are sampled AFTER the caller resolved the seeds, as before.
    pub fn reset_all(&mut self, seeds: &[String]) {
        self.reset_all_with(seeds, |_, _| {});
    }

    /// `reset_all`, then `after(i, slot)` on the worker that reset env `i`
    /// (used to write the obs straight into the batch).
    pub fn reset_all_with<F>(&mut self, seeds: &[String], after: F)
    where
        F: Fn(usize, &mut Slot) + Sync + Send,
    {
        let n = self.slots.len();
        assert_eq!(seeds.len(), n);
        self.plan.clear();
        self.sample_rungs(n);
        self.par_slots(|i, slot, _p, r, ctx| {
            reset_slot(slot, &seeds[i], r, ctx);
            after(i, slot);
        });
    }

    /// `reset_all` + write obs/masks (and neutral per-env outputs) into `out`.
    pub fn reset_arrays(&mut self, seeds: &[String], out: &OutPtrs) {
        assert_eq!(out.n, self.slots.len());
        let n = self.slots.len();
        self.plan.clear();
        self.sample_rungs(n);
        let out = *out;
        self.par_slots(|i, slot, _p, r, ctx| {
            reset_slot(slot, &seeds[i], r, ctx);
            // SAFETY: row i is written by this worker only (see OutPtrs).
            unsafe { out.write_neutral(i, slot) };
        });
    }

    /// The lean step: decode the action arrays, step every env in parallel
    /// (auto-reset included) and write obs / masks / per-env outputs straight
    /// into `out`. Returns the number of envs that finished this step. On an
    /// engine-rejected action the lowest-index offender is reported after the
    /// pass (the other envs have advanced, as with the dict API).
    pub fn step_arrays(&mut self, act: &ActionsIn<'_>, out: &OutPtrs) -> Result<usize, StepError> {
        let n = self.slots.len();
        assert_eq!(out.n, n);
        let tp = self.profile.then(std::time::Instant::now);
        self.plan_step();
        if let Some(t) = tp {
            self.prof_plan_ns += t.elapsed().as_nanos() as u64;
        }
        let tw = self.profile.then(std::time::Instant::now);
        let first_err: Mutex<Option<(usize, String)>> = Mutex::new(None);
        let n_done = std::sync::atomic::AtomicUsize::new(0);
        let out = *out;
        self.par_slots(|i, slot, p, r, ctx| {
            if slot.wi.done.is_some() {
                // Held lane whose game ended: ignore the action (whatif.rs).
                // SAFETY: row i is written by this worker only.
                unsafe { crate::whatif::write_held(&out, i, slot) };
                return;
            }
            let td = ctx.profile.then(std::time::Instant::now);
            let (a, fb) = match decode_row(&slot.core, act, i) {
                Ok(x) => x,
                Err(msg) => {
                    // Row not stepped: leave no stale finish record / outputs.
                    slot.fin = None;
                    // SAFETY: row i is written by this worker only.
                    unsafe { out.write_neutral(i, slot) };
                    record_err(&first_err, i, msg);
                    return;
                }
            };
            if let Some(t) = td {
                slot.prof[PH_DECODE] += t.elapsed().as_nanos() as u64;
            }
            match step_slot(slot, &a, p, r, ctx) {
                Err(msg) => {
                    // Engine rejected the action; step_slot already refreshed
                    // the masks. Publish the env's real state, neutral outputs.
                    // SAFETY: row i is written by this worker only.
                    unsafe { out.write_neutral(i, slot) };
                    record_err(&first_err, i, msg);
                }
                Ok(res) => {
                    if res.reset || slot.wi.done.is_some() {
                        n_done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    // SAFETY: row i is written by this worker only.
                    let tw = ctx.profile.then(std::time::Instant::now);
                    unsafe {
                        out.write_obs_masks(i, slot);
                        *out.reward.add(i) = res.out.reward as f32;
                        *out.terminated.add(i) = res.out.terminated as u8;
                        *out.truncated.add(i) = res.out.truncated as u8;
                        *out.blind_cleared.add(i) = res.out.blind_cleared as u8;
                        *out.fallback.add(i) = fb as u8;
                        *out.final_ante.add(i) = res.final_ante;
                        *out.final_won.add(i) = res.final_won as u8;
                        *out.final_rung.add(i) = res.final_rung;
                        *out.final_goal.add(i) = res.final_goal;
                        *out.final_goal_reached.add(i) = res.final_goal_reached as u8;
                        *out.final_restart.add(i) = res.final_restart;
                        *out.final_stake.add(i) = res.final_stake;
                        *out.final_challenge.add(i) = res.final_challenge;
                        out.write_build(i, slot, res.final_build);
                    }
                    if let Some(t) = tw {
                        slot.prof[PH_WRITE] += t.elapsed().as_nanos() as u64;
                    }
                }
            }
        });
        if let Some(t) = tw {
            self.prof_wall_ns += t.elapsed().as_nanos() as u64;
            self.prof_steps += n as u64;
        }
        self.wall_commit();
        match first_err.into_inner().unwrap() {
            Some((env, msg)) => Err(StepError::Illegal { env, msg }),
            None => Ok(n_done.load(std::sync::atomic::Ordering::Relaxed)),
        }
    }

    /// Sum and (optionally) clear the phase timers.
    pub fn take_prof(&mut self, clear: bool) -> ProfStats {
        let mut st = ProfStats {
            env_steps: self.prof_steps,
            plan_ns: self.prof_plan_ns,
            wall_ns: self.prof_wall_ns,
            ..Default::default()
        };
        for s in &mut self.slots {
            st.decode_ns += s.prof[PH_DECODE];
            st.step_ns += s.prof[PH_STEP];
            st.reset_ns += s.prof[PH_RESET];
            st.write_ns += s.prof[PH_WRITE];
            if clear {
                s.prof = [0; 4];
            }
        }
        if clear {
            self.prof_plan_ns = 0;
            self.prof_wall_ns = 0;
            self.prof_steps = 0;
        }
        st
    }

    /// Envs that finished on the last step: `(env, seed it played, seed it was
    /// reset to)`. Does not clear (the next step/reset does).
    pub fn finished(&self) -> Vec<(usize, String, String)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.fin.as_ref().map(|(a, b)| (i, a.clone(), b.clone())))
            .collect()
    }
}

fn record_err(m: &Mutex<Option<(usize, String)>>, i: usize, msg: String) {
    let mut g = m.lock().unwrap();
    match &*g {
        Some((j, _)) if *j <= i => {}
        _ => *g = Some((i, msg)),
    }
}
