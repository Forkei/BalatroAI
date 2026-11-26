//! WALL STARTS (docs/WALL_STARTS.md): training restarts from the net's own states at the antes
//! where the hard stakes are decided.
//!
//! Config key `wall_starts` of the VECTOR env (training only), for example
//! `{"prob": 0.3, "stakes": [6, 7, 8], "antes": [4, 7], "take": 0.25, "cap": 4096, "resample": true}`:
//!
//! * TAKE. When a lane that plays a FULL game (not itself a restart) at one of `stakes` arrives
//!   at the first blind-select of an ante in `antes` (inclusive; Small blind still to select,
//!   first arrival at that ante in the episode) and its episode has not reached its goal (nor the
//!   engine's own win), its whole env state (the `EnvCore`: the `Game` with its RNG, and the
//!   episode bookkeeping of the reward: steps, goal, goal reached, the deepest depth ante paid)
//!   goes into a shared ring of `cap` snapshots with probability `take`; when the ring is full
//!   the oldest is replaced.
//! * RESTORE. On an auto-reset, with probability `prob` and a non-empty ring, the lane becomes a
//!   snapshot drawn uniformly from the ring instead of a new game. With `resample` (default) the
//!   lane gets the FAIR WORLD of the snapshot (`whatif::world`): every piece of public
//!   information is kept (the observation and the masks at the restore point are identical),
//!   everything hidden (draw order, future shops / packs / bosses / tags / effects through the
//!   re-seeded RNG, unseen round targets and vouchers) is redrawn from a fresh world seed, so the
//!   continuation is a new, fair future, not the one of the game the snapshot came from. With
//!   `resample: false` the continuation is bit-identical (tests).
//!
//! Determinism and threads: every random decision (take or not, which snapshot, the world seed)
//! is drawn SEQUENTIALLY before the parallel pass of a step, from this module's own xorshift
//! stream (seeded by the key `seed`), and written into the lanes' plans; the workers only read
//! the ring (no lock is taken anywhere) and park a taken snapshot in their own slot; the ring
//! is updated after the pass, in lane order. A run is therefore reproducible for fixed reset
//! seeds whatever the thread count, and the seed / curriculum / rung streams of the env are
//! untouched (they are drawn exactly as without the key).
//!
//! Episode end: the vector env reports `final_restart` = the ante the ended episode was
//! restored at (0 = a full game) and `final_stake` = its stake, so the trainer keeps full games
//! and restarts apart. Restored episodes never feed the ring (it holds states the current
//! policy reaches from real starts).

use crate::core::EnvCore;
use crate::whatif::{restore_slot, Snap};
use crate::vecenv::Slot;
use balatro_engine::game::{BlindState, State};

/// Parsed `wall_starts` key.
#[derive(Clone, Debug, PartialEq)]
pub struct WallCfg {
    /// Probability that an auto-reset restores a snapshot (when the ring is not empty).
    pub prob: f64,
    /// Stakes whose lanes feed the ring (1..=8).
    pub stakes: Vec<u8>,
    /// Inclusive ante range of the snapshots.
    pub ante_lo: i32,
    pub ante_hi: i32,
    /// Probability that an eligible arrival is snapshotted.
    pub take: f64,
    /// Ring capacity (>= 1).
    pub cap: usize,
    /// Redraw the hidden state at restore (fair world); false = exact continuation.
    pub resample: bool,
    /// Seed of the module's own random stream.
    pub seed: u64,
}

impl Default for WallCfg {
    fn default() -> Self {
        WallCfg {
            prob: 0.3,
            stakes: vec![6, 7, 8],
            ante_lo: 4,
            ante_hi: 7,
            take: 0.25,
            cap: 4096,
            resample: true,
            seed: 0,
        }
    }
}

impl WallCfg {
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.prob) {
            return Err("wall_starts.prob must be in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.take) {
            return Err("wall_starts.take must be in [0, 1]".into());
        }
        if self.cap == 0 {
            return Err("wall_starts.cap must be >= 1".into());
        }
        if self.stakes.is_empty() || self.stakes.iter().any(|s| !(1..=8).contains(s)) {
            return Err("wall_starts.stakes must be a non-empty list of stakes in 1..=8".into());
        }
        if self.ante_lo < 1 || self.ante_hi < self.ante_lo {
            return Err("wall_starts.antes must be [lo, hi] with 1 <= lo <= hi".into());
        }
        Ok(())
    }

    /// The lane's state may be snapshotted (stake, ante, not yet won). The caller checks the
    /// arrival (first blind-select of the ante) and that the lane plays a full game.
    pub fn eligible(&self, e: &EnvCore) -> bool {
        let g = &e.game;
        !e.done
            && e.challenge.is_none()
            && !e.goal_reached
            && !g.won
            && (self.ante_lo..=self.ante_hi).contains(&g.ante)
            && self.stakes.contains(&g.stake)
    }
}

/// The first blind-select of an ante: Blind Select with the Small blind still on offer.
#[inline]
pub fn at_first_blind_select(e: &EnvCore) -> bool {
    e.game.state == State::BlindSelect && e.game.blind_states[0] == BlindState::Select
}

/// One ring entry.
pub struct Entry {
    pub snap: Snap,
    /// Ante and stake of the snapshot.
    pub ante: i32,
    pub stake: u8,
    /// Sequence number of the take (0, 1, 2, ... over the env's life).
    pub id: u64,
}

/// The decisions of one lane for one step, drawn before the parallel pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LanePlan {
    /// An eligible arrival in this step is snapshotted.
    pub take: bool,
    /// An auto-reset in this step restores ring entry `.0` (index at plan time) into world `.1`.
    pub restore: Option<(u32, u64)>,
}

/// Per-lane wall-start state (lives in [`Slot::ws`]). All zero / None without the key.
#[derive(Default)]
pub struct LaneWall {
    pub plan: LanePlan,
    /// The ante the CURRENT episode was restored at (0 = a full game).
    pub origin: i32,
    /// Highest ante whose first blind-select this episode has been considered for a take.
    pub seen_ante: i32,
    /// A snapshot taken in this step, moved into the ring after the pass.
    pub pending: Option<Box<Entry>>,
    /// Ring id restored in this step (counted after the pass).
    pub restored_id: Option<u64>,
}

/// The shared ring and its random stream (lives in `VecCore::wall`).
pub struct WallStarts {
    pub cfg: WallCfg,
    pub ring: Vec<Entry>,
    /// Next slot to overwrite once the ring is full (the oldest entry).
    pub head: usize,
    rng: u64,
    pub next_id: u64,
    /// Totals over the env's life.
    pub taken: u64,
    pub restored: u64,
    /// `(lane, id)` of the snapshots taken / restored in the last step (tests / diagnostics).
    pub last_taken: Vec<(usize, u64)>,
    pub last_restored: Vec<(usize, u64)>,
}

impl WallStarts {
    pub fn new(cfg: WallCfg) -> WallStarts {
        let rng = (cfg.seed ^ 0x5741_4C4C_5354_4152).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        WallStarts {
            ring: Vec::with_capacity(cfg.cap.min(1 << 16)),
            cfg,
            head: 0,
            rng,
            next_id: 0,
            taken: 0,
            restored: 0,
            last_taken: Vec::new(),
            last_restored: Vec::new(),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Sequential pre-pass: this step's decisions for every lane. Three draws per lane (take,
    /// restore, which entry / world seed) whatever the outcome, so the stream does not depend
    /// on the ring's contents beyond its length.
    pub fn plan(&mut self, slots: &mut [Slot]) {
        let len = self.ring.len();
        for s in slots.iter_mut() {
            let take = self.unit() < self.cfg.take;
            let r = self.unit();
            let pick = self.next_u64();
            let world = self.next_u64();
            let restore = (len > 0 && r < self.cfg.prob).then(|| ((pick % len as u64) as u32, world));
            s.ws.plan = LanePlan { take, restore };
        }
    }

    /// After the parallel pass: move the parked snapshots into the ring in lane order and
    /// count the restores.
    pub fn commit(&mut self, slots: &mut [Slot]) {
        self.last_taken.clear();
        self.last_restored.clear();
        for (i, s) in slots.iter_mut().enumerate() {
            if let Some(id) = s.ws.restored_id.take() {
                self.restored += 1;
                self.last_restored.push((i, id));
            }
            if let Some(mut e) = s.ws.pending.take() {
                e.id = self.next_id;
                self.next_id += 1;
                self.taken += 1;
                self.last_taken.push((i, e.id));
                if self.ring.len() < self.cfg.cap {
                    self.ring.push(*e);
                } else {
                    self.ring[self.head] = *e;
                    self.head = (self.head + 1) % self.cfg.cap;
                }
            }
        }
    }
}

/// Called by `vecenv::step_slot` after an engine step whose game goes on: on the first
/// blind-select of a new ante of a full game, park a snapshot when eligible and planned.
#[inline]
pub fn after_step(slot: &mut Slot, w: &WallStarts) {
    let e = &slot.core;
    if slot.ws.origin != 0 || !at_first_blind_select(e) || e.game.ante <= slot.ws.seen_ante {
        return;
    }
    slot.ws.seen_ante = e.game.ante;
    if slot.ws.plan.take && w.cfg.eligible(e) {
        let mut core = e.clone();
        core.tac_stats = Vec::new(); // statistics are not game state
        slot.ws.pending = Some(Box::new(Entry {
            ante: core.game.ante,
            stake: core.game.stake,
            snap: Snap { core, masks: slot.masks.clone() },
            id: 0,
        }));
    }
}

/// Called by `vecenv::step_slot` instead of a reset when the lane's plan restores: the lane
/// becomes ring entry `idx` (its fair world `world` when `resample`). Returns false when the
/// plan names no entry (the caller then resets normally).
pub fn restore_on_reset(slot: &mut Slot, w: &WallStarts) -> bool {
    let Some((idx, world)) = slot.ws.plan.restore else { return false };
    let Some(ent) = w.ring.get(idx as usize) else { return false };
    let episode = slot.core.episode;
    restore_slot(slot, &ent.snap, w.cfg.resample.then_some(world));
    slot.core.episode = episode + 1;
    slot.ws.origin = ent.ante;
    slot.ws.seen_ante = ent.ante;
    slot.ws.restored_id = Some(ent.id);
    true
}

/// A lane starts a full game (reset or auto-reset without a restore).
#[inline]
pub fn on_full_reset(slot: &mut Slot) {
    slot.ws.origin = 0;
    slot.ws.seen_ante = slot.core.game.ante;
}
