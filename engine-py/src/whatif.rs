//! What-if lanes of the vec env: snapshot / restore, FAIR re-sampled worlds and
//! a per-lane hold mode (docs/SHOP_ORACLE.md).
//!
//! * [`Store::snapshot`] copies a lane's whole env state (the `EnvCore`, which
//!   holds the `Game` with its RNG, plus the lane's cached masks) under a handle.
//! * [`Store::restore`] turns lanes into clones of snapshots. Without a world
//!   seed the clone is exact (the continuation under the same actions is bit
//!   for bit the original one). With a world seed the lane gets
//!   [`world`]`(snapshot, seed)`: everything the player cannot see is
//!   re-sampled as a function of (public information, seed) only. The packed
//!   observation and masks of the restored lanes are rewritten in the bound
//!   buffers (neutral per-env outputs), and the lane's episode bookkeeping
//!   (finish record, held-done flag) is cleared.
//! * HOLD: a held lane does not auto-reset when its game ends. It reports the
//!   end once (terminated / truncated, final_* as usual) and from then on
//!   ignores its actions and keeps reporting the same terminal row (reward 0,
//!   the same terminated / truncated flags) until it is restored or reset. It
//!   still consumes its entry of the auto-reset seed plan on every step, so the
//!   seed / curriculum / rung streams of the other lanes are exactly the ones
//!   they get without holds; `take_finished` never lists a held lane.
//!
//! # The fair world (what [`world`] re-samples)
//!
//! Hidden information of a Balatro state, and how each piece is handled:
//!
//! 1. the ORDER of the draw pile and the IDENTITY of face-down hand cards:
//!    `tactics::sample_world` - the unseen pool (draw pile + face-down cards,
//!    the multiset the observation's deck fold shows) is put in a canonical
//!    order (sorted by `sort_id` = creation index, then identity), shuffled with
//!    a private SplitMix64 seeded from the world seed, and dealt back;
//! 2. every future random draw (shops, rerolls, packs, tags, bosses, card and
//!    joker effects, the next deck shuffles): the game RNG is re-seeded from the
//!    world seed (`BalatroRng::reseed_for_determinization`: new seed string,
//!    every named stream reset, LuaJIT state re-seeded);
//! 3. the per-round targets of The Idol / Mail-In Rebate / Ancient Joker /
//!    Castle are rolled at every round end whether or not the joker is owned;
//!    a player sees one only while such a joker is owned or offered (the obs-v4
//!    rule `obs_v4::joker_visible`). Each target that is NOT visible is
//!    re-rolled with the world RNG through the game's own `reset_round_streams`
//!    (the Ancient suit from all four suits, since the previous suit it excludes
//!    is hidden too); visible ones are kept;
//! 4. after a boss falls, `cash_out` draws the next ante's boss and two skip
//!    tags before the shop opens, and observation v4 hides them for the whole
//!    post-boss Shop / PackOpen window (`EnvCore::next_ante_hidden`). In that
//!    window the tags are redrawn and the boss is redrawn with the hidden draw's
//!    `bosses_used` count undone first (no redraw under `force_boss`);
//! 5. the ante's shop voucher is drawn before anyone has seen it: at run start
//!    (seen in the first shop) and at the boss's round end (seen in the
//!    post-boss shop). Outside Shop / PackOpen observation v4 does not show it,
//!    so in the RoundEval right after a boss and before the first shop of the
//!    run (round 0, or round 1 while playing / evaluating it) it is redrawn.
//!
//! Everything else in the state is public (history the player saw: deck
//! composition, jokers and their counters, money, levels, vouchers, tags, the
//! current ante's boss and tags outside the post-boss window, pool flags,
//! `bosses_used`, unlocks, step counters) and is copied. The env's episode seed
//! string (only read by the in-round tactician for its solver seeds) becomes a
//! function of the world seed and the tactician call counter restarts.
//!
//! Residual assumption (documented in docs/SHOP_ORACLE.md): a card's `sort_id`
//! travels with its identity. For every deck but Erratic the pairing of
//! creation index and identity is fixed by the deck build and public history;
//! for Erratic's random initial build a human cannot see it. It decides which
//! card a random pick hits, never what the true future holds.
//!
//! The reference for "public" is observation v4: re-sampling never changes a
//! v4 observation (tested). Under obs v3 the leaked boss / voucher columns can
//! differ, which is exactly the v3 leak.

use crate::core::{seed_from_int, EnvCore, Masks, StepOut};
use crate::vecenv::{OutPtrs, Slot, StepRes, VecCore};
use balatro_engine::game::{BlindState, Game, State};
use balatro_engine::item_gen::{get_new_boss, get_next_tag_key, get_next_voucher_key};
use balatro_engine::tactics::sample_world;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Hold mode
// ---------------------------------------------------------------------------

/// How a held lane's game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldEnd {
    pub terminated: bool,
    pub truncated: bool,
}

/// Per-lane what-if state (lives in [`Slot::wi`]). Default: not held.
#[derive(Clone, Debug, Default)]
pub struct LaneHold {
    /// The lane does not auto-reset when its game ends.
    pub hold: bool,
    /// Set when a held lane's game ended; cleared by restore / reset.
    pub done: Option<HeldEnd>,
}

/// Called by `step_slot` after every engine step: on a held lane whose game
/// just ended, record the end and return true (no auto-reset).
#[inline]
pub fn hold_on_end(slot: &mut Slot, out: &StepOut) -> bool {
    if slot.wi.hold && (out.terminated || out.truncated) {
        slot.wi.done = Some(HeldEnd {
            terminated: out.terminated,
            truncated: out.truncated,
        });
        true
    } else {
        false
    }
}

/// `step_slot` of a held lane whose game already ended: nothing is stepped,
/// the result repeats the terminal flags.
#[inline]
pub fn held_step(slot: &Slot) -> Option<StepRes> {
    let h = slot.wi.done?;
    Some(StepRes {
        out: StepOut {
            terminated: h.terminated,
            truncated: h.truncated,
            ..Default::default()
        },
        final_ante: slot.core.game.ante,
        final_won: slot.core.game.won,
        final_rung: slot.core.last_rung,
        final_goal: slot.core.goal_ante(),
        final_goal_reached: slot.core.goal_reached,
        final_restart: slot.ws.origin,
        final_stake: slot.core.game.stake as i32,
        final_challenge: slot.core.challenge.map_or(-1, |c| c as i32),
        final_build: crate::vecenv::build_finals(&slot.core),
        reset: false,
    })
}

/// Output row of a held, finished lane (array API): its terminal obs / masks,
/// reward 0, the terminal flags, final_* of the game.
///
/// SAFETY: `i < out.n`, and no other worker touches row `i`.
pub unsafe fn write_held(out: &OutPtrs, i: usize, slot: &mut Slot) {
    slot.fin = None;
    out.write_neutral(i, slot);
    if let Some(h) = slot.wi.done {
        *out.terminated.add(i) = h.terminated as u8;
        *out.truncated.add(i) = h.truncated as u8;
    }
}

/// Turn hold mode on / off for `lanes`. Turning it off on a lane whose held
/// game already ended keeps it frozen until it is restored or reset (an
/// auto-reset needs a step that ends a game).
pub fn set_hold(vc: &mut VecCore, lanes: &[usize], on: bool) -> Result<(), String> {
    let n = vc.n();
    for &l in lanes {
        if l >= n {
            return Err(format!("lane {l} out of range (n = {n})"));
        }
    }
    for &l in lanes {
        vc.slots[l].wi.hold = on;
    }
    Ok(())
}

/// Per lane: is it a held lane whose game ended (waiting for a restore)?
pub fn held_done(vc: &VecCore) -> Vec<bool> {
    vc.slots.iter().map(|s| s.wi.done.is_some()).collect()
}

// ---------------------------------------------------------------------------
// The fair world
// ---------------------------------------------------------------------------

const SALT_POOL: u64 = 0x5748_4154_4946_0001; // "WHATIF" 1
const SALT_SEED: u64 = 0x5748_4154_4946_0002;

fn mix(seed: u64, salt: u64) -> u64 {
    let mut z = seed ^ salt;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The ante's shop voucher was drawn but has never been shown (rule 5 of the
/// module docs).
pub fn voucher_unseen(g: &Game) -> bool {
    if g.voucher.is_empty() || matches!(g.state, State::Shop | State::PackOpen) {
        return false;
    }
    let after_boss_eval = g.state == State::RoundEval && g.blind_states[2] == BlindState::Defeated;
    let before_first_shop = g.round == 0
        || (g.round == 1 && matches!(g.state, State::SelectingHand | State::RoundEval));
    after_boss_eval || before_first_shop
}

/// Re-roll the per-round targets nobody can see (rule 3).
fn resample_round_targets(w: &mut EnvCore) {
    let vis = [
        crate::obs_v4::joker_visible(w, "j_idol"),
        crate::obs_v4::joker_visible(w, "j_mail"),
        crate::obs_v4::joker_visible(w, "j_ancient"),
        crate::obs_v4::joker_visible(w, "j_castle"),
    ];
    if vis.iter().all(|&v| v) {
        return;
    }
    let g = &mut w.game;
    let keep = (g.idol_card, g.mail_rank_id, g.ancient_suit, g.castle_suit);
    if !vis[2] {
        // The roll excludes the previous suit, which is the hidden one.
        g.ancient_suit = None;
    }
    g.reset_round_streams();
    if vis[0] {
        g.idol_card = keep.0;
    }
    if vis[1] {
        g.mail_rank_id = keep.1;
    }
    if vis[2] {
        g.ancient_suit = keep.2;
    }
    if vis[3] {
        g.castle_suit = keep.3;
    }
}

/// The fair world `seed` of `core` (module docs). `core` is not modified.
/// Deterministic in (`core`, `seed`), and a function of `core`'s public
/// information and `seed` only.
pub fn world(core: &EnvCore, seed: u64) -> EnvCore {
    let mut w = core.clone();
    // 1 + 2: unseen pool in canonical order, private shuffle, RNG re-seeded.
    w.game = sample_world(&core.game, mix(seed, SALT_POOL));
    // 3: round targets nobody can see.
    resample_round_targets(&mut w);
    // 4: next ante's boss and tags inside the post-boss window, where the observation hides them
    // (revisions 3 and 4). Revision 5 shows them (and the Orbital hands that blind select will
    // draw), so they are public there: a fair world keeps them, the Orbital hands are pinned.
    if w.config.is_v5() && w.next_ante_hidden() {
        let hands = core.game.orbital_choices_shown();
        w.game.pin_orbital_choices(hands);
    }
    if w.next_ante_hidden() && !w.config.is_v5() {
        let g = &mut w.game;
        g.tag_small = get_next_tag_key(&mut g.rng, &g.item_ctx, "").to_string();
        g.tag_big = get_next_tag_key(&mut g.rng, &g.item_ctx, "").to_string();
        if g.force_boss.is_none() {
            if let Some(c) = g.item_ctx.bosses_used.get_mut(g.boss.as_str()) {
                *c -= 1;
            }
            g.boss = get_new_boss(&mut g.rng, &mut g.item_ctx).to_string();
        }
    }
    // 5: a voucher nobody has seen yet.
    if voucher_unseen(&w.game) {
        let g = &mut w.game;
        g.voucher = get_next_voucher_key(&mut g.rng, &g.item_ctx, false).to_string();
    }
    w.seed = seed_from_int(mix(seed, SALT_SEED));
    w.tac_calls = 0;
    w
}

// ---------------------------------------------------------------------------
// Snapshots
// ---------------------------------------------------------------------------

/// One snapshot: the lane's env state and its cached masks.
#[derive(Clone)]
pub struct Snap {
    pub core: EnvCore,
    pub masks: Masks,
}

/// Snapshot store of one vec env (handles are never reused).
#[derive(Default)]
pub struct Store {
    snaps: HashMap<u64, Snap>,
    next: u64,
}

impl Store {
    pub fn len(&self) -> usize {
        self.snaps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snaps.is_empty()
    }

    pub fn get(&self, h: u64) -> Option<&Snap> {
        self.snaps.get(&h)
    }

    /// Snapshot lane `lane`; returns its handle. A finished game (held and
    /// done, or `EnvCore::done`) cannot be snapshotted.
    pub fn snapshot(&mut self, vc: &VecCore, lane: usize) -> Result<u64, String> {
        let s = vc
            .slots
            .get(lane)
            .ok_or_else(|| format!("lane {lane} out of range (n = {})", vc.n()))?;
        if s.wi.done.is_some() || s.core.done {
            return Err(format!("lane {lane}: its game has ended, nothing to snapshot"));
        }
        let mut core = s.core.clone();
        // Accumulated statistics are not game state (restore keeps the lane's own).
        core.tac_stats = Vec::new();
        self.next += 1;
        self.snaps.insert(
            self.next,
            Snap {
                core,
                masks: s.masks.clone(),
            },
        );
        Ok(self.next)
    }

    /// Free handles (unknown handles are ignored).
    pub fn free(&mut self, handles: &[u64]) {
        for h in handles {
            self.snaps.remove(h);
        }
    }

    pub fn clear(&mut self) {
        self.snaps.clear();
    }

    /// Restore `lanes[k]` from `handles[k]` (re-sampled into world
    /// `world_seeds[k]` when given). Lanes must be distinct; a handle may be
    /// used for several lanes. With `out`, the lanes' obs / masks rows and
    /// neutral per-env outputs (reward 0, flags 0, final_* = current) are
    /// written. Runs on the vec env's pool, one lane per worker.
    pub fn restore(
        &self,
        vc: &mut VecCore,
        lanes: &[usize],
        handles: &[u64],
        world_seeds: Option<&[u64]>,
        out: Option<&OutPtrs>,
    ) -> Result<(), String> {
        let n = vc.n();
        if lanes.len() != handles.len() {
            return Err(format!("{} lanes but {} handles", lanes.len(), handles.len()));
        }
        if let Some(ws) = world_seeds {
            if ws.len() != lanes.len() {
                return Err(format!("{} lanes but {} world seeds", lanes.len(), ws.len()));
            }
        }
        if let Some(o) = out {
            if o.n != n {
                return Err("output buffers do not match the env".into());
            }
        }
        let mut plan: Vec<Option<(&Snap, Option<u64>)>> = vec![None; n];
        for (k, (&l, h)) in lanes.iter().zip(handles).enumerate() {
            if l >= n {
                return Err(format!("lane {l} out of range (n = {n})"));
            }
            if plan[l].is_some() {
                return Err(format!("lane {l} listed twice"));
            }
            let snap = self.snaps.get(h).ok_or_else(|| format!("unknown snapshot handle {h}"))?;
            plan[l] = Some((snap, world_seeds.map(|w| w[k])));
        }
        let out = out.copied();
        let plan = &plan;
        vc.par_slots(|i, slot, _p, _r, _ctx| {
            if let Some((snap, seed)) = plan[i] {
                restore_slot(slot, snap, seed);
                if let Some(o) = out {
                    // SAFETY: row i is written by this worker only.
                    unsafe { o.write_neutral(i, slot) };
                }
            }
        });
        Ok(())
    }
}

/// Make `slot` a clone of `snap` (or of its world `seed`), keeping the lane's
/// own statistics counters and hold mode, clearing its episode bookkeeping.
pub fn restore_slot(slot: &mut Slot, snap: &Snap, seed: Option<u64>) {
    let stats = std::mem::take(&mut slot.core.tac_stats);
    let rejects = slot.core.tac_rejects;
    match seed {
        None => {
            slot.core = snap.core.clone();
            slot.masks = snap.masks.clone();
        }
        Some(s) => {
            slot.core = world(&snap.core, s);
            slot.masks = slot.core.masks();
        }
    }
    slot.core.tac_stats = stats;
    slot.core.tac_rejects = rejects;
    slot.fin = None;
    slot.last = None;
    slot.wi.done = None;
}

// ---------------------------------------------------------------------------
// Lane info (for drivers)
// ---------------------------------------------------------------------------

/// A few facts about a lane's current state (Python `lane_info`).
#[derive(Clone, Debug)]
pub struct LaneInfo {
    pub ante: i32,
    pub round: i32,
    pub state: String,
    pub dollars: f64,
    /// Small / Big / Boss blind states (`BlindState` debug names).
    pub blind_states: [String; 3],
    pub n_jokers: usize,
    pub joker_slots: i64,
    pub done: bool,
    pub won: bool,
    pub held: bool,
    pub held_done: bool,
    pub steps: u32,
    pub seed: String,
    /// Post-boss Shop / PackOpen window (next boss and tags hidden in obs v4).
    pub next_ante_hidden: bool,
    /// The challenge id of the lane's episode (None = plain), the blind key being played (None
    /// outside a round) and the hands / discards left (for action traces, `challenge_panel.py`).
    pub challenge: Option<&'static str>,
    pub blind: Option<String>,
    pub hands_left: u32,
    pub discards_left: u32,
}

pub fn lane_info(vc: &VecCore, lane: usize) -> Result<LaneInfo, String> {
    let s = vc
        .slots
        .get(lane)
        .ok_or_else(|| format!("lane {lane} out of range (n = {})", vc.n()))?;
    let g = &s.core.game;
    Ok(LaneInfo {
        ante: g.ante,
        round: g.round,
        state: format!("{:?}", g.state),
        dollars: g.dollars,
        blind_states: [
            format!("{:?}", g.blind_states[0]),
            format!("{:?}", g.blind_states[1]),
            format!("{:?}", g.blind_states[2]),
        ],
        n_jokers: g.jokers.len(),
        joker_slots: g.joker_slots,
        done: s.core.done,
        won: g.won,
        held: s.wi.hold,
        held_done: s.wi.done.is_some(),
        steps: s.core.steps,
        seed: s.core.seed.clone(),
        next_ante_hidden: s.core.next_ante_hidden(),
        challenge: s.core.challenge.map(|c| balatro_engine::challenge::CHALLENGES[c as usize].id),
        blind: g.blind.as_ref().map(|b| b.key.clone()),
        hands_left: g.hands_left as u32,
        discards_left: g.discards_left as u32,
    })
}

// ---------------------------------------------------------------------------
// Python glue (called from the `BalatroVecEnv` methods in lib.rs)
// ---------------------------------------------------------------------------

pub(crate) mod py {
    use crate::{BalatroVecEnv, BufSet};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    fn err(e: String) -> PyErr {
        PyValueError::new_err(e)
    }

    pub fn snapshot(env: &mut BalatroVecEnv, lane: usize) -> PyResult<u64> {
        env.wi.snapshot(&env.core, lane).map_err(err)
    }

    pub fn restore(
        env: &mut BalatroVecEnv,
        py: Python<'_>,
        lanes: Vec<usize>,
        handles: Vec<u64>,
        world_seeds: Option<Vec<u64>>,
    ) -> PyResult<()> {
        let n = env.core.n();
        if env.bufs.is_none() {
            env.bufs = Some(BufSet::build(py, n, None)?);
        }
        let guards = env.bufs.as_ref().unwrap().lock(py, n)?;
        let ptrs = guards.ptrs;
        let (store, core) = (&env.wi, &mut env.core);
        let ws = world_seeds.as_deref();
        let r = py.allow_threads(|| store.restore(core, &lanes, &handles, ws, Some(&ptrs)));
        drop(guards);
        r.map_err(err)
    }

    pub fn set_hold(env: &mut BalatroVecEnv, lanes: Vec<usize>, on: bool) -> PyResult<()> {
        super::set_hold(&mut env.core, &lanes, on).map_err(err)
    }

    pub fn lane_info<'py>(env: &BalatroVecEnv, py: Python<'py>, lane: usize) -> PyResult<Bound<'py, PyDict>> {
        let li = super::lane_info(&env.core, lane).map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("ante", li.ante)?;
        d.set_item("round", li.round)?;
        d.set_item("state", li.state)?;
        d.set_item("dollars", li.dollars)?;
        d.set_item("blind_states", li.blind_states.to_vec())?;
        d.set_item("n_jokers", li.n_jokers)?;
        d.set_item("joker_slots", li.joker_slots)?;
        d.set_item("done", li.done)?;
        d.set_item("won", li.won)?;
        d.set_item("held", li.held)?;
        d.set_item("held_done", li.held_done)?;
        d.set_item("steps", li.steps)?;
        d.set_item("seed", li.seed)?;
        d.set_item("next_ante_hidden", li.next_ante_hidden)?;
        d.set_item("challenge", li.challenge)?;
        d.set_item("blind", li.blind)?;
        d.set_item("hands_left", li.hands_left)?;
        d.set_item("discards_left", li.discards_left)?;
        Ok(d)
    }
}
