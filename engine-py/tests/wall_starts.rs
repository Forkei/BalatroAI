//! Wall starts (`wallstart.rs`, docs/WALL_STARTS.md), on the packed vector env the trainer uses:
//!
//! (a) taking snapshots (and drawing the wall plan) changes nothing: with `prob` 0 every row of
//!     every lane is bit-identical to a run without the key;
//! (b) `resample: false`: a restored lane continues bit-identically to the lane the snapshot came
//!     from, for the whole remaining game (observation, masks, reward, termination, truncation,
//!     final_* outputs), with the win-then-depth reward, endless play, a goal mix and a step cap,
//!     so the episode bookkeeping (steps, goal, goal reached, depth paid) is shown to travel;
//! (c) `resample: true`: at every restore the observation and masks are the snapshot's, and the
//!     hidden future differs (dealt hands, first shops) across worlds of the same snapshot;
//! (d) thousands of resampled continuations at stakes 6 to 8 under a progress-biased random
//!     policy: no rejected action, and state invariants after every step;
//! (e) the ring: capacity (oldest replaced), stake and ante filters, the first blind-select of an
//!     ante only, once per ante, never after the win, never from a restored episode;
//! (f) reproducible for fixed reset seeds whatever the thread count.

use balatro_engine::game::{BlindState, State};
use balatro_engine::solver;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, Masks, UnlockMode};
use balatro_env::packed::*;
use balatro_env::vecenv::{encode_row, ActionsIn, OutBufs, VecCore};
use balatro_env::wallstart::{self, WallCfg};
use balatro_env::whatif;
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn fnv(h: &mut u64, x: u64) {
    *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01B3);
}

/// Progress-biased random legal action (array-encodable) with the "cheat" of the what-if tests
/// (lower the score still needed, a public quantity) so antes advance. A function of the state
/// and the rng only.
fn policy(e: &mut EnvCore, rng: &mut Rng, cheat: f64) -> Option<Action> {
    if e.done {
        return None;
    }
    let state = e.game.state;
    if state == State::SelectingHand && rng.unit() < cheat {
        if let Some(b) = e.game.blind.as_ref() {
            e.game.chips = (b.chips - 1.0).max(0.0);
        }
    }
    let legal: Vec<Action> = e.legal_actions().into_iter().filter(|a| encode_row(e, a).is_some()).collect();
    if legal.is_empty() {
        return None;
    }
    Some(match state {
        State::SelectingHand if rng.unit() < 0.7 => {
            let (subset, _) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
            let a = Action::Play(subset);
            if e.validate(&a).is_ok() && encode_row(e, &a).is_some() {
                a
            } else {
                legal[rng.below(legal.len())].clone()
            }
        }
        State::BlindSelect => {
            if rng.unit() < 0.1 && legal.contains(&Action::SkipBlind) {
                Action::SkipBlind
            } else {
                Action::SelectBlind
            }
        }
        State::RoundEval => Action::CashOut,
        _ => {
            let w = |a: &Action| -> f64 {
                match (state, a) {
                    (State::Shop, Action::EndShop) => 2.0,
                    (State::Shop, Action::Buy(_)) => 8.0,
                    (State::Shop, Action::OpenPack(_)) => 4.0,
                    (State::Shop, Action::Reroll) => 1.0,
                    (State::PackOpen, Action::PickPackCard(..)) => 5.0,
                    (State::PackOpen, Action::SkipPack) => 1.0,
                    (_, Action::SellJoker(_) | Action::SellConsumable(_)) => 0.1,
                    (_, Action::MoveJoker(..)) => 0.05,
                    _ => 0.3,
                }
            };
            let total: f64 = legal.iter().map(w).sum();
            let mut t = rng.unit() * total;
            let mut pick = legal.last().unwrap().clone();
            for a in &legal {
                t -= w(a);
                if t <= 0.0 {
                    pick = a.clone();
                    break;
                }
            }
            pick
        }
    })
}

fn wall(prob: f64, take: f64, stakes: &[u8], antes: (i32, i32), cap: usize, resample: bool) -> WallCfg {
    WallCfg { prob, take, stakes: stakes.to_vec(), ante_lo: antes.0, ante_hi: antes.1, cap, resample, seed: 7 }
}

/// Revision 5 with the engine's joker order (the training env), a stake mix over `stakes`.
fn cfg(stakes: &[u8], w: Option<WallCfg>) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(5);
    let mut mix = [0.0; 8];
    for &s in stakes {
        mix[s as usize - 1] = 1.0;
    }
    c.stake_mix = Some(mix);
    c.unlock_mode = UnlockMode::Random;
    c.auto_order = true;
    c.max_steps = 3000;
    c.wall_starts = w;
    c
}

/// Hash of what the agent sees for a core + masks (the packed obs / mask row).
fn view_hash(core: &EnvCore, masks: &Masks) -> u64 {
    let mut f = vec![0f32; OBS_F];
    let mut i = vec![0i64; OBS_I];
    core.obs_into(&mut f, &mut i);
    let mut b = vec![0u8; MASK_B];
    let mut mi = vec![0i32; MASK_I];
    masks.obs_space(core.hand_perm()).write_into(&mut b, &mut mi);
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    f.iter().for_each(|x| fnv(&mut h, x.to_bits() as u64));
    i.iter().for_each(|x| fnv(&mut h, *x as u64));
    b.iter().for_each(|x| fnv(&mut h, *x as u64));
    mi.iter().for_each(|x| fnv(&mut h, *x as u32 as u64));
    h
}

/// One output row: the view hash plus the per-env outputs (final_restart left out: it is the
/// one output a restart is supposed to change).
#[derive(Clone, Debug, PartialEq)]
struct Rec {
    view: u64,
    reward: u32,
    flags: [u8; 4],
    fin: [i32; 3],
    fin_b: [u8; 2],
}

struct H {
    vc: VecCore,
    out: OutBufs,
    cheat: f64,
    salt: u64,
}

impl H {
    fn new(n: usize, cfg: EnvConfig, threads: usize, seed0: u64, cheat: f64) -> H {
        let mut vc = VecCore::new(n, cfg, Some(threads)).unwrap();
        let mut out = OutBufs::new(n);
        let seeds: Vec<String> = (0..n as u64).map(|i| seed_from_int(seed0 + i)).collect();
        let p = out.ptrs();
        vc.reset_arrays(&seeds, &p);
        H { vc, out, cheat, salt: seed0 }
    }

    fn row_hash(&self, i: usize) -> u64 {
        let o = &self.out;
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        o.obs_f[i * OBS_F..(i + 1) * OBS_F].iter().for_each(|x| fnv(&mut h, x.to_bits() as u64));
        o.obs_i[i * OBS_I..(i + 1) * OBS_I].iter().for_each(|x| fnv(&mut h, *x as u64));
        o.mask_b[i * MASK_B..(i + 1) * MASK_B].iter().for_each(|x| fnv(&mut h, *x as u64));
        o.mask_i[i * MASK_I..(i + 1) * MASK_I].iter().for_each(|x| fnv(&mut h, *x as u32 as u64));
        h
    }

    fn rec(&self, i: usize) -> Rec {
        let o = &self.out;
        let done = o.terminated[i] != 0 || o.truncated[i] != 0;
        Rec {
            // a finished row shows the NEXT episode's first observation
            view: if done { 0 } else { self.row_hash(i) },
            reward: o.reward[i].to_bits(),
            flags: [o.terminated[i], o.truncated[i], o.blind_cleared[i], o.fallback[i]],
            fin: [o.final_ante[i], o.final_goal[i], o.final_stake[i]],
            fin_b: [o.final_won[i], o.final_goal_reached[i]],
        }
    }

    /// One step: every lane's action is a function of its current row (and the cheat).
    fn step(&mut self) -> usize {
        let n = self.vc.n();
        let (mut t, mut s, mut p, mut g, mut k) =
            (vec![-1i64; n], vec![-1i64; n], vec![-1i64; n], vec![-1i64; n * MAX_TGT], vec![0i64; n]);
        for i in 0..n {
            let mut rng = Rng(self.row_hash(i) ^ self.salt);
            let core = &mut self.vc.slots[i].core;
            if let Some(a) = policy(core, &mut rng, self.cheat) {
                let (tt, ss, pp, gg, kk) = encode_row(core, &a).unwrap();
                t[i] = tt;
                s[i] = ss;
                p[i] = pp;
                g[i * MAX_TGT..i * MAX_TGT + 3].copy_from_slice(&gg);
                k[i] = kk;
            }
        }
        let act = ActionsIn { a_type: &t, a_sub: &s, a_ptr: &p, a_tgt: &g, a_ntgt: &k };
        let ptrs = self.out.ptrs();
        self.vc.step_arrays(&act, &ptrs).unwrap_or_else(|e| panic!("step_arrays rejected an action: {e:?}"))
    }

    fn done(&self, i: usize) -> bool {
        self.out.terminated[i] != 0 || self.out.truncated[i] != 0
    }

    fn wall(&self) -> &wallstart::WallStarts {
        self.vc.wall.as_ref().unwrap()
    }
}

/// Every playing card exists once (no duplicated creation index across draw pile, hand and
/// discard pile), jokers and their meta stay length-locked, numbers are finite.
fn check_invariants(e: &EnvCore, what: &str) {
    let g = &e.game;
    assert_eq!(g.jokers.len(), g.joker_meta.len(), "{what}: jokers / joker_meta out of lock");
    let mut ids = HashSet::new();
    for c in g.deck.cards.iter().chain(g.hand.iter()).chain(g.discard_pile.iter()) {
        assert!(ids.insert(c.sort_id), "{what}: playing card {} appears twice", c.sort_id);
    }
    assert!(g.dollars.is_finite() && g.chips.is_finite(), "{what}: non-finite money / chips");
    // (the ante itself may be 0 or below: Hieroglyph / Petroglyph at ante 1, as in the game)
    assert!(g.stake >= 1 && g.stake <= 8, "{what}: stake {}", g.stake);
    assert!(!e.done, "{what}: a lane is left in a finished state after the step");
    assert!(!e.legal_actions_upto(1).is_empty(), "{what}: no legal action in state {:?}", g.state);
}

// ---------------------------------------------------------------------------
// (a) taking snapshots changes nothing
// ---------------------------------------------------------------------------

#[test]
fn taking_snapshots_changes_no_row() {
    let n = 24;
    let stakes = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut plain = H::new(n, cfg(&stakes, None), 3, 500, 0.5);
    let mut taking = H::new(n, cfg(&stakes, Some(wall(0.0, 1.0, &stakes, (2, 9), 64, true))), 3, 500, 0.5);
    for step in 0..2500 {
        let a = plain.step();
        let b = taking.step();
        assert_eq!(a, b, "step {step}: finished counts differ");
        for i in 0..n {
            assert!(plain.rec(i) == taking.rec(i) && plain.row_hash(i) == taking.row_hash(i), "step {step} lane {i}: rows differ");
            assert_eq!(taking.out.final_restart[i], 0);
        }
    }
    let w = taking.wall();
    eprintln!("taken {} restored {} ring {}", w.taken, w.restored, w.ring.len());
    assert!(w.taken > 64 && w.ring.len() == 64 && w.restored == 0, "taken {} ring {}", w.taken, w.ring.len());
    assert!(plain.vc.wall.is_none());
}

// ---------------------------------------------------------------------------
// (b) resample off: the continuation is the original one, bit for bit
// ---------------------------------------------------------------------------

#[test]
fn exact_restore_continues_the_original_game() {
    let n = 32;
    let stakes = [6, 7, 8];
    let mut c = cfg(&stakes, Some(wall(0.5, 1.0, &stakes, (4, 7), 100_000, false)));
    // win, then depth (log 26): the win pays once, every new ante after it once, nothing else;
    // played on after the win; a goal mix; a step cap so truncation is exercised too
    c.reward.blind_base = 0.0;
    c.reward.boss_extra = 0.0;
    c.reward.loss_frac_scale = 0.0;
    c.reward.win_bonus = 1.0;
    c.reward.post_goal_ante = 0.25;
    c.endless = true;
    c.goal_mix = Some(vec![(6, 1.0), (8, 1.0)]);
    c.max_steps = 700;
    let mut h = H::new(n, c, 4, 9_000, 0.55);
    let mut hist: Vec<Vec<Rec>> = vec![vec![h.rec(0)]; n];
    for (i, hh) in hist.iter_mut().enumerate() {
        hh[0] = h.rec(i);
    }
    let mut takes: Vec<Vec<(u64, usize)>> = vec![vec![]; n];
    let mut from: Vec<Option<u64>> = vec![None; n];
    let mut orig: HashMap<u64, Vec<Rec>> = HashMap::new();
    let mut rest: Vec<(u64, Vec<Rec>)> = Vec::new();
    let (mut truncs, mut post_goal, mut wins) = (0usize, 0usize, 0usize);
    for _ in 0..12_000 {
        h.step();
        for i in 0..n {
            let r = h.rec(i);
            if h.done(i) {
                hist[i].push(r);
                for &(id, idx) in &takes[i] {
                    orig.insert(id, hist[i][idx..].to_vec());
                }
                if let Some(id) = from[i] {
                    let ep = std::mem::take(&mut hist[i]);
                    truncs += (ep.last().unwrap().flags[1] != 0) as usize;
                    wins += (ep.last().unwrap().fin_b[1] != 0) as usize;
                    post_goal += ep.iter().filter(|x| f32::from_bits(x.reward) == 0.25).count();
                    rest.push((id, ep));
                }
                hist[i].clear();
                takes[i].clear();
                from[i] = None;
                hist[i].push(Rec { view: h.row_hash(i), reward: 0, flags: [0; 4], fin: [0; 3], fin_b: [0; 2] });
            } else {
                hist[i].push(r);
            }
        }
        for &(l, id) in &h.wall().last_restored.clone() {
            from[l] = Some(id);
        }
        for &(l, id) in &h.wall().last_taken.clone() {
            takes[l].push((id, hist[l].len() - 1));
        }
        let matched = rest.iter().filter(|(id, _)| orig.contains_key(id)).count();
        if matched >= 80 && truncs >= 3 && wins >= 10 {
            break;
        }
    }
    let mut matched = 0;
    for (id, r) in &rest {
        let Some(o) = orig.get(id) else { continue };
        matched += 1;
        assert_eq!(o.len(), r.len(), "snapshot {id}: the restored game lasted {} rows, the original {}", r.len(), o.len());
        assert_eq!(o[0].view, r[0].view, "snapshot {id}: the restore row differs from the snapshot row");
        for k in 1..o.len() {
            assert!(o[k] == r[k], "snapshot {id}: row {k} differs: {:?} vs {:?}", o[k], r[k]);
        }
    }
    eprintln!(
        "exact restores compared: {matched} (of {} restored episodes); truncated {truncs}, goal reached {wins}, depth payments {post_goal}",
        rest.len()
    );
    assert!(matched >= 80 && truncs >= 3 && wins >= 10, "matched {matched} truncs {truncs} wins {wins}");
}

// ---------------------------------------------------------------------------
// (c) resample on: same view, new future
// ---------------------------------------------------------------------------

/// The dealt hand after selecting the blind, and the joker offers of the first shop, of a core
/// played by the cheat policy.
fn future_of(mut e: EnvCore, seed: u64) -> (Vec<u64>, Vec<String>) {
    let mut rng = Rng(seed);
    assert!(wallstart::at_first_blind_select(&e));
    e.step(&Action::SelectBlind).unwrap();
    let mut hand: Vec<u64> = e.game.hand.iter().map(|c| c.sort_id).collect();
    hand.sort_unstable();
    for _ in 0..200 {
        if e.game.state == State::Shop {
            let shop = e.game.shop.as_ref().unwrap();
            return (hand, shop.jokers.iter().map(|c| c.center_key.to_string()).collect());
        }
        let Some(a) = policy(&mut e, &mut rng, 1.0) else { break };
        e.step(&a).unwrap();
        if e.done {
            break;
        }
    }
    (hand, Vec::new())
}

#[test]
fn resampled_restores_keep_the_view_and_redraw_the_future() {
    let n = 32;
    let stakes = [6, 7, 8];
    let mut h = H::new(n, cfg(&stakes, Some(wall(0.5, 1.0, &stakes, (4, 7), 100_000, true))), 4, 21_000, 0.5);
    let mut restores = 0usize;
    for _ in 0..4000 {
        h.step();
        let w = h.wall();
        for &(l, id) in &w.last_restored {
            let e = w.ring.iter().find(|e| e.id == id).expect("restored entry is in the ring");
            assert_eq!(h.row_hash(l), view_hash(&e.snap.core, &e.snap.masks), "restore of {id}: the view changed");
            let s = &h.vc.slots[l];
            assert!(wallstart::at_first_blind_select(&s.core) && s.core.game.ante == e.ante && s.ws.origin == e.ante);
            assert_eq!(s.core.game.stake, e.stake);
            // the same cards in another order: the draw pile is a permutation of the snapshot's
            let mut a: Vec<String> = s.core.game.deck.cards.iter().map(|c| format!("{c:?}")).collect();
            let mut b: Vec<String> = e.snap.core.game.deck.cards.iter().map(|c| format!("{c:?}")).collect();
            a.sort();
            b.sort();
            assert_eq!(a, b, "restore of {id}: the deck changed");
            // the bookkeeping of the reward travels
            assert_eq!(
                (s.core.steps, s.core.goal, s.core.goal_reached, s.core.post_goal_paid),
                (e.snap.core.steps, e.snap.core.goal, e.snap.core.goal_reached, e.snap.core.post_goal_paid)
            );
            restores += 1;
        }
        if restores >= 600 {
            break;
        }
    }
    assert!(restores >= 600, "only {restores} restores");
    // many worlds of the same snapshots: dealt hands and first shops differ, the exact
    // continuation's future is not singled out
    let w = h.wall();
    let mut tested = 0;
    for e in w.ring.iter().step_by((w.ring.len() / 12).max(1)).take(12) {
        let base = future_of(e.snap.core.clone(), 99);
        let worlds: Vec<(Vec<u64>, Vec<String>)> =
            (0..32u64).map(|s| future_of(whatif::world(&e.snap.core, 1_000 + s), 99)).collect();
        let hands: HashSet<&Vec<u64>> = worlds.iter().map(|x| &x.0).collect();
        let shops: HashSet<&Vec<String>> = worlds.iter().filter(|x| !x.1.is_empty()).map(|x| &x.1).collect();
        let n_shop = worlds.iter().filter(|x| !x.1.is_empty()).count();
        let same_as_base = worlds.iter().filter(|x| x.0 == base.0).count();
        assert!(hands.len() >= 30, "snapshot {}: only {} distinct dealt hands of 32 worlds", e.id, hands.len());
        assert!(same_as_base <= 1, "snapshot {}: {same_as_base} worlds deal the original hand", e.id);
        if n_shop >= 16 {
            assert!(shops.len() * 10 >= n_shop * 7, "snapshot {}: {} distinct first shops of {n_shop}", e.id, shops.len());
        }
        tested += 1;
    }
    eprintln!("resampled restores checked: {restores}; snapshots with 32 worlds each: {tested}");
    assert!(tested >= 10);
}

// ---------------------------------------------------------------------------
// (d) invariants over thousands of resampled continuations
// ---------------------------------------------------------------------------

#[test]
fn resampled_continuations_stay_valid_at_stakes_6_to_8() {
    let n = 64;
    let stakes = [6, 7, 8];
    let mut h = H::new(n, cfg(&stakes, Some(wall(0.9, 1.0, &stakes, (4, 7), 4096, true))), 4, 40_000, 0.35);
    let (mut finished_restarts, mut steps_in_restarts, mut won_restarts) = (0usize, 0usize, 0usize);
    let mut by_ante = [0usize; 9];
    for step in 0..40_000 {
        h.step();
        for i in 0..n {
            let s = &h.vc.slots[i];
            check_invariants(&s.core, &format!("step {step} lane {i}"));
            let o = &h.out;
            assert!(o.reward[i].is_finite());
            assert!(o.obs_f[i * OBS_F..(i + 1) * OBS_F].iter().all(|x| x.is_finite()), "step {step} lane {i}: non-finite obs");
            if s.ws.origin > 0 {
                assert!((4..=7).contains(&s.ws.origin) && stakes.contains(&s.core.game.stake));
                steps_in_restarts += 1;
            }
            if h.done(i) && o.final_restart[i] > 0 {
                finished_restarts += 1;
                won_restarts += o.final_goal_reached[i] as usize;
                by_ante[o.final_restart[i] as usize] += 1;
                assert!(stakes.contains(&(o.final_stake[i] as u8)));
            }
        }
        if finished_restarts >= 3000 {
            break;
        }
    }
    eprintln!(
        "restored continuations finished: {finished_restarts} (won {won_restarts}; by start ante 4-7: {:?}); lane-steps inside them: {steps_in_restarts}",
        &by_ante[4..8]
    );
    assert!(finished_restarts >= 3000);
    assert!(by_ante[4..8].iter().all(|&c| c > 50), "{by_ante:?}");
}

// ---------------------------------------------------------------------------
// (e) the ring
// ---------------------------------------------------------------------------

#[test]
fn ring_respects_capacity_filters_and_the_first_arrival() {
    let n = 32;
    let all = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut h = H::new(n, cfg(&all, Some(wall(0.0, 1.0, &[8], (5, 6), 8, true))), 3, 60_000, 0.6);
    let mut seen: HashSet<(usize, u64, i32)> = HashSet::new();
    let mut ids: Vec<u64> = Vec::new();
    for _ in 0..6000 {
        h.step();
        for &(l, id) in &h.wall().last_taken {
            let s = &h.vc.slots[l];
            assert!(seen.insert((l, s.core.episode, s.core.game.ante)), "two takes of one ante in one episode");
            assert_eq!(s.ws.origin, 0);
            ids.push(id);
        }
        let w = h.wall();
        assert!(w.ring.len() <= 8);
        for e in &w.ring {
            let c = &e.snap.core;
            assert!(e.stake == 8 && c.game.stake == 8 && (5..=6).contains(&e.ante) && c.game.ante == e.ante);
            assert!(wallstart::at_first_blind_select(c) && c.game.blind_states[1] == BlindState::Upcoming);
            assert!(!c.goal_reached && !c.game.won && !c.done);
        }
    }
    let w = h.wall();
    assert!(w.taken > 30, "taken {}", w.taken);
    let mut ring_ids: Vec<u64> = w.ring.iter().map(|e| e.id).collect();
    ring_ids.sort_unstable();
    assert_eq!(ring_ids, ((w.taken - 8)..w.taken).collect::<Vec<_>>(), "the ring must hold the 8 latest takes");
    assert_eq!(ids.len() as u64, w.taken);

    // played on after the win at White: nothing is taken once the goal ante's boss has fallen
    let mut c = cfg(&[1], Some(wall(0.0, 1.0, &[1], (1, 20), 100_000, true)));
    c.endless = true;
    let mut h = H::new(16, c, 2, 70_000, 0.9);
    let mut deep = 0;
    for _ in 0..5000 {
        h.step();
        deep += h.vc.slots.iter().filter(|s| s.core.game.ante > 8).count();
    }
    let w = h.wall();
    assert!(deep > 1000, "the runs did not get past the win ({deep} lane-steps past ante 8)");
    assert!(w.taken > 50 && w.ring.iter().all(|e| e.ante <= 8), "a snapshot after the win");
    // a restored episode never feeds the ring
    let mut h = H::new(32, cfg(&[6, 7, 8], Some(wall(0.6, 1.0, &[6, 7, 8], (4, 7), 100_000, true))), 3, 80_000, 0.5);
    let mut restored_steps = 0;
    for _ in 0..4000 {
        h.step();
        for &(l, _) in &h.wall().last_taken {
            assert_eq!(h.vc.slots[l].ws.origin, 0, "a restored episode fed the ring");
        }
        restored_steps += h.vc.slots.iter().filter(|s| s.ws.origin > 0).count();
    }
    assert!(h.wall().restored > 50 && restored_steps > 5000);
}

// ---------------------------------------------------------------------------
// cost (ignored; `cargo test --release --test wall_starts bench -- --ignored --nocapture`)
// ---------------------------------------------------------------------------

/// Single-thread cost of the three operations, on snapshots of stakes 6 to 8 at antes 4 to 7:
/// a take (`EnvCore` clone + masks clone, what a worker does at an eligible arrival), a resampled
/// restore (`whatif::world` + masks), an exact restore (clone), and the new game a restore
/// replaces (`EnvCore::reset` + masks); plus the mean cost of one env step of the harness.
#[test]
#[ignore]
fn bench_take_and_restore_cost() {
    use std::time::Instant;
    let stakes = [6, 7, 8];
    let mut h = H::new(64, cfg(&stakes, Some(wall(0.0, 1.0, &stakes, (4, 7), 4096, true))), 1, 123_000, 0.5);
    let t = Instant::now();
    let mut steps = 0usize;
    while h.wall().ring.len() < 400 {
        h.step();
        steps += 1;
    }
    let step_us = t.elapsed().as_secs_f64() * 1e6 / (steps * 64) as f64;
    let ents: Vec<(EnvCore, Masks)> = h.wall().ring.iter().map(|e| (e.snap.core.clone(), e.snap.masks.clone())).collect();
    let reps = 5;
    let t = Instant::now();
    let mut sink = 0usize;
    for _ in 0..reps {
        for (c, m) in &ents {
            let x = (c.clone(), m.clone());
            sink += x.0.game.deck.cards.len();
        }
    }
    let take_us = t.elapsed().as_secs_f64() * 1e6 / (reps * ents.len()) as f64;
    let t = Instant::now();
    for r in 0..reps {
        for (k, (c, _)) in ents.iter().enumerate() {
            let w = whatif::world(c, (r * 10_000 + k) as u64);
            let m = w.masks();
            sink += m.card.len();
        }
    }
    let world_us = t.elapsed().as_secs_f64() * 1e6 / (reps * ents.len()) as f64;
    let mut fresh = EnvCore::new(ents[0].0.config.clone());
    let t = Instant::now();
    for k in 0..(reps * ents.len()) {
        fresh.reset(&seed_from_int(k as u64));
        sink += fresh.masks().card.len();
    }
    let reset_us = t.elapsed().as_secs_f64() * 1e6 / (reps * ents.len()) as f64;
    let deck: f64 = ents.iter().map(|(c, _)| c.game.deck.cards.len() as f64).sum::<f64>() / ents.len() as f64;
    let jok: f64 = ents.iter().map(|(c, _)| c.game.jokers.len() as f64).sum::<f64>() / ents.len() as f64;
    eprintln!(
        "per op, one thread, {} snapshots (mean deck {deck:.1} cards, {jok:.1} jokers): take {take_us:.1} us, \
         resampled restore {world_us:.1} us, new game (reset) {reset_us:.1} us; harness env step {step_us:.1} us \
         (incl. the test policy) [{sink}]",
        ents.len()
    );
}

// ---------------------------------------------------------------------------
// (f) threads
// ---------------------------------------------------------------------------

#[test]
fn reproducible_for_any_thread_count() {
    let n = 24;
    let stakes = [5, 6, 7, 8];
    let w = || Some(wall(0.5, 0.5, &[6, 7, 8], (3, 7), 256, true));
    let mut a = H::new(n, cfg(&stakes, w()), 1, 90_000, 0.5);
    let mut b = H::new(n, cfg(&stakes, w()), 5, 90_000, 0.5);
    for step in 0..3000 {
        assert_eq!(a.step(), b.step());
        for i in 0..n {
            assert!(a.rec(i) == b.rec(i) && a.row_hash(i) == b.row_hash(i), "step {step} lane {i}");
            assert_eq!(a.out.final_restart[i], b.out.final_restart[i]);
        }
        assert_eq!(a.wall().last_restored, b.wall().last_restored);
        assert_eq!(a.wall().last_taken, b.wall().last_taken);
    }
    assert!(a.wall().restored > 20, "restored {}", a.wall().restored);
}
