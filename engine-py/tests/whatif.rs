//! What-if lanes (`whatif.rs`, docs/SHOP_ORACLE.md):
//!
//! (a) restore is exact: snapshot, play k steps, restore -> the obs / mask row
//!     equals the snapshot's and replaying the same actions reproduces the
//!     original continuation bit for bit;
//! (b) a world is deterministic in (root, seed), and different seeds really
//!     re-sample (teeth);
//! (c) FAIRNESS: two variants of a root with different hidden state and the
//!     same public state (made by the re-sampling itself with two seeds, and by
//!     perturbing every hidden field directly) give bit-identical worlds for the
//!     same world seed and identical trajectories under the same actions for 60
//!     steps; shop / pack / blind-select / in-round / round-eval states, post-boss
//!     windows, face-down cards, stakes 1 and 8; with teeth (the same variants
//!     WITHOUT re-sampling do diverge);
//! (d) re-sampling never changes the root's v4 observation or masks;
//! (e) held lanes never auto-reset and every other lane behaves exactly as in a
//!     vec env without holds (rows, finished lists, seed streams).

use balatro_engine::content::{BLINDS, TAGS, VOUCHERS};
use balatro_engine::game::{BlindState, State};
use balatro_engine::rng::BalatroRng;
use balatro_engine::solver;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::packed::*;
use balatro_env::spec::{MAX_PACK, MAX_SHOP_CARDS};
use balatro_env::vecenv::{ActionsIn, OutBufs, VecCore};
use balatro_env::whatif::{self, Store};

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

const FACE_DOWN_BOSSES: [&str; 4] = ["bl_fish", "bl_house", "bl_mark", "bl_wheel"];

fn cfg_for(ep: u64) -> EnvConfig {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.deck = (ep % 15) as u8;
    cfg.stake = if (ep / 15) % 2 == 0 { 1 } else { 8 };
    cfg.unlock_mode = if ep % 3 == 0 { UnlockMode::Full } else { UnlockMode::Random };
    cfg.auto_order = ep % 2 == 0;
    cfg.max_steps = 2000;
    if ep % 4 == 1 {
        cfg.force_boss = Some(FACE_DOWN_BOSSES[(ep / 4) as usize % 4].to_string());
    }
    cfg
}

/// Encode an engine action as the array API's (type, sub, ptr, tgt, ntgt).
fn encode(core: &EnvCore, a: &Action) -> Option<(i64, i64, i64, [i64; 3], i64)> {
    balatro_env::vecenv::encode_row(core, a)
}

/// Progress-biased random legal action (encodable by the array API), plus the
/// "cheat" of the obs-v4 tests (lower the round score still needed, a public
/// quantity) so antes advance and post-boss windows are common.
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
    let legal: Vec<Action> = e.legal_actions().into_iter().filter(|a| encode(&e, a).is_some()).collect();
    if legal.is_empty() {
        return None;
    }
    let a = match state {
        State::SelectingHand if rng.unit() < 0.7 => {
            let (subset, _) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
            let a = Action::Play(subset);
            if e.validate(&a).is_ok() && encode(&e, &a).is_some() {
                a
            } else {
                legal[rng.below(legal.len())].clone()
            }
        }
        State::BlindSelect => {
            if rng.unit() < 0.15 && legal.contains(&Action::SkipBlind) {
                Action::SkipBlind
            } else {
                Action::SelectBlind
            }
        }
        State::RoundEval => Action::CashOut,
        _ => {
            let w = |a: &Action| -> f64 {
                match (state, a) {
                    (State::Shop, Action::EndShop) => 1.5,
                    (State::Shop, Action::Buy(_)) => 10.0,
                    (State::Shop, Action::OpenPack(_)) => 7.0,
                    (State::Shop, Action::Reroll) => 1.5,
                    (State::Shop, Action::BuyAndUse(_)) => 2.0,
                    (State::PackOpen, Action::PickPackCard(..)) => 5.0,
                    (State::PackOpen, Action::SkipPack) => 0.7,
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
    };
    Some(a)
}

/// Packed obs bits + masks of a core (what the agent sees).
fn view(e: &EnvCore) -> (Vec<u32>, Vec<i64>, balatro_env::core::Masks) {
    let mut f = vec![0f32; OBS_F];
    let mut i = vec![0i64; OBS_I];
    e.obs_into(&mut f, &mut i);
    (f.iter().map(|x| x.to_bits()).collect(), i, e.masks())
}

/// Full-state digest of a core: the Game (with its RNG replaced by a constant
/// so HashMap iteration order cannot matter) + the RNG's order-free digest +
/// the env-level fields that steer the future.
fn digest(e: &EnvCore) -> (String, u64, String, u32, u32, u64, u64, i32) {
    let mut g = e.game.clone();
    g.rng = BalatroRng::new("DIGEST00");
    (
        format!("{g:?}"),
        e.game.rng.digest(),
        e.seed.clone(),
        e.steps,
        e.joker_moves,
        e.order_sig,
        e.order_fp,
        e.order_ante,
    )
}

/// One step of a core with a given action; returns the step's outputs (bits).
fn step_bits(e: &mut EnvCore, a: &Action) -> (u64, bool, bool, bool) {
    let o = e.step(a).expect("legal action rejected");
    (o.reward.to_bits(), o.terminated, o.truncated, o.blind_cleared)
}

/// Play up to `n` steps on `worlds` in lock step with the SAME action sequence
/// (picked on worlds[0]); asserts they stay identical. Returns steps played.
fn lockstep(worlds: &mut [EnvCore], seed: u64, n: usize, what: &str) -> usize {
    let mut rng = Rng(seed);
    for k in 0..n {
        let v0 = view(&worlds[0]);
        for (j, w) in worlds.iter().enumerate().skip(1) {
            assert!(view(w) == v0, "{what}: world {j} differs from world 0 at step {k}");
        }
        // the cheat writes a public field; it is applied identically everywhere
        let s = rng.next();
        let acts: Vec<Option<Action>> = worlds.iter_mut().map(|w| policy(w, &mut Rng(s), 0.6)).collect();
        let Some(a) = acts[0].clone() else { return k };
        for (j, x) in acts.iter().enumerate() {
            assert_eq!(x.as_ref(), Some(&a), "{what}: world {j} picked another action at step {k}");
        }
        let s0 = step_bits(&mut worlds[0], &a);
        for (j, w) in worlds.iter_mut().enumerate().skip(1) {
            assert_eq!(step_bits(w, &a), s0, "{what}: world {j} step outputs differ at step {k}");
        }
        if worlds[0].done {
            return k + 1;
        }
    }
    n
}

/// Does continuing `a` and `b` with the same actions diverge within `n` steps?
fn diverges(a: &EnvCore, b: &EnvCore, seed: u64, n: usize) -> bool {
    let (mut a, mut b) = (a.clone(), b.clone());
    let mut rng = Rng(seed);
    for _ in 0..n {
        if view(&a) != view(&b) {
            return true;
        }
        let s = rng.next();
        let pa = policy(&mut a, &mut Rng(s), 0.6);
        let pb = policy(&mut b, &mut Rng(s), 0.6);
        if pa != pb {
            return true;
        }
        let Some(x) = pa else { return false };
        if step_bits(&mut a, &x) != step_bits(&mut b, &x) {
            return true;
        }
        if a.done {
            return false;
        }
    }
    false
}

fn joker_visible(e: &EnvCore, key: &str) -> bool {
    let g = &e.game;
    g.jokers.iter().enumerate().any(|(i, j)| g.joker_meta.get(i).map(|m| m.key == key).unwrap_or_else(|| j.kind.key() == key))
        || g.shop.as_ref().is_some_and(|s| s.jokers.iter().take(MAX_SHOP_CARDS).any(|c| c.center_key == key))
        || g.pack.as_ref().is_some_and(|p| p.cards.iter().take(MAX_PACK).any(|it| it.card.center_key == key))
}

/// A variant of `e` with every HIDDEN field changed directly (not through
/// `whatif::world`): draw order, face-down identities, the whole RNG state,
/// invisible round targets, the post-boss boss / tags, an unseen voucher, the
/// env seed string and tactician counter.
fn perturb(e: &EnvCore, rng: &mut Rng) -> EnvCore {
    use balatro_engine::card::Suit;
    let mut v = e.clone();
    let g = &mut v.game;
    // draw order: an independent Fisher-Yates
    let n = g.deck.cards.len();
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        g.deck.cards.swap(i, j);
    }
    // face-down identities: swap with random draw-pile cards
    let fd: Vec<usize> = (0..g.hand.len()).filter(|&i| g.hand[i].face_down).collect();
    for &i in &fd {
        if g.deck.cards.is_empty() {
            break;
        }
        let j = rng.below(g.deck.cards.len());
        let mut c = g.deck.cards[j];
        let mut h = g.hand[i];
        c.face_down = true;
        c.forced_selection = h.forced_selection;
        h.face_down = false;
        h.forced_selection = false;
        g.hand[i] = c;
        g.deck.cards[j] = h;
    }
    // RNG: different seed, different stream positions
    g.rng.reseed_for_determinization(rng.next());
    for k in 0..(rng.below(5)) {
        let _ = g.rng.random(&format!("burn{k}"));
        let _ = g.rng.random("boss");
    }
    let suits = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
    let vis = [joker_visible(&v, "j_idol"), joker_visible(&v, "j_mail"), joker_visible(&v, "j_ancient"), joker_visible(&v, "j_castle")];
    let g = &mut v.game;
    if !vis[0] {
        g.idol_card = Some((2 + rng.below(13) as i32, suits[rng.below(4)]));
    }
    if !vis[1] {
        g.mail_rank_id = Some(2 + rng.below(13) as i32);
    }
    if !vis[2] {
        g.ancient_suit = Some(suits[rng.below(4)]);
    }
    if !vis[3] {
        g.castle_suit = Some(suits[rng.below(4)]);
    }
    if v.next_ante_hidden() {
        let g = &mut v.game;
        let tags: Vec<&str> = TAGS.iter().map(|t| t.key).collect();
        g.tag_small = tags[rng.below(tags.len())].to_string();
        g.tag_big = tags[rng.below(tags.len())].to_string();
        if g.force_boss.is_none() {
            let bosses: Vec<&'static str> = BLINDS.iter().filter(|b| b.boss).map(|b| b.key).collect();
            let nb = bosses[rng.below(bosses.len())];
            if let Some(c) = g.item_ctx.bosses_used.get_mut(g.boss.as_str()) {
                *c -= 1;
            }
            *g.item_ctx.bosses_used.entry(nb).or_insert(0) += 1;
            g.boss = nb.to_string();
        }
    }
    if whatif::voucher_unseen(&v.game) {
        let g = &mut v.game;
        let free: Vec<&str> = VOUCHERS.iter().map(|x| x.key).filter(|k| !g.item_ctx.used_vouchers.contains(*k)).collect();
        g.voucher = free[rng.below(free.len())].to_string();
    }
    v.seed = seed_from_int(rng.next());
    v.tac_calls = rng.next() % 7;
    v
}

#[derive(Default, Debug)]
struct Cover {
    states: usize,
    by_state: [usize; 6],
    post_boss_shop: usize,
    post_boss_pack: usize,
    boss_eval: usize,
    unseen_voucher: usize,
    face_down: usize,
    stake8: usize,
    hidden_target: usize,
    full_60: usize,
    traj_steps: usize,
    teeth: usize,
    teeth_tried: usize,
    decks: [bool; 15],
}

fn state_ix(s: State) -> usize {
    match s {
        State::BlindSelect => 0,
        State::SelectingHand => 1,
        State::RoundEval => 2,
        State::Shop => 3,
        State::PackOpen => 4,
        _ => 5,
    }
}

// ---------------------------------------------------------------------------
// (c) + (d): fairness at the core level, many states
// ---------------------------------------------------------------------------

#[test]
fn fair_worlds_ignore_hidden_state_and_keep_the_observation() {
    let mut cov = Cover::default();
    let mut ep = 0u64;
    while cov.states < 1300 {
        let cfg = cfg_for(ep);
        let stake = cfg.stake;
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(70_000 + ep));
        let mut rng = Rng(ep ^ 0xFA1F_FA1F);
        for _ in 0..400 {
            if e.done {
                break;
            }
            // subsample: every state class, post-boss windows over-sampled
            let special = e.next_ante_hidden() || whatif::voucher_unseen(&e.game) || e.game.hand.iter().any(|c| c.face_down);
            if rng.below(if special { 2 } else { 9 }) == 0 {
                check_fair_state(&e, &mut rng, &mut cov, stake);
            }
            let Some(a) = policy(&mut e, &mut rng, 0.3) else { break };
            e.step(&a).expect("legal action rejected");
        }
        ep += 1;
        assert!(ep < 5000, "could not reach the state quota: {cov:?}");
    }
    eprintln!("fairness coverage: {cov:?}");
    assert!(cov.by_state[0] > 100 && cov.by_state[1] > 150 && cov.by_state[2] > 50, "{cov:?}");
    assert!(cov.by_state[3] > 150 && cov.by_state[4] > 50, "{cov:?}");
    assert!(cov.post_boss_shop > 40 && cov.post_boss_pack > 10 && cov.boss_eval > 15, "{cov:?}");
    assert!(cov.unseen_voucher > 40 && cov.face_down > 40 && cov.stake8 > 300, "{cov:?}");
    assert!(cov.hidden_target > 500, "{cov:?}");
    assert!(cov.decks.iter().all(|&d| d), "not all 15 decks: {cov:?}");
    // the comparisons are long: at least 60 steps in most states
    assert!(cov.full_60 * 10 >= cov.states * 8, "{cov:?}");
    // teeth: the same two variants WITHOUT re-sampling diverge
    assert!(cov.teeth * 4 >= cov.teeth_tried, "{cov:?}");
}

fn check_fair_state(e: &EnvCore, rng: &mut Rng, cov: &mut Cover, stake: u8) {
    let g = &e.game;
    cov.states += 1;
    cov.by_state[state_ix(g.state)] += 1;
    cov.post_boss_shop += (e.next_ante_hidden() && g.state == State::Shop) as usize;
    cov.post_boss_pack += (e.next_ante_hidden() && g.state == State::PackOpen) as usize;
    cov.boss_eval += (g.state == State::RoundEval && g.blind_states[2] == BlindState::Defeated) as usize;
    cov.unseen_voucher += whatif::voucher_unseen(g) as usize;
    cov.face_down += g.hand.iter().any(|c| c.face_down) as usize;
    cov.stake8 += (stake == 8) as usize;
    cov.decks[e.game.deck_id as usize] = true;
    cov.hidden_target += ["j_idol", "j_mail", "j_ancient", "j_castle"].iter().any(|k| !joker_visible(e, k)) as usize;

    let v0 = view(e);
    // variants: re-sampled with two seeds, and perturbed directly
    let a = whatif::world(e, rng.next());
    let b = whatif::world(e, rng.next());
    let c = perturb(e, rng);
    for (name, x) in [("A", &a), ("B", &b), ("perturbed", &c)] {
        assert!(view(x) == v0, "(d) variant {name} changed the observation: state {:?}", g.state);
    }
    // teeth: without re-sampling the variants' futures differ
    if cov.teeth_tried < 400 {
        cov.teeth_tried += 1;
        cov.teeth += diverges(&a, &c, rng.next(), 60) as usize;
    }
    let s = rng.next();
    let mut ws = vec![whatif::world(&a, s), whatif::world(&b, s), whatif::world(&c, s), whatif::world(e, s)];
    let d0 = digest(&ws[0]);
    for (j, w) in ws.iter().enumerate().skip(1) {
        assert!(digest(w) == d0, "(c) world {j} of the same seed differs in state: {:?}", g.state);
    }
    let n = lockstep(&mut ws, rng.next(), 60, "fairness");
    cov.traj_steps += n;
    cov.full_60 += (n == 60) as usize;
}

// ---------------------------------------------------------------------------
// vec-level harness
// ---------------------------------------------------------------------------

struct H {
    vc: VecCore,
    out: OutBufs,
    store: Store,
}

type Row = (Vec<u32>, Vec<i64>, Vec<u8>, Vec<i32>, u32, [u8; 5], [i32; 2]);

impl H {
    fn new(cfg: EnvConfig, seeds: &[String]) -> H {
        let n = seeds.len();
        let mut vc = VecCore::new(n, cfg, Some(2)).unwrap();
        let mut out = OutBufs::new(n);
        let p = out.ptrs();
        vc.reset_arrays(seeds, &p);
        H { vc, out, store: Store::default() }
    }

    /// Step with one action per lane (None = fallback row).
    fn step(&mut self, acts: &[Option<Action>]) -> usize {
        let n = self.vc.n();
        let (mut t, mut s, mut p, mut g, mut k) =
            (vec![-1i64; n], vec![-1i64; n], vec![-1i64; n], vec![-1i64; n * MAX_TGT], vec![0i64; n]);
        for (i, a) in acts.iter().enumerate() {
            if let Some(a) = a {
                let (tt, ss, pp, gg, kk) = encode(&self.vc.slots[i].core, a).unwrap();
                t[i] = tt;
                s[i] = ss;
                p[i] = pp;
                g[i * MAX_TGT..i * MAX_TGT + 3].copy_from_slice(&gg);
                k[i] = kk;
            }
        }
        let act = ActionsIn { a_type: &t, a_sub: &s, a_ptr: &p, a_tgt: &g, a_ntgt: &k };
        let ptrs = self.out.ptrs();
        self.vc.step_arrays(&act, &ptrs).expect("step_arrays")
    }

    fn row(&self, i: usize) -> Row {
        let o = &self.out;
        (
            o.obs_f[i * OBS_F..(i + 1) * OBS_F].iter().map(|x| x.to_bits()).collect(),
            o.obs_i[i * OBS_I..(i + 1) * OBS_I].to_vec(),
            o.mask_b[i * MASK_B..(i + 1) * MASK_B].to_vec(),
            o.mask_i[i * MASK_I..(i + 1) * MASK_I].to_vec(),
            o.reward[i].to_bits(),
            [o.terminated[i], o.truncated[i], o.blind_cleared[i], o.fallback[i], o.final_won[i]],
            [o.final_ante[i], o.final_rung[i]],
        )
    }

    /// obs + masks part of a row only.
    fn view(&self, i: usize) -> (Vec<u32>, Vec<i64>, Vec<u8>, Vec<i32>) {
        let r = self.row(i);
        (r.0, r.1, r.2, r.3)
    }

    fn restore(&mut self, lanes: &[usize], handles: &[u64], seeds: Option<&[u64]>) {
        let p = self.out.ptrs();
        self.store.restore(&mut self.vc, lanes, handles, seeds, Some(&p)).unwrap();
    }

    /// The policy (with its public "cheat") on lane `i` with draw seed `s`:
    /// the same seed on lanes with the same public state gives the same
    /// cheat and the same action.
    fn pick(&mut self, i: usize, s: u64) -> Option<Action> {
        policy(&mut self.vc.slots[i].core, &mut Rng(s), 0.5)
    }

    /// Give lane `i` a fresh game (a finished held lane stays frozen otherwise).
    fn restart(&mut self, i: usize, seed: u64) {
        let mut fresh = EnvCore::new(self.vc.slots[i].core.config.clone());
        fresh.reset(&seed_from_int(seed));
        let slot = &mut self.vc.slots[i];
        slot.core = fresh;
        slot.masks = slot.core.masks();
        slot.wi.done = None;
    }

    /// `pick` with seed `s` on every lane of `lanes`; asserts they agree.
    fn pick_same(&mut self, lanes: &[usize], s: u64) -> Option<Action> {
        let a = self.pick(lanes[0], s);
        for &l in &lanes[1..] {
            assert!(self.pick(l, s) == a, "lanes {lanes:?} picked different actions");
        }
        a
    }
}

/// Short assertion on rows (the default Debug of a row is ~10k numbers).
fn same<T: PartialEq>(a: &T, b: &T, what: impl FnOnce() -> String) {
    assert!(a == b, "{}", what());
}

// ---------------------------------------------------------------------------
// (a) exact restore
// ---------------------------------------------------------------------------

#[test]
fn restore_is_exact_and_replays_bit_for_bit() {
    let mut checked = 0usize;
    let mut long = 0usize;
    let mut by_state = [0usize; 6];
    for round in 0..6u64 {
        let cfg = cfg_for(round * 7 + 3);
        let seeds: Vec<String> = (0..6).map(|i| seed_from_int(9_000 + round * 100 + i)).collect();
        let mut h = H::new(cfg, &seeds);
        whatif::set_hold(&mut h.vc, &[0, 1, 2, 3, 4, 5], true).unwrap();
        let mut rng = Rng(round ^ 0xABCD);
        for _ in 0..80 {
            // advance all lanes a random number of steps (>= 1: rows stay current)
            for _ in 0..1 + rng.below(25) {
                let acts: Vec<Option<Action>> = (0..6).map(|i| h.pick(i, rng.next())).collect();
                h.step(&acts);
            }
            let lane = rng.below(6);
            if h.vc.slots[lane].wi.done.is_some() {
                h.restart(lane, rng.next());
                continue;
            }
            let before = h.view(lane);
            let st = h.vc.slots[lane].core.game.state;
            let hd = h.store.snapshot(&h.vc, lane).unwrap();
            // the continuation (lane `lane` draws from recorded seeds)
            let k = 1 + rng.below(40);
            let mut seeds_k = Vec::new();
            let mut acts_k = Vec::new();
            let mut rows = Vec::new();
            for _ in 0..k {
                let s = rng.next();
                let mut acts: Vec<Option<Action>> =
                    (0..6).map(|i| if i == lane { None } else { h.pick(i, rng.next()) }).collect();
                acts[lane] = h.pick(lane, s);
                h.step(&acts);
                rows.push(h.row(lane));
                seeds_k.push(s);
                acts_k.push(acts[lane].clone());
            }
            h.restore(&[lane], &[hd], None);
            same(&h.view(lane), &before, || "restored row differs from the snapshot's".into());
            let r0 = h.row(lane);
            assert_eq!((r0.4, r0.5[..4].to_vec()), (0f32.to_bits(), vec![0u8; 4]), "restore writes neutral outputs");
            for j in 0..k {
                let mut acts: Vec<Option<Action>> =
                    (0..6).map(|i| if i == lane { None } else { h.pick(i, rng.next()) }).collect();
                acts[lane] = h.pick(lane, seeds_k[j]);
                assert_eq!(acts[lane], acts_k[j], "replay picked another action at step {j}");
                h.step(&acts);
                same(&h.row(lane), &rows[j], || format!("replay differs at step {j} of {k}"));
            }
            h.store.free(&[hd]);
            checked += 1;
            long += (k >= 20) as usize;
            by_state[state_ix(st)] += 1;
        }
    }
    eprintln!("exact restore: {checked} snapshots ({long} with >= 20 replayed steps), by state {by_state:?}");
    assert!(checked >= 200 && long >= 60, "{checked} {long}");
    assert!(by_state[..5].iter().all(|&c| c > 3), "{by_state:?}");
}

// ---------------------------------------------------------------------------
// (b) determinism of a world in (root, seed); different seeds re-sample
// ---------------------------------------------------------------------------

#[test]
fn worlds_are_deterministic_and_seeds_matter() {
    let (mut pairs, mut deck_differs, mut traj_differs, mut multi) = (0usize, 0usize, 0usize, 0usize);
    for round in 0..8u64 {
        let cfg = cfg_for(round * 5 + 1);
        let seeds: Vec<String> = (0..4).map(|i| seed_from_int(31_000 + round * 10 + i)).collect();
        let mut h = H::new(cfg, &seeds);
        whatif::set_hold(&mut h.vc, &[0, 1, 2, 3], true).unwrap();
        let mut rng = Rng(round ^ 0x5EED);
        for _ in 0..25 {
            for _ in 0..1 + rng.below(30) {
                let a = h.pick(0, rng.next());
                h.step(&[a, None, None, None]);
            }
            if h.vc.slots[0].wi.done.is_some() {
                h.restart(0, rng.next());
                continue;
            }
            let hd = h.store.snapshot(&h.vc, 0).unwrap();
            let (s, t) = (rng.next(), rng.next());
            // lanes 1 and 2: same world; lane 3: another seed
            h.restore(&[1, 2, 3], &[hd, hd, hd], Some(&[s, s, t]));
            let snap = h.store.get(hd).unwrap();
            assert!(digest(&h.vc.slots[1].core) == digest(&whatif::world(&snap.core, s)));
            assert!(digest(&h.vc.slots[1].core) == digest(&h.vc.slots[2].core));
            same(&h.view(1), &h.view(0), || "(d) a world changed the observation".into());
            same(&h.view(3), &h.view(0), || "(d) a world changed the observation".into());
            pairs += 1;
            if h.vc.slots[0].core.game.deck.cards.len() > 1 {
                multi += 1;
                let d = |i: usize| h.vc.slots[i].core.game.deck.cards.iter().map(|c| c.sort_id).collect::<Vec<_>>();
                deck_differs += (d(1) != d(3)) as usize;
            }
            // same draws on lanes 1..3 for 80 steps
            let mut diverged = false;
            for _ in 0..80 {
                let s = rng.next();
                let a = h.pick_same(&[1, 2], s);
                let a3 = if diverged { None } else { h.pick(3, s) };
                diverged |= a3 != a;
                h.step(&[None, a.clone(), a, if diverged { None } else { a3 }]);
                same(&h.row(1), &h.row(2), || "same root + seed gave different trajectories".into());
                if !diverged && h.row(1) != h.row(3) {
                    diverged = true;
                }
                if h.vc.slots[1].wi.done.is_some() {
                    break;
                }
            }
            traj_differs += diverged as usize;
            // lane 0 continues from its snapshot (exact clone)
            h.restore(&[0], &[hd], None);
            h.store.free(&[hd]);
        }
    }
    eprintln!("determinism: {pairs} roots, deck order differs between seeds in {deck_differs}/{multi}, trajectories in {traj_differs}");
    assert!(pairs >= 100);
    assert!(deck_differs * 10 >= multi * 9, "{deck_differs}/{multi}");
    assert!(traj_differs * 2 >= pairs, "{traj_differs}/{pairs}");
}

// ---------------------------------------------------------------------------
// (c) fairness through the vec env's restore path
// ---------------------------------------------------------------------------

#[test]
fn vec_restore_of_variants_gives_identical_worlds() {
    let mut roots = 0usize;
    let mut full = 0usize;
    let mut post_boss = 0usize;
    let mut stake8 = 0usize;
    for round in 0..12u64 {
        let cfg = cfg_for(round * 3 + 2);
        let st8 = cfg.stake == 8;
        let seeds: Vec<String> = (0..4).map(|i| seed_from_int(52_000 + round * 10 + i)).collect();
        let mut h = H::new(cfg, &seeds);
        whatif::set_hold(&mut h.vc, &[0, 1, 2, 3], true).unwrap();
        let mut rng = Rng(round ^ 0xC0FFEE);
        for _ in 0..30 {
            for _ in 0..1 + rng.below(20) {
                let a = h.pick(0, rng.next());
                h.step(&[a, None, None, None]);
            }
            if h.vc.slots[0].wi.done.is_some() {
                h.restart(0, rng.next());
                continue;
            }
            post_boss += h.vc.slots[0].core.next_ante_hidden() as usize;
            let root = h.store.snapshot(&h.vc, 0).unwrap();
            // variants of the root in lanes 1 and 2 (re-sampled / perturbed),
            // snapshotted, then both (and the root) restored into world S
            h.restore(&[1], &[root], Some(&[rng.next()]));
            let pert = perturb(&h.vc.slots[0].core, &mut rng);
            h.vc.slots[2].core = pert;
            h.vc.slots[2].masks = h.vc.slots[2].core.masks();
            h.vc.slots[2].wi.done = None;
            let va = h.store.snapshot(&h.vc, 1).unwrap();
            let vb = h.store.snapshot(&h.vc, 2).unwrap();
            let s = rng.next();
            h.restore(&[1, 2, 3], &[va, vb, root], Some(&[s, s, s]));
            assert!(digest(&h.vc.slots[1].core) == digest(&h.vc.slots[2].core));
            assert!(digest(&h.vc.slots[1].core) == digest(&h.vc.slots[3].core));
            same(&h.view(1), &h.view(0), || "(d) the world changed the observation".into());
            let mut n = 0;
            for _ in 0..70 {
                let a = h.pick_same(&[1, 2, 3], rng.next());
                h.step(&[None, a.clone(), a.clone(), a]);
                same(&h.row(1), &h.row(2), || format!("variants diverged in the same world at step {n}"));
                same(&h.row(1), &h.row(3), || format!("variant and root diverged in the same world at step {n}"));
                n += 1;
                if h.vc.slots[1].wi.done.is_some() {
                    break;
                }
            }
            full += (n >= 60) as usize;
            roots += 1;
            stake8 += st8 as usize;
            h.store.free(&[va, vb]);
            h.restore(&[0], &[root], None);
            h.store.free(&[root]);
        }
    }
    eprintln!("vec fairness: {roots} roots ({post_boss} post-boss, {stake8} at stake 8), {full} compared for >= 60 steps");
    assert!(roots >= 150 && full * 10 >= roots * 5 && post_boss >= 5 && stake8 >= 40, "{roots} {full} {post_boss} {stake8}");
}

// ---------------------------------------------------------------------------
// (e) holds change nothing for the other lanes
// ---------------------------------------------------------------------------

#[test]
fn held_lanes_never_reset_and_other_lanes_are_unchanged() {
    for (variant, cfg) in [(0u64, cfg_for(4)), (1, cfg_for(19))] {
        let n = 8;
        let seeds: Vec<String> = (0..n).map(|i| seed_from_int(77_000 + variant * 50 + i as u64)).collect();
        let mut plain = H::new(cfg.clone(), &seeds);
        let mut held = H::new(cfg, &seeds);
        // a curriculum, so the per-step seed plan draws from two streams
        for h in [&mut plain, &mut held] {
            h.vc.curr_seeds = vec!["CURRAAAA".into(), "CURRBBBB".into(), "CURRCCCC".into()];
            h.vc.curr_prob = 0.3;
        }
        let hl = [1usize, 4, 6];
        whatif::set_hold(&mut held.vc, &hl, true).unwrap();
        let seed0: Vec<String> = hl.iter().map(|&l| held.vc.slots[l].core.seed.clone()).collect();
        let mut rng = Rng(variant ^ 0x4E1D);
        let mut ended = [false; 3];
        let mut resets_plain = 0usize;
        let mut frozen_steps = 0usize;
        for step in 0..4000 {
            let mut acts = Vec::new();
            let mut acts_h = Vec::new();
            for i in 0..n {
                let s = rng.next();
                acts.push(plain.pick(i, s));
                acts_h.push(if !hl.contains(&i) {
                    held.pick(i, s)
                } else if held.vc.slots[i].wi.done.is_some() {
                    None
                } else {
                    held.pick(i, rng.next())
                });
                if !hl.contains(&i) {
                    assert_eq!(acts_h[i], acts[i], "lane {i}: the two envs disagree before step {step}");
                }
            }
            let _ = plain.step(&acts);
            let d_held = held.step(&acts_h);
            let fin_p = plain.vc.finished();
            let fin_h = held.vc.finished();
            resets_plain += fin_p.len();
            assert!(fin_h.iter().all(|(i, _, _)| !hl.contains(i)), "a held lane auto-reset");
            let keep: Vec<_> = fin_p.iter().filter(|(i, _, _)| !hl.contains(i)).cloned().collect();
            assert_eq!(keep, fin_h, "finished lists of the other lanes differ at step {step}");
            for i in 0..n {
                if !hl.contains(&i) {
                    same(&plain.row(i), &held.row(i), || format!("lane {i} differs at step {step}"));
                }
            }
            let mut newly = 0;
            for (k, &l) in hl.iter().enumerate() {
                let s = &held.vc.slots[l];
                assert_eq!(s.core.seed, seed0[k], "held lane {l} was reset");
                if s.wi.done.is_some() {
                    let r = held.row(l);
                    assert!(r.5[0] == 1 || r.5[1] == 1, "held lane {l} does not report done");
                    if ended[k] {
                        assert_eq!(r.4, 0f32.to_bits(), "a frozen lane earns no reward");
                        frozen_steps += 1;
                    } else {
                        newly += 1;
                    }
                    ended[k] = true;
                }
            }
            assert_eq!(d_held, keep.len() + newly, "n_done counts at step {step}");
            if ended.iter().all(|&x| x) && step > 600 {
                break;
            }
        }
        assert!(ended.iter().all(|&x| x), "held lanes never ended: {ended:?}");
        assert!(resets_plain > 5 && frozen_steps > 50, "{resets_plain} {frozen_steps}");
        // a held, finished lane restored from a snapshot of another lane plays on
        let live = (0..n).find(|i| !hl.contains(i) && !held.vc.slots[*i].core.done).unwrap();
        let hd = held.store.snapshot(&held.vc, live).unwrap();
        held.restore(&[hl[0]], &[hd], None);
        assert!(held.vc.slots[hl[0]].wi.done.is_none());
        same(&held.view(hl[0]), &held.view(live), || "restored lane differs".into());
        assert!(whatif::held_done(&held.vc)[hl[1]]);
        assert!(held.store.snapshot(&held.vc, hl[1]).is_err(), "a finished lane cannot be snapshotted");
    }
}


/// Review 24.9 (training F6): at revision 5 the post-boss shop SHOWS the next boss, both skip tags and
/// the Orbital hands, so a fair world must keep them (they are public); at revision 4 they are hidden
/// and re-sampled as before.
#[test]
fn fair_worlds_keep_the_public_next_ante_at_revision_5() {
    let mut seen = 0usize;
    let mut ep = 0u64;
    while seen < 40 {
        let mut cfg = cfg_for(ep);
        cfg = cfg.with_obs_version(5);
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(91_000 + ep));
        let mut rng = Rng(ep ^ 0xBEEF_0005);
        for _ in 0..400 {
            if e.done {
                break;
            }
            if e.next_ante_hidden() && rng.below(2) == 0 {
                let w = whatif::world(&e, rng.next());
                assert!(view(&w) == view(&e), "the revision-5 observation of a post-boss world differs from the root");
                assert_eq!(w.game.boss, e.game.boss, "next boss");
                assert_eq!(w.game.tag_small, e.game.tag_small, "small tag");
                assert_eq!(w.game.tag_big, e.game.tag_big, "big tag");
                assert_eq!(w.game.orbital_choices_shown(), e.game.orbital_choices_shown(), "orbital hands");
                seen += 1;
            }
            let Some(a) = policy(&mut e, &mut rng, 0.3) else { break };
            e.step(&a).expect("legal action rejected");
        }
        ep += 1;
        assert!(ep < 2000, "too few post-boss states: {seen}");
    }
}
