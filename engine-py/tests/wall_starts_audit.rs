//! Independent audit of wall starts (docs/WALL_STARTS.md section 5), written by a reviewer who did
//! not build the feature:
//!
//! (a) `fair_world_future_is_independent_of_the_original`: for many ring snapshots (stakes 6 to 8,
//!     antes 4 to 7, the restore point of a wall start), the hidden future of 64 fair worlds of ONE
//!     snapshot is compared with the ORIGINAL game's continuation from the same point: the hand dealt
//!     by selecting the blind, the whole draw order, the next ante's boss, the next shop (joker row and
//!     packs) and the contents of the first pack. Without a leak the original matches a world no more
//!     often than two worlds match each other. The observation and the masks at the restore point
//!     are identical in every column. Every top-level `Game` field that no world ever changes is listed
//!     (each must be public information).
//! (b) `threads_1_and_6_agree_over_a_long_run` (ignored; long): the vector env with wall starts on, 1
//!     against 6 worker threads in lockstep, `WS_LONG_STEPS` vector steps (default 200,000): no panic,
//!     no deadlock, identical outputs, takes, restores and rows.

use balatro_engine::game::State;
use balatro_engine::item_gen::{get_new_boss, shop_open};
use balatro_engine::solver;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, Masks, UnlockMode};
use balatro_env::packed::*;
use balatro_env::vecenv::{encode_row, ActionsIn, OutBufs, VecCore};
use balatro_env::wallstart::{self, WallCfg};
use balatro_env::whatif;
use std::collections::{BTreeMap, HashSet};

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

/// Progress-biased random legal action with the what-if tests' "cheat" (the score still needed
/// is lowered, so antes advance). A function of the state and the rng only.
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

fn wall(prob: f64, take: f64, stakes: &[u8], antes: (i32, i32), cap: usize) -> WallCfg {
    WallCfg { prob, take, stakes: stakes.to_vec(), ante_lo: antes.0, ante_hi: antes.1, cap, resample: true, seed: 11 }
}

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

struct H {
    vc: VecCore,
    out: OutBufs,
    cheat: f64,
    t: u64,
}

impl H {
    fn new(n: usize, cfg: EnvConfig, threads: usize, seed0: u64, cheat: f64) -> H {
        let mut vc = VecCore::new(n, cfg, Some(threads)).unwrap();
        let mut out = OutBufs::new(n);
        let seeds: Vec<String> = (0..n as u64).map(|i| seed_from_int(seed0 + i)).collect();
        let p = out.ptrs();
        vc.reset_arrays(&seeds, &p);
        H { vc, out, cheat, t: seed0 }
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

    /// Cheap state key for the policy's rng (the full row hash would dominate a long run).
    fn state_key(&self, i: usize) -> u64 {
        let g = &self.vc.slots[i].core.game;
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        fnv(&mut h, i as u64);
        fnv(&mut h, self.t);
        fnv(&mut h, self.vc.slots[i].core.steps as u64);
        fnv(&mut h, g.ante as u64);
        fnv(&mut h, g.dollars.to_bits());
        fnv(&mut h, g.hand.len() as u64);
        for c in &g.hand {
            fnv(&mut h, c.sort_id);
        }
        h
    }

    /// One step; returns a digest of every per-env output of the step.
    fn step(&mut self) -> u64 {
        self.t += 1;
        let n = self.vc.n();
        let (mut t, mut s, mut p, mut g, mut k) =
            (vec![-1i64; n], vec![-1i64; n], vec![-1i64; n], vec![-1i64; n * MAX_TGT], vec![0i64; n]);
        for i in 0..n {
            let mut rng = Rng(self.state_key(i));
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
        let fin = self.vc.step_arrays(&act, &ptrs).unwrap_or_else(|e| panic!("step_arrays rejected an action: {e:?}"));
        let o = &self.out;
        let mut h = fin as u64;
        for i in 0..n {
            fnv(&mut h, o.reward[i].to_bits() as u64);
            fnv(&mut h, (o.terminated[i] as u64) | (o.truncated[i] as u64) << 8 | (o.blind_cleared[i] as u64) << 16);
            fnv(&mut h, o.final_ante[i] as u64 ^ (o.final_restart[i] as u64) << 20 ^ (o.final_stake[i] as u64) << 40);
            fnv(&mut h, o.final_goal_reached[i] as u64 ^ (o.final_won[i] as u64) << 1);
        }
        let w = self.vc.wall.as_ref().unwrap();
        for &(l, id) in w.last_taken.iter().chain(w.last_restored.iter()) {
            fnv(&mut h, l as u64);
            fnv(&mut h, id);
        }
        h
    }
}

// ---------------------------------------------------------------------------
// (a) the hidden future of a restore
// ---------------------------------------------------------------------------

/// What a player cannot know at the restore point and learns later, read from one state.
#[derive(Clone, PartialEq, Debug)]
struct Future {
    hand: Vec<u64>,        // sorted creation indices of the hand dealt by selecting the blind
    order: Vec<u64>,       // the whole draw pile after that deal, in draw order
    boss_next: String,     // the boss the next ante would draw now
    shop: Vec<String>,     // the next shop's joker row (keys + editions) as it would open now
    packs: Vec<String>,    // and its two packs
    pack_cards: String,    // the contents of its first pack (opened with money added)
}

fn future(core: &EnvCore) -> Future {
    let mut e = core.clone();
    assert!(wallstart::at_first_blind_select(&e));
    // the next shop, the next ante's boss and the first pack, drawn from the state's own RNG
    let g0 = &core.game;
    let (mut rng, mut ctx) = (g0.rng.clone(), g0.item_ctx.clone());
    let boss_next = get_new_boss(&mut rng, &mut ctx).to_string();
    let (mut rng, mut ctx) = (g0.rng.clone(), g0.item_ctx.clone());
    let shop = shop_open(&mut rng, &mut ctx, "");
    let shop_keys: Vec<String> = shop.jokers.iter().map(|c| format!("{}/{:?}", c.center_key, c.edition)).collect();
    let packs: Vec<String> = shop.boosters.iter().map(|c| c.center_key.clone()).collect();
    let mut gp = g0.clone();
    gp.rng = rng;
    gp.item_ctx = ctx;
    gp.shop = Some(shop);
    gp.state = State::Shop;
    gp.dollars += 1_000.0;
    let pack_cards = if gp.buy_pack(0) { format!("{:?}", gp.pack.as_ref().map(|p| &p.cards)) } else { String::new() };
    // the deal
    e.step(&Action::SelectBlind).unwrap();
    let mut hand: Vec<u64> = e.game.hand.iter().map(|c| c.sort_id).collect();
    hand.sort_unstable();
    let order: Vec<u64> = e.game.deck.cards.iter().map(|c| c.sort_id).collect();
    Future { hand, order, boss_next, shop: shop_keys, packs, pack_cards }
}

/// Top-level fields of a `{:#?}` dump of a struct: name -> text.
fn fields(dump: &str) -> BTreeMap<String, String> {
    let mut m: BTreeMap<String, String> = BTreeMap::new();
    let mut cur: Option<String> = None;
    for line in dump.lines() {
        let top = line.starts_with("    ") && !line.starts_with("     ");
        if top {
            if let Some((name, _)) = line[4..].split_once(':') {
                if name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    cur = Some(name.to_string());
                    m.insert(name.to_string(), String::new());
                }
            }
        }
        if let Some(c) = &cur {
            let s = m.get_mut(c).unwrap();
            s.push_str(line);
            s.push('\n');
        }
    }
    m
}

#[test]
fn fair_world_future_is_independent_of_the_original() {
    let stakes = [6, 7, 8];
    let mut h = H::new(48, cfg(&stakes, Some(wall(0.0, 1.0, &stakes, (4, 7), 100_000))), 4, 31_000, 0.5);
    while h.vc.wall.as_ref().unwrap().ring.len() < 400 {
        h.step();
    }
    let w = h.vc.wall.as_ref().unwrap();
    const K: usize = 64;
    let snaps: Vec<&wallstart::Entry> = w.ring.iter().take(400).collect();
    // matches of the original against each world, and of world k against world k+1
    let mut m_orig = [0usize; 6];
    let mut m_pair = [0usize; 6];
    let (mut ov_orig, mut ov_pair, mut pos_orig, mut pos_pair) = (0usize, 0usize, 0usize, 0usize);
    let mut n_cmp = 0usize;
    let mut changed: BTreeMap<String, usize> = BTreeMap::new();
    let mut field_names: Vec<String> = Vec::new();
    let mut by_ante = BTreeMap::new();
    for ent in &snaps {
        *by_ante.entry((ent.stake, ent.ante)).or_insert(0usize) += 1;
        let core = &ent.snap.core;
        let v0 = view_hash(core, &ent.snap.masks);
        let f0 = future(core);
        let d0 = fields(&format!("{:#?}", core.game));
        if field_names.is_empty() {
            field_names = d0.keys().cloned().collect();
        }
        let worlds: Vec<EnvCore> = (0..K as u64).map(|s| whatif::world(core, 0xABCD_0000 + s * 7919 + ent.id)).collect();
        let fut: Vec<Future> = worlds.iter().map(future).collect();
        let mut seen_changed: HashSet<String> = HashSet::new();
        for (k, wc) in worlds.iter().enumerate() {
            // everything the player sees is the snapshot's, in every column
            assert_eq!(view_hash(wc, &wc.masks()), v0, "snapshot {}: world {k} changes the view", ent.id);
            for (name, text) in fields(&format!("{:#?}", wc.game)) {
                if d0.get(&name) != Some(&text) {
                    seen_changed.insert(name);
                }
            }
            let (a, b) = (&fut[k], &fut[(k + 1) % K]);
            let eq = |x: &Future, y: &Future| {
                [x.hand == y.hand, x.order == y.order, x.boss_next == y.boss_next, x.shop == y.shop, x.packs == y.packs,
                 x.pack_cards == y.pack_cards]
            };
            for (j, v) in eq(a, &f0).iter().enumerate() {
                m_orig[j] += *v as usize;
            }
            for (j, v) in eq(a, b).iter().enumerate() {
                m_pair[j] += *v as usize;
            }
            let ov = |x: &[u64], y: &[u64]| x.iter().filter(|c| y.contains(c)).count();
            ov_orig += ov(&a.hand, &f0.hand);
            ov_pair += ov(&a.hand, &b.hand);
            let pos = |x: &[u64], y: &[u64]| x.iter().zip(y).filter(|(p, q)| p == q).count();
            pos_orig += pos(&a.order, &f0.order);
            pos_pair += pos(&a.order, &b.order);
            n_cmp += 1;
        }
        for name in seen_changed {
            *changed.entry(name).or_insert(0) += 1;
        }
    }
    let names = ["dealt hand", "draw order", "next boss", "shop joker row", "shop packs", "first pack contents"];
    eprintln!("{} snapshots x {K} worlds (stake, ante): {by_ante:?}", snaps.len());
    eprintln!("{:<22} {:>14} {:>14}", "observable", "orig = world", "world = world");
    for j in 0..6 {
        eprintln!("{:<22} {:>14} {:>14}", names[j], m_orig[j], m_pair[j]);
    }
    let nf = n_cmp as f64;
    eprintln!(
        "dealt-hand overlap (cards in common, mean): orig-world {:.3}, world-world {:.3}; draw-order positions in common: orig-world {:.3}, world-world {:.3}",
        ov_orig as f64 / nf, ov_pair as f64 / nf, pos_orig as f64 / nf, pos_pair as f64 / nf
    );
    eprintln!("Game fields redrawn in >= 1 world (snapshots): {changed:?}");
    let kept: Vec<&String> = field_names.iter().filter(|f| !changed.contains_key(*f)).collect();
    eprintln!("Game fields never redrawn (must all be public at a first blind select): {kept:?}");
    // Without a leak orig = world is as frequent as world = world (binomial noise allowed for).
    for j in 0..6 {
        let (a, b) = (m_orig[j] as f64, m_pair[j] as f64);
        let slack = 4.0 * (b.max(1.0)).sqrt() + 3.0;
        assert!(a <= b + slack, "{}: the original's future is singled out ({a} against {b})", names[j]);
    }
    assert!((ov_orig as f64) <= ov_pair as f64 * 1.05 + 40.0, "dealt hands overlap the original's more than each other");
    assert!((pos_orig as f64) <= pos_pair as f64 * 1.10 + 40.0, "draw order follows the original's");
    // the hidden parts really are redrawn
    for f in ["rng", "deck"] {
        assert_eq!(changed.get(f).copied(), Some(snaps.len()), "field {f} not redrawn in every snapshot");
    }
    // and nothing outside this list of public fields is kept
    let hidden_if_kept = ["rng", "deck", "idol_card", "mail_rank_id", "ancient_suit", "castle_suit"];
    for f in kept {
        assert!(!hidden_if_kept.contains(&f.as_str()), "hidden field {f} is carried over unchanged");
    }
}

// ---------------------------------------------------------------------------
// (b) threads
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn threads_1_and_6_agree_over_a_long_run() {
    let steps: usize = std::env::var("WS_LONG_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let n = 16;
    let stakes = [5, 6, 7, 8];
    let mut c = cfg(&stakes, Some(wall(0.3, 0.5, &[6, 7, 8], (3, 7), 512)));
    c.reward.blind_base = 0.0;
    c.reward.boss_extra = 0.0;
    c.reward.loss_frac_scale = 0.0;
    c.reward.win_bonus = 1.0;
    c.reward.post_goal_ante = 0.25;
    c.endless = true;
    let mut a = H::new(n, c.clone(), 1, 500_000, 0.5);
    let mut b = H::new(n, c, 6, 500_000, 0.5);
    let t0 = std::time::Instant::now();
    let (mut ends, mut restart_ends, mut chained) = (0usize, 0usize, 0usize);
    for step in 0..steps {
        let (da, db) = (a.step(), b.step());
        assert_eq!(da, db, "step {step}: the outputs of 1 and 6 threads differ");
        for i in 0..n {
            if a.out.terminated[i] != 0 || a.out.truncated[i] != 0 {
                ends += 1;
                let r = a.out.final_restart[i] > 0;
                restart_ends += r as usize;
                // a restart that ends and is followed by another restart in the same lane
                let now = a.vc.slots[i].ws.origin > 0;
                chained += (r && now) as usize;
            }
        }
        if step % 5_000 == 4_999 || step + 1 == steps {
            for i in 0..n {
                assert_eq!(a.row_hash(i), b.row_hash(i), "step {step} lane {i}: rows differ");
            }
            let (wa, wb) = (a.vc.wall.as_ref().unwrap(), b.vc.wall.as_ref().unwrap());
            assert_eq!((wa.taken, wa.restored, wa.ring.len()), (wb.taken, wb.restored, wb.ring.len()));
            let ia: Vec<u64> = wa.ring.iter().map(|e| e.id).collect();
            let ib: Vec<u64> = wb.ring.iter().map(|e| e.id).collect();
            assert_eq!(ia, ib);
        }
        if step % 50_000 == 49_999 {
            let w = a.vc.wall.as_ref().unwrap();
            eprintln!(
                "step {}: {:.0}s, episode ends {ends} (restarts {restart_ends}, restart after restart {chained}), taken {} restored {} ring {}",
                step + 1, t0.elapsed().as_secs_f64(), w.taken, w.restored, w.ring.len()
            );
        }
    }
    let w = a.vc.wall.as_ref().unwrap();
    eprintln!(
        "{steps} vector steps x {n} lanes, 1 vs 6 threads identical: {:.0}s; episode ends {ends}, restarts {restart_ends}, restart after restart {chained}; taken {} restored {} ring {}/512",
        t0.elapsed().as_secs_f64(), w.taken, w.restored, w.ring.len()
    );
    assert!(w.restored > 1000 && w.taken > 512, "too few restores / takes for the check to mean much");
}
