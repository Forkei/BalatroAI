//! Build goals (`build.rs`, docs/BUILD_GOALS.md):
//!
//! (a) the mask against brute force: in thousands of hand-selection states (random games over
//!     every boss of interest, random hand-detection jokers, rewritten hands with Wild / Stone /
//!     face-down cards and repeated ranks), every window subset the play mask allows is exactly a
//!     legal play that the exact preview AND `Game::play` on a clone score as the goal's hand type
//!     without a boss rejection and without a face-down card; the three mask cases and the
//!     validator agree;
//! (b) The Eye and The Mouth suspend the goal (and a disabled one does not);
//! (c) no deadlock: long random-policy runs of the packed vector env under every goal (and a
//!     switching mix) never leave a lane without a legal action, never reject an action, and the
//!     type mask and the subset mask agree;
//! (d) sampling: reproducible for any thread count, independent of the stake draw, the episode's
//!     start (stake, deck, unlocks, the whole game) untouched by the keys;
//! (e) the goal changes only at the first Blind Select of an ante >= 2;
//! (f) keys absent: the new mask field is all ones, the new obs field and outputs all zero; the
//!     goal `none` gives the same rows as no key.

use balatro_engine::card::{Enhancement, Suit};
use balatro_engine::game::State;
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_engine::preview::{PreviewMode, SUBSETS};
use balatro_engine::solver;
use balatro_env::build::{self, BuildCfg, BM_FREE, BM_NO_PLAY, BM_ONLY};
use balatro_env::core::{mix_choice, seed_from_int, Action, EnvConfig, EnvCore, Masks, UnlockMode, MIX_SALT_STAKE};
use balatro_env::packed::*;
use balatro_env::spec::*;
use balatro_env::vecenv::{encode_row, ActionsIn, OutBufs, VecCore};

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

/// Progress-biased random legal action (array-encodable); lowers the score still needed now and
/// then (`cheat`) so that games reach later antes.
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
        State::SelectingHand if rng.unit() < 0.6 => {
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

fn fixed(code: u8) -> Option<BuildCfg> {
    Some(BuildCfg { fixed: code, mix: None, switch: 0.0 })
}

fn all_goals_mix(switch: f64) -> Option<BuildCfg> {
    Some(BuildCfg { fixed: 0, mix: Some((0..13u8).map(|c| (c, 1.0)).collect()), switch })
}

/// Revision 5, engine joker order, every stake, random unlocks.
fn cfg(build: Option<BuildCfg>) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(5);
    c.stake_mix = Some([1.0; 8]);
    c.unlock_mode = UnlockMode::Random;
    c.auto_order = true;
    c.max_steps = 3000;
    c.build = build;
    c
}

fn boss_active(e: &EnvCore, names: &[&str]) -> bool {
    e.game
        .blind
        .as_ref()
        .and_then(|b| b.boss.as_ref())
        .is_some_and(|b| !b.disabled && names.contains(&b.name))
}

/// The masks of `e` with the build part switched off (what the env shows without a goal).
fn base_masks(e: &EnvCore) -> Masks {
    let mut b = e.clone();
    b.config.build = None;
    b.masks()
}

/// Brute force of the build mask: (mode, allowed per window subset), from the base masks, the
/// exact preview of every legal window subset and, for `play_all` (else a sample), the real play
/// on a clone of the game. Asserts that the preview and the game agree on the subsets played.
fn brute(e: &EnvCore, rng: &mut Rng, play_all: bool, played: &mut u64) -> (u8, Vec<bool>) {
    let mut allowed = vec![false; N_SUB];
    let Some(z) = build::build_hand(e.bs.cur) else { return (BM_FREE, vec![true; N_SUB]) };
    if e.game.state != State::SelectingHand || boss_active(e, &["The Eye", "The Mouth"]) {
        return (BM_FREE, vec![true; N_SUB]);
    }
    let bm = base_masks(e);
    let perm = e.hand_perm();
    let hand_n = e.game.hand.len().min(e.hand_cap());
    let mut any = false;
    if bm.action_type[A_PLAY] {
        for (r, s) in SUBSETS.iter().enumerate() {
            let slots = s.to_vec();
            if slots.iter().any(|&k| k >= hand_n.min(HAND_WINDOW)) {
                continue;
            }
            let real = perm.real_sorted(&slots);
            if e.validate_with(&Action::Play(real.clone()), &bm).is_err() {
                continue;
            }
            let p = e.game.preview_play(&real, PreviewMode::LuckFree);
            assert!(p.valid, "a legal play previews as invalid");
            let fits = !p.played_face_down && p.hand == z && !p.debuffed_hand;
            if play_all || fits || rng.unit() < 0.05 {
                let mut g = e.game.clone();
                let res = g.play(real.clone());
                let hidden = real.iter().any(|&i| e.game.hand[i].face_down);
                assert_eq!(hidden, p.played_face_down);
                assert_eq!(res.hand, p.hand, "preview and Game::play disagree on the hand type");
                assert_eq!(res.debuffed_hand, p.debuffed_hand, "preview and Game::play disagree on the rejection");
                *played += 1;
            }
            allowed[r] = fits;
            any |= fits;
        }
    }
    let mode = if any {
        BM_ONLY
    } else if bm.action_type[A_DISCARD] {
        BM_NO_PLAY
    } else {
        BM_FREE
    };
    if mode == BM_FREE {
        allowed = vec![true; N_SUB];
    }
    (mode, allowed)
}

const DETECT_JOKERS: [&str; 5] = ["j_four_fingers", "j_shortcut", "j_smeared", "j_splash", "j_pareidolia"];

/// A clone of `e` with a rewritten hand (few ranks and suits, Wild / Stone cards, face-down
/// cards) and a random set of the hand-detection jokers.
fn mutate(e: &EnvCore, rng: &mut Rng) -> EnvCore {
    let mut c = e.clone();
    let ranks: Vec<i32> = (0..1 + rng.below(4)).map(|_| 2 + rng.below(13) as i32).collect();
    let suits = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
    let n_suits = 1 + rng.below(4);
    let straight_base = 2 + rng.below(9) as i32;
    let style = rng.below(3);
    for (k, card) in c.game.hand.iter_mut().enumerate() {
        card.id = match style {
            0 => ranks[rng.below(ranks.len())],
            1 => straight_base + (k as i32 % 5) + if rng.unit() < 0.2 { 1 } else { 0 },
            _ => 2 + rng.below(13) as i32,
        }
        .clamp(2, 14);
        card.suit = suits[rng.below(n_suits)];
        card.enhancement = match rng.below(12) {
            0 => Enhancement::Wild,
            1 => Enhancement::Stone,
            _ => card.enhancement,
        };
        if rng.unit() < 0.06 {
            card.face_down = true;
        }
    }
    let jokers: Vec<String> = DETECT_JOKERS.iter().filter(|_| rng.unit() < 0.35).map(|s| s.to_string()).collect();
    if !jokers.is_empty() {
        let mut keep: Vec<String> = c.game.jokers.iter().map(|j| j.kind.key().to_string()).collect();
        keep.truncate(2);
        keep.extend(jokers);
        c.set_jokers(&keep).unwrap();
    }
    c
}

/// Compare the env's masks of `e` with the brute force; check the validator. Returns the mode.
fn check_state(e: &EnvCore, rng: &mut Rng, play_all: bool, played: &mut u64) -> u8 {
    let m = e.masks();
    let (mode, allowed) = brute(e, rng, play_all, played);
    assert_eq!(m.build.mode, mode, "mode (goal {})", build::build_name(e.bs.cur));
    let mut row = vec![0u8; N_SUB];
    m.build.write_into(&mut row);
    for r in 0..N_SUB {
        assert_eq!(row[r] == 1, allowed[r], "subset {r} {:?} (goal {})", SUBSETS[r].to_vec(), build::build_name(e.bs.cur));
    }
    // everything else is the base mask; A_PLAY is off exactly in the no-play case
    let mut base = base_masks(e);
    if mode == BM_NO_PLAY {
        assert!(base.action_type[A_DISCARD] && m.action_type[A_DISCARD]);
        base.action_type[A_PLAY] = false;
    }
    base.build = m.build;
    assert_eq!(m, base, "only the build part and A_PLAY may differ from the base masks");
    // the validator: every allowed subset passes; a sample of the others fails (ONLY / NO_PLAY)
    let perm = e.hand_perm();
    let hand_n = e.game.hand.len().min(e.hand_cap());
    let bm = base_masks(e);
    for (r, s) in SUBSETS.iter().enumerate() {
        let slots = s.to_vec();
        if slots.iter().any(|&k| k >= hand_n.min(HAND_WINDOW)) {
            continue;
        }
        if !(allowed[r] || rng.unit() < 0.1) {
            continue;
        }
        let a = Action::Play(perm.real_sorted(&slots));
        let base_ok = bm.action_type[A_PLAY] && e.validate_with(&a, &bm).is_ok();
        let ok = e.validate_with(&a, &m).is_ok();
        let expect = base_ok && (mode == BM_FREE || allowed[r]) && m.action_type[A_PLAY];
        assert_eq!(ok, expect, "validator on {:?} (mode {mode})", SUBSETS[r].to_vec());
    }
    // the env's own legal-action list holds exactly the allowed plays in BM_ONLY mode
    if mode == BM_ONLY {
        let plays = e.legal_actions().into_iter().filter(|a| matches!(a, Action::Play(_))).count();
        assert_eq!(plays, allowed.iter().filter(|&&b| b).count());
        assert!(plays > 0);
    }
    mode
}

// ---------------------------------------------------------------------------
// (a) the mask against brute force
// ---------------------------------------------------------------------------

const BOSSES: [Option<&str>; 14] = [
    None,
    Some("bl_psychic"),
    Some("bl_house"),
    Some("bl_wheel"),
    Some("bl_mark"),
    Some("bl_fish"),
    Some("bl_plant"),
    Some("bl_final_bell"),
    Some("bl_water"),
    Some("bl_needle"),
    Some("bl_hook"),
    Some("bl_final_leaf"),
    Some("bl_arm"),
    Some("bl_ox"),
];

#[test]
fn mask_matches_brute_force_over_goals_bosses_and_jokers() {
    let mut rng = Rng(0xB01D_0001);
    let mut modes = [[0u32; 3]; 13];
    let mut states = 0u32;
    let mut played = 0u64;
    let mut by_boss = std::collections::BTreeMap::<String, u32>::new();
    for (bi, boss) in BOSSES.iter().enumerate() {
        for goal in 1..=12u8 {
            let mut c = cfg(fixed(goal));
            c.force_boss = boss.map(|s| s.to_string());
            let mut e = EnvCore::new(c);
            e.reset(&seed_from_int(9_000 + 100 * bi as u64 + goal as u64));
            let mut steps = 0;
            let mut checked = 0;
            while steps < 400 && checked < 25 {
                if e.done {
                    e.reset(&seed_from_int(rng.next() % 1_000_000));
                }
                if e.game.state == State::SelectingHand {
                    let play_all = checked % 5 == 0;
                    let mode = check_state(&e, &mut rng, play_all, &mut played);
                    modes[goal as usize][mode as usize] += 1;
                    let mc = mutate(&e, &mut rng);
                    let mode2 = check_state(&mc, &mut rng, play_all, &mut played);
                    modes[goal as usize][mode2 as usize] += 1;
                    states += 2;
                    checked += 1;
                    if let Some(b) = e.game.blind.as_ref().and_then(|b| b.boss.as_ref()) {
                        *by_boss.entry(b.name.to_string()).or_default() += 2;
                    }
                }
                let Some(a) = policy(&mut e, &mut rng, 0.3) else { break };
                e.step(&a).unwrap_or_else(|err| panic!("rejected {a:?}: {err}"));
                steps += 1;
            }
        }
    }
    eprintln!("states {states}, real plays on clones {played}");
    for (g, m) in modes.iter().enumerate().skip(1) {
        eprintln!("  {:16} only {:5} no-play {:5} free {:5}", build::build_name(g as u8), m[1], m[2], m[0]);
    }
    eprintln!("  states with a boss: {by_boss:?}");
    assert!(states > 5_000, "{states}");
    // every goal saw the restricted case; the frequent types saw all three
    for g in 1..=12 {
        assert!(modes[g][BM_NO_PLAY as usize] > 0, "goal {g} never in the no-play case");
    }
    for g in [7usize, 8, 9, 10, 11] {
        assert!(modes[g][BM_ONLY as usize] > 0 && modes[g][BM_FREE as usize] > 0, "goal {g}: {:?}", modes[g]);
    }
    for b in ["The Psychic", "The House", "The Wheel", "The Mark", "Cerulean Bell", "The Water", "The Needle"] {
        assert!(by_boss.get(b).copied().unwrap_or(0) > 20, "boss {b} barely covered: {by_boss:?}");
    }
}

// ---------------------------------------------------------------------------
// (b) suspended bosses
// ---------------------------------------------------------------------------

#[test]
fn the_eye_and_the_mouth_suspend_the_goal_unless_disabled() {
    let mut rng = Rng(0xB01D_0002);
    let mut seen = [0u32; 2];
    let mut disabled_checks = 0u32;
    let mut played = 0u64;
    for (bi, boss) in ["bl_eye", "bl_mouth"].iter().enumerate() {
        for goal in 1..=12u8 {
            let mut c = cfg(fixed(goal));
            c.force_boss = Some(boss.to_string());
            let mut e = EnvCore::new(c);
            e.reset(&seed_from_int(77_000 + 50 * bi as u64 + goal as u64));
            for _ in 0..400 {
                if e.done {
                    e.reset(&seed_from_int(rng.next() % 1_000_000));
                }
                if e.game.state == State::SelectingHand {
                    let on_boss = e.game.blind.as_ref().and_then(|b| b.boss.as_ref()).is_some();
                    let m = e.masks();
                    if on_boss {
                        assert!(e.build_suspended());
                        assert_eq!(m.build.mode, BM_FREE);
                        assert_eq!(m, base_masks(&e), "a suspended goal changes nothing");
                        seen[bi] += 1;
                        // the same state with the boss disabled: the goal applies again
                        let mut d = e.clone();
                        d.game.blind.as_mut().unwrap().boss.as_mut().unwrap().disabled = true;
                        assert!(!d.build_suspended());
                        check_state(&d, &mut rng, false, &mut played);
                        disabled_checks += 1;
                    } else {
                        check_state(&e, &mut rng, false, &mut played);
                    }
                }
                let Some(a) = policy(&mut e, &mut rng, 0.3) else { break };
                e.step(&a).unwrap();
            }
        }
    }
    eprintln!("Eye states {}, Mouth states {}, disabled re-checks {disabled_checks}", seen[0], seen[1]);
    assert!(seen[0] > 50 && seen[1] > 50, "{seen:?}");
}

// ---------------------------------------------------------------------------
// (c) no deadlock, packed vector env
// ---------------------------------------------------------------------------

struct H {
    vc: VecCore,
    out: OutBufs,
    salt: u64,
}

impl H {
    fn new(n: usize, c: EnvConfig, threads: usize, seed0: u64) -> H {
        let mut vc = VecCore::new(n, c, Some(threads)).unwrap();
        let mut out = OutBufs::new(n);
        let seeds: Vec<String> = (0..n as u64).map(|i| seed_from_int(seed0 + i)).collect();
        let p = out.ptrs();
        vc.reset_arrays(&seeds, &p);
        H { vc, out, salt: seed0 }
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

    fn outputs(&self, i: usize) -> Vec<u64> {
        let o = &self.out;
        let mut v = vec![
            o.reward[i].to_bits() as u64,
            o.terminated[i] as u64,
            o.truncated[i] as u64,
            o.blind_cleared[i] as u64,
            o.fallback[i] as u64,
            o.final_ante[i] as u64,
            o.final_won[i] as u64,
            o.final_goal[i] as u64,
            o.final_goal_reached[i] as u64,
            o.final_stake[i] as u64,
        ];
        v.extend(o.final_build.iter().map(|b| b[i] as u64));
        v.push(o.build_point[i] as u64);
        v
    }

    fn step(&mut self, cheat: f64) -> usize {
        let n = self.vc.n();
        let (mut t, mut s, mut p, mut g, mut k) =
            (vec![-1i64; n], vec![-1i64; n], vec![-1i64; n], vec![-1i64; n * MAX_TGT], vec![0i64; n]);
        for i in 0..n {
            let mut rng = Rng(self.row_hash(i) ^ self.salt);
            let core = &mut self.vc.slots[i].core;
            if let Some(a) = policy(core, &mut rng, cheat) {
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
}

/// The policy's subset predicate (`policy._subset_masks`) on a packed mask row, ANDed with
/// `play_sub_mask`: the play subsets the net may pick.
fn policy_play_subsets(mb: &[u8], mi: &[i32]) -> usize {
    let f = |name: &str| MASK_B_FIELDS.iter().find(|x| x.name == name).unwrap();
    let card = &mb[f("card_mask").offset..f("card_mask").offset + HAND_WINDOW];
    let forced_base = &mb[f("card_forced_mask").offset..f("card_forced_mask").offset + MAX_HAND];
    let x5 = f("mask_x5").offset;
    let forced_x = &mb[x5 + MX5_FORCED..x5 + MX5_FORCED + HAND_X5];
    let ps = &mb[f("play_sub_mask").offset..f("play_sub_mask").offset + N_SUB];
    if forced_base[HAND_WINDOW..].iter().chain(forced_x).any(|&b| b != 0) {
        return 0;
    }
    let (lo, hi) = (mi[0], mi[1]);
    let mut n = 0;
    for (r, s) in SUBSETS.iter().enumerate() {
        let sl = s.to_vec();
        let len = sl.len() as i32;
        if len < lo || len > hi || ps[r] == 0 {
            continue;
        }
        if sl.iter().any(|&k| card[k] == 0) {
            continue;
        }
        if (0..HAND_WINDOW).any(|k| forced_base[k] != 0 && !sl.contains(&k)) {
            continue;
        }
        n += 1;
    }
    n
}

#[test]
fn no_deadlock_under_every_goal_long_random_runs() {
    let at = MASK_B_FIELDS[0].offset;
    let mut summary = Vec::new();
    for goal in 0..=13u8 {
        // 0..=12 fixed goals, 13 = the switching mix over all goals
        let b = if goal == 13 { all_goals_mix(0.5) } else { fixed(goal) };
        let mut c = cfg(b);
        c.max_steps = 1_000_000; // any truncation would be the stall guard (no legal action)
        c.endless = true;
        let n = 16;
        let mut h = H::new(n, c, 4, 500_000 + 1000 * goal as u64);
        let (mut ends, mut plays, mut gplays, mut hand_rows, mut no_play_rows) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for _ in 0..2_500 {
            h.step(0.25);
            for i in 0..n {
                assert_eq!(h.out.truncated[i], 0, "goal {goal}: a lane was truncated (no legal action)");
                if h.out.terminated[i] != 0 {
                    ends += 1;
                    plays += h.out.final_build[3][i] as u64;
                    gplays += h.out.final_build[4][i] as u64;
                }
                let mb = &h.out.mask_b[i * MASK_B..(i + 1) * MASK_B];
                let mi = &h.out.mask_i[i * MASK_I..(i + 1) * MASK_I];
                assert!(mb[at..at + N_ACTION_TYPES].iter().any(|&x| x != 0), "goal {goal}: empty type mask");
                let slot = &h.vc.slots[i];
                assert!(!slot.core.legal_actions_upto(1).is_empty());
                if slot.core.game.state == State::SelectingHand {
                    hand_rows += 1;
                    let k = policy_play_subsets(mb, mi);
                    if mb[at + A_PLAY] != 0 {
                        assert!(k > 0, "goal {goal}: play legal in the type mask but no subset allowed");
                    } else {
                        no_play_rows += 1;
                        assert!(mb[at + A_DISCARD] != 0, "goal {goal}: neither play nor discard");
                    }
                }
            }
        }
        summary.push(format!(
            "{}: ends {ends}, plays {plays} of which goal {gplays}, hand rows {hand_rows}, no-play rows {no_play_rows}",
            if goal == 13 { "mix+switch" } else { build::build_name(goal) }
        ));
        assert!(ends > 10, "goal {goal}: only {ends} episodes ended");
    }
    for s in summary {
        eprintln!("{s}");
    }
}

// ---------------------------------------------------------------------------
// (d) sampling
// ---------------------------------------------------------------------------

#[test]
fn reproducible_for_any_thread_count() {
    let c = cfg(all_goals_mix(0.5));
    let n = 24;
    let mut a = H::new(n, c.clone(), 1, 4242);
    let mut b = H::new(n, c, 5, 4242);
    let mut ends = 0;
    let mut switches = 0;
    for step in 0..1_500 {
        a.step(0.3);
        b.step(0.3);
        for i in 0..n {
            assert_eq!(a.row_hash(i), b.row_hash(i), "step {step} lane {i}: rows differ");
            assert_eq!(a.outputs(i), b.outputs(i), "step {step} lane {i}: outputs differ");
            if a.out.terminated[i] != 0 || a.out.truncated[i] != 0 {
                ends += 1;
                switches += a.out.final_build[2][i];
            }
        }
    }
    eprintln!("1 vs 5 threads: identical over 1,500 steps x {n} lanes, {ends} episode ends, {switches} goal changes");
    assert!(ends > 20 && switches > 5);
}

#[test]
fn goal_draw_is_independent_of_the_stake_draw_and_follows_the_weights() {
    let weights: Vec<(u8, f64)> = vec![(0, 5.0), (7, 1.0), (8, 1.0), (10, 1.0), (11, 1.0), (12, 1.0)];
    let bc = BuildCfg { fixed: 0, mix: Some(weights.clone()), switch: 0.0 };
    let sw = [0.15, 0.05, 0.1, 0.15, 0.1, 0.1, 0.1, 0.25];
    let n = 60_000usize;
    let k = weights.len();
    let mut table = vec![[0f64; 8]; k];
    for s in 0..n {
        let seed = seed_from_int(s as u64);
        let g = build::draw_start(&bc, &seed);
        let gi = weights.iter().position(|w| w.0 == g).unwrap();
        let st = mix_choice(&seed, MIX_SALT_STAKE, &sw);
        table[gi][st] += 1.0;
    }
    let rows: Vec<f64> = table.iter().map(|r| r.iter().sum()).collect();
    let cols: Vec<f64> = (0..8).map(|j| table.iter().map(|r| r[j]).sum()).collect();
    let mut chi = 0.0;
    for i in 0..k {
        for j in 0..8 {
            let e = rows[i] * cols[j] / n as f64;
            chi += (table[i][j] - e).powi(2) / e;
        }
    }
    // df = 5 * 7 = 35; 1% critical value 57.3
    let tot: f64 = weights.iter().map(|w| w.1).sum();
    let mut chi_w = 0.0;
    for (i, w) in weights.iter().enumerate() {
        let e = n as f64 * w.1 / tot;
        chi_w += (rows[i] - e).powi(2) / e;
    }
    eprintln!("independence chi2 {chi:.1} (df 35, 1% crit 57.3); weights chi2 {chi_w:.1} (df 5, 1% crit 15.1)");
    eprintln!("goal shares: {:?}", rows.iter().map(|r| r / n as f64).collect::<Vec<_>>());
    assert!(chi < 57.3, "{chi}");
    assert!(chi_w < 15.1, "{chi_w}");
    // the switch coin: P(switch) = p per ante, independent across antes
    let sc = BuildCfg { fixed: 0, mix: Some(weights), switch: 0.15 };
    let mut hits = [0u32; 8];
    let mut both = 0u32;
    for s in 0..n {
        let seed = seed_from_int(s as u64);
        let a: Vec<bool> = (2..=9).map(|a| build::switch_draw(&sc, &seed, a).is_some()).collect();
        for (j, &x) in a.iter().enumerate() {
            hits[j] += x as u32;
        }
        both += (a[0] && a[1]) as u32;
        assert!(build::switch_draw(&sc, &seed, 1).is_none());
    }
    for h in hits {
        let p = h as f64 / n as f64;
        assert!((p - 0.15).abs() < 0.01, "switch rate {p}");
    }
    let pb = both as f64 / n as f64;
    assert!((pb - 0.0225).abs() < 0.004, "joint rate {pb}");
}

#[test]
fn the_keys_leave_the_start_of_every_episode_untouched() {
    // stake / deck / goal-ante mixes and random unlocks: the reset game is the same with and
    // without the build keys (all observation columns but g_build, all masks but the build part)
    let mut c0 = cfg(None);
    c0.deck_mix = Some([1.0; 15]);
    c0.goal_mix = Some(vec![(6, 1.0), (8, 2.0), (10, 1.0)]);
    let mut c1 = c0.clone();
    c1.build = all_goals_mix(0.3);
    let mut a = EnvCore::new(c0);
    let mut b = EnvCore::new(c1);
    let gb = OBS_F_FIELDS.iter().find(|f| f.name == "g_build").unwrap();
    let mut goals = [0u32; 13];
    let mut rng = Rng(5);
    for s in 0..400u64 {
        let seed = seed_from_int(1_000_000 + s);
        a.reset(&seed);
        b.reset(&seed);
        goals[b.bs.cur as usize] += 1;
        assert_eq!(a.game.stake, b.game.stake);
        assert_eq!(a.goal_ante(), b.goal_ante());
        assert_eq!(a.unlock_bits, b.unlock_bits);
        // a few steps of the same actions (no hand selection before the first blind is chosen)
        for _ in 0..3 {
            let (mut fa, mut ia, mut fb, mut ib) = (vec![0f32; OBS_F], vec![0i64; OBS_I], vec![0f32; OBS_F], vec![0i64; OBS_I]);
            a.obs_into(&mut fa, &mut ia);
            b.obs_into(&mut fb, &mut ib);
            assert_eq!(fa[..gb.offset], fb[..gb.offset], "seed {seed}: observation differs");
            assert_eq!(ia, ib);
            // (in hand selection the goal may legitimately take the play away: the only difference)
            let (mut ma, mut mb) = (a.masks(), b.masks());
            if mb.build.mode == BM_NO_PLAY {
                ma.action_type[A_PLAY] = false;
            }
            mb.build = ma.build;
            assert_eq!(ma, mb);
            if a.game.state != State::BlindSelect {
                break;
            }
            let Some(act) = policy(&mut a.clone(), &mut rng, 0.0) else { break };
            if matches!(act, Action::SelectBlind | Action::SkipBlind) {
                a.step(&act).unwrap();
                b.step(&act).unwrap();
            } else {
                break;
            }
        }
    }
    eprintln!("start goals over 400 seeds: {goals:?}");
    assert!(goals.iter().all(|&g| g > 10));
}

// ---------------------------------------------------------------------------
// (e) goal changes only at the first Blind Select of an ante >= 2
// ---------------------------------------------------------------------------

#[test]
fn goal_switches_only_at_the_first_blind_select_of_an_ante() {
    let n = 16;
    let mut h = H::new(n, cfg(all_goals_mix(1.0)), 4, 31_000);
    let mut prev: Vec<(u8, i32, u64)> = h.vc.slots.iter().map(|s| (s.core.bs.cur, s.core.bs.ante_seen, s.core.episode)).collect();
    let (mut arrivals, mut changes, mut redraws_same) = (0u32, 0u32, 0u32);
    for _ in 0..3_000 {
        h.step(0.35);
        for i in 0..n {
            let core = &h.vc.slots[i].core;
            let (cur, seen, ep) = (core.bs.cur, core.bs.ante_seen, core.episode);
            if ep != prev[i].2 {
                // a new episode: the start goal, the decision point at ante 1
                assert_eq!(core.bs.start, cur);
                assert!(core.bs.point && h.out.build_point[i] == 1);
            } else {
                let arrived = core.game.state == State::BlindSelect && seen > prev[i].1;
                assert_eq!(core.bs.point, arrived, "the decision point is the arrival");
                assert_eq!(h.out.build_point[i] as u8, arrived as u8);
                if arrived {
                    arrivals += 1;
                    assert!(core.game.ante >= 2);
                    // switch 1.0: the goal IS the redraw of this ante
                    let want = build::switch_draw(core.config.build.as_ref().unwrap(), &core.seed, core.game.ante).unwrap();
                    assert_eq!(cur, want);
                    if cur != prev[i].0 {
                        changes += 1;
                    } else {
                        redraws_same += 1;
                    }
                } else {
                    assert_eq!(cur, prev[i].0, "the goal changed away from an ante's first Blind Select");
                }
            }
            prev[i] = (cur, seen, ep);
        }
    }
    eprintln!("arrivals {arrivals}: goal changed {changes}, redrawn the same {redraws_same}");
    assert!(arrivals > 100 && changes > 50);
}

// ---------------------------------------------------------------------------
// (f) keys absent
// ---------------------------------------------------------------------------

#[test]
fn keys_absent_rows_are_unchanged_and_goal_none_is_no_goal() {
    let n = 16;
    let mut a = H::new(n, cfg(None), 4, 61_000);
    let mut b = H::new(n, cfg(fixed(0)), 4, 61_000);
    let ps = MASK_B_FIELDS.iter().find(|f| f.name == "play_sub_mask").unwrap();
    let gb = OBS_F_FIELDS.iter().find(|f| f.name == "g_build").unwrap();
    let mut points = 0u32;
    for step in 0..2_000 {
        a.step(0.3);
        b.step(0.3);
        for i in 0..n {
            let mb = &a.out.mask_b[i * MASK_B..(i + 1) * MASK_B];
            assert!(mb[ps.offset..ps.offset + ps.len].iter().all(|&x| x == 1));
            let of = &a.out.obs_f[i * OBS_F..(i + 1) * OBS_F];
            assert!(of[gb.offset..gb.offset + gb.len].iter().all(|&x| x == 0.0));
            assert!(a.out.final_build.iter().all(|v| v[i] == 0) && a.out.build_point[i] == 0);
            assert_eq!(a.row_hash(i), b.row_hash(i), "step {step}: goal none differs from no key");
            let (oa, ob) = (a.outputs(i), b.outputs(i));
            assert_eq!(oa[..10], ob[..10]);
            points += b.out.build_point[i] as u32;
        }
    }
    assert!(points > 50);
}

// ---------------------------------------------------------------------------
// cost
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn bench_mask_cost() {
    use std::time::Instant;
    let mut rng = Rng(9);
    let mut states: Vec<EnvCore> = Vec::new();
    let mut e = EnvCore::new(cfg(fixed(11)));
    e.reset(&seed_from_int(3));
    while states.len() < 2_000 {
        if e.done {
            e.reset(&seed_from_int(rng.next() % 1_000_000));
        }
        if e.game.state == State::SelectingHand {
            states.push(e.clone());
        }
        let Some(a) = policy(&mut e, &mut rng, 0.3) else { break };
        e.step(&a).unwrap();
    }
    let reps = 5;
    let mut sink = 0usize;
    let t = Instant::now();
    for _ in 0..reps {
        for s in &states {
            sink += s.masks().build.count();
        }
    }
    let with = t.elapsed().as_secs_f64() / (reps * states.len()) as f64;
    let plain: Vec<EnvCore> = states
        .iter()
        .map(|s| {
            let mut c = s.clone();
            c.config.build = None;
            c
        })
        .collect();
    let t = Instant::now();
    for _ in 0..reps {
        for s in &plain {
            sink += s.masks().action_type.iter().filter(|&&b| b).count();
        }
    }
    let without = t.elapsed().as_secs_f64() / (reps * states.len()) as f64;
    eprintln!("masks() in hand selection: {:.1} us with goal pair, {:.1} us without ({sink})", with * 1e6, without * 1e6);
}
