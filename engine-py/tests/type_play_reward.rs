//! The hand-type push (`reward.type_play`, env key `reward_type_play`, engine-py/README.md): a bonus
//! paid once per PLAY whose scored hand type has an entry; a play the boss rejects pays nothing.
//!
//! (a) on random games (every boss that rejects plays: The Mouth, The Eye, The Psychic), a clone of
//!     the env without the key is stepped beside the env with it: the reward differs by exactly the
//!     bonus of the type an independent `Game::play` on a clone of the game scores (0 when that play
//!     is rejected), and by nothing on any other action;
//! (b) built hands: Flush (also through Four Fingers and Smeared Joker), Straight Flush NOT paid as
//!     Flush, once per play (not once per scoring card), other types and discards pay nothing;
//! (c) the packed vector env, lane by lane, against the same lanes without the key;
//! (d) keys absent / all zero: the rows and the per-type counters stay as without the feature.

use balatro_engine::card::{Enhancement, Suit};
use balatro_engine::game::State;
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_engine::solver;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::packed::*;
use balatro_env::vecenv::{encode_row, ActionsIn, OutBufs, VecCore};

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
/// then (`cheat`) so that games reach the bosses.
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
        State::SelectingHand if rng.unit() < 0.5 => {
            let (subset, _) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
            let a = Action::Play(subset);
            if e.validate(&a).is_ok() && encode_row(e, &a).is_some() {
                a
            } else {
                legal[rng.below(legal.len())].clone()
            }
        }
        State::SelectingHand => {
            // a random play of 1-5 cards now and then (The Psychic rejects the short ones)
            let plays: Vec<&Action> = legal.iter().filter(|a| matches!(a, Action::Play(_))).collect();
            if !plays.is_empty() && rng.unit() < 0.7 {
                plays[rng.below(plays.len())].clone()
            } else {
                legal[rng.below(legal.len())].clone()
            }
        }
        State::BlindSelect => Action::SelectBlind,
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

/// Distinct, exactly representable bonuses per hand type (`HAND_TYPES` order): 1/4, 1/2, ... .
fn bonuses() -> [f64; 12] {
    let mut b = [0.0; 12];
    for (t, x) in b.iter_mut().enumerate() {
        *x = 0.0625 * (t as f64 + 1.0);
    }
    b
}

fn base_cfg(boss: Option<&str>, push: Option<[f64; 12]>) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(5);
    c.stake_mix = Some([1.0; 8]);
    c.unlock_mode = UnlockMode::Random;
    c.auto_order = true;
    c.max_steps = 3000;
    c.force_boss = boss.map(|s| s.to_string());
    c.reward.type_play = push;
    c
}

/// The type the engine scores for `Play(pos)` now, and whether the boss rejects the play: an
/// independent `Game::play` on a clone of the game.
fn scored(e: &EnvCore, pos: &[usize]) -> (usize, bool) {
    let mut g = e.game.clone();
    let r = g.play(pos.to_vec());
    (HAND_TYPES.iter().position(|h| h.name() == r.hand.name()).unwrap(), r.debuffed_hand)
}

// ---------------------------------------------------------------------------
// (a) random games, every rejecting boss
// ---------------------------------------------------------------------------

#[test]
fn the_bonus_is_the_scored_type_and_nothing_for_a_rejected_play() {
    let b = bonuses();
    let mut paid_by_type = [0u32; 12];
    let mut rejected = std::collections::HashMap::<&str, u32>::new();
    let mut other_actions = 0u64;
    for (bi, boss) in [None, Some("bl_mouth"), Some("bl_eye"), Some("bl_psychic")].into_iter().enumerate() {
        let mut rng = Rng(0x7195_0000 + bi as u64);
        let mut e = EnvCore::new(base_cfg(boss, Some(b)));
        e.reset(&seed_from_int(88_000 + bi as u64));
        for _ in 0..1500 {
            if e.done {
                e.reset(&seed_from_int(rng.next() % 1_000_000));
            }
            let Some(a) = policy(&mut e, &mut rng, 0.35) else {
                e.reset(&seed_from_int(rng.next() % 1_000_000));
                continue;
            };
            // the same state without the key
            let mut plain = e.clone();
            plain.config.reward.type_play = None;
            let want = match &a {
                Action::Play(pos) => {
                    let (t, rej) = scored(&e, pos);
                    if rej {
                        *rejected.entry(boss.unwrap_or("none")).or_default() += 1;
                        0.0
                    } else {
                        paid_by_type[t] += 1;
                        b[t]
                    }
                }
                _ => {
                    other_actions += 1;
                    0.0
                }
            };
            let with = e.step(&a).unwrap();
            let without = plain.step(&a).unwrap();
            assert!(
                (with.reward - without.reward - want).abs() < 1e-12,
                "boss {boss:?} {a:?}: {} - {} != {want}",
                with.reward,
                without.reward
            );
            if want == 0.0 {
                assert_eq!(with.reward.to_bits(), without.reward.to_bits(), "a play without a bonus must not move the reward");
            }
            assert_eq!(with.terminated, without.terminated);
            assert_eq!(with.blind_cleared, without.blind_cleared);
            // the game itself is the same game
            assert_eq!(e.game.dollars.to_bits(), plain.game.dollars.to_bits());
            assert_eq!(e.game.chips.to_bits(), plain.game.chips.to_bits());
        }
    }
    eprintln!("paid plays by type {paid_by_type:?}, rejected plays {rejected:?}, other actions {other_actions}");
    assert!(paid_by_type.iter().filter(|&&n| n > 0).count() >= 5, "{paid_by_type:?}");
    for boss in ["bl_mouth", "bl_eye", "bl_psychic"] {
        assert!(rejected.get(boss).copied().unwrap_or(0) >= 3, "no rejected play seen under {boss}: {rejected:?}");
    }
}

// ---------------------------------------------------------------------------
// (b) built hands
// ---------------------------------------------------------------------------

const H: Suit = Suit::Hearts;
const D: Suit = Suit::Diamonds;
const S: Suit = Suit::Spades;
const C: Suit = Suit::Clubs;

/// A fresh run at the first hand selection with `jokers`, the hand replaced by `cards` (rank, suit),
/// every reward other than the push off.
fn table(jokers: &[&str], cards: &[(i32, Suit)], push: &[(usize, f64)]) -> EnvCore {
    let mut p = [0.0; 12];
    for &(t, x) in push {
        p[t] = x;
    }
    let mut c = EnvConfig::default().with_obs_version(5);
    c.reward.blind_base = 0.0;
    c.reward.boss_extra = 0.0;
    c.reward.loss_frac_scale = 0.0;
    c.reward.win_bonus = 0.0;
    c.reward.type_play = Some(p);
    let mut e = EnvCore::new(c);
    e.reset("TYPEPLAY");
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    if !jokers.is_empty() {
        e.set_jokers(&jokers.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
    }
    assert!(e.game.hand.len() >= cards.len());
    for (k, &(rank, suit)) in cards.iter().enumerate() {
        let card = &mut e.game.hand[k];
        card.id = rank;
        card.suit = suit;
        card.enhancement = Enhancement::None;
        card.edition = None;
        card.seal = None;
        card.face_down = false;
        card.debuff = false;
    }
    e
}

fn ti(name: &str) -> usize {
    HAND_TYPES.iter().position(|h| h.name() == name).unwrap_or_else(|| panic!("no hand type {name}"))
}

fn play(e: &mut EnvCore, n: usize) -> (f64, &'static str) {
    let out = e.step(&Action::Play((0..n).collect())).unwrap();
    (out.reward, out.last_play.expect("a play").hand_name)
}

#[test]
fn flush_through_four_fingers_and_smeared_joker() {
    let (flush, sflush, hc) = (ti("Flush"), ti("Straight Flush"), ti("High Card"));
    // five hearts, no sequence: a plain Flush, paid once (not once per scoring card)
    let five = [(2, H), (5, H), (7, H), (9, H), (13, H), (3, S), (4, C), (6, D)];
    let mut e = table(&[], &five, &[(flush, 0.75)]);
    assert_eq!(play(&mut e, 5), (0.75, "Flush"));
    // the same Flush with only a Straight Flush entry: nothing
    let mut e = table(&[], &five, &[(sflush, 3.0)]);
    assert_eq!(play(&mut e, 5), (0.0, "Flush"));

    // five hearts in sequence: a Straight Flush is NOT a Flush unless listed
    let seq = [(5, H), (6, H), (7, H), (8, H), (9, H), (3, S), (13, C), (2, D)];
    let mut e = table(&[], &seq, &[(flush, 0.75)]);
    assert_eq!(play(&mut e, 5), (0.0, "Straight Flush"));
    let mut e = table(&[], &seq, &[(flush, 0.75), (sflush, 3.0)]);
    assert_eq!(play(&mut e, 5), (3.0, "Straight Flush"));

    // four hearts and a spade: High Card without Four Fingers, Flush with it (four cards played)
    let four = [(2, H), (5, H), (9, H), (13, H), (3, S), (4, C), (6, D), (8, S)];
    let mut e = table(&[], &four, &[(flush, 0.75), (hc, 0.5)]);
    assert_eq!(play(&mut e, 4), (0.5, "High Card"));
    let mut e = table(&["j_four_fingers"], &four, &[(flush, 0.75), (hc, 0.5)]);
    assert_eq!(play(&mut e, 4), (0.75, "Flush"));

    // hearts and diamonds mixed: High Card, but a Flush under Smeared Joker
    let mixed = [(2, H), (5, D), (7, H), (9, D), (13, H), (3, S), (4, C), (6, S)];
    let mut e = table(&[], &mixed, &[(flush, 0.75)]);
    assert_eq!(play(&mut e, 5), (0.0, "High Card"));
    let mut e = table(&["j_smeared"], &mixed, &[(flush, 0.75)]);
    assert_eq!(play(&mut e, 5), (0.75, "Flush"));
}

#[test]
fn other_types_and_other_actions_pay_nothing() {
    let (flush, pair, two) = (ti("Flush"), ti("Pair"), ti("Two Pair"));
    let hand = [(9, H), (9, S), (4, C), (6, D), (13, H), (2, S), (3, C), (11, D)];
    // a Pair with only Flush and Two Pair listed: nothing
    let mut e = table(&[], &hand, &[(flush, 1.0), (two, 1.0)]);
    assert_eq!(play(&mut e, 2), (0.0, "Pair"));
    // listed: its bonus, once, and the next play pays again (once per PLAY)
    let mut e = table(&[], &hand, &[(pair, 0.25)]);
    assert_eq!(play(&mut e, 2), (0.25, "Pair"));
    if e.game.state == State::SelectingHand {
        let (r, name) = play(&mut e, 1);
        assert_eq!((r, name), (0.0, "High Card"));
    }
    // a discard pays nothing even when it would leave a listed hand
    let mut e = table(&[], &hand, &[(pair, 0.25)]);
    let out = e.step(&Action::Discard(vec![2, 3])).unwrap();
    assert_eq!(out.reward, 0.0);
    // a zero entry is a counter without a reward
    let mut e = table(&[], &hand, &[(pair, 0.0)]);
    assert_eq!(play(&mut e, 2), (0.0, "Pair"));
    assert_eq!(e.bs.type_plays[pair], 1);
    assert_eq!(e.bs.plays, 1);
}

// ---------------------------------------------------------------------------
// (c) the packed vector env, lane by lane
// ---------------------------------------------------------------------------

fn row_hash(o: &OutBufs, i: usize) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    o.obs_f[i * OBS_F..(i + 1) * OBS_F].iter().for_each(|x| fnv(&mut h, x.to_bits() as u64));
    o.obs_i[i * OBS_I..(i + 1) * OBS_I].iter().for_each(|x| fnv(&mut h, *x as u64));
    o.mask_b[i * MASK_B..(i + 1) * MASK_B].iter().for_each(|x| fnv(&mut h, *x as u64));
    o.mask_i[i * MASK_I..(i + 1) * MASK_I].iter().for_each(|x| fnv(&mut h, *x as u32 as u64));
    h
}

fn make(n: usize, c: EnvConfig, seed0: u64) -> (VecCore, OutBufs) {
    let mut vc = VecCore::new(n, c, Some(2)).unwrap();
    let mut out = OutBufs::new(n);
    let seeds: Vec<String> = (0..n as u64).map(|i| seed_from_int(seed0 + i)).collect();
    let p = out.ptrs();
    vc.reset_arrays(&seeds, &p);
    (vc, out)
}

#[test]
fn the_vector_env_pays_the_same_bonus_lane_by_lane() {
    let n = 12;
    let b = bonuses();
    let (mut with, mut wout) = make(n, base_cfg(Some("bl_psychic"), Some(b)), 91_000);
    let (mut plain, mut pout) = make(n, base_cfg(Some("bl_psychic"), None), 91_000);
    let (mut paid, mut rejected) = (0u32, 0u32);
    for step in 0..1_200 {
        let (mut t, mut s, mut p, mut k) = (vec![-1i64; n], vec![-1i64; n], vec![-1i64; n], vec![0i64; n]);
        let mut tgt = vec![-1i64; n * MAX_TGT];
        let mut want = vec![0.0f64; n];
        for i in 0..n {
            assert_eq!(row_hash(&wout, i), row_hash(&pout, i), "step {step} lane {i}: the rows differ");
            let mut ra = Rng(row_hash(&wout, i) ^ step as u64);
            let mut rb = Rng(row_hash(&wout, i) ^ step as u64);
            let a = policy(&mut with.slots[i].core, &mut ra, 0.35);
            let b2 = policy(&mut plain.slots[i].core, &mut rb, 0.35);
            assert_eq!(a, b2);
            if let Some(a) = a {
                if let Action::Play(pos) = &a {
                    let (ty, rej) = scored(&with.slots[i].core, pos);
                    if rej {
                        rejected += 1;
                    } else {
                        want[i] = b[ty];
                        paid += 1;
                    }
                }
                let (tt, ss, pp, gg, kk) = encode_row(&with.slots[i].core, &a).unwrap();
                t[i] = tt;
                s[i] = ss;
                p[i] = pp;
                tgt[i * MAX_TGT..i * MAX_TGT + 3].copy_from_slice(&gg);
                k[i] = kk;
            }
        }
        let act = ActionsIn { a_type: &t, a_sub: &s, a_ptr: &p, a_tgt: &tgt, a_ntgt: &k };
        let ptrs = wout.ptrs();
        with.step_arrays(&act, &ptrs).unwrap();
        let ptrs = pout.ptrs();
        plain.step_arrays(&act, &ptrs).unwrap();
        for i in 0..n {
            let d = wout.reward[i] as f64 - pout.reward[i] as f64;
            assert!((d - want[i]).abs() < 2e-6, "step {step} lane {i}: reward differs by {d}, want {}", want[i]);
        }
    }
    eprintln!("vector env: {paid} paid plays, {rejected} rejected plays");
    assert!(paid > 100 && rejected > 0);
}

// ---------------------------------------------------------------------------
// (d) the default
// ---------------------------------------------------------------------------

#[test]
fn off_by_default_and_all_zero_pays_nothing() {
    assert!(EnvConfig::default().reward.type_play.is_none());
    // no key: the per-type counters stay at zero (they are not switched on)
    let mut rng = Rng(0xD0D0);
    let mut e = EnvCore::new(base_cfg(None, None));
    e.reset(&seed_from_int(5));
    for _ in 0..600 {
        if e.done {
            e.reset(&seed_from_int(rng.next() % 1000));
        }
        let Some(a) = policy(&mut e, &mut rng, 0.2) else { break };
        e.step(&a).unwrap();
    }
    assert_eq!(e.bs.plays, 0);
    assert!(e.bs.type_plays.iter().all(|&x| x == 0));
    // all-zero bonuses: the rewards are those of no key, bit for bit; the counters count the plays
    let mut rng = Rng(0xD0D1);
    let mut a = EnvCore::new(base_cfg(None, Some([0.0; 12])));
    let mut b = EnvCore::new(base_cfg(None, None));
    a.reset(&seed_from_int(6));
    b.reset(&seed_from_int(6));
    let mut plays = 0;
    for _ in 0..800 {
        if a.done {
            let s = seed_from_int(rng.next() % 1000);
            a.reset(&s);
            b.reset(&s);
        }
        let Some(act) = policy(&mut a, &mut rng, 0.2) else { break };
        // keep `b` on the same state as `a` (policy may have lowered a's chips)
        b.game.chips = a.game.chips;
        let ra = a.step(&act).unwrap();
        let rb = b.step(&act).unwrap();
        assert_eq!(ra.reward.to_bits(), rb.reward.to_bits());
        if let Action::Play(_) = act {
            plays += 1;
        }
    }
    assert!(plays > 20);
    assert_eq!(a.bs.type_plays.iter().sum::<u32>(), a.bs.plays);
}
