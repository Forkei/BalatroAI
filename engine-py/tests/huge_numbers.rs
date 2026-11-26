//! Large-number hardening of the env layer (the development log, "Endless and
//! huge numbers"): every observation array and every reward is finite for any
//! f64 the game can produce (inf scores / requirements / dollars, NaN, 1e300),
//! through both the allocating `obs()` path and the packed `obs_into` path, and
//! nothing that was finite changes.

use balatro_engine::game::State;
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, Obs};
use balatro_env::obs_v4::lg16_req;
use balatro_env::packed::*;
use balatro_env::spec::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
}

const SPECIALS: [f64; 16] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    1e15,
    9007199254740993.0,
    1e150,
    1e300,
    1.0e300 * 1.0000001,
    f64::MAX,
    f64::MIN,
    f64::MIN_POSITIVE,
    5e-324,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
];

#[test]
fn saturating_helpers_are_finite_and_unchanged_for_finite_inputs() {
    for &x in &SPECIALS {
        assert!(l2(x).is_finite(), "l2({x})");
        assert!(l2_req(x).is_finite(), "l2_req({x})");
        assert!(ln1p_sat(x).is_finite(), "ln1p_sat({x})");
        assert!(balatro_env::obs_v4::lg16(x).is_finite(), "lg16({x})");
        assert!(lg16_req(x).is_finite(), "lg16_req({x})");
    }
    // Saturation values documented in the log.
    assert_eq!(l2(f64::INFINITY), l2(f64::MAX));
    assert_eq!(l2(f64::INFINITY), 1024.0);
    assert_eq!(l2(f64::NEG_INFINITY), -1024.0);
    assert_eq!(l2(f64::NAN), 0.0);
    assert_eq!(l2_req(f64::NAN), 1024.0);
    assert_eq!(l2_req(f64::INFINITY), 1024.0);
    assert!((ln1p_sat(f64::INFINITY) - 709.782712893384).abs() < 1e-9);
    assert_eq!(ln1p_sat(f64::NAN), 0.0);
    assert_eq!(ln1p_sat(-5.0), 0.0);
    assert_eq!(lg16_req(f64::NAN), balatro_env::obs_v4::lg16(f64::INFINITY));
    assert_eq!(lg16_req(f64::NAN), (1.0e300f64 + 1.0).log2() as f32 / 16.0);
    // Bit-identical to the pre-hardening formulas for every finite input.
    let mut r = Rng(7);
    let mut n = 0;
    for k in 0..2_000_000u64 {
        let x = if k % 4 == 0 {
            // wide log-uniform magnitudes
            let e = (r.next() % 2046) as i32 - 1022;
            let m = 1.0 + (r.next() >> 12) as f64 / (1u64 << 52) as f64;
            let s = if r.next() & 1 == 0 { 1.0 } else { -1.0 };
            s * m * 2f64.powi(e.clamp(-1022, 1023))
        } else {
            let b = f64::from_bits(r.next());
            if !b.is_finite() {
                continue;
            }
            b
        };
        let old_l2: f32 = if x == 0.0 { 0.0 } else { (x.signum() * (1.0 + x.abs()).log2()) as f32 };
        assert_eq!(l2(x).to_bits(), old_l2.to_bits(), "l2({x:e})");
        assert_eq!(l2_req(x).to_bits(), old_l2.to_bits(), "l2_req({x:e})");
        let old_ln = (1.0 + x.max(0.0)).ln();
        assert_eq!(ln1p_sat(x).to_bits(), old_ln.to_bits(), "ln1p_sat({x:e})");
        n += 1;
    }
    assert!(n > 1_000_000);
}

fn env_v4(deck: u8, stake: u8) -> EnvCore {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.deck = deck;
    cfg.stake = stake;
    cfg.max_steps = 100_000;
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(3));
    e
}

/// Flatten an `Obs` into the same order as the packed row and compare the two
/// paths (allocating `obs()` vs `obs_into`).
fn packed_equals_obs(e: &EnvCore) -> (Vec<f32>, Obs) {
    let o = e.obs();
    let mut f = vec![0f32; OBS_F];
    let mut ids = vec![0i64; OBS_I];
    e.obs_into(&mut f, &mut ids);
    let arrays: [&Vec<f32>; 20] = [
        &o.hand, &o.jokers, &o.consumables, &o.shop, &o.pack, &o.pack_effect,
        &o.deck_remaining, &o.deck_aux, &o.deck_mods, &o.global, &o.sub_play, &o.g_pv,
        &o.shop_x, &o.pack_x, &o.jokers_x, &o.g_x, &o.g_r5, &o.tok_r5, &o.x5, &o.g_build,
    ];
    let flat: Vec<f32> = arrays.iter().flat_map(|a| a.iter().copied()).collect();
    assert_eq!(flat.len(), f.len());
    for (i, (a, b)) in flat.iter().zip(&f).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "packed row differs from obs() at {i}");
    }
    (f, o)
}

fn assert_all_finite(e: &EnvCore, what: &str) -> Obs {
    let (f, o) = packed_equals_obs(e);
    for (i, x) in f.iter().enumerate() {
        assert!(x.is_finite(), "{what}: packed obs_f[{i}] = {x}");
    }
    o
}

fn hand_state(e: &mut EnvCore) {
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    e.game.hands_left = 50;
}

#[test]
fn observation_is_finite_for_inf_nan_and_1e300_in_every_state() {
    for (deck, stake) in [(0u8, 1u8), (13, 3)] {
        // ---- SelectingHand: hand levels, jokers, round chips, dollars, blind
        let mut e = env_v4(deck, stake);
        e.set_jokers(&["j_hologram".to_string(), "j_square".to_string(), "j_green_joker".to_string()])
            .unwrap();
        hand_state(&mut e);
        let base = assert_all_finite(&e, "baseline");
        assert_eq!(base.g_pv[PV_OVERFLOW], 0.0, "no flag for a normal state");
        assert_eq!(base.g_pv[PV_REQ_NAN], 0.0);
        assert_eq!(base.g_pv[PV_NAN_SCORE], 0.0);

        for &x in &SPECIALS {
            let mut e2 = e.clone();
            e2.game.chips = x;
            e2.game.dollars = x;
            e2.game.blind.as_mut().unwrap().chips = x;
            for h in HAND_TYPES {
                e2.game.levels.debug_set_chips_mult(h, x, x);
            }
            e2.game.jokers[0].x_mult = x;
            e2.game.jokers[1].chips = x;
            e2.game.jokers[2].mult = x;
            let o = assert_all_finite(&e2, &format!("deck {deck} everything = {x}"));
            let beyond = !(x.abs() <= 1e300);
            if beyond && x != f64::NEG_INFINITY && x != f64::MIN {
                assert_eq!(o.g_pv[PV_OVERFLOW], 1.0, "overflow flag for {x}");
            }
            if x.is_nan() {
                assert_eq!(o.g_pv[PV_REQ_NAN], 1.0);
                assert_eq!(o.g_pv[PV_OVERFLOW], 1.0);
            }
        }

        // inf * 0: chips 0, mult inf -> every previewed score is NaN
        let mut e3 = e.clone();
        for h in HAND_TYPES {
            e3.game.levels.debug_set_chips_mult(h, 0.0, f64::INFINITY);
        }
        for c in &mut e3.game.hand {
            c.debuff = true; // debuffed cards add no chips: 0 chips * inf mult
        }
        let o = assert_all_finite(&e3, "inf*0 previews");
        // Plasma balances (0 + inf) / 2 = inf each way: inf * inf, no NaN.
        let want_nan = if deck == 13 { 0.0 } else { 1.0 };
        assert_eq!(o.g_pv[PV_NAN_SCORE], want_nan, "NaN preview flag, deck {deck}");
        assert_eq!(o.g_pv[PV_OVERFLOW], 1.0);
        // requirement finite, round chips NaN: remaining = infinitely far (not 0)
        let mut e4 = e.clone();
        e4.game.chips = f64::NAN;
        let o = assert_all_finite(&e4, "NaN round chips");
        assert_eq!(o.g_pv[PV_L_REMAINING], balatro_env::obs_v4::lg16(f64::INFINITY));
        assert_eq!(o.g_pv[PV_OVERFLOW], 1.0);
        // inf round chips against an inf requirement: not clearable (inf - inf is NaN)
        let mut e5 = e.clone();
        e5.game.chips = f64::INFINITY;
        e5.game.blind.as_mut().unwrap().chips = f64::INFINITY;
        let o = assert_all_finite(&e5, "inf vs inf");
        assert_eq!(o.g_pv[PV_L_REMAINING], balatro_env::obs_v4::lg16(f64::INFINITY));
    }
}

#[test]
fn blind_select_at_ante_39_flags_the_nan_requirement() {
    let mut e = env_v4(0, 1);
    for ante in [8, 9, 20, 38, 39, 40, 80] {
        e.game.ante = ante;
        e.game.item_ctx.ante = ante as i64;
        let o = assert_all_finite(&e, &format!("blind select at ante {ante}"));
        let nan_expected = ante >= 39;
        assert_eq!(o.g_pv[PV_REQ_NAN], nan_expected as u8 as f32, "ante {ante}");
        // NaN requirement saturates HIGH like inf (never 0 = "no blind")
        let req = o.g_pv[PV_L_REQ_SMALL];
        if nan_expected {
            assert_eq!(req, balatro_env::obs_v4::lg16(f64::INFINITY));
            assert_eq!(o.g_pv[PV_L_ANTE_LEFT], balatro_env::obs_v4::lg16(f64::INFINITY));
            assert_eq!(o.global[G_BLIND_CHIPS], 0.0, "no live blind in BlindSelect");
            assert_eq!(o.g_pv[PV_OVERFLOW], 1.0, "NaN requirement is an overflow");
        } else {
            assert!(req > 0.0 && req < 62.0, "ante {ante}: req {req}");
            assert_eq!(o.g_pv[PV_OVERFLOW], 0.0);
        }
    }
    // the live blind at ante 39: G_BLIND_CHIPS saturates high
    let mut e = env_v4(0, 1);
    e.game.ante = 39;
    e.game.item_ctx.ante = 39;
    e.step(&Action::SelectBlind).unwrap();
    assert!(e.game.blind.as_ref().unwrap().chips.is_nan());
    let o = assert_all_finite(&e, "live NaN blind");
    assert_eq!(o.global[G_BLIND_CHIPS], 1024.0);
    assert_eq!(o.g_pv[PV_REQ_NAN], 1.0);
    assert_eq!(o.g_pv[PV_L_REMAINING], balatro_env::obs_v4::lg16(f64::INFINITY));
}

#[test]
fn shop_and_round_eval_observations_are_finite_with_infinite_money() {
    let mut e = env_v4(0, 1);
    hand_state(&mut e);
    e.game.blind.as_mut().unwrap().chips = 1.0;
    let n = e.game.hand.len().min(5);
    e.step(&Action::Play((0..n).collect())).unwrap();
    assert_eq!(e.game.state, State::RoundEval);
    let mut e_re = e.clone();
    e_re.game.dollars = f64::INFINITY;
    e_re.game.chips = f64::INFINITY;
    assert_all_finite(&e_re, "round eval, inf dollars and chips");
    e.step(&Action::CashOut).unwrap();
    assert_eq!(e.game.state, State::Shop);
    for &x in &SPECIALS {
        let mut e2 = e.clone();
        e2.game.dollars = x;
        e2.game.reroll_cost = x;
        assert_all_finite(&e2, &format!("shop, dollars {x}"));
    }
}

fn set_all_hands(e: &mut EnvCore, chips: f64, mult: f64) {
    for h in HAND_TYPES {
        e.game.levels.debug_set_chips_mult(h, chips, mult);
    }
}

#[test]
fn rewards_stay_finite_when_scores_overflow() {
    for score_coef in [0.0, 0.5] {
        for money_coef in [0.0, 0.3] {
            // overflowed round score: 1e200 * 1e200 = inf chips on a cleared blind
            let mut cfg = EnvConfig::default().with_obs_version(4);
            cfg.reward.score_coef = score_coef;
            cfg.reward.money_coef = money_coef;
            let mut e = EnvCore::new(cfg.clone());
            e.reset(&seed_from_int(5));
            hand_state(&mut e);
            set_all_hands(&mut e, 1e200, 1e200);
            let n = e.game.hand.len().min(5);
            let out = e.step(&Action::Play((0..n).collect())).unwrap();
            assert!(out.blind_cleared);
            assert!(e.game.chips.is_infinite());
            assert!(out.reward.is_finite(), "score_coef {score_coef} money_coef {money_coef}: reward {}", out.reward);
            if score_coef != 0.0 {
                // saturated, not skipped: ln(1 + f64::MAX)
                assert!(out.reward > 0.5 * 700.0, "saturated score term present: {}", out.reward);
            }
            // NaN round chips on a death (blind never clearable): finite loss reward
            let mut e = EnvCore::new(cfg.clone());
            e.reset(&seed_from_int(5));
            hand_state(&mut e);
            e.game.hands_left = 1;
            e.game.blind.as_mut().unwrap().chips = f64::NAN;
            set_all_hands(&mut e, 1e200, 1e200);
            let n = e.game.hand.len().min(5);
            let out = e.step(&Action::Play((0..n).collect())).unwrap();
            assert!(out.terminated, "an unclearable blind ends the run when hands run out");
            assert_eq!(e.game.state, State::GameOver);
            assert!(out.reward.is_finite(), "NaN blind: reward {}", out.reward);
            // game over against an infinite requirement with infinite chips
            let mut e = EnvCore::new(cfg.clone());
            e.reset(&seed_from_int(5));
            hand_state(&mut e);
            e.game.hands_left = 1;
            e.game.blind.as_mut().unwrap().chips = f64::INFINITY;
            set_all_hands(&mut e, 1e200, 1e200);
            let n = e.game.hand.len().min(5);
            let out = e.step(&Action::Play((0..n).collect())).unwrap();
            assert_eq!(e.game.state, State::GameOver, "inf - inf is NaN: not cleared");
            assert!(out.reward.is_finite(), "inf blind: reward {}", out.reward);
            // inf - inf in dollars
            let mut e = EnvCore::new(cfg.clone());
            e.reset(&seed_from_int(5));
            hand_state(&mut e);
            e.game.dollars = f64::INFINITY;
            let n = e.game.hand.len().min(5);
            let out = e.step(&Action::Play((0..n).collect())).unwrap();
            assert!(out.reward.is_finite(), "inf dollars: reward {}", out.reward);
        }
    }
}
