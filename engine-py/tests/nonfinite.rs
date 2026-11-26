//! Endless play at the edge of the double (docs/NANEINF_FRONTIER.md section 1.2):
//! a naneinf board scores `inf`; from ante 39 the blind requirement is NaN and
//! no score can clear it. Reward and observation must stay finite there (a NaN
//! reward poisons GAE / value targets; a NaN or inf observation poisons the
//! network). Review finding: `score_coef * ln(1 + inf)` was NaN even with the
//! default 0.0 coefficient, the loss term and the v3 `l2` fed NaN / inf through.

use balatro_engine::frontier::Board;
use balatro_engine::game::{get_blind_amount, State};
use balatro_env::core::{Action, EnvConfig, EnvCore, Obs};
use balatro_env::spec::*;

/// A real overflow board (fixture row whose oracle score is `inf`).
fn overflow_board() -> Board {
    let fixture = include_str!("../../engine/tests/fixtures/frontier_vectors.tsv");
    let line = fixture.lines().find(|l| l.split('\t').nth(3) == Some("inf")).unwrap();
    Board::parse(line.split('\t').nth(1).unwrap())
}

/// An env whose game is the overflow board at `ante`, in SelectingHand with
/// one hand left and the given blind requirement.
fn env_at(cfg: EnvConfig, ante: i32, blind_chips: f64) -> (EnvCore, Board) {
    let mut e = EnvCore::new(cfg);
    e.reset("NONFINITE");
    let b = overflow_board();
    let mut g = Board::workspace();
    b.apply(&mut g);
    g.ante = ante;
    g.hands_left = 1;
    g.blind.as_mut().unwrap().chips = blind_chips;
    e.game = g;
    (e, b)
}

fn assert_obs_finite(o: &Obs, what: &str) {
    for (name, v) in [("global", &o.global), ("hand", &o.hand), ("jokers", &o.jokers), ("shop", &o.shop)] {
        assert!(v.iter().all(|x| x.is_finite()), "{what}: non-finite value in obs.{name}");
    }
}

#[test]
fn l2_is_finite_and_unchanged_for_finite_values() {
    assert_eq!(l2(f64::INFINITY), l2(f64::MAX));
    assert_eq!(l2(f64::NEG_INFINITY), -l2(f64::MAX));
    assert_eq!(l2(f64::NAN), 0.0);
    assert!(l2(f64::INFINITY).is_finite());
    // l2 saturates at f64::MAX (the numerics representation, README "Large numbers"):
    // every finite double keeps its plain value, only +-inf is clamped
    assert!(l2(f64::MAX) == 1024.0 && l2(1.0e300) < 1000.0);
    // below the clamp the value is the plain formula, bit for bit
    for x in [0.0, 1.0, -3.5, 8.0e4, 1.0e25, 3.0e299] {
        let want = if x == 0.0 { 0.0 } else { ((x as f64).signum() * (1.0 + (x as f64).abs()).log2()) as f32 };
        assert_eq!(l2(x).to_bits(), want.to_bits(), "l2({x})");
    }
}

#[test]
fn infinite_round_score_gives_finite_reward_and_obs() {
    for score_coef in [0.0, 0.5] {
        let mut cfg = EnvConfig::default();
        cfg.endless = true;
        cfg.reward.score_coef = score_coef;
        // ante 38: the blind is finite (4.5e288) and an infinite score clears it
        let (mut e, b) = env_at(cfg, 38, get_blind_amount(38, 1));
        assert_obs_finite(&e.obs(), "before play");
        let out = e.step(&Action::Play((0..b.played_n).collect())).unwrap();
        assert_eq!(e.game.state, State::RoundEval, "an infinite score clears the ante-38 blind");
        assert!(e.game.chips.is_infinite(), "the board really overflows");
        assert!(out.blind_cleared);
        assert!(out.reward.is_finite(), "score_coef {score_coef}: reward {}", out.reward);
        assert_obs_finite(&e.obs(), "round eval with inf chips");
    }
}

#[test]
fn nan_blind_at_ante_39_gives_finite_reward_and_obs() {
    let mut cfg = EnvConfig::default();
    cfg.endless = true;
    cfg.reward.score_coef = 0.5;
    cfg.reward.loss_frac_scale = 1.0;
    let blind = get_blind_amount(39, 1);
    assert!(blind.is_nan(), "ante 39 requirement is NaN");
    let (mut e, b) = env_at(cfg, 39, blind);
    assert_obs_finite(&e.obs(), "NaN blind, before play");
    let out = e.step(&Action::Play((0..b.played_n).collect())).unwrap();
    assert_eq!(e.game.state, State::GameOver, "no score clears a NaN blind");
    assert!(out.terminated);
    assert!(out.reward.is_finite(), "reward {}", out.reward);
    assert_obs_finite(&e.obs(), "game over at the NaN blind");
}

/// An unclearable round (NaN requirement from ante 39, or an inf one) played with
/// an `inf` score must not earn the loss fraction: ln1p_sat saturates both sides
/// to the same ceiling, so the plain formula read "inf / inf = fully cleared".
#[test]
fn unclearable_round_earns_no_loss_credit() {
    for blind in [get_blind_amount(39, 1), f64::INFINITY] {
        let mut rewards = [0.0f64; 2];
        for (i, scale) in [0.0f64, 1.0].into_iter().enumerate() {
            let mut cfg = EnvConfig::default();
            cfg.endless = true;
            cfg.reward.loss_frac_scale = scale;
            let (mut e, b) = env_at(cfg, 39, blind);
            let out = e.step(&Action::Play((0..b.played_n).collect())).unwrap();
            assert_eq!(e.game.state, State::GameOver, "blind {blind}");
            assert!(e.game.chips.is_infinite(), "the board overflows");
            rewards[i] = out.reward;
        }
        assert_eq!(rewards[0].to_bits(), rewards[1].to_bits(), "blind {blind}: loss_frac must be 0");
    }
}
