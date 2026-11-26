//! The strength tie-breaker (`reward.margin_coef`, the development log section 28): a cleared
//! blind pays margin_coef * clear_margin(round score, requirement), the decades of overkill capped
//! at `margin_decades`. It pays for strength, never for survival: a blind cleared exactly pays 0.
//! Driven by a scripted player whose hand levels are set to a chosen multiple of the requirement.

use balatro_engine::game::{BlindKind, State};
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_env::core::{clear_margin, seed_from_int, Action, EnvConfig, EnvCore};

/// Sets every hand level so that base chips x mult is `k` times the current requirement.
fn boost(e: &mut EnvCore, k: f64) {
    let req = e.game.blind.as_ref().unwrap().chips;
    let b = if req.is_finite() { (k * req).sqrt().max(1.0) } else { 1e150 };
    for h in HAND_TYPES {
        e.game.levels.debug_set_chips_mult(h, b * 4.0, b / 4.0);
    }
}

fn scripted(e: &mut EnvCore, k: f64) -> Action {
    match e.game.state {
        State::BlindSelect => Action::SelectBlind,
        State::SelectingHand => {
            boost(e, k);
            let mut pos: Vec<usize> =
                (0..e.game.hand.len()).filter(|&i| e.game.hand[i].forced_selection).collect();
            for i in 0..e.game.hand.len() {
                if pos.len() >= 5.min(e.game.hand.len()) {
                    break;
                }
                if !pos.contains(&i) {
                    pos.push(i);
                }
            }
            pos.sort_unstable();
            Action::Play(pos)
        }
        State::RoundEval => Action::CashOut,
        State::Shop => Action::EndShop,
        s => panic!("unexpected state {s:?}"),
    }
}

fn margin_only(coef: f64, decades: f64) -> EnvConfig {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.endless = true;
    cfg.reward.blind_base = 0.0;
    cfg.reward.boss_extra = 0.0;
    cfg.reward.loss_frac_scale = 0.0;
    cfg.reward.win_bonus = 0.0;
    cfg.reward.margin_coef = coef;
    cfg.reward.margin_decades = decades;
    cfg
}

#[test]
fn clear_margin_values() {
    let m = |c: f64, r: f64| clear_margin(c, r, 1.0);
    assert_eq!(m(100.0, 100.0), 0.0); // cleared exactly: nothing
    assert_eq!(m(99.0, 100.0), 0.0);
    assert!((m(1000.0, 100.0) - 1.0).abs() < 1e-12);
    assert!((m(316.227_766_016_837_95, 100.0) - 0.5).abs() < 1e-12);
    assert_eq!(m(1e9, 100.0), 1.0); // capped
    assert_eq!(m(f64::INFINITY, 100.0), 1.0);
    assert_eq!(m(f64::NAN, 100.0), 0.0);
    assert_eq!(m(1e300, f64::NAN), 0.0); // the NaN blind of ante 39
    assert_eq!(m(f64::INFINITY, f64::INFINITY), 0.0);
    assert_eq!(m(5.0, 0.0), 0.0);
    assert_eq!(m(5.0, -1.0), 0.0);
    // two decades: a hundred times the requirement pays in full, ten times pays half
    assert!((clear_margin(1000.0, 100.0, 2.0) - 0.5).abs() < 1e-12);
    assert!((clear_margin(10_000.0, 100.0, 2.0) - 1.0).abs() < 1e-12);
    assert_eq!(clear_margin(1000.0, 100.0, 0.0), 0.0);
    for c in [0.0, 1.0, 1e308, f64::INFINITY, f64::NAN, -3.0] {
        for r in [0.0, 1.0, 1e308, f64::INFINITY, f64::NAN, -3.0] {
            let v = m(c, r);
            assert!(v.is_finite() && (0.0..=1.0).contains(&v), "{c} {r} -> {v}");
        }
    }
}

/// Plays `blinds` blinds with overkill factor `k`; returns per cleared blind
/// (reward of the clearing step, the margin recomputed from the game state at round end, boss?).
fn run(coef: f64, decades: f64, k: f64, seed: u64, blinds: usize) -> (Vec<(f64, f64, bool)>, f64) {
    let mut e = EnvCore::new(margin_only(coef, decades));
    e.reset(&seed_from_int(seed));
    let mut cleared = Vec::new();
    let mut other = 0.0;
    let mut steps = 0;
    while !e.done && cleared.len() < blinds && steps < 6000 {
        let boss = e.game.blind.as_ref().map(|b| b.kind == BlindKind::Boss).unwrap_or(false);
        let a = scripted(&mut e, k);
        let out = e.step(&a).unwrap();
        if out.blind_cleared {
            let req = e.game.blind.as_ref().map(|b| b.chips).unwrap();
            cleared.push((out.reward, clear_margin(e.game.chips, req, decades), boss));
        } else {
            other += out.reward.abs();
        }
        steps += 1;
    }
    (cleared, other)
}

#[test]
fn every_cleared_blind_pays_its_margin_and_nothing_else_pays() {
    for (k, lo, hi) in [(3.0, 0.3, 0.95), (1.6, 0.1, 0.7)] {
        for ep in 0..4u64 {
            let (cleared, other) = run(0.01, 1.0, k, 95_000 + ep, 30);
            assert_eq!(cleared.len(), 30, "k {k} ep {ep}: the scripted player died");
            assert_eq!(other, 0.0, "a step that cleared no blind paid something");
            assert!(cleared.iter().any(|c| c.2) && cleared.iter().any(|c| !c.2));
            let mut inside = 0;
            for (reward, margin, _) in &cleared {
                assert_eq!(reward.to_bits(), (0.01 * margin).to_bits());
                if *margin > lo && *margin < hi {
                    inside += 1;
                }
            }
            // base chips x mult is k times the requirement; the played cards add a little
            assert!(inside >= 20, "k {k} ep {ep}: margins {:?}", cleared.iter().map(|c| c.1).collect::<Vec<_>>());
        }
    }
}

#[test]
fn the_cap_and_the_decades_setting() {
    // 400 times the requirement: capped at 1 with one decade, about 0.87 with three
    let (one, _) = run(0.01, 1.0, 400.0, 96_000, 12);
    assert!(one.iter().all(|c| c.0 == 0.01 && c.1 == 1.0));
    let (three, _) = run(0.01, 3.0, 400.0, 96_000, 12);
    assert!(three.iter().all(|c| c.1 > 0.85 && c.1 < 0.95 && c.0.to_bits() == (0.01 * c.1).to_bits()));
}

#[test]
fn the_default_is_off_and_changes_nothing() {
    assert_eq!(EnvConfig::default().reward.margin_coef, 0.0);
    assert_eq!(EnvConfig::default().reward.margin_decades, 1.0);
    // coefficient 0: no step of a 20-blind run pays anything under the margin-only config
    let (cleared, other) = run(0.0, 1.0, 3.0, 97_000, 20);
    assert_eq!(cleared.len(), 20);
    assert!(cleared.iter().all(|c| c.0 == 0.0) && other == 0.0);
    // and a run with the default reward pays bit for bit the same with the key at its default
    let pay = |set: bool| {
        let mut cfg = EnvConfig::default().with_obs_version(5);
        cfg.endless = true;
        if set {
            cfg.reward.margin_coef = 0.0;
            cfg.reward.margin_decades = 2.5;
        }
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(97_001));
        let mut v = Vec::new();
        let mut steps = 0;
        while !e.done && e.game.ante <= 9 && steps < 4000 {
            let a = scripted(&mut e, 16.0);
            v.push(e.step(&a).unwrap().reward.to_bits());
            steps += 1;
        }
        v
    };
    assert_eq!(pay(false), pay(true));
}
