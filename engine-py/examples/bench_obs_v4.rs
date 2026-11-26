//! Cost of obs v4 per SelectingHand state, on states from random play (jokers,
//! hand levels, bosses). Single thread, no Python.
//! Run: cargo run --release --example bench_obs_v4

use balatro_engine::game::State;
use balatro_engine::solver;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::packed::{OBS_F, OBS_I};
use std::time::Instant;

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

fn step_policy(e: &mut EnvCore, rng: &mut Rng) -> bool {
    if e.done {
        return false;
    }
    let state = e.game.state;
    if state == State::SelectingHand && rng.unit() < 0.2 {
        if let Some(b) = e.game.blind.as_ref() {
            e.game.chips = (b.chips - 1.0).max(0.0);
        }
    }
    let legal = e.legal_actions();
    let a = match state {
        State::SelectingHand if rng.unit() < 0.8 => {
            let (subset, _) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
            let a = Action::Play(subset);
            if e.validate(&a).is_ok() { a } else { legal[rng.below(legal.len())].clone() }
        }
        State::BlindSelect => Action::SelectBlind,
        State::RoundEval => Action::CashOut,
        State::Shop => {
            // buy jokers eagerly so states carry jokers
            let buys: Vec<&Action> = legal.iter().filter(|a| matches!(a, Action::Buy(_))).collect();
            if !buys.is_empty() && rng.unit() < 0.8 {
                buys[rng.below(buys.len())].clone()
            } else if rng.unit() < 0.5 {
                Action::EndShop
            } else {
                legal[rng.below(legal.len())].clone()
            }
        }
        _ => legal[rng.below(legal.len())].clone(),
    };
    e.step(&a).is_ok()
}

fn main() {
    let mut states: Vec<EnvCore> = Vec::new();
    let mut other: Vec<EnvCore> = Vec::new();
    let mut ep = 0u64;
    let mut rng = Rng(7);
    while states.len() < 3000 {
        let mut cfg = EnvConfig::default().with_obs_version(4);
        cfg.unlock_mode = UnlockMode::Random;
        cfg.stake = 1 + (ep % 3) as u8;
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(500 + ep));
        for _ in 0..400 {
            if e.game.state == State::SelectingHand {
                if rng.below(4) == 0 {
                    states.push(e.clone());
                }
            } else if rng.below(8) == 0 && other.len() < 3000 {
                other.push(e.clone());
            }
            if !step_policy(&mut e, &mut rng) {
                break;
            }
        }
        ep += 1;
    }
    let mean_jokers = states.iter().map(|e| e.game.jokers.len()).sum::<usize>() as f64 / states.len() as f64;
    println!("{} SelectingHand states ({} others), mean jokers {:.2}", states.len(), other.len(), mean_jokers);

    let mut f = vec![0f32; OBS_F];
    let mut ids = vec![0i64; OBS_I];
    let reps = 5;
    let time = |label: &str, set: &[EnvCore], mut cfgf: Box<dyn FnMut(&mut EnvCore)>, f: &mut Vec<f32>, ids: &mut Vec<i64>| -> f64 {
        let mut set: Vec<EnvCore> = set.to_vec();
        for e in set.iter_mut() {
            cfgf(e);
        }
        let t0 = Instant::now();
        for _ in 0..reps {
            for e in &set {
                e.obs_into(f, ids);
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / (reps * set.len()) as f64;
        println!("  {label:34}: {us:7.2} us / obs_into");
        us
    };
    println!("SelectingHand states:");
    let v3 = time("v3", &states, Box::new(|e| e.config = EnvConfig::default()), &mut f, &mut ids);
    let off = time("v4 preview=false", &states, Box::new(|e| e.config.preview = false), &mut f, &mut ids);
    let on = time("v4 preview=true", &states, Box::new(|e| e.config.preview = true), &mut f, &mut ids);
    println!("  preview adds {:.2} us per hand state; other v4 fields add {:.2} us", on - off, off - v3);
    // raw engine preview
    let mut buf = Vec::new();
    let t0 = Instant::now();
    for _ in 0..reps {
        for e in &states {
            e.game.preview_subsets_into(&mut buf);
        }
    }
    println!(
        "  raw Game::preview_subsets_into      : {:7.2} us / state",
        t0.elapsed().as_secs_f64() * 1e6 / (reps * states.len()) as f64
    );
    println!("Non-hand states:");
    let v3o = time("v3", &other, Box::new(|e| e.config = EnvConfig::default()), &mut f, &mut ids);
    let ono = time("v4", &other, Box::new(|_| {}), &mut f, &mut ids);
    println!("  v4 adds {:.2} us per non-hand state", ono - v3o);
}
