//! Cost of `auto_card_order` on the env step (CPU only, single thread, no Python).
//!
//! 1. `obs_into` per SelectingHand state with the key off and on (the `sub_play` rows are
//!    then each subset's best-arrangement preview).
//! 2. Whole episodes with a greedy play policy (the solver's best play), obs built every
//!    step: env steps per second with the key off and on, same seeds.
//!
//! Run: cargo run --release --example bench_card_order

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

fn cfg(auto: bool) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(4);
    c.unlock_mode = UnlockMode::Random;
    c.auto_order = true;
    c.auto_card_order = auto;
    c
}

fn policy(e: &mut EnvCore, rng: &mut Rng) -> Action {
    let legal = e.legal_actions();
    match e.game.state {
        State::SelectingHand if rng.unit() < 0.85 => {
            let (subset, _) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
            let a = Action::Play(subset);
            if e.validate(&a).is_ok() {
                a
            } else {
                legal[rng.below(legal.len())].clone()
            }
        }
        State::BlindSelect => Action::SelectBlind,
        State::RoundEval => Action::CashOut,
        State::Shop => {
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
    }
}

fn main() {
    // harvest hand states (auto_order on so the jokers are arranged like in training)
    let mut states: Vec<EnvCore> = Vec::new();
    let mut ep = 0u64;
    let mut rng = Rng(7);
    while states.len() < 1500 {
        let mut e = EnvCore::new(cfg(false));
        e.reset(&seed_from_int(500 + ep));
        for _ in 0..400 {
            if e.game.state == State::SelectingHand && rng.below(4) == 0 {
                states.push(e.clone());
            }
            if e.done {
                break;
            }
            let a = policy(&mut e, &mut rng);
            if e.step(&a).is_err() {
                break;
            }
        }
        ep += 1;
    }
    let mean_jokers = states.iter().map(|e| e.game.jokers.len()).sum::<usize>() as f64 / states.len() as f64;
    println!("{} SelectingHand states, mean jokers {:.2}", states.len(), mean_jokers);
    let mut f = vec![0f32; OBS_F];
    let mut ids = vec![0i64; OBS_I];
    let reps = 5;
    let mut us = [0f64; 2];
    for (k, auto) in [false, true].into_iter().enumerate() {
        let mut set = states.clone();
        for e in set.iter_mut() {
            e.config.auto_card_order = auto;
        }
        for e in &set {
            e.obs_into(&mut f, &mut ids); // warm
        }
        let t0 = Instant::now();
        for _ in 0..reps {
            for e in &set {
                e.obs_into(&mut f, &mut ids);
            }
        }
        us[k] = t0.elapsed().as_secs_f64() * 1e6 / (reps * set.len()) as f64;
        println!("  obs_into, SelectingHand, auto_card_order={auto:5}: {:8.2} us", us[k]);
    }
    println!("  auto_card_order adds {:.2} us per hand state ({:.2}x)", us[1] - us[0], us[1] / us[0]);

    // whole episodes, same seeds
    println!();
    println!("whole episodes (greedy plays, obs built every step), 150 episodes of up to 500 steps");
    let mut sps = [0f64; 2];
    for (k, auto) in [false, true].into_iter().enumerate() {
        let mut steps = 0usize;
        let mut play_steps = 0usize;
        let t0 = Instant::now();
        for ep in 0..150u64 {
            let mut e = EnvCore::new(cfg(auto));
            e.reset(&seed_from_int(1000 + ep));
            let mut rng = Rng(ep * 31 + 5);
            for _ in 0..500 {
                if e.done {
                    break;
                }
                let a = policy(&mut e, &mut rng);
                play_steps += matches!(a, Action::Play(_)) as usize;
                if e.step(&a).is_err() {
                    break;
                }
                e.obs_into(&mut f, &mut ids);
                steps += 1;
            }
        }
        let el = t0.elapsed().as_secs_f64();
        sps[k] = steps as f64 / el;
        println!(
            "  auto_card_order={auto:5}: {steps} steps ({play_steps} plays) in {el:.2} s = {:.0} steps/s ({:.2} us per step)",
            sps[k],
            el * 1e6 / steps as f64
        );
    }
    println!("  throughput ratio on / off: {:.3}", sps[1] / sps[0]);
}
