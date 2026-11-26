//! Throughput probe: pure-Rust core stepping (no Python), greedy policy.
//! Run: cargo run --release --example bench

use balatro_env::core::{self, Action, EnvConfig, EnvCore};
use balatro_engine::game::State;
use std::time::Instant;

fn main() {
    let mut steps = 0u64;
    let mut obs_builds = 0u64;
    let mut episodes = 0u64;
    let mut lcg: u64 = 1;
    let mut next = |m: usize| {
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((lcg >> 33) as usize) % m
    };
    let t0 = Instant::now();
    let mut e = EnvCore::new(EnvConfig::default());
    let mut seed_n = 0u64;
    let mut obs_time = std::time::Duration::ZERO;
    while t0.elapsed().as_secs_f64() < 5.0 {
        if e.done {
            seed_n += 1;
            episodes += 1;
            e.reset(&core::seed_from_int(seed_n));
        }
        let a = match e.game.state {
            State::SelectingHand => {
                let (subset, _) = balatro_engine::solver::best_play(
                    &e.game.hand,
                    &e.game.levels,
                    e.game.eval_ctx(),
                );
                let a = Action::Play(subset);
                if e.validate(&a).is_ok() {
                    a
                } else {
                    let acts = e.legal_actions();
                    acts[next(acts.len())].clone()
                }
            }
            State::Shop => {
                let acts = e.legal_actions();
                let buys: Vec<&Action> = acts
                    .iter()
                    .filter(|a| matches!(a, Action::Buy(_) | Action::OpenPack(_)))
                    .collect();
                if !buys.is_empty() && next(2) == 0 {
                    (*buys[next(buys.len())]).clone()
                } else {
                    Action::EndShop
                }
            }
            State::PackOpen => Action::SkipPack,
            State::BlindSelect => Action::SelectBlind,
            State::RoundEval => Action::CashOut,
            State::GameOver => unreachable!(),
        };
        e.step(&a).expect("legal");
        let ot = Instant::now();
        let o = e.obs();
        std::hint::black_box(&o.global);
        obs_time += ot.elapsed();
        obs_builds += 1;
        steps += 1;
    }
    let wall = t0.elapsed().as_secs_f64();
    println!(
        "greedy policy (incl. solver + obs build): {:.0} steps/s over {steps} steps, {episodes} episodes",
        steps as f64 / wall
    );
    println!(
        "obs build alone: {:.1} us/step ({:.0} builds/s)",
        obs_time.as_secs_f64() * 1e6 / obs_builds as f64,
        obs_builds as f64 / obs_time.as_secs_f64()
    );

    // Raw step throughput: cheap fixed policy (play first card), no obs.
    let mut e = EnvCore::new(EnvConfig::default());
    let mut steps2 = 0u64;
    let mut seed2 = 100_000u64;
    let t1 = Instant::now();
    while t1.elapsed().as_secs_f64() < 3.0 {
        if e.done {
            seed2 += 1;
            e.reset(&core::seed_from_int(seed2));
        }
        let a = match e.game.state {
            State::SelectingHand => Action::Play(vec![0]),
            State::BlindSelect => Action::SelectBlind,
            State::RoundEval => Action::CashOut,
            State::Shop => Action::EndShop,
            State::PackOpen => Action::SkipPack,
            State::GameOver => unreachable!(),
        };
        e.step(&a).expect("legal");
        steps2 += 1;
    }
    println!(
        "raw core step (play-first-card, no obs): {:.0} steps/s",
        steps2 as f64 / t1.elapsed().as_secs_f64()
    );
}
