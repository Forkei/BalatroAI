//! Engine throughput benchmark: full jokerless rounds per second.
//! Run: cargo run --release --example throughput

use balatro_engine::game::{Game, State};
use std::time::Instant;

fn main() {
    let seeds: Vec<String> = (0..10_000).map(|i| format!("BENCH{i:03}")).collect();

    // Fixed policy: discard 6-8 before first play while discards remain,
    // then play first five. Mirrors the parity-trace policy.
    let t0 = Instant::now();
    let mut actions: u64 = 0;
    let mut rounds: u64 = 0;
    let mut wins: u64 = 0;
    for seed in &seeds {
        let mut g = Game::new_run(seed);
        let mut safety = 0;
        loop {
            safety += 1;
            if safety > 200 {
                break;
            }
            match g.state {
                State::BlindSelect => {
                    if g.blind_states[1] == balatro_engine::game::BlindState::Defeated {
                        break; // stop before boss (not modeled yet)
                    }
                    g.select_blind();
                    rounds += 1;
                }
                State::SelectingHand => {
                    let fresh = g.hands_left == g.round_resets_hands;
                    if fresh && g.discards_left > 0 && g.hand.len() >= 8 {
                        g.discard(vec![5, 6, 7]);
                    } else {
                        g.play(vec![0, 1, 2, 3, 4]);
                    }
                }
                State::RoundEval => {
                    wins += 1;
                    g.cash_out();
                }
                State::Shop => g.end_shop(),
                State::PackOpen => g.pack_skip(),
                State::GameOver => break,
            }
            actions += 1;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{} runs, {} rounds, {} round-wins, {} actions in {:.3}s",
        seeds.len(),
        rounds,
        wins,
        actions,
        dt
    );
    println!(
        "{:.0} rounds/sec, {:.0} actions/sec, {:.1} us/action",
        rounds as f64 / dt,
        actions as f64 / dt,
        dt / actions as f64 * 1e6
    );
}
