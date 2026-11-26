//! Solver-driven jokerless bot: best-subset play + discard-the-rest rule.
//! Measures round win rates and throughput. Boss rounds stop the run
//! (boss effects not modeled yet).
//! Run: cargo run --release --example solver_bot

use balatro_engine::game::{BlindState, Game, State};
use balatro_engine::hand_eval::EvalContext;
use balatro_engine::solver::{best_play, non_contributing};
use std::time::Instant;

fn main() {
    let n_runs = 2_000;
    let t0 = Instant::now();
    let (mut small_wins, mut big_wins, mut games) = (0u64, 0u64, 0u64);
    for i in 0..n_runs {
        let seed = format!("SOLVE{i:03}");
        let mut g = Game::new_run(&seed);
        games += 1;
        let mut safety = 0;
        loop {
            safety += 1;
            if safety > 300 {
                break;
            }
            match g.state {
                State::BlindSelect => {
                    if g.blind_states[1] == BlindState::Defeated {
                        break; // stop before boss
                    }
                    g.select_blind();
                }
                State::SelectingHand => {
                    let ctx = EvalContext::default();
                    let (subset, est) = best_play(&g.hand, &g.levels, ctx);
                    let need = g.blind.as_ref().unwrap().chips - g.chips;
                    if est < need && est < 150.0 && g.discards_left > 0 && g.hands_left > 1 {
                        let mut junk = non_contributing(&g.hand, &subset);
                        junk.truncate(5);
                        if junk.is_empty() {
                            g.play(subset);
                        } else {
                            g.discard(junk);
                        }
                    } else {
                        g.play(subset);
                    }
                }
                State::RoundEval => {
                    match g.blind.as_ref().unwrap().kind {
                        balatro_engine::game::BlindKind::Small => small_wins += 1,
                        balatro_engine::game::BlindKind::Big => big_wins += 1,
                        _ => {}
                    }
                    g.cash_out();
                }
                State::Shop => g.end_shop(),
                State::PackOpen => g.pack_skip(),
                State::GameOver => break,
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{} jokerless runs in {:.2}s ({:.0} runs/sec)",
        games,
        dt,
        games as f64 / dt
    );
    println!(
        "small blind won: {:.1}%  big blind won: {:.1}%",
        100.0 * small_wins as f64 / games as f64,
        100.0 * big_wins as f64 / games as f64
    );
}
