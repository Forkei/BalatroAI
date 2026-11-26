//! Env-only throughput of the lean array path in pure Rust (no Python, no NN):
//! a scripted greedy+random policy is run once (untimed) to record per-step
//! action arrays for N envs; the same actions are then replayed through a fresh
//! VecCore with the same seeds while ONLY `step_arrays` is timed.
//!
//! Run: cargo run --release --example bench_vec -- [N] [threads] [steps] [reps]
//! Defaults: N=512 threads=8 steps=120 reps=5.

use balatro_engine::game::State;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::packed::*;
use balatro_env::vecenv::{ActionsIn, OutBufs, VecCore};
use std::time::Instant;

fn encode(core: &EnvCore, a: &Action) -> Option<(i64, i64, i64, [i64; 3], i64)> {
    balatro_env::vecenv::encode_row(core, a)
}

fn scripted(e: &EnvCore, rng: &mut u64) -> Option<Action> {
    let mut next = |m: usize| {
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*rng >> 33) as usize) % m
    };
    match e.game.state {
        State::SelectingHand => {
            let g = &e.game;
            let (subset, est) = balatro_engine::solver::best_play(&g.hand, &g.levels, g.eval_ctx());
            let need = g.blind.as_ref().map(|b| (b.chips - g.chips).max(0.0)).unwrap_or(0.0)
                / g.hands_left.max(1) as f64;
            if g.discards_left > 0 && g.hands_left > 1 && est < need {
                // weak hand: discard everything outside the best subset
                let mut idx: Vec<usize> =
                    (0..g.hand.len().min(8)).filter(|i| !subset.contains(i)).collect();
                idx.truncate(5);
                if !idx.is_empty() {
                    let a = Action::Discard(idx);
                    if encode(&e, &a).is_some() && e.validate(&a).is_ok() {
                        return Some(a);
                    }
                }
            }
            let a = Action::Play(subset);
            if encode(&e, &a).is_some() && e.validate(&a).is_ok() {
                return Some(a);
            }
            None // -> fallback row
        }
        State::Shop => {
            let acts = e.legal_actions();
            let buys: Vec<&Action> = acts
                .iter()
                .filter(|a| matches!(a, Action::Buy(_) | Action::OpenPack(_)))
                .collect();
            if !buys.is_empty() && next(5) != 0 {
                Some((*buys[next(buys.len())]).clone())
            } else {
                Some(Action::EndShop)
            }
        }
        State::PackOpen => Some(Action::SkipPack),
        State::BlindSelect => Some(Action::SelectBlind),
        State::RoundEval => Some(Action::CashOut),
        State::GameOver => unreachable!(),
    }
}

struct Trace {
    a_type: Vec<Vec<i64>>,
    a_sub: Vec<Vec<i64>>,
    a_ptr: Vec<Vec<i64>>,
    a_tgt: Vec<Vec<i64>>,
    a_ntgt: Vec<Vec<i64>>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (n, threads, steps, reps) = (arg(1, 512), arg(2, 8), arg(3, 120), arg(4, 5));
    let mut cfg = EnvConfig::default();
    cfg.unlock_mode = UnlockMode::Random;
    let seeds: Vec<String> = (0..n).map(|i| seed_from_int(500_000 + i as u64)).collect();

    // ---- record (untimed) ----
    let mut vec = VecCore::new(n, cfg.clone(), Some(threads)).unwrap();
    let mut out = OutBufs::new(n);
    let p = out.ptrs();
    vec.reset_arrays(&seeds, &p);
    let mut tr = Trace { a_type: vec![], a_sub: vec![], a_ptr: vec![], a_tgt: vec![], a_ntgt: vec![] };
    let mut rng = 12345u64;
    let mut episodes = 0usize;
    for _ in 0..steps {
        let mut a_type = vec![-1i64; n];
        let mut a_sub = vec![-1i64; n];
        let mut a_ptr = vec![-1i64; n];
        let mut a_tgt = vec![-1i64; n * MAX_TGT];
        let mut a_ntgt = vec![0i64; n];
        for i in 0..n {
            if let Some(a) = scripted(&vec.slots[i].core, &mut rng) {
                if let Some((t, s, p, tg, nt)) = encode(&vec.slots[i].core, &a) {
                    a_type[i] = t;
                    a_sub[i] = s;
                    a_ptr[i] = p;
                    a_tgt[i * MAX_TGT..(i + 1) * MAX_TGT].copy_from_slice(&tg);
                    a_ntgt[i] = nt;
                }
            }
        }
        let act = ActionsIn { a_type: &a_type, a_sub: &a_sub, a_ptr: &a_ptr, a_tgt: &a_tgt, a_ntgt: &a_ntgt };
        let p = out.ptrs();
        episodes += vec.step_arrays(&act, &p).expect("step");
        tr.a_type.push(a_type);
        tr.a_sub.push(a_sub);
        tr.a_ptr.push(a_ptr);
        tr.a_tgt.push(a_tgt);
        tr.a_ntgt.push(a_ntgt);
    }
    let fallback_rows: usize = tr.a_type.iter().map(|v| v.iter().filter(|&&t| t < 0).count()).sum();
    println!(
        "trace: {steps} steps x {n} envs, {episodes} episodes ended, {fallback_rows} fallback rows ({:.1}%)",
        100.0 * fallback_rows as f64 / (steps * n) as f64
    );

    // ---- replay (timed) ----
    let mut rates = Vec::new();
    let mut last_prof = None;
    for rep in 0..reps {
        let mut vec = VecCore::new(n, cfg.clone(), Some(threads)).unwrap();
        let mut out = OutBufs::new(n);
        let p = out.ptrs();
        vec.reset_arrays(&seeds, &p);
        // warm-up: 10 steps untimed
        let warm = 10.min(steps);
        let step_once = |vec: &mut VecCore, out: &mut OutBufs, s: usize| {
            let act = ActionsIn {
                a_type: &tr.a_type[s],
                a_sub: &tr.a_sub[s],
                a_ptr: &tr.a_ptr[s],
                a_tgt: &tr.a_tgt[s],
                a_ntgt: &tr.a_ntgt[s],
            };
            let p = out.ptrs();
            vec.step_arrays(&act, &p).expect("replay step");
        };
        for s in 0..warm {
            step_once(&mut vec, &mut out, s);
        }
        vec.profile = rep == reps - 1;
        let t = Instant::now();
        for s in warm..steps {
            step_once(&mut vec, &mut out, s);
        }
        let dt = t.elapsed().as_secs_f64();
        let steps_timed = ((steps - warm) * n) as f64;
        rates.push(steps_timed / dt);
        if vec.profile {
            last_prof = Some((vec.take_prof(true), dt, steps_timed));
        }
    }
    rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = rates[rates.len() / 2];
    println!(
        "step_arrays N={n} threads={threads}: median {:.0} env-steps/s ({:.2} us/env-step wall), best {:.0}, worst {:.0}",
        med,
        1e6 / med,
        rates.last().unwrap(),
        rates[0]
    );
    if let Some((p, dt, st)) = last_prof {
        let per = |ns: u64| ns as f64 / 1e3 / st; // CPU-us per env-step
        println!(
            "breakdown (last rep, profile on; wall {:.2} us/env-step): plan(seq) {:.3} | decode {:.3} | engine step {:.3} | auto-reset {:.3} | obs+mask write {:.3}  (CPU-us per env-step; threads sum)",
            dt * 1e6 / st,
            per(p.plan_ns),
            per(p.decode_ns),
            per(p.step_ns),
            per(p.reset_ns),
            per(p.write_ns)
        );
        let cpu = per(p.decode_ns) + per(p.step_ns) + per(p.reset_ns) + per(p.write_ns);
        println!(
            "  parallel-region wall {:.2} us/env-step vs CPU sum/threads {:.2} us (fork/join + imbalance = remainder)",
            p.wall_ns as f64 / 1e3 / st,
            cpu / threads as f64
        );
    }
}
