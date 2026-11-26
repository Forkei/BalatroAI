//! Per-piece A/B micro-benchmarks of the env-layer optimisations, single
//! thread, on realistic states (greedy+solver policy, mixed decks).
//!
//! "legacy" = what every env-step used to pay in the vec env:
//!   * `step()` -> validate rebuilds the pre-step masks, the stall guard builds
//!     post-step masks, and the export builds them a 3rd time
//!   * `deck_phi` twice per step even when deck_quality_coef == 0
//!   * one seed String per env per step
//!   * `obs()` (15 Vec allocations) + stacking copy into the batch
//! "new" = `step_masked(Some(pre))` (1 mask build), phi skipped, no seed String,
//! `obs_into` straight into the batch row.
//!
//! Run: cargo run --release --example bench_pieces

use balatro_engine::game::State;
use balatro_env::core::{self, Action, EnvConfig, EnvCore, Masks};
use balatro_env::packed::*;
use std::hint::black_box;
use std::time::Instant;

fn policy(e: &EnvCore, rng: &mut u64) -> Action {
    let mut next = |m: usize| {
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*rng >> 33) as usize) % m
    };
    match e.game.state {
        State::SelectingHand => {
            let (subset, _) =
                balatro_engine::solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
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
    }
}

/// Pre-compute (state-before, action) pairs along greedy trajectories so both
/// variants replay exactly the same engine work and the policy cost is excluded.
fn corpus(n_steps: usize) -> Vec<(balatro_engine::game::Game, Action)> {
    let mut out = Vec::new();
    let mut rng = 1u64;
    let mut seed = 0u64;
    let mut e = EnvCore::new(EnvConfig::default());
    while out.len() < n_steps {
        if e.done {
            seed += 1;
            e.reset(&core::seed_from_int(seed));
        }
        let a = policy(&e, &mut rng);
        out.push((e.game.clone(), a.clone()));
        e.step(&a).expect("legal");
    }
    out
}

fn time<F: FnMut()>(rounds: usize, mut f: F) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..rounds {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn main() {
    let n = 4000;
    let corp = corpus(n);
    let cfg = EnvConfig::default();
    println!("corpus: {n} realistic (state, action) pairs\n");

    // Shared scratch EnvCore we re-seat the game into (a Game clone is the
    // same cost in both variants and is excluded by timing around it).
    let mut e = EnvCore::new(cfg.clone());

    // ---- 1. masks(): cost of ONE build ------------------------------------
    let mut tot_masks = 0.0;
    let mut tot_phi = 0.0;
    let mut tot_seed = 0.0;
    let mut tot_obs_old = 0.0;
    let mut tot_obs_new = 0.0;
    let mut tot_step_legacy = 0.0;
    let mut tot_step_new = 0.0;
    let mut acc = 0usize;

    let mut batch_f = vec![0.0f32; OBS_F];
    let mut batch_i = vec![0i64; OBS_I];
    let mut mb = vec![0u8; MASK_B];
    let mut mi = vec![0i32; MASK_I];
    // emulate the old stack_obs target: 15 growing Vecs
    let mut stack: Vec<Vec<f32>> = (0..10).map(|_| Vec::with_capacity(n * 1100)).collect();
    let mut stack_i: Vec<Vec<i64>> = (0..5).map(|_| Vec::with_capacity(n * 16)).collect();

    let rounds = 5;
    for _ in 0..rounds {
        let mut r_masks = 0.0;
        let mut r_phi = 0.0;
        let mut r_seed = 0.0;
        let mut r_obs_old = 0.0;
        let mut r_obs_new = 0.0;
        let mut r_leg = 0.0;
        let mut r_new = 0.0;
        for (g, a) in &corp {
            e.game = g.clone();
            e.done = false;
            e.steps = 0;
            let t = Instant::now();
            let m = e.masks();
            r_masks += t.elapsed().as_secs_f64();
            acc += m.action_type[0] as usize;

            let t = Instant::now();
            let p = core::deck_phi(&e.game);
            r_phi += t.elapsed().as_secs_f64();
            acc += p as usize;

            let t = Instant::now();
            let s = core::seed_from_int(acc as u64 + 17);
            r_seed += t.elapsed().as_secs_f64();
            acc += s.len();

            // obs: old (alloc 15 Vecs + stack copy) vs new (obs_into a row)
            let t = Instant::now();
            let o = e.obs();
            for (i, f) in [
                &o.hand, &o.jokers, &o.consumables, &o.shop, &o.pack, &o.pack_effect,
                &o.deck_remaining, &o.deck_aux, &o.deck_mods, &o.global,
            ]
            .iter()
            .enumerate()
            {
                stack[i].extend_from_slice(f);
            }
            for (i, f) in [&o.jokers_id, &o.consumables_id, &o.shop_id, &o.pack_id, &o.global_ids]
                .iter()
                .enumerate()
            {
                stack_i[i].extend_from_slice(f);
            }
            r_obs_old += t.elapsed().as_secs_f64();
            let t = Instant::now();
            e.obs_into(&mut batch_f, &mut batch_i);
            r_obs_new += t.elapsed().as_secs_f64();
            acc += batch_f[0] as usize;
            if stack[0].len() > n * 400 {
                for v in &mut stack {
                    v.clear();
                }
                for v in &mut stack_i {
                    v.clear();
                }
            }

            // full per-env-step engine+export work, legacy vs new; the order
            // alternates per state so neither variant systematically runs on
            // the colder cache.
            let pre: Masks = e.masks();
            let snapshot = g.clone();
            for pass in 0..2 {
                let legacy_first = (acc + pass) % 2 == 0;
                let is_legacy = (pass == 0) == legacy_first;
                e.game = snapshot.clone();
                e.done = false;
                if is_legacy {
                    // step() (2 mask builds) + export masks() (3rd) + the two
                    // deck_phi calls the shaping branch used to pay always +
                    // the per-step seed String.
                    let t = Instant::now();
                    let _ = black_box(core::deck_phi(&e.game));
                    let out = e.step(a).unwrap();
                    let _ = black_box(core::deck_phi(&e.game));
                    let exported = e.masks();
                    let _s = core::seed_from_int(7);
                    r_leg += t.elapsed().as_secs_f64();
                    acc += out.terminated as usize + exported.action_type[1] as usize;
                } else {
                    let t = Instant::now();
                    let (out2, post) = e.step_masked(a, Some(&pre)).unwrap();
                    post.write_into(&mut mb, &mut mi);
                    r_new += t.elapsed().as_secs_f64();
                    acc += out2.terminated as usize;
                }
            }
        }
        tot_masks = f64::min(if tot_masks == 0.0 { f64::MAX } else { tot_masks }, r_masks);
        tot_phi = f64::min(if tot_phi == 0.0 { f64::MAX } else { tot_phi }, r_phi);
        tot_seed = f64::min(if tot_seed == 0.0 { f64::MAX } else { tot_seed }, r_seed);
        tot_obs_old = f64::min(if tot_obs_old == 0.0 { f64::MAX } else { tot_obs_old }, r_obs_old);
        tot_obs_new = f64::min(if tot_obs_new == 0.0 { f64::MAX } else { tot_obs_new }, r_obs_new);
        tot_step_legacy = f64::min(if tot_step_legacy == 0.0 { f64::MAX } else { tot_step_legacy }, r_leg);
        tot_step_new = f64::min(if tot_step_new == 0.0 { f64::MAX } else { tot_step_new }, r_new);
    }
    let _ = time(1, || {});
    let us = |x: f64| x * 1e6 / n as f64;
    println!("per-env-step costs (best of {rounds} rounds, single thread):");
    println!("  masks() build            : {:7.3} us   (legacy builds 3 per step -> {:.3} us, new 1 -> {:.3} us)",
        us(tot_masks), 3.0 * us(tot_masks), us(tot_masks));
    println!("  deck_phi x2 (legacy)     : {:7.3} us   (skipped when deck_quality_coef == 0)", 2.0 * us(tot_phi));
    println!("  per-step seed String     : {:7.3} us   (now only for envs that reset)", us(tot_seed));
    println!("  obs: obs()+stack copy    : {:7.3} us", us(tot_obs_old));
    println!("  obs: obs_into batch row  : {:7.3} us", us(tot_obs_new));
    println!("  step+export, legacy      : {:7.3} us   (step() + phi x2 + masks() + seed String)", us(tot_step_legacy));
    println!("  step+export, new         : {:7.3} us   (step_masked(Some(pre)) + write_into)", us(tot_step_new));
    println!("(checksum {acc})");
}
