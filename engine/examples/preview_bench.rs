//! Score-preview micro-benchmark: microseconds per `preview_subsets` call
//! (218 subsets of an 8-card hand), single thread.
//!
//! States are harvested from live runs: injected jokers (mixed kinds —
//! scaling / retrigger / copy / RNG / flat), optionally a couple of real
//! hands played so scaling jokers have grown, then the hand-selection state
//! is cloned. Reported for 0, 3 and 5 jokers.
//!
//! Run: cargo run --release --example preview_bench [-- N_STATES REPS]

use balatro_engine::content;
use balatro_engine::game::{Game, State};
use balatro_engine::item_gen::Edition;
use balatro_engine::jokers::JokerKind;
use balatro_engine::hand_eval::{evaluate_poker_hand, EvalContext};
use balatro_engine::hand_fast::fast_eval;
use balatro_engine::preview::{base_subsets, PlayPreview, PreviewMode};
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Mixed joker pool (all implemented, includes scaling / retrigger / copy).
const POOL: &[&str] = &[
    "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_half", "j_misprint", "j_banner",
    "j_mystic_summit", "j_abstract", "j_scary_face", "j_smiley", "j_even_steven", "j_odd_todd",
    "j_scholar", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
    "j_supernova", "j_green_joker", "j_ride_the_bus", "j_constellation", "j_hologram",
    "j_obelisk", "j_lucky_cat", "j_flash", "j_wee", "j_runner", "j_square", "j_castle",
    "j_blueprint", "j_brainstorm", "j_hack", "j_sock_and_buskin", "j_mime", "j_dusk",
    "j_selzer", "j_hanging_chad", "j_baron", "j_photograph", "j_bloodstone", "j_business",
    "j_hiker", "j_dna", "j_vampire", "j_steel_joker", "j_raised_fist", "j_blackboard",
    "j_bull", "j_acrobat", "j_card_sharp", "j_loyalty_card", "j_ancient", "j_idol",
    "j_triboulet", "j_shoot_the_moon", "j_stencil", "j_baseball", "j_fibonacci",
    "j_walkie_talkie", "j_triplet_rhino", "j_duo", "j_trio", "j_tribe", "j_order", "j_family",
];

fn unlocked() -> std::collections::HashSet<String> {
    content::JOKERS.iter().map(|j| j.key.to_string()).collect()
}

fn harvest(n_jokers: usize, n_states: usize) -> Vec<Game> {
    let mut out = Vec::new();
    let mut rng = Rng(0xA5A5_1234_DEAD_BEEF ^ (n_jokers as u64 + 1) * 7919);
    let pool: Vec<&str> =
        POOL.iter().copied().filter(|k| JokerKind::from_key(k).is_some()).collect();
    let mut seed_i = 0u64;
    while out.len() < n_states {
        seed_i += 1;
        let seed = format!("BEN{n_jokers}{seed_i:05}");
        let mut g = Game::new_run_deck_staked(&seed, None, unlocked(), 1, (seed_i % 15) as u8);
        while g.jokers.len() < n_jokers {
            let key = pool[rng.below(pool.len())];
            let ed = match rng.below(10) {
                0 => Some(Edition::Foil),
                1 => Some(Edition::Holo),
                2 => Some(Edition::Polychrome),
                _ => None,
            };
            g.debug_add_joker(key, ed);
        }
        g.select_blind();
        // Play 0-2 real hands so scaling jokers have state, harvest each
        // intermediate hand-selection state.
        for _ in 0..3 {
            if g.state != State::SelectingHand || g.hand.len() < 8 {
                break;
            }
            if rng.below(4) != 0 {
                out.push(g.clone());
            }
            if g.hands_left <= 1 {
                break;
            }
            let pos: Vec<usize> = (0..5).collect();
            let _ = g.play(pos);
        }
    }
    out.truncate(n_states);
    out
}

/// (mean of per-call means, mean of per-state best-of-reps) in microseconds.
/// The best-of figure filters scheduler / co-tenant noise on a shared
/// machine; the mean shows the typical cost.
fn time_batch(states: &[Game], reps: usize) -> (f64, f64, f64) {
    let mut buf: Vec<PlayPreview> = Vec::with_capacity(218);
    for g in states {
        g.preview_subsets_into(&mut buf); // warm-up
    }
    let (mut sum_mean, mut sum_min) = (0.0, 0.0);
    let mut mins: Vec<f64> = Vec::new();
    for g in states {
        let mut best = f64::INFINITY;
        let mut tot = 0.0;
        for _ in 0..reps {
            let t = Instant::now();
            g.preview_subsets_into(&mut buf);
            black_box(&buf);
            let us = t.elapsed().as_secs_f64() * 1e6;
            best = best.min(us);
            tot += us;
        }
        sum_mean += tot / reps as f64;
        sum_min += best;
        mins.push(best);
    }
    mins.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = states.len() as f64;
    (sum_mean / n, sum_min / n, mins[mins.len() / 2])
}

/// Reference cost of the "obvious" approach: clone the whole Game and replay
/// the real play per subset (what `PreviewMode::Exact` does).
fn time_exact_reference(states: &[Game], n: usize) -> f64 {
    let mut best = f64::INFINITY;
    for g in states.iter().take(n) {
        let t = Instant::now();
        for sub in base_subsets().iter() {
            black_box(g.preview_play(&sub.to_vec(), PreviewMode::Exact));
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e6);
    }
    best
}

/// Evaluator micro-benchmark: ns per call, original vs fast, over every
/// subset of the harvested hands.
fn evaluator_micro(states: &[Game]) -> (f64, f64) {
    let mut hands: Vec<Vec<balatro_engine::card::Card>> = Vec::new();
    for g in states {
        for sub in base_subsets().iter() {
            if sub.idx[..sub.len as usize].iter().all(|&i| (i as usize) < g.hand.len()) {
                hands.push(sub.idx[..sub.len as usize].iter().map(|&i| g.hand[i as usize]).collect());
            }
        }
    }
    let ctx = EvalContext::default();
    let (mut slow, mut fast) = (f64::INFINITY, f64::INFINITY);
    for _ in 0..5 {
        let t = Instant::now();
        for h in &hands {
            black_box(evaluate_poker_hand(h, ctx).top);
        }
        slow = slow.min(t.elapsed().as_secs_f64() * 1e9 / hands.len() as f64);
        let t = Instant::now();
        for h in &hands {
            black_box(fast_eval(h, ctx).top);
        }
        fast = fast.min(t.elapsed().as_secs_f64() * 1e9 / hands.len() as f64);
    }
    (slow, fast)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_states: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(120);
    let reps: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(40);
    println!("preview_subsets (218 subsets, 8-card hand), single thread, {n_states} states x {reps} reps");
    println!(
        "{:>8} {:>12} {:>16} {:>16} {:>12}",
        "jokers", "mean us", "best-of mean us", "best-of median", "ns/subset"
    );
    for nj in [0usize, 3, 5] {
        let states = harvest(nj, n_states);
        let (mean, best, med) = time_batch(&states, reps);
        println!("{nj:>8} {mean:>12.1} {best:>16.1} {med:>16.1} {:>12.0}", best * 1e3 / 218.0);
    }
    // A/B of the joker-dispatch skipping, interleaved, same states.
    println!();
    println!("dispatch skipping A/B (interleaved, best-of mean us): off -> on");
    for nj in [3usize, 5] {
        let states = harvest(nj, 60);
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for _ in 0..5 {
            balatro_engine::preview::set_dispatch_skipping_disabled(true);
            off.push(time_batch(&states, 12).1);
            balatro_engine::preview::set_dispatch_skipping_disabled(false);
            on.push(time_batch(&states, 12).1);
        }
        off.sort_by(|a, b| a.partial_cmp(b).unwrap());
        on.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "  {nj} jokers: {:.1} -> {:.1} us (medians of 5 interleaved rounds; {:.1}x)",
            off[2],
            on[2],
            off[2] / on[2]
        );
    }
    let states5 = harvest(5, 30);
    println!();
    println!(
        "reference: Exact mode (clone Game + replay play, per subset) x218, 5 jokers, best of 30 states: {:.0} us",
        time_exact_reference(&states5, 30)
    );
    let (slow, fast) = evaluator_micro(&states5);
    println!(
        "hand evaluator: evaluate_poker_hand {slow:.0} ns/call, fast_eval {fast:.0} ns/call ({:.1}x)",
        slow / fast
    );
}
