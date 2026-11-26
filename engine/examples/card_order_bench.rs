//! Card-order solver micro-benchmark (single thread, CPU only).
//!
//! 1. `preview_subsets_into` (the unarranged previews every subset of the hand) against
//!    `preview_subsets_best_order_into` (every subset under ITS best arrangement), in
//!    microseconds per call, for 0 / 3 / 5 jokers and 8-card and 10-card hands.
//! 2. `Game::best_card_order` on single plays: ns per call, split into order-insensitive
//!    boards (one traced evaluation) and order-sensitive ones (the search runs), with the
//!    mean number of scoring passes and the share of plays the arrangement changes.
//!
//! States are harvested from live runs like `preview_bench` (injected jokers drawn from a
//! mixed pool, half of them order-relevant ones, a few real hands played so that hands
//! have levels and scaling jokers have grown).
//!
//! Run: cargo run --release --example card_order_bench [-- N_STATES REPS]

use balatro_engine::content;
use balatro_engine::game::{Game, State};
use balatro_engine::jokers::JokerKind;
use balatro_engine::preview::{PlayPreview, Subset};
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

const GENERIC: &[&str] = &[
    "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_half", "j_misprint", "j_banner",
    "j_mystic_summit", "j_abstract", "j_supernova", "j_green_joker", "j_ride_the_bus",
    "j_constellation", "j_hologram", "j_obelisk", "j_flash", "j_runner", "j_square", "j_castle",
    "j_dna", "j_steel_joker", "j_blackboard", "j_bull", "j_acrobat", "j_card_sharp",
    "j_loyalty_card", "j_stencil", "j_baseball", "j_triplet_rhino", "j_duo", "j_trio", "j_tribe",
    "j_order", "j_family",
];

const ORDER_RELEVANT: &[&str] = &[
    "j_hanging_chad", "j_photograph", "j_raised_fist", "j_baron", "j_shoot_the_moon", "j_mime",
    "j_triboulet", "j_smiley", "j_scholar", "j_fibonacci", "j_even_steven", "j_odd_todd",
    "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_bloodstone",
    "j_idol", "j_ancient", "j_walkie_talkie", "j_onyx_agate", "j_hack", "j_sock_and_buskin",
    "j_scary_face", "j_arrowhead", "j_hiker", "j_wee", "j_lucky_cat", "j_blueprint",
    "j_brainstorm", "j_dusk", "j_selzer",
];

fn unlocked() -> std::collections::HashSet<String> {
    content::JOKERS.iter().map(|j| j.key.to_string()).collect()
}

fn harvest(n_jokers: usize, n_states: usize, hand_size_extra: usize) -> Vec<Game> {
    let mut out = Vec::new();
    let mut rng = Rng(0xA5A5_1234_DEAD_BEEF ^ ((n_jokers as u64 + 1) * 7919) ^ ((hand_size_extra as u64) << 33));
    let generic: Vec<&str> = GENERIC.iter().copied().filter(|k| JokerKind::from_key(k).is_some()).collect();
    let rel: Vec<&str> = ORDER_RELEVANT.iter().copied().filter(|k| JokerKind::from_key(k).is_some()).collect();
    let mut seed_i = 0u64;
    while out.len() < n_states {
        seed_i += 1;
        let seed = format!("COB{n_jokers}{seed_i:05}");
        let mut g = Game::new_run_deck_staked(&seed, None, unlocked(), 1, (seed_i % 15) as u8);
        g.joker_slots = 8;
        while g.jokers.len() < n_jokers {
            let pool = if rng.below(2) == 0 { &rel } else { &generic };
            g.debug_add_joker(pool[rng.below(pool.len())], None);
        }
        g.hand_size += hand_size_extra as i64;
        g.select_blind();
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

fn best_of(states: &[Game], reps: usize, mut f: impl FnMut(&Game)) -> f64 {
    let mut sum = 0.0;
    for g in states {
        f(g); // warm-up
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let t = Instant::now();
            f(g);
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
        }
        sum += best;
    }
    sum / states.len() as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_states: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(80);
    let reps: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(15);
    println!("card order bench: {n_states} states x {reps} reps, single thread");
    println!();
    println!("every-subset preview, microseconds per call (best-of mean over states)");
    println!(
        "{:>8} {:>6} {:>8} {:>16} {:>16} {:>8}",
        "jokers", "hand", "rows", "unarranged us", "best-order us", "ratio"
    );
    for (nj, extra) in [(0usize, 0usize), (3, 0), (5, 0), (3, 2), (5, 2)] {
        let states = harvest(nj, n_states, extra);
        let mut buf: Vec<PlayPreview> = Vec::new();
        let base = best_of(&states, reps, |g| {
            g.preview_subsets_into(&mut buf);
            black_box(&buf);
        });
        balatro_engine::card_order::reset_solver_counters();
        let ord = best_of(&states, reps, |g| {
            g.preview_subsets_best_order_into(&mut buf);
            black_box(&buf);
        });
        let (solves, searches, passes) = balatro_engine::card_order::solver_counters();
        println!("         reasons [-,hc,photo,rf,played,held]: {:?}", balatro_engine::card_order::solver_reasons());
        println!(
            "         search ran on {:.2}% of the {} solved rows, {:.3} scoring passes per row",
            100.0 * searches as f64 / solves as f64,
            solves,
            passes as f64 / solves as f64
        );
        let rows = balatro_engine::preview::rows_for_hand(states[0].hand.len());
        println!(
            "{nj:>8} {:>6} {rows:>8} {base:>16.1} {ord:>16.1} {:>8.2}",
            states[0].hand.len(),
            ord / base
        );
    }

    // Single plays.
    println!();
    println!("best_card_order on single 5-card plays (5 jokers, half of them order-relevant)");
    let states = harvest(5, n_states, 0);
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let (mut ns_ins, mut n_ins, mut ns_sens, mut n_sens, mut changed, mut evals_sens) =
        (0.0f64, 0usize, 0.0f64, 0usize, 0usize, 0usize);
    for g in &states {
        for _ in 0..40 {
            let mut slots: Vec<usize> = (0..g.hand.len()).collect();
            for i in (1..slots.len()).rev() {
                slots.swap(i, rng.below(i + 1));
            }
            let k = 1 + rng.below(5);
            let mut pos = slots[..k].to_vec();
            pos.sort_unstable();
            if Subset::from_positions(&pos).is_none() {
                continue;
            }
            let _ = g.best_card_order(&pos);
            let mut best_ns = f64::INFINITY;
            let mut res = None;
            for _ in 0..5 {
                let t = Instant::now();
                let r = g.best_card_order(&pos);
                best_ns = best_ns.min(t.elapsed().as_secs_f64() * 1e9);
                res = black_box(r);
            }
            let Some(r) = res else { continue };
            if r.evals == 1 {
                ns_ins += best_ns;
                n_ins += 1;
            } else {
                ns_sens += best_ns;
                n_sens += 1;
                evals_sens += r.evals as usize;
            }
            changed += r.changed as usize;
        }
    }
    let total = n_ins + n_sens;
    println!(
        "  {} plays: {:.1}% need one scoring pass ({:.0} ns per call); {:.1}% run the search ({:.0} ns per call, {:.2} scoring passes on average); arrangement changed on {:.2}%",
        total,
        100.0 * n_ins as f64 / total as f64,
        ns_ins / n_ins.max(1) as f64,
        100.0 * n_sens as f64 / total as f64,
        ns_sens / n_sens.max(1) as f64,
        evals_sens as f64 / n_sens.max(1) as f64,
        100.0 * changed as f64 / total as f64
    );
    // reference: one plain luck-free preview of the same plays
    let mut plain = 0.0;
    let mut cnt = 0usize;
    for g in states.iter().take(20) {
        for k in 1..=5usize {
            let pos: Vec<usize> = (0..k).collect();
            let _ = g.preview_play(&pos, balatro_engine::preview::PreviewMode::LuckFree);
            let t = Instant::now();
            for _ in 0..5 {
                black_box(g.preview_play(&pos, balatro_engine::preview::PreviewMode::LuckFree));
            }
            plain += t.elapsed().as_secs_f64() * 1e9 / 5.0;
            cnt += 1;
        }
    }
    println!("  reference: one plain preview_play call {:.0} ns (includes building the batch preparation)", plain / cnt as f64);
}
