//! Pure-Rust panel runner for the expert strategy program (no Python): plays a
//! seed panel with the ESP alone through the SAME env core, masks and action
//! validation as `BalatroVecEnv.expert_actions`, and writes rows in evalkit's CSV
//! format (`seed,won,final_ante,blinds,steps,moves,truncated,last_blind`) plus a
//! loss-digest file. Used for tuning and as the reference for the
//! Python path (`tests/expert_paths.rs` / `python/expert_eval.py --check`).
//!
//! cargo run --release --example esp_panel -- --panel ESP --n 1000 --stake 1 \
//!     --threads 6 --out rows.csv --digests digests.txt [--params file] [--auto-order 1] \
//!     [--boards boards.txt] [--rules 1]
//!
//! `--boards` writes one line per game (wins too): money, the most-played hand
//! type with its level, the highest-level type, and the jokers held at the end.
//! `--antes` writes the same kind of line (plus vouchers redeemed) at the start of
//! every ante reached, for trajectory comparisons of wins and losses.
//!
//! Panels: ESP (tune) `ESP{:05}`, ESH (hold) `ESH{:05}`, SOLVE `SOLVE{:04}`,
//! TST/DEV/FIN `{:05}`. Conditions equal the net's evaluation: obs_version 4,
//! unlock_mode random, Red deck.

use balatro_env::core::{Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::expert_py::lane_decide;
use balatro_expert::{kind, Expert, Params, Rule};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Row {
    pub seed: String,
    pub won: bool,
    pub final_ante: i32,
    pub blinds: u32,
    pub steps: u32,
    pub moves: u32,
    pub truncated: bool,
    pub last_blind: String,
    pub digest: String,
    /// End-of-game board: `seed won $money main=hand:Llevel:Pplayed top=hand:Llevel jokers=a,b,..`.
    pub board: String,
    /// One line per ante reached, taken at its first blind-select screen.
    pub antes: String,
    pub rules: Vec<u32>,
    pub illegal: u32,
    pub secs: f64,
}

pub fn seeds_of(panel: &str, first: usize, n: usize) -> Vec<String> {
    (first..first + n)
        .map(|i| match panel {
            "SOLVE" => format!("SOLVE{i:04}"),
            "ESP" => format!("ESP{i:05}"),
            "ESH" => format!("ESH{i:05}"),
            p => format!("{p}{i:05}"),
        })
        .collect()
}

pub fn make_config(stake: u8, auto_order: bool) -> EnvConfig {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.unlock_mode = UnlockMode::Random;
    cfg.stake = stake;
    cfg.auto_order = auto_order;
    cfg
}

/// Ante-start snapshot for `--antes` (read by the driver after the fact, never by
/// decision code): `seed won=WON? ante $money slots jokers main=type:Llevel:Pplayed
/// top=type:Llevel vouchers=a,b`. `WON?` is filled in at game end.
fn ante_line(seed: &str, g: &balatro_engine::game::Game) -> String {
    use balatro_engine::hand_eval::HAND_TYPES;
    let lv = |t| g.levels.get(t);
    let main = HAND_TYPES.iter().copied().max_by_key(|&t| lv(t).played).unwrap();
    let top = HAND_TYPES.iter().copied().max_by_key(|&t| lv(t).level).unwrap();
    let mut vs: Vec<&str> = g.item_ctx.used_vouchers.iter().map(|s| s.trim_start_matches("v_")).collect();
    vs.sort();
    format!(
        "{seed} won=WON? ante={} ${:.0} slots={} jokers={} main={:?}:L{}:P{} top={:?}:L{} vouchers={}\n",
        g.ante,
        g.dollars,
        g.joker_slots,
        g.jokers.iter().map(|j| j.kind.key().trim_start_matches("j_")).collect::<Vec<_>>().join(","),
        main,
        lv(main).level,
        lv(main).played,
        top,
        lv(top).level,
        vs.join(",")
    )
}

pub fn play_game(core: &mut EnvCore, seed: &str, expert: &mut Expert, kinds: u32, step_cap: u32) -> Row {
    let t0 = Instant::now();
    core.reset(seed);
    expert.new_game();
    let mut rules = vec![0u32; Rule::ALL.len()];
    let (mut blinds, mut steps, mut moves, mut illegal) = (0u32, 0u32, 0u32, 0u32);
    let mut last_blind = String::new();
    let mut truncated = false;
    let mut masks = core.masks();
    let mut antes = String::new();
    let mut last_ante = 0;
    while !core.done {
        if let Some(b) = &core.game.blind {
            last_blind = b.key.clone();
        }
        if core.game.state == balatro_engine::game::State::BlindSelect && core.game.ante != last_ante {
            last_ante = core.game.ante;
            antes.push_str(&ante_line(seed, &core.game));
        }
        let o = lane_decide(expert, core, &masks, kinds);
        rules[o.rule as usize] += 1;
        if o.illegal {
            illegal += 1;
            eprintln!("ILLEGAL {seed} step {steps} state {:?}: {}", core.game.state, o.note);
        }
        let a = match o.action {
            Some(a) => a,
            None => core.legal_actions_upto(1).into_iter().next().expect("a legal action"),
        };
        if matches!(a, Action::MoveJoker(..)) {
            moves += 1;
        }
        let (out, post) = core.step_masked(&a, Some(&masks)).expect("validated action");
        masks = post;
        steps += 1;
        if out.blind_cleared {
            blinds += 1;
        }
        if !out.terminated && steps >= step_cap {
            truncated = true;
            break;
        }
        if out.truncated {
            truncated = true;
        }
    }
    let won = core.game.won && !truncated;
    let antes = antes.replace("WON?", if won { "1" } else { "0" });
    let board = {
        use balatro_engine::hand_eval::HAND_TYPES;
        let g = &core.game;
        let lv = |t| g.levels.get(t);
        let main = HAND_TYPES.iter().copied().max_by_key(|&t| lv(t).played).unwrap();
        let top = HAND_TYPES.iter().copied().max_by_key(|&t| lv(t).level).unwrap();
        format!(
            "{} {} ${:.0} main={:?}:L{}:P{} top={:?}:L{} jokers={}",
            seed,
            won as u8,
            g.dollars,
            main,
            lv(main).level,
            lv(main).played,
            top,
            lv(top).level,
            g.jokers.iter().map(|j| j.kind.key().trim_start_matches("j_")).collect::<Vec<_>>().join(",")
        )
    };
    Row {
        board,
        antes,
        seed: seed.to_string(),
        won,
        final_ante: core.game.ante,
        blinds,
        steps,
        moves,
        truncated,
        last_blind,
        digest: if won { String::new() } else { expert.digest().map(|d| d.to_line()).unwrap_or_default() },
        rules,
        illegal,
        secs: t0.elapsed().as_secs_f64(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: &str| -> String {
        args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned().unwrap_or(d.to_string())
    };
    let panel = get("--panel", "ESP");
    let first: usize = get("--first", "0").parse().unwrap();
    let n: usize = get("--n", "100").parse().unwrap();
    let stake: u8 = get("--stake", "1").parse().unwrap();
    let threads: usize = get("--threads", "6").parse().unwrap();
    let auto_order = get("--auto-order", "1") == "1";
    let step_cap: u32 = get("--step-cap", "4000").parse().unwrap();
    let kinds = kind::parse(&get("--kinds", "all")).unwrap_or(kind::ALL);
    let params = match get("--params", "").as_str() {
        "" => Params::default(),
        p => Params::from_text(&std::fs::read_to_string(p).expect("params file")).expect("params"),
    };
    let seeds = seeds_of(&panel, first, n);
    let cfg = make_config(stake, auto_order);
    let next = AtomicUsize::new(0);
    let rows: Mutex<Vec<Row>> = Mutex::new(Vec::new());
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let mut core = EnvCore::new(cfg.clone());
                let mut ex = Expert::new(params.clone());
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= seeds.len() {
                        break;
                    }
                    let r = play_game(&mut core, &seeds[i], &mut ex, kinds, step_cap);
                    rows.lock().unwrap().push(r);
                }
            });
        }
    });
    let wall = t0.elapsed().as_secs_f64();
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| a.seed.cmp(&b.seed));
    let n = rows.len() as f64;
    let wins = rows.iter().filter(|r| r.won).count() as f64;
    let p = wins / n;
    let ante: f64 = rows.iter().map(|r| r.final_ante as f64).sum::<f64>() / n;
    let cpu: f64 = rows.iter().map(|r| r.secs).sum();
    println!(
        "{panel}[{first}:{}] stake={stake} win {:.4} +/- {:.4}  ante {:.3}  truncated {}  illegal {}  \
         {:.2} games/s wall ({threads} threads), {:.2} games/s/core",
        first + rows.len(),
        p,
        1.96 * (p * (1.0 - p) / n).sqrt(),
        ante,
        rows.iter().filter(|r| r.truncated).count(),
        rows.iter().map(|r| r.illegal).sum::<u32>(),
        n / wall,
        n / cpu
    );
    let out = get("--out", "");
    if !out.is_empty() {
        let mut s = String::from("seed,won,final_ante,blinds,steps,moves,truncated,last_blind\n");
        for r in &rows {
            s.push_str(&format!(
                "{},{},{},{},{},{},{},{}\n",
                r.seed, r.won as u8, r.final_ante, r.blinds, r.steps, r.moves, r.truncated as u8, r.last_blind
            ));
        }
        std::fs::write(&out, s).unwrap();
    }
    let dg = get("--digests", "");
    if !dg.is_empty() {
        let mut s = String::new();
        for r in rows.iter().filter(|r| !r.won) {
            s.push_str(&format!("{} {}\n", r.seed, r.digest));
        }
        std::fs::write(&dg, s).unwrap();
    }
    let bf = get("--boards", "");
    if !bf.is_empty() {
        let s: String = rows.iter().map(|r| format!("{}\n", r.board)).collect();
        std::fs::write(&bf, s).unwrap();
    }
    let af = get("--antes", "");
    if !af.is_empty() {
        let s: String = rows.iter().map(|r| r.antes.as_str()).collect();
        std::fs::write(&af, s).unwrap();
    }
    {
        use balatro_expert::view::calc::{PROF_N, PROF_NS};
        use std::sync::atomic::Ordering::Relaxed;
        for (nm, i) in [("board_value", 0), ("play_table", 1), ("tactician", 2), ("  world-part-of-board_value", 3)] {
            let (ns, c) = (PROF_NS[i].load(Relaxed) as f64, PROF_N[i].load(Relaxed) as f64);
            println!("  prof {nm}: {c:.0} calls, {:.2} ms/game, {:.3} ms/call", ns / 1e6 / rows.len() as f64, ns / 1e6 / c.max(1.0));
        }
    }
    let mut tot = vec![0u64; Rule::ALL.len()];
    for r in &rows {
        for (t, c) in tot.iter_mut().zip(&r.rules) {
            *t += *c as u64;
        }
    }
    if get("--rules", "0") == "1" {
        for (r, c) in Rule::ALL.iter().zip(&tot) {
            if *c > 0 {
                println!("  {:>8} {}", c, r.name());
            }
        }
    }
}
