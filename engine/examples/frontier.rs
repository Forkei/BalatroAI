//! Naneinf frontier study (CPU only). See docs/NANEINF_FRONTIER.md.
//!
//!   cargo run --release --example frontier -- engines      # hand-built engine library + ablations
//!   cargo run --release --example frontier -- specs        # boards for the LuaJIT oracle (tools/frontier)
//!   cargo run --release --example frontier -- ladder       # blind requirement ladder by ante
//!   cargo run --release --example frontier -- search ...   # simulated-annealing ceiling table
//!   cargo run --release --example frontier -- reach        # reachability arithmetic
//!   cargo run --release --example frontier -- agent        # place the agent's stored results on the log axis

#[path = "frontier/common.rs"]
mod common;
#[path = "frontier/engines.rs"]
mod engines;
#[path = "frontier/search.rs"]
mod search;
#[path = "frontier/reach.rs"]
mod reach;

use common::*;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("engines");
    match cmd {
        "engines" => cmd_engines(),
        "specs" => cmd_specs(&args[1..]),
        "check" => cmd_check(&args[1..]),
        "explain" => cmd_explain(&args[1..]),
        "search" => cmd_search(&args[1..]),
        "ladder" => cmd_ladder(),
        "agent" => cmd_agent(&args[1..]),
        "reach" => cmd_reach(&args[1..]),
        other => {
            eprintln!("unknown command {other}");
            std::process::exit(2);
        }
    }
}

fn cmd_engines() {
    let mut ws = Ws::new();
    let lib = engines::library(&mut ws);
    for e in &lib {
        let (p, pos) = ws.best(&e.board);
        println!("== {} {} [{}]", e.id, e.title, e.board.name);
        println!("   spec: {}", e.board.to_spec());
        println!(
            "   best play {:?} -> {} chips {:.4e} mult {:.4e} log10(score) = {}",
            pos,
            p.hand.name(),
            p.chips,
            p.mult,
            fmt_l(balatro_engine::frontier::log_score(&p))
        );
        for (label, l) in ablations(&mut ws, &e.board) {
            println!("   {:<50} {}", label, fmt_l(l));
        }
    }
}

/// Ablation table of every board spec line found in the files (annealer output).
fn cmd_explain(files: &[String]) {
    let mut ws = Ws::new();
    for f in files {
        for l in std::fs::read_to_string(f).unwrap().lines() {
            let Some(sp) = l.split("spec: ").nth(1) else { continue };
            let b = balatro_engine::frontier::Board::parse(sp.trim()).with_best_play(&mut ws.g);
            let base = ws.l(&b);
            println!("== {} L={}", b.name, fmt_l(base));
            for (label, l) in ablations(&mut ws, &b) {
                println!("   {:<46} {}  (drop {})", label, fmt_l(l), if base.is_finite() { format!("{:.1}", base - l) } else { "n/a".into() });
            }
        }
    }
}

/// Compare oracle rows (`FR <spec> <hand> <score>`) with the engine, print every row.
fn cmd_check(files: &[String]) {
    let mut ws = Ws::new();
    for f in files {
        for l in std::fs::read_to_string(f).unwrap().lines() {
            let c: Vec<&str> = l.split('\t').collect();
            if c.len() < 4 {
                continue;
            }
            let b = balatro_engine::frontier::Board::parse(c[1]);
            let p = ws.played(&b);
            let want: f64 = match c[3] { "inf" => f64::INFINITY, s => s.parse().unwrap() };
            println!(
                "{} {:<10} engine {:.6e} oracle {:.6e} {}",
                if p.score == want { "OK  " } else { "DIFF" },
                b.name, p.score, want, if p.hand.name() != c[2] { "HAND-MISMATCH" } else { "" }
            );
        }
    }
}

/// Board specs for the LuaJIT oracle: the engine library plus every board spec
/// line found in the given files (annealer output lines `... spec: <board>`).
fn cmd_specs(files: &[String]) {
    let mut ws = Ws::new();
    for e in engines::library(&mut ws) {
        println!("{}", e.board.to_spec());
    }
    for f in files {
        for l in std::fs::read_to_string(f).unwrap().lines() {
            let sp = if let Some(sp) = l.split("spec: ").nth(1) {
                sp.trim()
            } else if l.contains('|') && !l.starts_with('#') {
                l.trim()
            } else {
                continue;
            };
            let b = balatro_engine::frontier::Board::parse(sp);
            println!("{}", b.with_best_play(&mut ws.g).to_spec());
        }
    }
}

fn budgets() -> Vec<search::Budget> {
    let b = |name, slots, hand, mods, dups, levels, planets, jedit, events, obs, plasma| search::Budget {
        name, slots, hand, mods, dups, levels, planets, jedit, events, obs, plasma, dupj: false, ban: vec![], max_total: usize::MAX, max_legend: usize::MAX,
    };
    let mut v = vec![
        //  name        slots hand mods dups lvls plan jed  events obs  plasma
        b("B0-ante8",      5,   8,   6,   2,  20,   0,  2,   20, false, false),
        b("B1-mid",        5,   8,  15,   6,  40,   4,  3,   60, true,  false),
        b("B2-strong",     5,   9,  30,  15,  80,  12,  4,  150, true,  true),
        b("B3-neg6",       6,  10,  60,  30, 150,  30,  5,  300, true,  true),
        b("B4-neg8",       8,  10, 120,  60, 300,  60,  8,  600, true,  true),
        b("B5-wide",       8,  12, 300, 100, 600, 150,  8, 1500, true,  true),
        b("B6-unbounded",  8,  12, 400, 200,2000,1500,  8,10000, true,  true),
        // what the simulator's own economy can have supplied by ante A (docs/NANEINF_FRONTIER.md section 5)
        b("Bnat12",        5,   9,  25,   4,  35,   4,  2,   25, true,  true),
        b("Bnat20",        5,  10,  45,   7,  60,   6,  3,   45, true,  true),
        b("Bnat38",        5,  10,  70,  10, 100,  10,  3,   80, true,  true),
        b("Bnat38+Perkeo", 5,  10,  70,  10, 100, 342,  3,   80, true,  true),
        // Perkeo hoards that the reach MC says are actually possible: Perkeo + Telescope + Observatory
        // all offered by ante 24 (7% of runs) -> at most 9 x (39 - 24) = 135 Planets; by ante 16 (2%) -> 207
        b("Bnat24+Perkeo", 5,  10,  55,   8,  75, 135,  3,   60, true,  true),
        b("Bnat16+Perkeo", 5,  10,  35,   5,  48, 207,  3,   35, true,  true),
        // B5 with the countable resources (mods, dups, levels, planets, events) scaled up
        b("B5x2",          8,  12, 600, 200,1200, 300,  8, 3000, true,  true),
        b("B5x4",          8,  12, 600, 200,2400, 600,  8, 6000, true,  true),
        b("B5x8",          8,  12, 600, 200,4800,1200,  8,12000, true,  true),
    ];
    // REALISTIC-SLOT rows ("R"): at most 8 jokers in total including negatives,
    // hand size at most 10 (base 8 + Paint Brush + Palette), ONE legendary
    // (one Soul). Same countable resources as the abstract class they follow.
    let real: Vec<search::Budget> = [
        ("B2r-strong", 5, 9, 30, 15, 80, 12, 4, 150),
        ("B4r-neg8", 5, 10, 120, 60, 300, 60, 8, 600),
        ("B5xr2-hand10", 5, 10, 600, 200, 1200, 300, 8, 3000),
        ("B5xr4-hand10", 5, 10, 600, 200, 2400, 600, 8, 6000),
        ("B5xr8-hand10", 5, 10, 600, 200, 4800, 1200, 8, 12000),
        ("B6r-hand10", 5, 10, 400, 200, 2000, 1500, 8, 10000),
    ]
    .iter()
    .map(|&(name, slots, hand, mods, dups, levels, planets, jedit, events)| search::Budget {
        max_total: 8,
        max_legend: 1,
        ..b(name, slots, hand, mods, dups, levels, planets, jedit, events, true, true)
    })
    .collect();
    v.extend(real);
    // duplicate-joker variants (Ring Master buys duplicates, then is sold)
    let dup: Vec<search::Budget> = v
        .iter()
        .filter(|b| matches!(b.name, "B2-strong" | "B4-neg8" | "B6-unbounded"))
        .map(|b| search::Budget {
            name: match b.name {
                "B2-strong" => "B2d-strong+dupJ",
                "B4-neg8" => "B4d-neg8+dupJ",
                _ => "B6d-unbounded+dupJ",
            },
            dupj: true,
            ..b.clone()
        })
        .collect();
    v.extend(dup);
    v
}

fn cmd_search(args: &[String]) {
    let mut secs = 60u64;
    let mut threads = 6usize;
    let mut only: Vec<String> = Vec::new();
    let mut seed = 1u64;
    let mut ban: Vec<String> = Vec::new();
    let mut label = String::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ban" => { ban = args[i + 1].split(',').map(|x| x.to_string()).collect(); i += 1; }
            "--label" => { label = args[i + 1].clone(); i += 1; }
            "--secs" => { secs = args[i + 1].parse().unwrap(); i += 1; }
            "--threads" => { threads = args[i + 1].parse::<usize>().unwrap().min(6); i += 1; }
            "--budget" => { only.push(args[i + 1].clone()); i += 1; }
            "--seed" => { seed = args[i + 1].parse().unwrap(); i += 1; }
            _ => {}
        }
        i += 1;
    }
    println!("# frontier search: {secs}s per budget, {threads} threads");
    for mut b in budgets() {
        if !only.is_empty() && !only.iter().any(|o| b.name.starts_with(o.as_str())) {
            continue;
        }
        if !ban.is_empty() {
            b.ban = ban.clone();
            b.name = Box::leak(format!("{}[{}]", b.name, label).into_boxed_str());
        }
        let (found, evals) = search::run_budget(&b, secs, threads, seed);
        let cx = search::Ctx::new(b.clone());
        let mut ws = Ws::new();
        println!("## {} {:?}", b.name, b);
        println!("evals {evals}");
        for (k, f) in found.iter().enumerate() {
            let board = f.g.to_board(&cx, b.name);
            let (p, pos) = ws.best(&board);
            println!(
                "run {k}: L={} (best play {:?} {}) spec: {}",
                fmt_l(f.l), pos, p.hand.name(), board.to_spec()
            );
        }
    }
}

fn cmd_ladder() {
    use balatro_engine::game::get_blind_amount;
    println!("| ante | scaling 1: Small | Boss x2 | Violet x6 | scaling 2: Boss x2 | scaling 3: Boss x2 |");
    println!("|---|---|---|---|---|---|");
    let f = |x: f64| if x.is_nan() { "NaN (unclearable)".to_string() } else { format!("{:.2}", x.log10()) };
    for a in 1..=40 {
        let b1 = get_blind_amount(a, 1);
        let b2 = get_blind_amount(a, 2);
        let b3 = get_blind_amount(a, 3);
        println!(
            "| {a} | {} | {} | {} | {} | {} |",
            f(b1), f(b1 * 2.0), f(b1 * 6.0), f(b2 * 2.0), f(b3 * 2.0)
        );
    }
    for sc in 1..=3u8 {
        let last = (1..=60).filter(|&a| get_blind_amount(a, sc).is_finite()).max().unwrap();
        println!("scaling {sc}: last finite ante {last}; ante {} blind amount = {}", last + 1, get_blind_amount(last + 1, sc));
    }
}

fn parse_agent_log(path: &str) -> Vec<(i32, bool)> {
    let txt = std::fs::read_to_string(path).unwrap_or_default();
    let mut v = Vec::new();
    for l in txt.lines() {
        if let Some(r) = l.split("reached ante ").nth(1) {
            let ante: i32 = r.split(' ').next().unwrap().parse().unwrap();
            v.push((ante, r.contains("won-by-8=True")));
        }
    }
    v
}

fn cmd_agent(args: &[String]) {
    use balatro_engine::game::get_blind_amount;
    let path = args.first().cloned().unwrap_or_else(|| "endless100.log".into());
    let v = parse_agent_log(&path);
    println!("# agent endless evaluation: {} games from {path}", v.len());
    let n = v.len() as f64;
    let mean = v.iter().map(|x| x.0 as f64).sum::<f64>() / n;
    println!("mean final ante {mean:.2}, max {}, won-by-8 {}", v.iter().map(|x| x.0).max().unwrap_or(0), v.iter().filter(|x| x.1).count());
    println!("| final ante | games | boss-x2 requirement of the last cleared ante (log10) | requirement of the ante it died in (log10) |");
    println!("|---|---|---|---|");
    for a in 1..=14 {
        let c = v.iter().filter(|x| x.0 == a).count();
        if c == 0 {
            continue;
        }
        let lo = if a > 1 { get_blind_amount(a - 1, 1) * 2.0 } else { 0.0 };
        let hi = get_blind_amount(a, 1) * 2.0;
        println!("| {a} | {c} | {:.2} | {:.2} |", if lo > 0.0 { lo.log10() } else { 0.0 }, hi.log10());
    }
}

fn cmd_reach(args: &[String]) {
    let mut n = 400usize;
    let mut threads = 4usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => { n = args[i + 1].parse().unwrap(); i += 1; }
            "--threads" => { threads = args[i + 1].parse::<usize>().unwrap().min(6); i += 1; }
            _ => {}
        }
        i += 1;
    }
    let antes = 38;
    let at = [4, 8, 12, 16, 24, 38];
    for &rr in &[0u32, 4] {
        let t0 = std::time::Instant::now();
        let sm = reach::run_many(n, antes, rr, threads, &format!("r{rr}"));
        println!("## {n} seeds, ante 1..={antes}, {rr} extra rerolls per shop ({:.1}s)", t0.elapsed().as_secs_f64());
        println!("P(piece offered at least once by ante {:?}):", at);
        for k in [
            "j_baron", "j_mime", "j_blueprint", "j_brainstorm", "j_triboulet", "j_photograph", "j_hanging_chad",
            "j_sock_and_buskin", "j_ring_master", "j_perkeo", "c_soul", "c_chariot", "c_deja_vu", "c_cryptid",
            "c_justice", "c_black_hole", "pc_any", "pc_seal_Red", "pc_edition_Polychrome", "pc_m_steel", "pc_m_glass", "c_aura", "v_telescope", "v_observatory", "v_hone", "v_glow_up",
            "v_paint_brush", "v_palette", "c_wraith", "c_judgement", "c_the_wheel_of_fortune", "c_ankh", "c_sigil", "c_ouija",
        ] {
            let p = sm.p_by(k, &at);
            println!("  {:<22} {}", k, p.iter().map(|x| format!("{:.2}", x)).collect::<Vec<_>>().join("  "));
        }
        let sets: Vec<(&str, Vec<(&str, usize)>)> = vec![
            ("E01-lite  Baron+Mime + steel/red-seal King base + 3 Cryptid", vec![("j_baron",1),("j_mime",1),("c_chariot",1),("c_deja_vu",1),("c_cryptid",3)]),
            ("E01 full  + Blueprint + Brainstorm", vec![("j_baron",1),("j_mime",1),("j_blueprint",1),("j_brainstorm",1),("c_chariot",1),("c_deja_vu",1),("c_cryptid",3)]),
            ("E01 jokers only (Baron, Mime, Blueprint, Brainstorm)", vec![("j_baron",1),("j_mime",1),("j_blueprint",1),("j_brainstorm",1)]),
            ("E06 Perkeo (via Soul) + Telescope + Observatory", vec![("j_perkeo",1),("v_telescope",1),("v_observatory",1)]),
            ("E06 Perkeo (via Soul) alone", vec![("j_perkeo",1)]),
            ("any legendary via Soul", vec![("c_soul",1)]),
            ("E02 Triboulet (via Soul) + Blueprint, Brainstorm, Sock, Chad, 5 Deja Vu, 2 Cryptid", vec![("j_triboulet",1),("j_blueprint",1),("j_brainstorm",1),("j_sock_and_buskin",1),("j_hanging_chad",1),("c_deja_vu",5),("c_cryptid",2)]),
        ];
        println!("Ante by which the whole piece set has been offered (p10 / median / p90; '-' = not within ante {antes}):");
        for (name, pieces) in &sets {
            let (a, b, c) = sm.set_ante(pieces);
            let f = |x: Option<i32>| x.map(|v| v.to_string()).unwrap_or("-".into());
            println!("  {:<100} {} / {} / {}", name, f(a), f(b), f(c));
        }
        // Perkeo hoard size distribution (review finding 5): the hoard can start
        // only once Perkeo AND Telescope -> Observatory have all been offered
        // (ante A); 3 shops per ante and at most 3 negative Planet copies per
        // shop exit (Perkeo + Blueprint + Brainstorm) make 9 Planets per ante,
        // so a run completing at ante A has a hoard bound of 9 x (39 - A) (342 only for A = 1);
        // the table lists the SMALLEST bound among the runs that complete by A.
        {
            let a = sm.set_antes(&[("j_perkeo", 1), ("v_telescope", 1), ("v_observatory", 1)]);
            println!("Perkeo hoard upper bound by the ante A at which Perkeo + Telescope + Observatory are all offered ({} seeds):", a.len());
            println!("  {:>6} {:>12} {:>14} {:>18} {:>22}", "by A", "P(complete)", "hoard bound >=", "+log10 (Observ.)", "+log10 with Plasma");
            for &lim in &[4, 8, 12, 16, 24, 38] {
                let p = a.iter().filter(|&&x| x <= lim).count() as f64 / a.len() as f64;
                let hoard = 9 * (39 - lim);
                println!("  {:>6} {:>12.3} {:>14} {:>18.1} {:>22.1}", lim, p, hoard, 0.176 * hoard as f64, 2.0 * 0.176 * hoard as f64);
            }
            let exp: f64 = a.iter().map(|&x| if x == i32::MAX { 0.0 } else { 9.0 * (39 - x) as f64 }).sum::<f64>() / a.len() as f64;
            println!("  expected maximum hoard over all runs (0 when the set never completes): {exp:.1} Planets");
        }
        println!("mean sightings per ante: celestial packs {:.2}, planets in them {:.2}, negative jokers {:.3}, polychrome jokers {:.3}",
            sm.per_seed.iter().map(|s| s.celestial_packs[1..=antes as usize].iter().sum::<u32>() as f64).sum::<f64>() / n as f64 / antes as f64,
            sm.per_seed.iter().map(|s| s.planets_offered[1..=antes as usize].iter().sum::<u32>() as f64).sum::<f64>() / n as f64 / antes as f64,
            sm.per_seed.iter().map(|s| s.neg_jokers[1..=antes as usize].iter().sum::<u32>() as f64).sum::<f64>() / n as f64 / antes as f64,
            sm.per_seed.iter().map(|s| s.poly_jokers[1..=antes as usize].iter().sum::<u32>() as f64).sum::<f64>() / n as f64 / antes as f64);
        println!("mean shops simulated per run {:.1}", sm.per_seed.iter().map(|s| s.shops as f64).sum::<f64>() / n as f64);
        println!("mean sightings per ante (all packs opened and skipped; shop slots incl. rerolls):");
        println!("  {:<22} {:>8} {:>8} {:>8} {:>10}", "piece", "ante1-8", "ante9-16", "ante17-38", "total/38");
        for k in ["j_baron", "j_mime", "j_blueprint", "j_brainstorm", "j_dusk", "j_selzer", "j_hack", "j_sock_and_buskin",
            "j_hanging_chad", "j_photograph", "j_ring_master", "c_chariot", "c_justice", "c_deja_vu", "c_cryptid",
            "c_aura", "c_wraith", "c_black_hole", "pc_any", "pc_seal_Red", "pc_edition_Polychrome", "pc_m_steel", "pc_m_glass"] {
            println!("  {:<22} {:>8.3} {:>8.3} {:>8.3} {:>10.2}", k, sm.rate(k, 1, 8), sm.rate(k, 9, 16), sm.rate(k, 17, 38),
                sm.rate(k, 1, 38) * 38.0);
        }
    }
}
