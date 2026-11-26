//! Phase-0 heuristic baseline bot (the pre-RL calibration bot).
//!
//! Full Balatro-playing heuristic over the complete engine action API:
//! - Blind play: solver::best_play candidates re-scored EXACTLY by cloning
//!   the whole Game and applying the candidate play (joker effects, boss
//!   debuffs and card RNG all included — the chosen play then reproduces
//!   the same score on the real game, since the clone shares the RNG state).
//! - Discards: when the best playable score < remaining_requirement /
//!   hands_left and discards remain, discard the non-contributing cards
//!   (lowest ranks first).
//! - Shop: static joker tier list (xmult > scaling/retrigger > flat mult >
//!   chips; economy boosted early), voucher/pack/planet purchases with a
//!   simple interest-reserve rule, one reroll when rich and the shop is
//!   weak. Blind skip: never (v1).
//!
//! This bot's numbers are the RL gate (docs/ARCHITECTURE.md "Course
//! corrections" #1) and its rollouts the engine soak driver.
//!
//! Run: cargo run --release --example phase0 [-- N_FULL N_SHOPLESS]
//! Defaults: 2000 full runs (SOLVE0000..SOLVE1999), 200 shop-disabled runs.

use balatro_engine::card::Card;
use balatro_engine::consumables::planet_hand;
use balatro_engine::game::{BlindKind, Game, PackState, State};
use balatro_engine::hand_eval::EvalContext;
use balatro_engine::item_gen::center_set;
use balatro_engine::jokers::Joker;
use balatro_engine::solver;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::time::Instant;

static LAST_PANIC: Mutex<Option<String>> = Mutex::new(None);

// ---------------------------------------------------------------------------
// Joker tier list (static, derived from effect class).
// 5 = xmult / copy / top engines, 4 = scaling mult & retriggers (economy
// jokers are promoted to 4 while ante <= 3), 3 = flat mult, 2 = chips /
// small utility, 1 = situational, 0 = never buy (self-sabotaging for this
// bot: destroys jokers / removes discards / removes hands / shrinks hand).
// ---------------------------------------------------------------------------
fn joker_tier(key: &str, ante: i32) -> i32 {
    match key {
        // Never: destructive or anti-synergy with a 4-hand/4-discard bot.
        "j_madness" | "j_ceremonial" | "j_burglar" | "j_stuntman" | "j_troubadour" => 0,

        // Tier 5: xmult class, copy jokers, legendaries.
        "j_blueprint" | "j_brainstorm" | "j_triboulet" | "j_caino" | "j_yorick" | "j_perkeo"
        | "j_chicot" | "j_duo" | "j_trio" | "j_family" | "j_order" | "j_tribe" | "j_baron"
        | "j_ancient" | "j_idol" | "j_steel_joker" | "j_glass" | "j_hologram"
        | "j_constellation" | "j_campfire" | "j_acrobat" | "j_photograph" | "j_lucky_cat"
        | "j_flower_pot" | "j_seeing_double" | "j_drivers_license" | "j_bloodstone"
        | "j_baseball" | "j_cavendish" | "j_card_sharp" | "j_obelisk" | "j_vampire"
        | "j_throwback" | "j_hit_the_road" | "j_stencil" => 5,

        // Tier 4: scaling mult, retriggers, strong engines.
        "j_ride_the_bus" | "j_green_joker" | "j_red_card" | "j_supernova" | "j_abstract"
        | "j_fortune_teller" | "j_flash" | "j_trousers" | "j_castle" | "j_wee" | "j_runner"
        | "j_square" | "j_bull" | "j_dusk" | "j_hack" | "j_mime" | "j_sock_and_buskin"
        | "j_hanging_chad" | "j_selzer" | "j_loyalty_card" | "j_blackboard" | "j_ramen"
        | "j_astronomer" | "j_dna" | "j_hiker" => 4,

        // Economy: strong early (interest/tempo), weak late.
        "j_golden" | "j_ticket" | "j_business" | "j_cloud_9" | "j_delayed_grat" | "j_rocket"
        | "j_satellite" | "j_to_the_moon" | "j_reserved_parking" | "j_mail" | "j_faceless"
        | "j_rough_gem" | "j_gift" | "j_todo_list" | "j_matador" | "j_vagabond"
        | "j_diet_cola" => {
            if ante <= 3 {
                4
            } else {
                2
            }
        }

        // Tier 3: flat mult.
        "j_joker" | "j_jolly" | "j_zany" | "j_mad" | "j_crazy" | "j_droll" | "j_half"
        | "j_misprint" | "j_greedy_joker" | "j_lusty_joker" | "j_wrathful_joker"
        | "j_gluttenous_joker" | "j_even_steven" | "j_odd_todd" | "j_scholar" | "j_fibonacci"
        | "j_mystic_summit" | "j_raised_fist" | "j_smiley" | "j_walkie_talkie"
        | "j_gros_michel" | "j_popcorn" | "j_swashbuckler" | "j_shoot_the_moon"
        | "j_onyx_agate" | "j_bootstraps" | "j_riff_raff" | "j_cartomancer" => 3,

        // Tier 1: situational build-arounds this bot can't exploit.
        "j_four_fingers" | "j_shortcut" | "j_smeared" | "j_pareidolia" | "j_splash"
        | "j_invisible" | "j_ring_master" | "j_merry_andy" | "j_erosion" => 1,

        // Tier 2: chips and everything else (default).
        _ => 2,
    }
}

// ---------------------------------------------------------------------------
// Blind play.
// ---------------------------------------------------------------------------

/// Per-size best candidates by the solver's static estimate; the exact
/// clone-scoring pass runs on this shortlist. Keeping every size represented
/// matters for bosses like The Psychic (5-card plays only).
const K_PER_SIZE: usize = 10;

fn candidate_subsets(g: &Game) -> Vec<Vec<usize>> {
    let ctx = g.eval_ctx();
    let n = g.hand.len();
    let mut per: [Vec<(f64, Vec<usize>)>; 5] = Default::default();
    let mut idx: Vec<usize> = Vec::with_capacity(5);
    fn rec(
        start: usize,
        n: usize,
        idx: &mut Vec<usize>,
        g: &Game,
        ctx: EvalContext,
        per: &mut [Vec<(f64, Vec<usize>)>; 5],
    ) {
        if !idx.is_empty() {
            let est = solver::estimate_play(&g.hand, idx, &g.levels, ctx);
            per[idx.len() - 1].push((est, idx.clone()));
        }
        if idx.len() == 5 {
            return;
        }
        for i in start..n {
            idx.push(i);
            rec(i + 1, n, idx, g, ctx, per);
            idx.pop();
        }
    }
    rec(0, n, &mut idx, g, ctx, &mut per);
    let mut out = Vec::new();
    for v in per.iter_mut() {
        v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (_, s) in v.iter().take(K_PER_SIZE) {
            out.push(s.clone());
        }
    }
    out
}

/// Exact score of playing `subset` right now: clone the whole Game, apply
/// the play, read the result. Shares the RNG state with the real game, so
/// the chosen candidate replays identically.
fn exact_score(g: &Game, subset: &[usize]) -> f64 {
    let mut sim = g.clone();
    sim.play(subset.to_vec()).score
}

fn junk_value(c: &Card) -> i32 {
    if c.is_stone() {
        1000 // stones always score; never discard first
    } else {
        c.id
    }
}

/// Returns false when the position is unplayable (empty hand) — abort run.
fn play_or_discard(g: &mut Game, trace: &mut Vec<String>) -> bool {
    if g.hand.is_empty() {
        trace.push("ANOMALY: empty hand in SelectingHand".into());
        return false;
    }
    let cands = candidate_subsets(g);
    let mut best_subset: Vec<usize> = cands[0].clone();
    let mut best_score = -1.0;
    for s in &cands {
        let sc = exact_score(g, s);
        if sc > best_score {
            best_score = sc;
            best_subset = s.clone();
        }
    }
    let need = (g.blind.as_ref().unwrap().chips - g.chips).max(0.0);
    let per_hand = need / g.hands_left.max(1) as f64;
    if best_score < per_hand && g.discards_left > 0 {
        let mut junk: Vec<usize> = (0..g.hand.len())
            .filter(|i| !best_subset.contains(i))
            .collect();
        junk.sort_by_key(|&i| junk_value(&g.hand[i]));
        junk.truncate(5);
        junk.sort_unstable();
        if !junk.is_empty() {
            trace.push(format!("discard {junk:?}"));
            g.discard(junk);
            return true;
        }
    }
    trace.push(format!("play {best_subset:?} score={best_score}"));
    g.play(best_subset);
    true
}

// ---------------------------------------------------------------------------
// Shop policy.
// ---------------------------------------------------------------------------

/// Use money/planet consumables from the inventory, sell the rest (the bot
/// never holds targeted tarots across states). Returns true if it acted.
fn handle_consumables(g: &mut Game, trace: &mut Vec<String>) -> bool {
    for i in 0..g.consumables.len() {
        let key = g.consumables[i].key.clone();
        let usable_untargeted = planet_hand(&key).is_some()
            || matches!(key.as_str(), "c_hermit" | "c_temperance" | "c_black_hole")
            || (key == "c_judgement" && (g.jokers.len() as i64) < g.joker_slots);
        if usable_untargeted && g.use_consumable(i, Vec::new()) {
            trace.push(format!("use consumable {key}"));
            return true;
        }
        if !usable_untargeted && g.sell_consumable(i) {
            trace.push(format!("sell consumable {key}"));
            return true;
        }
    }
    false
}

fn shop_joker_candidate(g: &Game) -> Option<(usize, i32, i64)> {
    let shop = g.shop.as_ref()?;
    let mut best: Option<(usize, i32, i64)> = None;
    for (i, c) in shop.jokers.iter().enumerate() {
        if center_set(&c.center_key).unwrap_or("Default") != "Joker" {
            continue;
        }
        if Joker::by_key(&c.center_key).is_none() {
            continue; // engine placeholder: inert if bought — skip
        }
        let t = joker_tier(&c.center_key, g.ante);
        if t <= 0 {
            continue;
        }
        let better = match best {
            None => true,
            Some((_, bt, bc)) => t > bt || (t == bt && c.cost < bc),
        };
        if better {
            best = Some((i, t, c.cost));
        }
    }
    best
}

fn worst_owned_joker(g: &Game) -> Option<(usize, i32)> {
    let mut worst: Option<(usize, i32)> = None;
    for i in 0..g.jokers.len().min(g.joker_meta.len()) {
        if g.jokers[i].eternal {
            continue;
        }
        let m = &g.joker_meta[i];
        let t = if m.placeholder {
            -1
        } else {
            joker_tier(&m.key, g.ante)
        };
        if worst.map_or(true, |(_, wt)| t < wt) {
            worst = Some((i, t));
        }
    }
    worst
}

fn try_buy_joker(g: &mut Game, trace: &mut Vec<String>) -> bool {
    let Some((i, tier, cost)) = shop_joker_candidate(g) else {
        return false;
    };
    let affordable = cost as f64 <= g.dollars - g.bankrupt_at;
    if (g.jokers.len() as i64) < g.joker_slots {
        // Strong buys ignore the interest reserve: xmult/scaling class, or
        // an early empty board.
        let strong = tier >= 4 || g.jokers.len() < 3;
        if affordable && (strong || g.dollars - cost as f64 >= 25.0) {
            let key = g.shop.as_ref().unwrap().jokers[i].center_key.clone();
            if g.buy_joker(i) {
                trace.push(format!("buy joker {key} (tier {tier}, ${cost})"));
                return true;
            }
        }
        return false;
    }
    // Full: sell a strictly-dominated joker when a tier-better one is
    // affordable after the sale.
    if tier >= 3
        && let Some((w, wt)) = worst_owned_joker(g)
        && tier > wt
        && cost as f64 <= g.dollars + g.joker_sell_value(w) - g.bankrupt_at
    {
        let sold = g.joker_meta[w].key.clone();
        if g.sell_joker(w) {
            let key = g.shop.as_ref().unwrap().jokers[i].center_key.clone();
            if g.buy_joker(i) {
                trace.push(format!("swap joker {sold} -> {key} (tier {wt} -> {tier})"));
                return true;
            }
        }
    }
    false
}

/// Buy-and-use planets (level hands) and Hermit (money doubling) straight
/// from the shop card row.
fn try_buy_shop_consumable(g: &mut Game, trace: &mut Vec<String>) -> bool {
    let shop = g.shop.as_ref().unwrap();
    let picks: Vec<(usize, String, i64)> = shop
        .jokers
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let set = center_set(&c.center_key).unwrap_or("Default");
            if set == "Planet" || c.center_key == "c_hermit" {
                Some((i, c.center_key.clone(), c.cost))
            } else {
                None
            }
        })
        .collect();
    for (i, key, cost) in picks {
        let want = if key == "c_hermit" {
            g.dollars >= 10.0 // doubling pays for itself
        } else {
            g.dollars - cost as f64 >= 15.0 || g.ante <= 2
        };
        if want && g.buy_and_use_consumable(i) {
            trace.push(format!("buy+use {key} (${cost})"));
            return true;
        }
    }
    false
}

fn try_buy_voucher(g: &mut Game, trace: &mut Vec<String>) -> bool {
    let Some(v) = g.shop.as_ref().unwrap().voucher.clone() else {
        return false;
    };
    // Hieroglyph/Petroglyph trade a permanent hand/discard for an ante
    // replay — bad for a fixed heuristic; skip them.
    if matches!(v.center_key.as_str(), "v_hieroglyph" | "v_petroglyph") {
        return false;
    }
    if g.dollars > 20.0 && g.buy_voucher() {
        trace.push(format!("buy voucher {} (${})", v.center_key, v.cost));
        return true;
    }
    false
}

fn pack_kind(key: &str) -> &'static str {
    if key.contains("arcana") {
        "Arcana"
    } else if key.contains("celestial") {
        "Celestial"
    } else if key.contains("spectral") {
        "Spectral"
    } else if key.contains("standard") {
        "Standard"
    } else {
        "Buffoon"
    }
}

fn try_buy_pack(g: &mut Game, trace: &mut Vec<String>) -> bool {
    let boosters: Vec<(usize, String, i64)> = g
        .shop
        .as_ref()
        .unwrap()
        .boosters
        .iter()
        .enumerate()
        .map(|(i, b)| (i, b.center_key.clone(), b.cost))
        .collect();
    for (i, key, cost) in boosters {
        let after = g.dollars - cost as f64;
        let want = match pack_kind(&key) {
            "Celestial" => after >= 15.0 || (g.ante <= 2 && after >= 0.0),
            "Arcana" => after >= 20.0,
            "Buffoon" => {
                (g.jokers.len() as i64) < g.joker_slots && (after >= 25.0 || g.jokers.len() < 2)
            }
            _ => false, // Standard/Spectral: skip (v1)
        };
        if want && g.buy_pack(i) {
            trace.push(format!("buy pack {key} (${cost})"));
            return true;
        }
    }
    false
}

/// Ranked pick list for the open pack; pack_policy tries them in order.
fn pack_pick_choices(g: &Game, pack: &PackState) -> Vec<(usize, Vec<usize>)> {
    let mut scored: Vec<(i32, usize, Vec<usize>)> = Vec::new();
    // Targets = highest-rank cards (hand is sorted desc) — the cards the
    // best-subset player scores most often.
    let top_k = |k: usize| -> Vec<usize> { (0..k.min(g.hand.len())).collect() };
    let bottom_k = |k: usize| -> Vec<usize> {
        let n = g.hand.len();
        (n.saturating_sub(k)..n).collect()
    };
    for (i, item) in pack.cards.iter().enumerate() {
        let key = item.card.center_key.as_str();
        let set = center_set(key).unwrap_or("Default");
        let (score, targets): (i32, Vec<usize>) = match set {
            "Planet" => {
                if key == "c_black_hole" {
                    (1000, Vec::new())
                } else if let Some(h) = planet_hand(key) {
                    // Level the most-played hand.
                    (100 + 10 * g.levels.get(h).played as i32, Vec::new())
                } else {
                    (50, Vec::new())
                }
            }
            "Joker" => {
                if Joker::by_key(key).is_none() || g.jokers.len() as i64 >= g.joker_slots {
                    (0, Vec::new())
                } else {
                    (10 * joker_tier(key, g.ante), Vec::new())
                }
            }
            "Tarot" | "Spectral" => match key {
                "c_judgement" if (g.jokers.len() as i64) < g.joker_slots => (100, Vec::new()),
                "c_hermit" => (90, Vec::new()),
                "c_high_priestess" | "c_emperor"
                    if g.consumables.len() < g.consumable_slots =>
                {
                    (70, Vec::new())
                }
                "c_temperance" => (60, Vec::new()),
                "c_devil" => (58, top_k(1)),
                "c_chariot" => (56, top_k(1)),
                "c_heirophant" => (54, top_k(2)),
                "c_empress" => (52, top_k(2)),
                "c_magician" => (40, top_k(2)),
                "c_lovers" => (35, top_k(1)),
                "c_justice" => (30, top_k(1)),
                "c_wheel_of_fortune" => (28, Vec::new()),
                "c_hanged_man" => (25, bottom_k(2)),
                "c_strength" => (20, top_k(2)),
                "c_fool" => (18, Vec::new()),
                _ => (5, Vec::new()),
            },
            // Standard-pack playing cards: pick only as a last resort.
            _ => (1, Vec::new()),
        };
        if score > 0 {
            scored.push((score, i, targets));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0));
    scored.into_iter().map(|(_, i, t)| (i, t)).collect()
}

fn pack_policy(g: &mut Game, trace: &mut Vec<String>) {
    let mut safety = 0;
    while g.state == State::PackOpen {
        safety += 1;
        if safety > 20 {
            g.pack_skip();
            return;
        }
        let pack = g.pack.clone().expect("PackOpen has a pack");
        let choices = pack_pick_choices(g, &pack);
        let mut picked = false;
        for (i, targets) in choices {
            let key = pack.cards[i].card.center_key.clone();
            if g.pack_pick(i, targets.clone()) {
                trace.push(format!("pack pick {key} targets {targets:?}"));
                picked = true;
                break;
            }
        }
        if !picked {
            trace.push("pack skip".into());
            g.pack_skip();
        }
    }
}

fn shop_is_weak(g: &Game) -> bool {
    g.shop.as_ref().is_none_or(|s| {
        s.jokers.iter().all(|c| {
            center_set(&c.center_key).unwrap_or("Default") != "Joker"
                || Joker::by_key(&c.center_key).is_none()
                || joker_tier(&c.center_key, g.ante) < 3
        })
    })
}

fn shop_policy(g: &mut Game, trace: &mut Vec<String>) {
    let mut rerolled = false;
    for _ in 0..60 {
        if g.state == State::PackOpen {
            pack_policy(g, trace);
            continue;
        }
        if g.state != State::Shop {
            return; // e.g. a consumable ended the state (should not happen)
        }
        if handle_consumables(g, trace) {
            continue;
        }
        if try_buy_voucher(g, trace) {
            continue;
        }
        if try_buy_joker(g, trace) {
            continue;
        }
        if try_buy_shop_consumable(g, trace) {
            continue;
        }
        if try_buy_pack(g, trace) {
            continue;
        }
        if !rerolled
            && g.dollars >= 15.0
            && (g.jokers.len() as i64) < g.joker_slots
            && shop_is_weak(g)
            && g.reroll()
        {
            trace.push("reroll".into());
            rerolled = true;
            continue;
        }
        break;
    }
    if g.state == State::Shop {
        trace.push("end shop".into());
        g.end_shop();
    }
}

// ---------------------------------------------------------------------------
// Run harness.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct Outcome {
    won: bool,
    /// Death ante for losses; 9 for wins (run ends after clearing ante 8).
    ante_reached: i32,
    final_dollars: f64,
    blinds_beaten: u32,
    /// (ante, blind kind, blind key) at death.
    death: Option<(i32, BlindKind, String)>,
    anomaly: bool,
}

fn run_seed(seed: &str, shop_enabled: bool, trace: &mut Vec<String>) -> Outcome {
    let mut g = Game::new_run(seed);
    let mut out = Outcome::default();
    let mut actions = 0u64;
    loop {
        actions += 1;
        if actions > 20_000 {
            trace.push("ANOMALY: action cap hit".into());
            out.anomaly = true;
            break;
        }
        match g.state {
            State::BlindSelect => {
                trace.push(format!("select blind (ante {})", g.ante));
                g.select_blind();
            }
            State::SelectingHand => {
                if !play_or_discard(&mut g, trace) {
                    out.anomaly = true;
                    break;
                }
            }
            State::RoundEval => {
                out.blinds_beaten += 1;
                trace.push("cash out".into());
                g.cash_out();
            }
            State::Shop => {
                if shop_enabled {
                    shop_policy(&mut g, trace);
                } else {
                    g.end_shop();
                }
            }
            State::PackOpen => {
                if shop_enabled {
                    pack_policy(&mut g, trace);
                } else {
                    g.pack_skip();
                }
            }
            State::GameOver => break,
        }
        if g.won {
            break;
        }
    }
    out.won = g.won;
    out.ante_reached = if g.won { 9 } else { g.ante };
    out.final_dollars = g.dollars;
    if g.state == State::GameOver
        && let Some(b) = g.blind.as_ref()
    {
        out.death = Some((g.ante, b.kind, b.key.clone()));
    }
    out
}

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

struct Batch {
    label: String,
    outcomes: Vec<Outcome>,
    panics: Vec<(String, String)>, // (seed, message)
    secs: f64,
    seed_hash: u64,
}

fn run_batch(label: &str, n: usize, shop_enabled: bool) -> Batch {
    let seeds: Vec<String> = (0..n).map(|i| format!("SOLVE{i:04}")).collect();
    let seed_hash = fnv1a64(seeds.join("\n").as_bytes());
    let t0 = Instant::now();
    let mut outcomes = Vec::with_capacity(n);
    let mut panics = Vec::new();
    for seed in &seeds {
        let mut trace = Vec::new();
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let mut t = Vec::new();
            let o = run_seed(seed, shop_enabled, &mut t);
            (o, t)
        }));
        match res {
            Ok((o, _t)) => outcomes.push(o),
            Err(_) => {
                let msg = LAST_PANIC
                    .lock()
                    .unwrap()
                    .take()
                    .unwrap_or_else(|| "<no panic message captured>".into());
                // Deterministic bot + engine: re-run with tracing for the
                // action trace (panics again at the same point).
                trace.clear();
                let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                    run_seed(seed, shop_enabled, &mut trace)
                }));
                eprintln!("\n=== ENGINE PANIC seed {seed} ===");
                eprintln!("{msg}");
                eprintln!("last actions:");
                for line in trace.iter().rev().take(60).rev() {
                    eprintln!("  {line}");
                }
                panics.push((seed.clone(), msg));
            }
        }
    }
    Batch {
        label: label.to_string(),
        outcomes,
        panics,
        secs: t0.elapsed().as_secs_f64(),
        seed_hash,
    }
}

fn report(b: &Batch) {
    let n = b.outcomes.len().max(1);
    let wins = b.outcomes.iter().filter(|o| o.won).count();
    let mut antes: Vec<i32> = b.outcomes.iter().map(|o| o.ante_reached).collect();
    antes.sort_unstable();
    let mean_ante = antes.iter().map(|&a| a as f64).sum::<f64>() / n as f64;
    let median_ante = antes[n / 2];
    let mean_dollars =
        b.outcomes.iter().map(|o| o.final_dollars).sum::<f64>() / n as f64;
    let mean_blinds = b.outcomes.iter().map(|o| o.blinds_beaten as f64).sum::<f64>() / n as f64;
    println!("\n================ {} ================", b.label);
    println!("runs: {}   wall: {:.1}s   throughput: {:.2} runs/sec", n, b.secs, n as f64 / b.secs);
    println!("seed list hash (FNV-1a 64): {:016x}", b.seed_hash);
    println!(
        "win rate (cleared ante 8): {}/{} = {:.2}%",
        wins,
        n,
        100.0 * wins as f64 / n as f64
    );
    println!(
        "mean ante reached: {mean_ante:.3} (wins count as 9)   median: {median_ante}"
    );
    println!("mean blinds beaten: {mean_blinds:.2}   mean final dollars: {mean_dollars:.2}");
    // Ante distribution.
    print!("ante distribution: ");
    for a in 1..=9 {
        let c = antes.iter().filter(|&&x| x == a).count();
        if a == 9 {
            print!("won:{c}");
        } else {
            print!("{a}:{c}  ");
        }
    }
    println!();
    // Loss attribution: deaths by (ante, blind kind).
    let mut kill = [[0usize; 3]; 9]; // ante 1..8 (+overflow), kind
    let mut boss_kills: std::collections::BTreeMap<String, usize> = Default::default();
    for o in &b.outcomes {
        if let Some((ante, kind, key)) = &o.death {
            let a = (*ante).clamp(1, 9) as usize - 1;
            kill[a][*kind as usize] += 1;
            if *kind == BlindKind::Boss {
                *boss_kills.entry(key.clone()).or_default() += 1;
            }
        }
    }
    println!("deaths by ante x blind (Small/Big/Boss):");
    for (a, row) in kill.iter().enumerate() {
        if row.iter().sum::<usize>() > 0 {
            println!(
                "  ante {}: small {}  big {}  boss {}",
                a + 1,
                row[0],
                row[1],
                row[2]
            );
        }
    }
    let mut bosses: Vec<(String, usize)> = boss_kills.into_iter().collect();
    bosses.sort_by(|a, b| b.1.cmp(&a.1));
    if !bosses.is_empty() {
        print!("top killer bosses: ");
        for (k, c) in bosses.iter().take(8) {
            print!("{k}:{c}  ");
        }
        println!();
    }
    let anomalies = b.outcomes.iter().filter(|o| o.anomaly).count();
    println!("panics: {}   anomalies: {}", b.panics.len(), anomalies);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_full: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let n_shopless: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(200);

    // Capture panic messages quietly (the batch reports them with traces).
    panic::set_hook(Box::new(|info| {
        *LAST_PANIC.lock().unwrap() = Some(info.to_string());
    }));

    let full = run_batch("Phase-0 full bot (blind play + shop policy)", n_full, true);
    let shopless = run_batch("Blind-play only (shop policy disabled)", n_shopless, false);

    let _ = panic::take_hook();

    report(&full);
    report(&shopless);

    let total_panics = full.panics.len() + shopless.panics.len();
    if total_panics == 0 {
        println!("\nSANITY: no engine panics across {} runs.", full.outcomes.len() + shopless.outcomes.len());
    } else {
        println!("\nSANITY FAILED: {total_panics} engine panics (see traces above).");
    }
}
