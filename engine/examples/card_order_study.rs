//! Card-order study (CPU only, <= 4 threads): how often, and by how much, does the best
//! arrangement of the played and held cards beat the fixed rank-descending order on
//! realistic boards?
//!
//! Boards are harvested by self-play of a simple preview-greedy bot that BUYS jokers (priority
//! by kind, plus noise so boards differ), plays the best-scoring play by the exact luck-free
//! preview and discards toward it. Runs cover stakes 1 / 3 / 5 / 8 and every deck. At EVERY
//! hand-selection state the bot is about to act in, two things are measured:
//!
//! * the COMMITTED play (the play the bot makes: best unarranged preview): its score in the
//!   fixed order against its score under the best arrangement (`Game::best_card_order`);
//! * the BEST AVAILABLE play: the best score over all selectable subsets, unarranged against
//!   each subset under its own best arrangement (what a net that sees the arranged previews
//!   can reach).
//!
//! Reported: the share of plays whose score the order changes, the mean / median / tail of the
//! relative gain, which part of the arrangement carries it (played order, held order, both),
//! blind-clearing flips, and the same split by ante, stake and per joker / card feature.
//!
//! Run: cargo run --release --example card_order_study [-- --runs N --threads T --seed S]

use balatro_engine::card_order::{reset_solver_counters, solver_counters, CardOrder};
use balatro_engine::content;
use balatro_engine::game::{Game, State};
use balatro_engine::item_gen::center_set;
use balatro_engine::preview::{PlayPreview, SUBSETS};
use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

struct Sp(u64);
impl Sp {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn unlocked() -> HashSet<String> {
    content::JOKERS.iter().map(|j| j.key.to_string()).collect()
}

const XMULT: &[&str] = &[
    "j_cavendish", "j_photograph", "j_hologram", "j_constellation", "j_ride_the_bus", "j_vampire",
    "j_lucky_cat", "j_madness", "j_obelisk", "j_glass", "j_throwback", "j_card_sharp", "j_stencil",
    "j_steel_joker", "j_baron", "j_bloodstone", "j_idol", "j_triboulet", "j_ancient", "j_ramen",
    "j_acrobat", "j_loyalty_card", "j_blackboard", "j_duo", "j_trio", "j_family", "j_order",
    "j_tribe", "j_flower_pot", "j_seeing_double", "j_baseball", "j_hit_the_road",
];
const RETRIGGER: &[&str] = &["j_hack", "j_sock_and_buskin", "j_hanging_chad", "j_dusk", "j_mime", "j_selzer"];
const HELD: &[&str] = &["j_baron", "j_shoot_the_moon", "j_raised_fist", "j_mime", "j_blackboard"];
const ADDITIVE: &[&str] = &[
    "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll", "j_sly", "j_wily", "j_clever",
    "j_devious", "j_crafty", "j_half", "j_banner", "j_mystic_summit", "j_misprint", "j_greedy_joker",
    "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_scary_face", "j_smiley",
    "j_even_steven", "j_odd_todd", "j_scholar", "j_fibonacci", "j_supernova", "j_green_joker",
    "j_runner", "j_square", "j_wee", "j_bull", "j_walkie_talkie", "j_onyx_agate", "j_arrowhead",
    "j_rough_gem", "j_abstract", "j_hiker",
];

fn tier(key: &str) -> f64 {
    if key == "j_blueprint" || key == "j_brainstorm" {
        5.0
    } else if XMULT.contains(&key) {
        4.0
    } else if RETRIGGER.contains(&key) || HELD.contains(&key) {
        3.0
    } else if ADDITIVE.contains(&key) {
        2.0
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------
// the bot
// ---------------------------------------------------------------------------

fn shop_phase(g: &mut Game, rng: &mut Sp) {
    let mut rerolls = 0;
    let mut to_pack = false;
    for _ in 0..40 {
        let cards = g.shop.as_ref().map(|s| s.jokers.clone()).unwrap_or_default();
        if let Some(i) = cards
            .iter()
            .position(|c| center_set(&c.center_key) == Some("Planet") && (c.cost as f64) <= g.dollars - 2.0)
            && g.buy_and_use_consumable(i)
        {
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        for (i, c) in cards.iter().enumerate() {
            if center_set(&c.center_key) != Some("Joker") || (c.cost as f64) > g.dollars {
                continue;
            }
            if tier(&c.center_key) < 2.0 && g.jokers.len() >= 3 {
                continue;
            }
            let p = tier(&c.center_key) + rng.unit() * 1.6;
            if best.is_none_or(|(_, bp)| p > bp) {
                best = Some((i, p));
            }
        }
        if let Some((i, p)) = best {
            if (g.jokers.len() as i64) < g.joker_slots {
                if g.buy_joker(i) {
                    continue;
                }
            } else {
                let worst = (0..g.jokers.len())
                    .filter(|&k| !g.jokers[k].eternal)
                    .map(|k| (k, tier(g.jokers[k].kind.key())))
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                if let Some((k, wt)) = worst
                    && p > wt + 1.5
                    && g.sell_joker(k)
                    && g.buy_joker(i)
                {
                    continue;
                }
            }
        }
        let boosters = g.shop.as_ref().map(|s| s.boosters.clone()).unwrap_or_default();
        // Buffoon / Celestial packs, and Standard packs (enhanced / edition / sealed playing cards)
        if let Some(i) = boosters.iter().position(|b| {
            ((b.center_key.contains("buffoon") || b.center_key.contains("celestial"))
                && (b.cost as f64) <= g.dollars - 3.0
                && (!b.center_key.contains("buffoon") || (g.jokers.len() as i64) < g.joker_slots))
                || (b.center_key.contains("standard") && (b.cost as f64) <= g.dollars - 4.0 && rng.unit() < 0.7)
        }) && g.buy_pack(i)
        {
            to_pack = true;
            break;
        }
        if g.dollars >= 14.0 && rerolls < 3 && g.reroll_cost <= g.dollars - 8.0 && g.reroll() {
            rerolls += 1;
            continue;
        }
        break;
    }
    if !to_pack {
        g.end_shop();
    }
}

fn pack_phase(g: &mut Game, rng: &mut Sp) {
    for _ in 0..6 {
        let Some(pack) = g.pack.as_ref() else { break };
        if pack.choices_left == 0 || pack.cards.is_empty() {
            break;
        }
        let mut pick: Option<(usize, f64)> = None;
        for (i, it) in pack.cards.iter().enumerate() {
            let k = it.card.center_key.as_str();
            let p = match center_set(k) {
                Some("Joker") => tier(k) + rng.unit() * 1.6,
                Some("Planet") => 0.5 + rng.unit(),
                _ if it.card.front_key.is_some() => {
                    // a Standard-pack playing card: prefer enhanced / edition / sealed ones
                    let mut v = rng.unit();
                    if it.card.center_key != "c_base" {
                        v += 2.0;
                    }
                    if it.card.edition.is_some() {
                        v += 1.5;
                    }
                    if it.seal.is_some() {
                        v += 1.5;
                    }
                    v
                }
                _ => continue,
            };
            if pick.is_none_or(|(_, bp)| p > bp) {
                pick = Some((i, p));
            }
        }
        match pick {
            Some((i, _)) if g.pack_pick(i, vec![]) => {}
            _ => break,
        }
    }
    if g.state == State::PackOpen {
        g.pack_skip();
    }
}

// ---------------------------------------------------------------------------
// records
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct Rec {
    assist: bool,
    stake: u8,
    ante: i32,
    n_jokers: usize,
    jokers: Vec<&'static str>,
    /// features of the committed play's scoring cards: glass, mult, steel, lucky, polychrome,
    /// red seal, gold seal
    cards: [bool; 7],
    base: f64,
    best: f64,
    base_clears: bool,
    best_clears: bool,
    /// 0 = unchanged, 1 = played order only, 2 = held order only, 3 = both
    kind: u8,
    any_base: f64,
    any_best: f64,
    evals: u32,
    /// how many of the first 218 rows beat their unarranged score
    rows_changed: u32,
    rows_valid: u32,
}

fn gain(base: f64, best: f64) -> f64 {
    if base > 0.0 && base.is_finite() && best.is_finite() {
        best / base - 1.0
    } else {
        0.0
    }
}

fn analyse(g: &Game, stake: u8, assist: bool, rec: &mut Vec<Rec>) {
    let prev = g.preview_subsets();
    let mut prev_o: Vec<PlayPreview> = Vec::new();
    g.preview_subsets_best_order_into(&mut prev_o);
    let mut b: Option<usize> = None;
    for (i, p) in prev.iter().enumerate() {
        if p.valid && !p.played_face_down && b.is_none_or(|k| p.score > prev[k].score) {
            b = Some(i);
        }
    }
    let Some(b) = b else { return };
    let sub = SUBSETS[b];
    let pos = sub.to_vec();
    let Some(best) = g.best_card_order(&pos) else { return };
    let ident = CardOrder::identity(&pos, g.hand.len());
    let mut kind = 0u8;
    if best.changed {
        // the solver lists only the visible held cards; the identity lists all of them
        let vis_held: Vec<usize> = ident.held.iter().copied().filter(|&i| !g.hand[i].face_down).collect();
        if best.order.played != ident.played {
            kind |= 1;
        }
        if best.order.held != vis_held {
            kind |= 2;
        }
    }
    let mut cards = [false; 7];
    for &i in &pos {
        if prev[b].scoring_mask & (1 << i) == 0 {
            continue;
        }
        let c = &g.hand[i];
        use balatro_engine::card::{Edition, Enhancement, Seal};
        cards[0] |= c.enhancement == Enhancement::Glass;
        cards[1] |= c.enhancement == Enhancement::Mult;
        cards[2] |= c.enhancement == Enhancement::Steel;
        cards[3] |= c.enhancement == Enhancement::Lucky;
        cards[4] |= c.edition == Some(Edition::Polychrome);
        cards[5] |= c.seal == Some(Seal::Red);
        cards[6] |= c.seal == Some(Seal::Gold);
    }
    let valid_max = |v: &[PlayPreview]| {
        v.iter().filter(|p| p.valid && !p.played_face_down).map(|p| p.score).fold(0.0f64, f64::max)
    };
    let mut rows_changed = 0u32;
    let mut rows_valid = 0u32;
    for (p, q) in prev.iter().zip(prev_o.iter()) {
        if p.valid && !p.played_face_down {
            rows_valid += 1;
            rows_changed += (q.score > p.score) as u32;
        }
    }
    rec.push(Rec {
        assist,
        stake,
        ante: g.ante,
        n_jokers: g.jokers.len(),
        jokers: g.jokers.iter().map(|j| j.kind.key()).collect(),
        cards,
        base: prev[b].score,
        best: best.preview.score,
        base_clears: best.baseline.clears_blind,
        best_clears: best.preview.clears_blind,
        kind,
        any_base: valid_max(&prev),
        any_best: valid_max(&prev_o),
        evals: best.evals,
        rows_changed,
        rows_valid,
    });
}

fn hand_phase(g: &mut Game, rng: &mut Sp) {
    let prev = g.preview_subsets();
    let mut order: Vec<usize> = (0..prev.len()).filter(|&i| prev[i].valid).collect();
    order.sort_by(|&a, &b| prev[b].score.partial_cmp(&prev[a].score).unwrap_or(std::cmp::Ordering::Equal));
    let Some(&b0) = order.first() else {
        let _ = g.play(vec![0]);
        return;
    };
    // mostly the greedy play, now and then one of the next best (a net that does not play greedily)
    let b = if rng.unit() < 0.2 && order.len() > 3 { order[1 + (rng.next() % 3) as usize] } else { b0 };
    let need = g.blind.as_ref().map_or(0.0, |bl| bl.chips - g.chips);
    let sub = SUBSETS[b];
    let enough = prev[b].score * g.hands_left as f64 >= need;
    if g.discards_left > 0 && !enough && g.hands_left > 1 {
        let mask = sub.mask();
        let junk: Vec<usize> = (0..g.hand.len()).filter(|&i| mask & (1 << i) == 0).take(5).collect();
        if !junk.is_empty() {
            g.discard(junk);
            return;
        }
    }
    let _ = g.play(sub.to_vec());
}

fn run_one(seed: u64, stake: u8, deck: u8, assist: bool) -> Vec<Rec> {
    let mut rng = Sp(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0xC0FFEE);
    let mut g = Game::new_run_deck_staked(&format!("STD{seed:05}"), None, unlocked(), stake, deck);
    let mut out = Vec::new();
    for _ in 0..4000 {
        if g.ante > 10 {
            break;
        }
        match g.state {
            State::BlindSelect => g.select_blind(),
            State::SelectingHand => {
                // assisted runs: now and then the next play is enough to clear the blind, so the
                // run reaches deeper antes (and more shops) than the bot's own strength would
                if assist && rng.unit() < 0.35 {
                    if let Some(b) = g.blind.as_ref() {
                        g.chips = (b.chips - 1.0).max(g.chips);
                    }
                }
                analyse(&g, stake, assist, &mut out);
                hand_phase(&mut g, &mut rng);
            }
            State::RoundEval => g.cash_out(),
            State::Shop => shop_phase(&mut g, &mut rng),
            State::PackOpen => pack_phase(&mut g, &mut rng),
            State::GameOver => break,
        }
    }
    out
}

// ---------------------------------------------------------------------------
// statistics
// ---------------------------------------------------------------------------

struct Agg {
    n: usize,
    changed: usize,
    sum_gain: f64,
    gains: Vec<f64>,
}
impl Agg {
    fn new() -> Agg {
        Agg { n: 0, changed: 0, sum_gain: 0.0, gains: Vec::new() }
    }
    fn add(&mut self, g: f64) {
        self.n += 1;
        self.sum_gain += g;
        if g > 1e-12 {
            self.changed += 1;
            self.gains.push(g);
        }
    }
    fn line(&mut self) -> String {
        self.gains.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |p: f64| -> f64 {
            if self.gains.is_empty() {
                0.0
            } else {
                self.gains[((self.gains.len() - 1) as f64 * p) as usize]
            }
        };
        let mean_changed = if self.gains.is_empty() { 0.0 } else { self.gains.iter().sum::<f64>() / self.gains.len() as f64 };
        format!(
            "{:>7} states, order changes the score on {:>6.2}%, mean gain overall {:>7.3}%, when it changes: mean {:>6.1}% median {:>6.1}% p90 {:>6.1}% max {:>7.1}%",
            self.n,
            100.0 * self.changed as f64 / self.n.max(1) as f64,
            100.0 * self.sum_gain / self.n.max(1) as f64,
            100.0 * mean_changed,
            100.0 * q(0.5),
            100.0 * q(0.9),
            100.0 * self.gains.last().copied().unwrap_or(0.0)
        )
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, d: u64| -> u64 {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
    };
    let runs = arg("--runs", 80);
    let threads = arg("--threads", 4).clamp(1, 4) as usize;
    let seed0 = arg("--seed", 1);
    let t0 = Instant::now();
    reset_solver_counters();
    let stakes = [1u8, 3, 5, 8];
    let next = std::sync::atomic::AtomicU64::new(0);
    let recs: Vec<Rec> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads {
            hs.push(s.spawn(|| {
                let mut out = Vec::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= runs {
                        break;
                    }
                    let stake = stakes[(i % 4) as usize];
                    let deck = ((i / 4) % 15) as u8;
                    out.extend(run_one(seed0 * 1000 + i, stake, deck, (i / 60) % 2 == 1));
                }
                out
            }));
        }
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    println!("card order study: {} runs, {} hand states in {:.0} s ({} threads)", runs, recs.len(), t0.elapsed().as_secs_f64(), threads);
    let (solves, searches, passes) = solver_counters();
    println!(
        "solver: {} subsets solved in all, {:.2}% needed the search, {:.3} scoring passes per subset",
        solves,
        100.0 * searches as f64 / solves.max(1) as f64,
        passes as f64 / solves.max(1) as f64
    );

    println!();
    println!("A. the COMMITTED play (best unarranged preview), score under the best arrangement vs the fixed order");
    let mut all = Agg::new();
    let mut flips = 0usize;
    let mut kinds = [0usize; 4];
    for r in &recs {
        all.add(gain(r.base, r.best));
        flips += (!r.base_clears && r.best_clears) as usize;
        kinds[r.kind as usize] += 1;
    }
    println!("  all plays: {}", all.line());
    let thresholds = [0.01, 0.05, 0.10, 0.25, 1.0];
    let shares: Vec<String> = thresholds
        .iter()
        .map(|&t| {
            let k = recs.iter().filter(|r| gain(r.base, r.best) >= t).count();
            format!(">= {:>3.0}%: {:.2}%", t * 100.0, 100.0 * k as f64 / recs.len() as f64)
        })
        .collect();
    println!("  share of plays with a gain {}", shares.join("   "));
    println!(
        "  arrangement kind: unchanged {}, played order only {}, held order only {}, both {}; plays that turn from not clearing the blind to clearing it: {} ({:.3}%)",
        kinds[0], kinds[1], kinds[2], kinds[3], flips, 100.0 * flips as f64 / recs.len() as f64
    );
    let mut loss_free = 0usize;
    for r in &recs {
        if r.best < r.base {
            loss_free += 1;
        }
    }
    println!("  plays where the best arrangement scores LESS than the fixed order (must be 0): {loss_free}");

    println!();
    println!("B. the BEST AVAILABLE play (max over subsets): fixed order vs each subset under its best arrangement");
    let mut any = Agg::new();
    let mut subset_changed = 0usize;
    for r in &recs {
        any.add(gain(r.any_base, r.any_best));
        subset_changed += (r.any_best > r.any_base) as usize;
    }
    println!("  all hands: {}", any.line());
    let rows: (u64, u64) = recs.iter().fold((0, 0), |a, r| (a.0 + r.rows_changed as u64, a.1 + r.rows_valid as u64));
    println!("  rows (candidate plays) whose score the arrangement raises: {:.2}% of {} rows", 100.0 * rows.0 as f64 / rows.1.max(1) as f64, rows.1);
    let _ = subset_changed;

    println!();
    println!("B2. committed play, unassisted runs against assisted runs (blinds cleared early: deeper antes)");
    for (name, flag) in [("unassisted", false), ("assisted", true)] {
        let mut a = Agg::new();
        for r in recs.iter().filter(|r| r.assist == flag) {
            a.add(gain(r.base, r.best));
        }
        println!("  {name:<10}: {}", a.line());
    }
    println!();
    println!("C. by ante (committed play)");
    let mut by: BTreeMap<String, Agg> = BTreeMap::new();
    for r in &recs {
        let k = match r.ante {
            1..=2 => "ante 1-2",
            3..=4 => "ante 3-4",
            5..=6 => "ante 5-6",
            7..=8 => "ante 7-8",
            _ => "ante 9+",
        };
        by.entry(k.to_string()).or_insert_with(Agg::new).add(gain(r.base, r.best));
    }
    for (k, a) in by.iter_mut() {
        println!("  {k:>9}: {}", a.line());
    }
    println!();
    println!("D. by stake (committed play)");
    let mut by: BTreeMap<u8, Agg> = BTreeMap::new();
    for r in &recs {
        by.entry(r.stake).or_insert_with(Agg::new).add(gain(r.base, r.best));
    }
    for (k, a) in by.iter_mut() {
        println!("  stake {k}: {}", a.line());
    }
    println!();
    println!("E. by number of jokers (committed play)");
    let mut by: BTreeMap<usize, Agg> = BTreeMap::new();
    for r in &recs {
        by.entry(r.n_jokers.min(6)).or_insert_with(Agg::new).add(gain(r.base, r.best));
    }
    for (k, a) in by.iter_mut() {
        println!("  {k}{} jokers: {}", if *k == 6 { "+" } else { " " }, a.line());
    }

    println!();
    println!("F. by joker owned (committed play; a board counts once per joker it owns)");
    let mut by: BTreeMap<&'static str, Agg> = BTreeMap::new();
    for r in &recs {
        for &j in &r.jokers {
            by.entry(j).or_insert_with(Agg::new).add(gain(r.base, r.best));
        }
    }
    let mut rows: Vec<(&&str, &mut Agg)> = by.iter_mut().filter(|(_, a)| a.n >= 40).collect();
    rows.sort_by(|a, b| {
        let ga = a.1.sum_gain / a.1.n as f64;
        let gb = b.1.sum_gain / b.1.n as f64;
        gb.partial_cmp(&ga).unwrap()
    });
    for (k, a) in rows.iter_mut().take(24) {
        println!("  {k:<22} {}", a.line());
    }
    println!();
    println!("G. by card features of the committed play's scoring cards");
    let names = ["glass", "mult card", "steel", "lucky", "polychrome", "red seal", "gold seal"];
    for (i, name) in names.iter().enumerate() {
        let mut a = Agg::new();
        for r in recs.iter().filter(|r| r.cards[i]) {
            a.add(gain(r.base, r.best));
        }
        println!("  {name:<12} {}", a.line());
    }
    let mut a = Agg::new();
    for r in recs.iter().filter(|r| r.jokers.is_empty()) {
        a.add(gain(r.base, r.best));
    }
    println!("  no jokers    {}", a.line());
    println!();
    let mean_evals = recs.iter().map(|r| r.evals as f64).sum::<f64>() / recs.len() as f64;
    println!("solver passes for the committed play: {mean_evals:.3} on average");
}
