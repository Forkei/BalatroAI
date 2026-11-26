//! Joker-ordering study (CPU only, <= 6 threads).
//!
//! Harvests hand-selection states with 2..=7 jokers from full runs of a
//! scripted bot that BUYS jokers (priority: copy jokers > xmult > retrigger /
//! held-card > additive > the rest, plus noise so purchase orders vary), plays
//! the best-scoring play by the exact luck-free preview, discards toward it,
//! buys Planets and rerolls when rich. Runs cover stakes 1 and 8 and all 15
//! decks; a fraction of the runs get +1 / +2 joker slots (Black deck /
//! Antimatter-like boards) so 6- and 7-joker states exist in volume.
//!
//! Every harvested state is analysed immediately (no `Game` is stored):
//!
//! * orders compared: (i) purchase order (what the bot bought, left to right),
//!   (ii-cached) the hand-independent macro computed at the last joker-set
//!   change (shop exit), (ii-fresh) the macro recomputed now, (iii) the
//!   per-hand-state optimum, (iv) the per-play optimum, and TRUE = brute force
//!   over EVERY permitted order (n! x all selectable subsets, no pruning).
//! * block A: best available play's score under each order.
//! * block B: a COMMITTED play (the play a score-greedy agent picks under the
//!   purchase order); block C: a committed play drawn at random among the top 5
//!   under the per-hand order (a net that does not play the greedy play).
//!   Both are scored under purchase / macro-cached / macro-fresh / per-hand /
//!   per-play (engine search) / TRUE per-play.
//!
//! The methods under test are the engine's LEAK-FREE searches (face-down cards
//! are never read); TRUE and every reported score use the ORACLE evaluator
//! (real card identities), exactly what `Game::play` would score. When the
//! leak-free per-play / per-hand search has no answer (all candidate plays
//! hidden) the macro order stands in, as the recommended policy does.
//!
//! Then it times each method per call for n = 2..=7, measures the hybrid's CPU
//! per bot run, and runs a synthetic probe for round-state-gated jokers.
//!
//! Run: cargo run --release --example joker_order_study [-- --states N --threads T --seed S]

use balatro_engine::content;
use balatro_engine::game::{Game, State};
use balatro_engine::item_gen::center_set;
use balatro_engine::joker_order::OrderEval;
use balatro_engine::jokers::JokerKind;
use balatro_engine::preview::{Subset, SUBSETS};
use std::collections::{BTreeMap, HashSet};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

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
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn unlocked() -> HashSet<String> {
    content::JOKERS.iter().map(|j| j.key.to_string()).collect()
}

const XMULT: &[&str] = &[
    "j_cavendish", "j_photograph", "j_hologram", "j_constellation", "j_ride_the_bus",
    "j_vampire", "j_lucky_cat", "j_madness", "j_obelisk", "j_glass", "j_throwback",
    "j_card_sharp", "j_stencil", "j_steel_joker", "j_baron", "j_bloodstone", "j_idol",
    "j_triboulet", "j_ancient", "j_ramen", "j_acrobat", "j_loyalty_card", "j_blackboard",
    "j_duo", "j_trio", "j_family", "j_order", "j_tribe", "j_flower_pot", "j_seeing_double",
    "j_baseball", "j_hit_the_road", "j_drivers_license", "j_campfire", "j_canio",
    "j_yorick", "j_square_unused",
];
const RETRIGGER: &[&str] = &[
    "j_hack", "j_sock_and_buskin", "j_hanging_chad", "j_dusk", "j_mime", "j_selzer",
];
const HELD: &[&str] = &["j_baron", "j_shoot_the_moon", "j_raised_fist", "j_mime", "j_blackboard"];
const ADDITIVE: &[&str] = &[
    "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll", "j_sly", "j_wily",
    "j_clever", "j_devious", "j_crafty", "j_half", "j_banner", "j_mystic_summit",
    "j_misprint", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker",
    "j_gluttenous_joker", "j_scary_face", "j_smiley", "j_even_steven", "j_odd_todd",
    "j_scholar", "j_fibonacci", "j_supernova", "j_green_joker", "j_runner", "j_square",
    "j_wee", "j_bull", "j_walkie_talkie", "j_onyx_agate", "j_arrowhead", "j_rough_gem",
    "j_abstract", "j_gros_michel", "j_popcorn", "j_swashbuckler",
    "j_erosion", "j_stone", "j_flash", "j_castle", "j_hiker", "j_ice_cream",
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

fn has_any(g: &Game, list: &[&str]) -> bool {
    g.jokers.iter().any(|j| list.contains(&j.kind.key()))
}
fn is_copier(g: &Game) -> bool {
    g.jokers.iter().any(|j| matches!(j.kind, JokerKind::Blueprint | JokerKind::Brainstorm))
}

// ---------------------------------------------------------------------------
// the scripted bot
// ---------------------------------------------------------------------------

/// `inject_copier`: enrichment runs. The shop rarely offers Blueprint /
/// Brainstorm, so in these runs a copy joker is handed to the bot (as if the
/// shop had offered and the bot had bought it) at a random shop with a free
/// slot. Such runs are flagged and reported separately.
fn shop_phase(g: &mut Game, rng: &mut Sp, inject_copier: bool, injected: &mut bool) {
    if inject_copier
        && !*injected
        && (g.jokers.len() as i64) < g.joker_slots
        && !is_copier(g)
        && rng.unit() < 0.45
    {
        let key = if rng.unit() < 0.6 { "j_blueprint" } else { "j_brainstorm" };
        g.debug_add_joker(key, None);
        *injected = true;
    }
    let mut rerolls = 0;
    let mut return_to_pack = false;
    for _ in 0..40 {
        let cards = g.shop.as_ref().map(|s| s.jokers.clone()).unwrap_or_default();
        // Planets first (cheap, make plays bigger).
        if let Some(i) = cards.iter().position(|c| {
            center_set(&c.center_key) == Some("Planet") && (c.cost as f64) <= g.dollars - 2.0
        }) && g.buy_and_use_consumable(i)
        {
            continue;
        }
        // Best joker on offer.
        let mut best: Option<(usize, f64)> = None;
        for (i, c) in cards.iter().enumerate() {
            if center_set(&c.center_key) != Some("Joker") || (c.cost as f64) > g.dollars {
                continue;
            }
            // Do not clog slots with filler once the board has a core.
            if tier(&c.center_key) < 2.0 && g.jokers.len() >= 3 {
                continue;
            }
            let mut p = tier(&c.center_key) + rng.unit() * 1.6;
            match c.edition {
                Some(balatro_engine::item_gen::Edition::Polychrome) => p += 1.0,
                Some(balatro_engine::item_gen::Edition::Holo) => p += 0.6,
                Some(balatro_engine::item_gen::Edition::Negative) => p += 1.5,
                _ => {}
            }
            if c.perishable {
                p -= 0.8;
            }
            if best.is_none_or(|(_, bp)| p > bp) {
                best = Some((i, p));
            }
        }
        if let Some((i, p)) = best {
            let neg = cards[i].edition == Some(balatro_engine::item_gen::Edition::Negative);
            if (g.jokers.len() as i64) < g.joker_slots + i64::from(neg) {
                if g.buy_joker(i) {
                    continue;
                }
            } else {
                // Full: swap out the weakest non-eternal owned joker.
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
        // Buffoon / Celestial packs with spare money.
        let boosters = g.shop.as_ref().map(|s| s.boosters.clone()).unwrap_or_default();
        if let Some(i) = boosters.iter().position(|b| {
            (b.center_key.contains("buffoon") || b.center_key.contains("celestial"))
                && (b.cost as f64) <= g.dollars - 3.0
                && (!b.center_key.contains("buffoon") || (g.jokers.len() as i64) < g.joker_slots)
        }) && g.buy_pack(i)
        {
            return_to_pack = true;
            break;
        }
        if g.dollars >= 14.0 && rerolls < 3 && g.reroll_cost <= g.dollars - 8.0 && g.reroll() {
            rerolls += 1;
            continue;
        }
        break;
    }
    if !return_to_pack {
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

fn hand_phase(g: &mut Game) {
    let prev = g.preview_subsets();
    let mut best: Option<usize> = None;
    for (i, p) in prev.iter().enumerate() {
        if p.valid && best.is_none_or(|b| p.score > prev[b].score) {
            best = Some(i);
        }
    }
    let Some(b) = best else {
        // No legal subset: play the first card (should not happen).
        let _ = g.play(vec![0]);
        return;
    };
    let need = g.blind.as_ref().map_or(0.0, |bl| bl.chips - g.chips);
    let sub = SUBSETS[b];
    let enough = prev[b].score * g.hands_left as f64 >= need;
    if g.discards_left > 0 && !enough && g.hands_left > 1 {
        let mask = sub.mask();
        let junk: Vec<usize> =
            (0..g.hand.len()).filter(|&i| mask & (1 << i) == 0).take(5).collect();
        if !junk.is_empty() {
            g.discard(junk);
            return;
        }
    }
    let _ = g.play(sub.to_vec());
}

fn next_perm(a: &mut [u32]) -> bool {
    let n = a.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

// ---------------------------------------------------------------------------
// the analysis of one harvested state
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct Rec {
    n: usize,
    copier: bool,
    stake: u8,
    deck: u8,
    ante: i32,
    cat: [bool; 6], // xmult, retrigger, held, baseball, dagger, copier-targets-xmult? (unused)
    macro_changed: bool,
    hand_changed: bool,
    macro_ne_hand: bool,
    macro_cached_stale: bool,
    pinned: bool,
    injected: bool,
    /// A: best play under purchase, macro-cached, macro-fresh, hand, TRUE.
    a: [f64; 5],
    /// B / C: committed play under purchase, mc, mf, hand, per-play search, TRUE.
    b: [f64; 6],
    bd: [f64; 6],
    c: [f64; 6],
    cd: [f64; 6],
    search_exhaustive: bool,
    /// Hybrid trigger: a copier is owned (`Game::joker_order_hand_dependent`).
    dep: bool,
    /// A round-state-gated joker (Acrobat, Dusk, Mystic Summit, Card Sharp,
    /// Loyalty Card) is owned.
    gated: bool,
    /// ... and it is the last hand of the round (`hands_left == 1` pre-play).
    last_hand: bool,
    /// Some hand card is face down (Wheel / House / Mark / Fish).
    face_down: bool,
    /// The leak-free per-hand search had no candidate play (all hidden):
    /// the macro order stands in for it.
    hand_none: bool,
    /// The permitted set is smaller than n! (a pin or a copy guard binds).
    binds: bool,
    /// ... because of a Ceremonial Dagger block (else: copy-class guard).
    dagger_bind: bool,
    /// Best play under the UNCONSTRAINED n! ceiling (== a[4] when !binds).
    unc: f64,
}

struct MacroCache {
    keys: Vec<&'static str>,
    order: Vec<usize>,
}

/// The recommended exhaustive limit by joker count: exhaustive to 5 jokers,
/// the hill-climb (`120`) from 6.
const RECOMMENDED_LIMIT_FOR: [usize; 9] = [720, 720, 720, 720, 720, 720, 120, 120, 120];

fn joker_keys(g: &Game) -> Vec<&'static str> {
    g.jokers.iter().map(|j| j.kind.key()).collect()
}

fn analyze(g: &Game, cache: &Option<MacroCache>, rng: &mut Sp, stake: u8, deck: u8, injected: bool) -> Option<Rec> {
    let n = g.jokers.len();
    let identity: Vec<usize> = (0..n).collect();
    // ORACLE evaluator: scores the real cards (what `play` would do); the
    // methods under test run leak-free inside the engine.
    let mut ev = OrderEval::new_oracle(g)?;
    let subs: Vec<Subset> = ev.valid_subsets();
    if subs.is_empty() {
        return None;
    }
    let plan = g.joker_order_plan();
    let allowed = plan.all_permitted_orders();

    // TRUE: per-subset optimum over every permitted order.
    let mut best_by_sub = vec![f64::NEG_INFINITY; subs.len()];
    for o in &allowed {
        ev.set_order(o);
        for (si, s) in subs.iter().enumerate() {
            let sc = ev.run(s).score;
            if sc > best_by_sub[si] {
                best_by_sub[si] = sc;
            }
        }
    }
    let true_a = best_by_sub.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    // Unconstrained ceiling (every n! order, pins and copy guards ignored),
    // only needed where the permitted set is smaller.
    let nfact: usize = (1..=n).product();
    let binds = allowed.len() < nfact;
    let mut unc = true_a;
    if binds {
        let mut p: Vec<u32> = (0..n as u32).collect();
        loop {
            let o: Vec<usize> = p.iter().map(|&x| x as usize).collect();
            ev.set_order(&o);
            let (m, _) = ev.best_subset(&subs);
            if m > unc {
                unc = m;
            }
            if !next_perm(&mut p) {
                break;
            }
        }
    }

    let mf = g.best_joker_order_macro().map(|c| c.order).unwrap_or_else(|| identity.clone());
    let (mc, stale) = match cache {
        Some(c) if c.keys == joker_keys(g) && c.order.len() == n => (c.order.clone(), false),
        _ => (mf.clone(), true), // joker set changed since the cache: recompute now
    };
    // Leak-free per-hand search; when every candidate play is face down
    // (The House) the macro order stands in, as the recommended policy does.
    let hand_opt = g.best_joker_order_for_hand();
    let hand_none = hand_opt.is_none();
    let ho = hand_opt.as_ref().map(|c| c.order.clone()).unwrap_or_else(|| mf.clone());
    let hand_exh = hand_opt.as_ref().is_none_or(|c| c.exhaustive);

    let scores = |ev: &mut OrderEval, o: &[usize]| -> Vec<f64> {
        ev.set_order(o);
        subs.iter().map(|s| ev.run(s).score).collect()
    };
    let s_id = scores(&mut ev, &identity);
    let s_mc = scores(&mut ev, &mc);
    let s_mf = scores(&mut ev, &mf);
    let s_h = scores(&mut ev, &ho);
    let mx = |v: &[f64]| v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let argmax = |v: &[f64]| {
        let mut b = 0;
        for i in 1..v.len() {
            if v[i] > v[b] {
                b = i;
            }
        }
        b
    };

    // Committed plays.
    let b_idx = argmax(&s_id);
    let mut top: Vec<usize> = (0..subs.len()).collect();
    top.sort_by(|&x, &y| s_h[y].partial_cmp(&s_h[x]).unwrap().then(x.cmp(&y)));
    let c_idx = top[rng.below(5.min(top.len()))];

    let mut rec = Rec {
        n,
        copier: is_copier(g),
        stake,
        deck,
        ante: g.ante,
        macro_changed: mf != identity,
        hand_changed: ho != identity,
        macro_ne_hand: mf != ho,
        macro_cached_stale: stale,
        injected,
        dep: g.joker_order_hand_dependent(),
        gated: g.joker_order_gated(),
        last_hand: g.hands_left == 1,
        face_down: g.hand.iter().any(|c| c.face_down),
        hand_none,
        binds,
        dagger_bind: plan.glued_blocks() > 0 || plan.has_tail_pin(),
        unc,
        pinned: plan.unit_count() < n || plan.has_tail_pin(),
        search_exhaustive: hand_exh,
        ..Default::default()
    };
    rec.cat = [
        has_any(g, XMULT),
        has_any(g, RETRIGGER),
        has_any(g, HELD),
        has_any(g, &["j_baseball"]),
        has_any(g, &["j_ceremonial"]),
        false,
    ];
    rec.a = [mx(&s_id), mx(&s_mc), mx(&s_mf), mx(&s_h), true_a];
    for (which, idx) in [(0, b_idx), (1, c_idx)] {
        let sub = subs[idx];
        let pos = sub.to_vec();
        // Per-play search is leak-free: a play containing a face-down card has
        // no answer and the macro order stands in.
        let per_order = g.best_joker_order_for_play(&pos).map(|c| c.order).unwrap_or_else(|| mf.clone());
        let mut sc = [0.0f64; 6];
        let mut dl = [0.0f64; 6];
        let orders: [&Vec<usize>; 5] = [&identity, &mc, &mf, &ho, &per_order];
        for (k, o) in orders.iter().enumerate() {
            ev.set_order(o);
            let p = ev.run(&sub);
            sc[k] = p.score;
            dl[k] = p.dollars;
        }
        sc[5] = best_by_sub[idx];
        // dollars at the TRUE order: re-find (order with the max score; ties -> first)
        let mut dl_true = 0.0;
        for o in &allowed {
            ev.set_order(o);
            let p = ev.run(&sub);
            if p.score == best_by_sub[idx] {
                dl_true = p.dollars;
                break;
            }
        }
        dl[5] = dl_true;
        if which == 0 {
            rec.b = sc;
            rec.bd = dl;
        } else {
            rec.c = sc;
            rec.cd = dl;
        }
    }
    Some(rec)
}

// ---------------------------------------------------------------------------
// harvesting
// ---------------------------------------------------------------------------

struct Quota {
    want: [usize; 8],
    got: [AtomicUsize; 8],
}

impl Quota {
    fn full(&self) -> bool {
        (2..=7).all(|n| self.got[n].load(Ordering::Relaxed) >= self.want[n])
    }
    fn try_take(&self, n: usize) -> bool {
        if n < 2 || n > 7 {
            return false;
        }
        let prev = self.got[n].fetch_add(1, Ordering::Relaxed);
        if prev >= self.want[n] {
            self.got[n].fetch_sub(1, Ordering::Relaxed);
            return false;
        }
        true
    }
}

struct Harvest {
    recs: Vec<Rec>,
    keep: BTreeMap<usize, Vec<Game>>,
    runs: usize,
    steps: u64,
    ante_hist: [usize; 12],
    won: usize,
    max_ante_runs: usize,
    macro_calls: u64,
    hand_steps: u64,
    copier_hand_steps: u64,
    /// Hand steps on boards that trigger the hybrid (copier or gated joker).
    dep_hand_steps: u64,
    /// CPU spent in the hybrid's per-hand call over those steps (ns), and in
    /// the macro at joker-set changes (ns).
    hybrid_ns: u128,
    macro_ns: u128,
    /// The same counters for NATURAL runs only (no copy joker handed out).
    nat: Nat,
}

#[derive(Default, Clone, Copy)]
struct Nat {
    runs: u64,
    steps: u64,
    hand_steps: u64,
    dep_steps: u64,
    hybrid_ns: u128,
    macro_ns: u128,
}

/// Harvest probability per hand-selection state: late antes are rarer, so they
/// are sampled harder.
fn sample_p(ante: i32) -> f64 {
    match ante {
        ..=2 => 0.12,
        3..=4 => 0.35,
        _ => 0.90,
    }
}

fn worker(tid: usize, threads: usize, seed: u64, quota: &Quota, max_runs: usize) -> Harvest {
    let mut h = Harvest {
        recs: Vec::new(),
        keep: BTreeMap::new(),
        runs: 0,
        steps: 0,
        ante_hist: [0; 12],
        won: 0,
        max_ante_runs: 0,
        macro_calls: 0,
        hand_steps: 0,
        copier_hand_steps: 0,
        dep_hand_steps: 0,
        hybrid_ns: 0,
        macro_ns: 0,
        nat: Nat::default(),
    };
    let mut run_i = tid;
    while !quota.full() && run_i < max_runs {
        let mut rng = Sp(seed ^ (run_i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let stake: u8 = if rng.unit() < 0.5 { 1 } else { 8 };
        let deck = rng.below(15) as u8;
        let mut g = Game::new_run_deck_staked(&format!("JOS{run_i:06}"), None, unlocked(), stake, deck);
        // Slot boost: Black deck / Antimatter-like boards.
        let u = rng.unit();
        let boost = if u < 0.40 { 0 } else if u < 0.70 { 1 } else { 2 };
        g.joker_slots += boost;
        let mut cache: Option<MacroCache> = None;
        let copy_run = rng.unit() < 0.30;
        let mut injected = false;
        let mut taken_this_run = 0usize;
        let mut max_ante = 1;
        for _ in 0..1500 {
            h.steps += 1;
            if !copy_run {
                h.nat.steps += 1;
            }
            max_ante = max_ante.max(g.ante);
            match g.state {
                State::BlindSelect => {
                    // The macro is recomputed ONLY when the joker set (kinds in
                    // slot order) changed since the cached order was made.
                    let keys = joker_keys(&g);
                    if g.jokers.len() >= 2 && cache.as_ref().is_none_or(|c| c.keys != keys) {
                        h.macro_calls += 1;
                        // Cost of the recommended configuration (timed only; the
                        // cached order itself comes from the default exhaustive
                        // search so every table below uses the same method).
                        let t = Instant::now();
                        black_box(g.best_joker_order_macro_with(RECOMMENDED_LIMIT_FOR[g.jokers.len().min(8)]));
                        let dt = t.elapsed().as_nanos();
                        h.macro_ns += dt;
                        if !copy_run {
                            h.nat.macro_ns += dt;
                        }
                        cache = g
                            .best_joker_order_macro()
                            .map(|c| MacroCache { keys, order: c.order });
                    }
                    g.select_blind();
                }
                State::SelectingHand => {
                    let n = g.jokers.len();
                    h.hand_steps += 1;
                    if !copy_run {
                        h.nat.hand_steps += 1;
                    }
                    h.copier_hand_steps += u64::from(is_copier(&g));
                    if n >= 2 && g.joker_order_hand_dependent() {
                        // The recommended hybrid: re-order per hand state on
                        // these boards (exhaustive to 5 jokers, hill-climb 6+).
                        h.dep_hand_steps += 1;
                        let t = Instant::now();
                        black_box(g.best_joker_order_for_hand_with(RECOMMENDED_LIMIT_FOR[n.min(8)]));
                        let dt = t.elapsed().as_nanos();
                        h.hybrid_ns += dt;
                        if !copy_run {
                            h.nat.dep_steps += 1;
                            h.nat.hybrid_ns += dt;
                        }
                    }
                    if (2..=7).contains(&n) && taken_this_run < 45 && rng.unit() < sample_p(g.ante) && quota.try_take(n)
                    {
                        taken_this_run += 1;
                        let mut r2 = Sp(rng.next());
                        match analyze(&g, &cache, &mut r2, stake, deck, injected) {
                            Some(rec) => {
                                if h.keep.entry(n).or_default().len() < 12 && r2.unit() < 0.25 {
                                    h.keep.get_mut(&n).unwrap().push(g.clone());
                                }
                                h.recs.push(rec);
                            }
                            None => {
                                quota.got[n].fetch_sub(1, Ordering::Relaxed);
                            }
                        }
                    }
                    hand_phase(&mut g);
                }
                State::RoundEval => g.cash_out(),
                State::Shop => {
                    shop_phase(&mut g, &mut rng, copy_run, &mut injected);
                }
                State::PackOpen => {
                    pack_phase(&mut g, &mut rng);
                    if g.state == State::Shop {
                        // Back in the shop after the pack: keep shopping.
                        shop_phase(&mut g, &mut rng, copy_run, &mut injected);
                    }
                }
                State::GameOver => break,
            }
            if g.state == State::GameOver {
                break;
            }
        }
        h.runs += 1;
        if !copy_run {
            h.nat.runs += 1;
        }
        h.ante_hist[(max_ante as usize).min(11)] += 1;
        if g.won {
            h.won += 1;
        }
        if max_ante >= 5 {
            h.max_ante_runs += 1;
        }
        run_i += threads;
    }
    h
}

// ---------------------------------------------------------------------------
// statistics
// ---------------------------------------------------------------------------

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((s.len() - 1) as f64 * p).round() as usize;
    s[i]
}

/// log2 loss of `got` against `want` (>= 0 when got <= want); None when both 0.
fn loss(want: f64, got: f64) -> Option<f64> {
    if want <= 0.0 && got <= 0.0 {
        return None;
    }
    Some((want.max(1.0) / got.max(1.0)).log2())
}

const LOSS5: f64 = 0.07400058144377; // log2(1/0.95)

fn row(label: &str, v: &[f64]) -> String {
    if v.is_empty() {
        return format!("  {label:<34} n=0");
    }
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let eq = v.iter().filter(|&&x| x.abs() < 1e-9).count() as f64 / n;
    let l5 = v.iter().filter(|&&x| x > LOSS5).count() as f64 / n;
    let l50 = v.iter().filter(|&&x| x > 1.0).count() as f64 / n;
    format!(
        "  {label:<34} n={:<6} mean {:>7.4}  med {:>7.4}  p90 {:>7.4}  p99 {:>7.4}  equal {:>5.1}%  >5% {:>5.1}%  >50% {:>5.1}%",
        v.len(),
        mean,
        pct(v, 0.5),
        pct(v, 0.9),
        pct(v, 0.99),
        100.0 * eq,
        100.0 * l5,
        100.0 * l50
    )
}

fn report_pair<F: Fn(&Rec) -> Option<f64>>(title: &str, recs: &[Rec], f: F) {
    println!("{title}  (log2 score loss; 1.0 = half the score)");
    report_rows(recs, &f);
}

fn report_rows<F: Fn(&Rec) -> Option<f64>>(recs: &[Rec], f: &F) {
    let all: Vec<f64> = recs.iter().filter_map(f).collect();
    println!("{}", row("all states", &all));
    for n in 2..=7 {
        let v: Vec<f64> = recs.iter().filter(|r| r.n == n).filter_map(f).collect();
        println!("{}", row(&format!("n = {n}"), &v));
    }
    let with: Vec<f64> = recs.iter().filter(|r| r.copier).filter_map(f).collect();
    let without: Vec<f64> = recs.iter().filter(|r| !r.copier).filter_map(f).collect();
    println!("{}", row("with Blueprint/Brainstorm", &with));
    println!("{}", row("without copy jokers", &without));
    println!();
}

// ---------------------------------------------------------------------------
// timing
// ---------------------------------------------------------------------------

fn best_of<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e6);
    }
    best
}

fn timing(keep: &BTreeMap<usize, Vec<Game>>) {
    println!("CPU cost per call, single thread, best-of-3 per state, mean over states (microseconds):");
    println!(
        "{:>3} {:>7} {:>14} {:>14} {:>14} {:>16} {:>14} {:>12} {:>10}",
        "n", "states", "preview(1 play)", "per-play (a)", "per-hand (b)", "macro (c) fresh", "brute-force/play", "apply order", "(b) evals"
    );
    for (&n, states) in keep {
        if states.is_empty() {
            continue;
        }
        let (mut t_prev, mut t_a, mut t_b, mut t_c, mut t_bf, mut t_ap) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut evals_b = 0u64;
        for g in states {
            let pos = vec![0usize, 1, 2, 3, 4];
            let id: Vec<usize> = (0..n).collect();
            t_prev += best_of(3, || {
                black_box(g.preview_play_ordered(&pos, &id));
            });
            t_a += best_of(3, || {
                black_box(g.best_joker_order_for_play(&pos));
            });
            t_b += best_of(3, || {
                black_box(g.best_joker_order_for_hand());
            });
            if let Some(c) = g.best_joker_order_for_hand() {
                evals_b += c.evals;
            }
            t_c += best_of(3, || {
                black_box(g.best_joker_order_macro());
            });
            let sub = Subset::from_positions(&pos).unwrap();
            t_bf += best_of(3, || {
                let mut ev = OrderEval::new_oracle(g).unwrap();
                black_box(ev.brute_force_play(&sub));
            });
            let mut rev = id.clone();
            rev.reverse();
            t_ap += best_of(3, || {
                let mut g2 = g.clone();
                black_box(g2.apply_joker_order(&rev));
            });
        }
        let k = states.len() as f64;
        println!(
            "{n:>3} {:>7} {:>14.1} {:>14.1} {:>14.1} {:>16.1} {:>14.1} {:>12.1} {:>10}",
            states.len(),
            t_prev / k,
            t_a / k,
            t_b / k,
            t_c / k,
            t_bf / k,
            t_ap / k,
            evals_b / states.len() as u64
        );
    }
    println!("(apply order includes one Game::clone; subtract ~clone cost, it is a handful of move_joker calls)");
    // Baseline: what one raw engine play step costs on the same states.
    let (mut t_clone, mut t_play, mut k) = (0.0, 0.0, 0usize);
    for states in keep.values() {
        for g in states {
            t_clone += best_of(3, || {
                black_box(g.clone());
            });
            t_play += best_of(3, || {
                let mut g2 = g.clone();
                black_box(g2.play(vec![0, 1, 2, 3, 4]));
            });
            k += 1;
        }
    }
    if k > 0 {
        println!(
            "baseline: Game::play (5 cards) costs {:.1} us net of the clone ({:.1} us clone) averaged over {} kept states; the packed env measures 224k raw steps/s/thread = 4.5 us per step (the development log 1.1)",
            (t_play - t_clone) / k as f64,
            t_clone / k as f64,
            k
        );
    }
}


/// Hill-climb (`limit = 0`) versus exhaustive search on the kept states.
fn reduced_table(keep: &BTreeMap<usize, Vec<Game>>) {
    println!();
    println!("reduced search (seeded hill-climb) vs exhaustive, per method, kept states:");
    println!(
        "{:>3} {:>7} | {:>34} | {:>34} | {:>40}",
        "n", "states", "per-play (a): exact / worst ratio / us", "per-hand (b): exact / worst ratio / us", "macro (c): exact / worst d(mean ln) / us"
    );
    for (&n, states) in keep {
        if n < 4 || states.is_empty() {
            continue;
        }
        let (mut ea, mut eb, mut ec) = (0usize, 0usize, 0usize);
        let (mut wa, mut wb, mut wc) = (1.0f64, 1.0f64, 0.0f64);
        let (mut ta, mut tb, mut tc) = (0.0f64, 0.0f64, 0.0f64);
        let (mut ta_x, mut tb_x, mut tc_x) = (0.0f64, 0.0f64, 0.0f64);
        let mut cnt = 0usize;
        for g in states {
            let pos = vec![0usize, 1, 2, 3, 4];
            let (Some(x), Some(h)) = (
                g.best_joker_order_for_play_with(&pos, usize::MAX),
                g.best_joker_order_for_play_with(&pos, 0),
            ) else {
                continue;
            };
            cnt += 1;
            ea += usize::from(h.value == x.value);
            if x.value > 0.0 {
                wa = wa.min(h.value / x.value);
            }
            ta += best_of(2, || {
                black_box(g.best_joker_order_for_play_with(&pos, 0));
            });
            ta_x += best_of(2, || {
                black_box(g.best_joker_order_for_play_with(&pos, usize::MAX));
            });
            let (xb, hb) = (
                g.best_joker_order_for_hand_with(usize::MAX).unwrap(),
                g.best_joker_order_for_hand_with(0).unwrap(),
            );
            eb += usize::from(hb.value == xb.value);
            if xb.value > 0.0 {
                wb = wb.min(hb.value / xb.value);
            }
            tb += best_of(2, || {
                black_box(g.best_joker_order_for_hand_with(0));
            });
            tb_x += best_of(2, || {
                black_box(g.best_joker_order_for_hand_with(usize::MAX));
            });
            if let (Some(xc), Some(hc)) =
                (g.best_joker_order_macro_with(usize::MAX), g.best_joker_order_macro_with(0))
            {
                ec += usize::from((hc.value - xc.value).abs() < 1e-12);
                wc = wc.max(xc.value - hc.value);
                tc += best_of(2, || {
                    black_box(g.best_joker_order_macro_with(0));
                });
                tc_x += best_of(2, || {
                    black_box(g.best_joker_order_macro_with(usize::MAX));
                });
            }
        }
        let k = cnt.max(1) as f64;
        println!(
            "{n:>3} {cnt:>7} | {:>3}/{cnt:<3} {:>7.4} {:>7.1} (exh {:>7.1}) | {:>3}/{cnt:<3} {:>7.4} {:>8.1} (exh {:>8.1}) | {:>3}/{cnt:<3} {:>9.5} {:>8.1} (exh {:>8.1})",
            ea, wa, ta / k, ta_x / k, eb, wb, tb / k, tb_x / k, ec, wc, tc / k, tc_x / k
        );
    }
}

/// Synthetic probe for round-state-gated jokers: the bot rarely holds
/// Acrobat on the last hand, so build boards on purpose (one gated joker,
/// 1..=5 others from the additive / xmult lists, last hand or not) and compare
/// the macro and the per-hand order with the ceiling.
fn gated_probe(count: usize) {
    const GATED: [&str; 5] = ["j_acrobat", "j_dusk", "j_mystic_summit", "j_card_sharp", "j_loyalty_card"];
    let mut rng = Sp(0xACE_0F_BA5E);
    let mut recs: Vec<Rec> = Vec::new();
    let mut i = 0usize;
    while recs.len() < count && i < count * 4 {
        i += 1;
        let n = 2 + rng.below(6); // 2..=7
        let mut g = Game::new_run_deck_staked(&format!("JOSG{i:05}"), None, unlocked(), 1, (i % 15) as u8);
        g.joker_slots = 8;
        g.select_blind();
        if g.state != State::SelectingHand {
            continue;
        }
        g.debug_add_joker(GATED[rng.below(GATED.len())], None);
        while g.jokers.len() < n {
            let pool = if rng.unit() < 0.6 { ADDITIVE } else { XMULT };
            let key = pool[rng.below(pool.len())];
            if !matches!(key, "j_ceremonial" | "j_riff_raff" | "j_stencil") && key != "j_square_unused" {
                g.debug_add_joker(key, None);
            }
        }
        if rng.unit() < 0.5 {
            g.hands_left = 1;
            g.discards_left = 0;
        }
        if g.state != State::SelectingHand || g.jokers.len() != n {
            continue;
        }
        let mut r2 = Sp(rng.next());
        if let Some(rec) = analyze(&g, &None, &mut r2, 1, (i % 15) as u8, false) {
            recs.push(rec);
        }
    }
    let last: Vec<Rec> = recs.iter().filter(|r| r.last_hand).cloned().collect();
    let mid: Vec<Rec> = recs.iter().filter(|r| !r.last_hand).cloned().collect();
    println!();
    println!(
        "== synthetic gated-joker probe: {} boards with one of Acrobat / Dusk / Mystic Summit / Card Sharp / Loyalty Card ({} on the last hand with no discards) ==",
        recs.len(),
        last.len()
    );
    for (name, set) in [("last hand, no discards", &last), ("mid-round", &mid)] {
        println!("-- {name} ({} boards) --", set.len());
        println!("{}", row("purchase order vs TRUE", &set.iter().filter_map(|r| loss(r.a[4], r.a[0])).collect::<Vec<_>>()));
        println!("{}", row("macro (fresh) vs TRUE", &set.iter().filter_map(|r| loss(r.a[4], r.a[2])).collect::<Vec<_>>()));
        println!("{}", row("per-hand vs TRUE", &set.iter().filter_map(|r| loss(r.a[4], r.a[3])).collect::<Vec<_>>()));
        let nocopy: Vec<f64> = set.iter().filter(|r| !r.copier).filter_map(|r| loss(r.a[4], r.a[2])).collect();
        println!("{}", row("macro vs TRUE, no copier", &nocopy));
    }
}

// ---------------------------------------------------------------------------

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, d: usize| -> usize {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let total = arg("--states", 22_000);
    let threads = arg("--threads", 6).clamp(1, 6);
    let seed = arg("--seed", 20261120) as u64;
    let weights = [0.0, 0.0, 0.14, 0.20, 0.21, 0.21, 0.14, 0.10];
    let mut want = [0usize; 8];
    for n in 2..=7 {
        want[n] = (total as f64 * weights[n]).round() as usize;
    }
    let quota = Quota { want, got: Default::default() };
    let t0 = Instant::now();
    let results: Vec<Harvest> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let q = &quota;
                s.spawn(move || worker(t, threads, seed, q, 200_000))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let wall = t0.elapsed().as_secs_f64();
    let mut recs: Vec<Rec> = Vec::new();
    let mut keep: BTreeMap<usize, Vec<Game>> = BTreeMap::new();
    let (mut runs, mut steps, mut won, mut hi) = (0, 0u64, 0, 0);
    let (mut macro_calls, mut hand_steps, mut copier_hand_steps) = (0u64, 0u64, 0u64);
    let (mut dep_steps, mut hybrid_ns, mut macro_ns) = (0u64, 0u128, 0u128);
    let mut nat = Nat::default();
    let mut ante_hist = [0usize; 12];
    for h in results {
        recs.extend(h.recs);
        runs += h.runs;
        steps += h.steps;
        won += h.won;
        hi += h.max_ante_runs;
        macro_calls += h.macro_calls;
        hand_steps += h.hand_steps;
        copier_hand_steps += h.copier_hand_steps;
        dep_steps += h.dep_hand_steps;
        hybrid_ns += h.hybrid_ns;
        macro_ns += h.macro_ns;
        nat.runs += h.nat.runs;
        nat.steps += h.nat.steps;
        nat.hand_steps += h.nat.hand_steps;
        nat.dep_steps += h.nat.dep_steps;
        nat.hybrid_ns += h.nat.hybrid_ns;
        nat.macro_ns += h.nat.macro_ns;
        for (k, v) in h.keep {
            keep.entry(k).or_default().extend(v);
        }
        for i in 0..12 {
            ante_hist[i] += h.ante_hist[i];
        }
    }
    println!("== harvest ==");
    println!(
        "{} states analysed in {:.0}s wall ({} threads); {} bot runs, {} steps; {} runs won, {} reached ante >= 5",
        recs.len(),
        wall,
        threads,
        runs,
        steps,
        won,
        hi
    );
    println!(
        "per bot run: {:.1} macro recomputations (joker-set changes, 2+ jokers), {:.1} hand-selection steps ({:.1} with a copier owned)",
        macro_calls as f64 / runs as f64,
        hand_steps as f64 / runs as f64,
        copier_hand_steps as f64 / runs as f64
    );
    println!(
        "hybrid trigger (a Blueprint / Brainstorm owned) on {:.1}% of hand-selection steps ({:.1} per run)",
        100.0 * dep_steps as f64 / hand_steps as f64,
        dep_steps as f64 / runs as f64
    );
    println!(
        "hybrid CPU per bot run (recommended config: exhaustive to 5 jokers, hill-climb 6+): per-hand calls {:.2} ms/run ({:.0} us per call over {} calls), macro {:.2} ms/run ({:.0} us per call); amortized over {:.1} env steps/run: {:.1} us per env step",
        hybrid_ns as f64 / 1e6 / runs as f64,
        hybrid_ns as f64 / 1e3 / dep_steps.max(1) as f64,
        dep_steps,
        macro_ns as f64 / 1e6 / runs as f64,
        macro_ns as f64 / 1e3 / macro_calls.max(1) as f64,
        steps as f64 / runs as f64,
        (hybrid_ns + macro_ns) as f64 / 1e3 / steps as f64
    );
    println!(
        "NATURAL runs only ({} runs, no copy joker handed out): trigger on {:.1}% of hand steps; hybrid {:.2} ms/run + macro {:.2} ms/run over {:.1} env steps/run = {:.1} us per env step",
        nat.runs,
        100.0 * nat.dep_steps as f64 / nat.hand_steps.max(1) as f64,
        nat.hybrid_ns as f64 / 1e6 / nat.runs.max(1) as f64,
        nat.macro_ns as f64 / 1e6 / nat.runs.max(1) as f64,
        nat.steps as f64 / nat.runs.max(1) as f64,
        (nat.hybrid_ns + nat.macro_ns) as f64 / 1e3 / nat.steps.max(1) as f64
    );
    print!("run max-ante histogram:");
    for (a, c) in ante_hist.iter().enumerate().skip(1) {
        print!(" a{a}={c}");
    }
    println!();
    let cnt = |f: &dyn Fn(&Rec) -> bool| recs.iter().filter(|r| f(r)).count();
    print!("states by joker count:");
    for n in 2..=7 {
        print!(" n{n}={}", cnt(&|r| r.n == n));
    }
    println!();
    println!(
        "coverage: Blueprint/Brainstorm {} | xmult jokers {} | retrigger {} | held-card {} | Baseball {} | Dagger {} | pinned/glued boards {}",
        cnt(&|r| r.copier),
        cnt(&|r| r.cat[0]),
        cnt(&|r| r.cat[1]),
        cnt(&|r| r.cat[2]),
        cnt(&|r| r.cat[3]),
        cnt(&|r| r.cat[4]),
        cnt(&|r| r.pinned)
    );
    println!(
        "states from copier-injection runs: {} | natural: {}",
        cnt(&|r| r.injected),
        cnt(&|r| !r.injected)
    );
    println!(
        "stake 1: {} | stake 8: {} | ante 1-2: {} | ante 3-4: {} | ante 5-6: {} | ante 7+: {}",
        cnt(&|r| r.stake == 1),
        cnt(&|r| r.stake == 8),
        cnt(&|r| r.ante <= 2),
        cnt(&|r| (3..=4).contains(&r.ante)),
        cnt(&|r| (5..=6).contains(&r.ante)),
        cnt(&|r| r.ante >= 7)
    );
    println!(
        "round-state-gated jokers owned (Acrobat/Dusk/Mystic Summit/Card Sharp/Loyalty): {} states ({} of them on the LAST hand) | hybrid-trigger (copier) boards: {} | face-down hand cards present: {} states, per-hand search had no candidate (all hidden): {}",
        cnt(&|r| r.gated),
        cnt(&|r| r.gated && r.last_hand),
        cnt(&|r| r.dep),
        cnt(&|r| r.face_down),
        cnt(&|r| r.hand_none)
    );
    let decks: Vec<usize> = (0..15).map(|d| cnt(&|r| r.deck as usize == d)).collect();
    println!("states per deck: {decks:?}");
    println!(
        "macro order != purchase order: {:.1}% | per-hand order != purchase: {:.1}% | macro(fresh) != per-hand order: {:.1}% | macro cache stale (joker set changed): {:.1}%",
        100.0 * cnt(&|r| r.macro_changed) as f64 / recs.len() as f64,
        100.0 * cnt(&|r| r.hand_changed) as f64 / recs.len() as f64,
        100.0 * cnt(&|r| r.macro_ne_hand) as f64 / recs.len() as f64,
        100.0 * cnt(&|r| r.macro_cached_stale) as f64 / recs.len() as f64,
    );
    println!(
        "per-hand score > macro(fresh) score (best play): {:.1}% of states",
        100.0 * cnt(&|r| r.a[3] > r.a[2] * (1.0 + 1e-12)) as f64 / recs.len() as f64
    );
    println!(
        "per-hand search exhaustive: {:.1}% of states; per-hand score == TRUE ceiling: {:.1}%; per-hand < TRUE: {}",
        100.0 * cnt(&|r| r.search_exhaustive) as f64 / recs.len() as f64,
        100.0 * cnt(&|r| r.a[3] == r.a[4]) as f64 / recs.len() as f64,
        cnt(&|r| r.a[3] < r.a[4])
    );
    println!();

    println!("== block A: best available play under each order, vs the TRUE ceiling ==");
    report_pair("(i) purchase order  vs TRUE", &recs, |r| loss(r.a[4], r.a[0]));
    report_pair("(ii) macro, cached at last joker-set change  vs TRUE", &recs, |r| loss(r.a[4], r.a[1]));
    report_pair("(ii') macro, fresh  vs TRUE", &recs, |r| loss(r.a[4], r.a[2]));
    report_pair("(iii) per-hand-state optimum  vs TRUE", &recs, |r| loss(r.a[4], r.a[3]));
    report_pair("pair: macro(cached) vs purchase [loss of purchase relative to macro]", &recs, |r| loss(r.a[1], r.a[0]));
    report_pair("pair: macro(cached) loses to purchase [negative = macro better]", &recs, |r| loss(r.a[0], r.a[1]));
    report_pair("pair: per-hand vs macro(cached) [loss of macro]", &recs, |r| loss(r.a[3], r.a[1]));
    report_pair("pair: per-hand vs macro(fresh) [loss of macro]", &recs, |r| loss(r.a[3], r.a[2]));

    // Hybrid: the cached macro everywhere, the per-hand optimum only on
    // boards that hold a copy joker or a round-state-gated joker.
    report_pair(
        "hybrid (macro cached; per-hand when a copier is owned)  vs TRUE",
        &recs,
        |r| if r.dep { loss(r.a[4], r.a[3]) } else { loss(r.a[4], r.a[1]) },
    );
    report_pair(
        "hybrid + gated trigger (per-hand also when a gated joker is owned)  vs TRUE",
        &recs,
        |r| if r.dep || r.gated { loss(r.a[4], r.a[3]) } else { loss(r.a[4], r.a[1]) },
    );
    let gated: Vec<Rec> = recs.iter().filter(|r| r.gated).cloned().collect();
    println!("-- boards owning a round-state-gated joker: {} states ({} on the last hand) --", gated.len(), gated.iter().filter(|r| r.last_hand).count());
    report_pair("macro cached  vs TRUE [gated boards]", &gated, |r| loss(r.a[4], r.a[1]));
    report_pair("macro fresh   vs TRUE [gated boards]", &gated, |r| loss(r.a[4], r.a[2]));
    report_pair("per-hand      vs TRUE [gated boards]", &gated, |r| loss(r.a[4], r.a[3]));
    let last: Vec<Rec> = gated.iter().filter(|r| r.last_hand).cloned().collect();
    report_pair("macro fresh   vs TRUE [gated, last hand]", &last, |r| loss(r.a[4], r.a[2]));
    report_pair("per-hand      vs TRUE [gated, last hand]", &last, |r| loss(r.a[4], r.a[3]));
    // The permitted ceiling vs the unconstrained n! ceiling.
    let bind: Vec<Rec> = recs.iter().filter(|r| r.binds).cloned().collect();
    println!(
        "-- permitted ceiling vs UNCONSTRAINED n! ceiling: the pins / copy guard shrink the order set on {} of {} states ({:.1}%); Dagger-bound {}, copy-guard-bound {} --",
        bind.len(),
        recs.len(),
        100.0 * bind.len() as f64 / recs.len() as f64,
        bind.iter().filter(|r| r.dagger_bind).count(),
        bind.iter().filter(|r| !r.dagger_bind).count()
    );
    println!("(loss of the PERMITTED ceiling relative to the unconstrained one, log2; what the guards cost)");
    println!("{}", row("all states", &recs.iter().filter_map(|r| loss(r.unc, r.a[4])).collect::<Vec<_>>()));
    println!("{}", row("states where the set shrinks", &bind.iter().filter_map(|r| loss(r.unc, r.a[4])).collect::<Vec<_>>()));
    println!(
        "{}",
        row(
            "  ... copy-guard-bound",
            &bind.iter().filter(|r| !r.dagger_bind).filter_map(|r| loss(r.unc, r.a[4])).collect::<Vec<_>>()
        )
    );
    println!(
        "{}",
        row(
            "  ... Dagger-bound",
            &bind.iter().filter(|r| r.dagger_bind).filter_map(|r| loss(r.unc, r.a[4])).collect::<Vec<_>>()
        )
    );
    println!(
        "states where the unconstrained ceiling is strictly higher: {} ({:.2}% of all)",
        recs.iter().filter(|r| r.unc > r.a[4] * (1.0 + 1e-12)).count(),
        100.0 * recs.iter().filter(|r| r.unc > r.a[4] * (1.0 + 1e-12)).count() as f64 / recs.len() as f64
    );
    println!();
    report_pair("(iii) per-hand  vs UNCONSTRAINED ceiling", &recs, |r| loss(r.unc, r.a[3]));
    report_pair("hybrid  vs UNCONSTRAINED ceiling", &recs, |r| if r.dep { loss(r.unc, r.a[3]) } else { loss(r.unc, r.a[1]) });
    // Natural runs only (no copy joker handed to the bot).
    let nat: Vec<Rec> = recs.iter().filter(|r| !r.injected).cloned().collect();
    println!(
        "-- block A restricted to NATURAL runs (no injected copier): {} states --",
        nat.len()
    );
    report_pair("(i) purchase order  vs TRUE [natural]", &nat, |r| loss(r.a[4], r.a[0]));
    report_pair("(ii) macro cached  vs TRUE [natural]", &nat, |r| loss(r.a[4], r.a[1]));
    report_pair("(iii) per-hand  vs TRUE [natural]", &nat, |r| loss(r.a[4], r.a[3]));
    // Conditional on order mattering at all (TRUE > purchase).
    let sens: Vec<Rec> = recs.iter().filter(|r| r.a[4] > r.a[0] * (1.0 + 1e-12)).cloned().collect();
    println!(
        "-- block A restricted to ORDER-SENSITIVE states (TRUE ceiling > purchase score): {} of {} states ({:.1}%) --",
        sens.len(),
        recs.len(),
        100.0 * sens.len() as f64 / recs.len() as f64
    );
    report_pair("(i) purchase order  vs TRUE [sensitive]", &sens, |r| loss(r.a[4], r.a[0]));
    report_pair("(ii) macro cached  vs TRUE [sensitive]", &sens, |r| loss(r.a[4], r.a[1]));
    report_pair("(ii') macro fresh  vs TRUE [sensitive]", &sens, |r| loss(r.a[4], r.a[2]));
    report_pair("(iii) per-hand  vs TRUE [sensitive]", &sens, |r| loss(r.a[4], r.a[3]));
    for (name, sel) in [("B: committed play = greedy under purchase order", 0), ("C: committed play = random top-5 under per-hand order", 1)] {
        println!("== block {name}; loss vs TRUE per-play optimum ==");
        let get = |r: &Rec, k: usize| if sel == 0 { r.b[k] } else { r.c[k] };
        report_pair("purchase", &recs, |r| loss(get(r, 5), get(r, 0)));
        report_pair("macro cached", &recs, |r| loss(get(r, 5), get(r, 1)));
        report_pair("macro fresh", &recs, |r| loss(get(r, 5), get(r, 2)));
        report_pair("per-hand order (iii)", &recs, |r| loss(get(r, 5), get(r, 3)));
        report_pair("per-play search (iv, engine)", &recs, |r| loss(get(r, 5), get(r, 4)));
        report_pair(
            "hybrid (macro cached; per-play when a copier is owned)",
            &recs,
            |r| if r.dep { loss(get(r, 5), get(r, 4)) } else { loss(get(r, 5), get(r, 1)) },
        );
    }

    // Money side effects of optimising the score: dollars of the committed
    // play (block B) under each order vs under the purchase order.
    let worse = |k: usize| {
        recs.iter().filter(|r| r.bd[k] < r.bd[0] - 1e-9 && r.b[k] >= r.b[0]).count() as f64 / recs.len() as f64
    };
    println!(
        "committed play (block B) pays dollars (any order) in {} of {} states; order changes the dollars in {} states",
        recs.iter().filter(|r| r.bd.iter().any(|&d| d > 0.0)).count(),
        recs.len(),
        recs.iter().filter(|r| r.bd.iter().any(|&d| (d - r.bd[0]).abs() > 1e-9)).count()
    );
    println!(
        "dollars paid by the committed play (block B) LOWER than under the purchase order: macro(c) {:.2}% | macro(f) {:.2}% | per-hand {:.2}% | per-play {:.2}% | TRUE {:.2}% of states",
        100.0 * worse(1), 100.0 * worse(2), 100.0 * worse(3), 100.0 * worse(4), 100.0 * worse(5)
    );
    println!();

    gated_probe(arg("--probe", 600));
    timing(&keep);
    reduced_table(&keep);
}
