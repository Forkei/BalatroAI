//! Simulated-annealing frontier search over a discrete board description under
//! explicit budgets. CPU only; `threads` independent annealers with restarts.

use crate::common::*;
use balatro_engine::card::{Card, Edition, Enhancement, Seal, Suit};
use balatro_engine::content;
use balatro_engine::frontier::{log_score, Board, JokerSpec};
use balatro_engine::hand_eval::{HandType, HAND_TYPES};
use balatro_engine::jokers::Joker;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Budget {
    pub name: &'static str,
    /// base joker slots (negative jokers add their own)
    pub slots: usize,
    pub hand: usize,
    /// enhancements + editions + seals across hand AND deck
    pub mods: usize,
    /// extra copies of an already-present (rank, suit) card (Cryptid/DNA/Death...)
    pub dups: usize,
    /// total hand levels above 1 (all hand types)
    pub levels: u32,
    /// held Planet cards
    pub planets: u32,
    /// jokers carrying an edition (incl. negative)
    pub jedit: usize,
    /// banked scaling events over all scaler jokers
    pub events: u32,
    pub obs: bool,
    pub plasma: bool,
    /// duplicate jokers allowed (assembled with Ring Master, sold afterwards)
    pub dupj: bool,
    /// jokers removed from the catalogue (forces a different mechanism)
    pub ban: Vec<String>,
    /// cap on the TOTAL joker count including negatives (usize::MAX = only the
    /// `slots + negatives` rule). The `R` rows use 8: base 5 + Antimatter /
    /// negatives, never more than the brief's 6-8.
    pub max_total: usize,
    /// cap on legendary jokers in the row (each costs one Soul, p ~ 0.15 per
    /// run by ante 38); usize::MAX = free.
    pub max_legend: usize,
}

/// Legendary jokers: only obtainable from The Soul (or Wraith-free sources).
pub const LEGENDS: [&str; 5] = ["j_caino", "j_triboulet", "j_yorick", "j_chicot", "j_perkeo"];

/// Largest scaling state a TRANSIENT scaler can carry into one scoring hand.
/// Hit the Road resets to x1 at the end of every round (card.lua:3011-3016):
/// only the Jacks discarded this round count, at most 5 cards per discard and
/// 5 discards. Campfire resets when a boss blind is defeated (card.lua:2889):
/// only the cards sold since the last boss count; 60 is generous (about 20
/// buy+sell cycles per shop over three shops). Everything else in `SCALERS`
/// persists for the whole run.
pub fn ev_cap(key: &str) -> u32 {
    match key {
        "j_hit_the_road" => 25,
        "j_campfire" => 60,
        _ => u32::MAX,
    }
}

/// Held Planets that can be bought / picked by hand (the 2 consumable slots,
/// a Crystal Ball, a few negatives); more needs Perkeo.
pub const FREE_PLANETS: u32 = 6;

pub struct Scaler {
    pub key: &'static str,
    pub is_x: bool,
    pub base: f64,
    pub step: f64,
}

pub const SCALERS: &[Scaler] = &[
    Scaler { key: "j_hologram", is_x: true, base: 1.0, step: 0.25 },
    Scaler { key: "j_constellation", is_x: true, base: 1.0, step: 0.1 },
    Scaler { key: "j_vampire", is_x: true, base: 1.0, step: 0.1 },
    Scaler { key: "j_campfire", is_x: true, base: 1.0, step: 0.25 },
    Scaler { key: "j_lucky_cat", is_x: true, base: 1.0, step: 0.25 },
    Scaler { key: "j_glass", is_x: true, base: 1.0, step: 0.75 },
    Scaler { key: "j_caino", is_x: true, base: 1.0, step: 1.0 },
    Scaler { key: "j_hit_the_road", is_x: true, base: 1.0, step: 0.5 },
    Scaler { key: "j_yorick", is_x: true, base: 1.0, step: 1.0 },
    Scaler { key: "j_green_joker", is_x: false, base: 0.0, step: 1.0 },
    Scaler { key: "j_ride_the_bus", is_x: false, base: 0.0, step: 1.0 },
    Scaler { key: "j_flash", is_x: false, base: 0.0, step: 2.0 },
    Scaler { key: "j_red_card", is_x: false, base: 0.0, step: 3.0 },
];

/// Cost of one scaling event in budget units: Yorick needs 23 discards per
/// +1, everything else is one concrete action (a card created, a planet used,
/// a joker sold, a glass card broken, a face card destroyed...). Madness is
/// excluded (it destroys a joker each time).
fn ev_weight(key: &str) -> u64 {
    match key {
        "j_yorick" => 23,
        _ => 1,
    }
}

fn scaler_of(key: &str) -> Option<&'static Scaler> {
    SCALERS.iter().find(|s| s.key == key)
}

#[derive(Clone, Debug)]
pub struct JG {
    pub key: usize, // catalog index; usize::MAX = empty slot
    pub ed: u8,     // 0 none, 1 foil, 2 holo, 3 poly, 4 negative
    pub ev: u32,    // scaling events (scalers only)
}

#[derive(Clone, Copy, Debug)]
pub struct CG {
    pub rank: u8, // 2..=14
    pub suit: u8, // 0..4
    pub enh: u8,  // 0..=8
    pub ed: u8,   // 0..=3 (no negative on playing cards for scoring)
    pub seal: u8, // 0..=4
}

#[derive(Clone, Debug)]
pub struct Genome {
    pub row: Vec<JG>,
    pub cards: Vec<CG>,
    pub deck_n: usize,
    pub levels: [u32; 12],
    pub planets: [u32; 12],
    pub obs: bool,
    pub plasma: bool,
    pub last: bool,
}

pub struct Ctx {
    pub catalog: Vec<&'static str>,
    pub b: Budget,
    pub neg_max: usize,
}

impl Ctx {
    pub fn new(b: Budget) -> Ctx {
        let catalog: Vec<&'static str> = content::JOKERS
            .iter()
            .map(|j| j.key)
            .filter(|k| Joker::by_key(k).is_some() && *k != "j_obelisk" && !b.ban.iter().any(|x| x == k))
            .collect();
        let neg_max = b.jedit.min(4);
        Ctx { catalog, b, neg_max }
    }
}

const ENH: [Enhancement; 9] = [
    Enhancement::None,
    Enhancement::Bonus,
    Enhancement::Mult,
    Enhancement::Wild,
    Enhancement::Glass,
    Enhancement::Steel,
    Enhancement::Stone,
    Enhancement::Gold,
    Enhancement::Lucky,
];
const EDS: [Option<Edition>; 5] =
    [None, Some(Edition::Foil), Some(Edition::Holo), Some(Edition::Polychrome), Some(Edition::Negative)];
const SEALS: [Option<Seal>; 5] = [None, Some(Seal::Gold), Some(Seal::Red), Some(Seal::Blue), Some(Seal::Purple)];
const SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn card_of(c: &CG) -> Card {
    let mut k = Card::new(c.rank as i32, SUITS[c.suit as usize]);
    k.enhancement = ENH[c.enh as usize];
    k.edition = EDS[c.ed as usize];
    k.seal = SEALS[c.seal as usize];
    k
}

fn cg_mods(c: &CG) -> usize {
    (c.enh != 0) as usize + (c.ed != 0) as usize + (c.seal != 0) as usize
}

impl Genome {
    pub fn to_board(&self, cx: &Ctx, name: &str) -> Board {
        let mut jokers = Vec::new();
        let mut neg = 0;
        for j in &self.row {
            if j.key == usize::MAX {
                continue;
            }
            let key = cx.catalog[j.key];
            let mut js = JokerSpec::new(key);
            js.edition = EDS[j.ed as usize];
            if j.ed == 4 {
                neg += 1;
            }
            if let Some(sc) = scaler_of(key) {
                let v = sc.base + sc.step * j.ev as f64;
                if sc.is_x {
                    js.x_mult = Some(v);
                } else {
                    js.mult = Some(v);
                }
            }
            jokers.push(js);
        }
        let _ = neg;
        let hand: Vec<Card> = self.cards.iter().map(card_of).collect();
        let mut deck: Vec<Card> = Vec::new();
        if let Some(t) = self.cards.first() {
            for _ in 0..self.deck_n {
                deck.push(card_of(t));
            }
        }
        while hand.len() + deck.len() < 52 {
            deck.push(Card::new(2, Suit::Spades));
        }
        let levels = (0..12)
            .filter(|&i| self.levels[i] > 0)
            .map(|i| (HAND_TYPES[i], 1 + self.levels[i]))
            .collect();
        let planets = (0..12)
            .filter(|&i| self.planets[i] > 0)
            .map(|i| (HAND_TYPES[i], self.planets[i]))
            .collect();
        Board {
            name: name.to_string(),
            jokers,
            slots: cx.b.slots,
            hand,
            played_n: 0,
            deck,
            levels,
            planets,
            observatory: self.obs,
            hands_left: if self.last { 1 } else { 4 },
            discards_left: if self.last { 0 } else { 4 },
            ante: 1,
            dollars: 0.0,
            idol: None,
            plasma: self.plasma,
        }
    }

    pub fn feasible(&self, cx: &Ctx) -> bool {
        let b = &cx.b;
        let n_j = self.row.iter().filter(|j| j.key != usize::MAX).count();
        let neg = self.row.iter().filter(|j| j.key != usize::MAX && j.ed == 4).count();
        if n_j > b.slots + neg || n_j > b.max_total {
            return false;
        }
        let legends = self
            .row
            .iter()
            .filter(|j| j.key != usize::MAX && LEGENDS.contains(&cx.catalog[j.key]))
            .count();
        if legends > b.max_legend {
            return false;
        }
        if self.row.iter().any(|j| j.key != usize::MAX && j.ev > ev_cap(cx.catalog[j.key])) {
            return false;
        }
        let ed = self.row.iter().filter(|j| j.key != usize::MAX && j.ed != 0).count();
        if ed > b.jedit {
            return false;
        }
        if !b.dupj {
            let mut seen: HashSet<usize> = HashSet::new();
            for j in &self.row {
                if j.key != usize::MAX && !seen.insert(j.key) {
                    return false;
                }
            }
        }
        let ev: u64 = self
            .row
            .iter()
            .filter(|j| j.key != usize::MAX)
            .map(|j| j.ev as u64 * ev_weight(cx.catalog[j.key]))
            .sum();
        if ev > b.events as u64 {
            return false;
        }
        if self.cards.len() != b.hand {
            return false;
        }
        let mut mods: usize = self.cards.iter().map(cg_mods).sum();
        if let Some(t) = self.cards.first() {
            mods += self.deck_n * cg_mods(t);
        }
        if mods > b.mods {
            return false;
        }
        let mut seen: HashSet<(u8, u8)> = HashSet::new();
        let mut dups = self.deck_n;
        for c in &self.cards {
            if !seen.insert((c.rank, c.suit)) {
                dups += 1;
            }
        }
        if dups > b.dups {
            return false;
        }
        if self.deck_n + self.cards.len() > 52 {
            return false;
        }
        if self.levels.iter().sum::<u32>() > b.levels {
            return false;
        }
        let psum: u32 = self.planets.iter().sum();
        if psum > b.planets {
            return false;
        }
        // More than a hand-picked few held Planets needs a hoarding source:
        // Perkeo (its negative copies) must be in the row.
        if psum > FREE_PLANETS && !self.has_perkeo(cx) {
            return false;
        }
        if self.obs && !b.obs {
            return false;
        }
        if self.plasma && !b.plasma {
            return false;
        }
        true
    }

    pub fn has_perkeo(&self, cx: &Ctx) -> bool {
        self.row.iter().any(|j| j.key != usize::MAX && cx.catalog[j.key] == "j_perkeo")
    }

    pub fn random(cx: &Ctx, rng: &mut Rng) -> Genome {
        let b = &cx.b;
        let mut g = Genome {
            row: (0..b.slots + cx.neg_max).map(|_| JG { key: usize::MAX, ed: 0, ev: 0 }).collect(),
            cards: (0..b.hand)
                .map(|_| CG { rank: 2 + rng.below(13) as u8, suit: rng.below(4) as u8, enh: 0, ed: 0, seal: 0 })
                .collect(),
            deck_n: 0,
            levels: [0; 12],
            planets: [0; 12],
            obs: false,
            plasma: false,
            last: false,
        };
        for i in 0..b.slots {
            g.row[i].key = rng.below(cx.catalog.len());
        }
        g
    }

    pub fn mutate(&mut self, cx: &Ctx, rng: &mut Rng) {
        let b = &cx.b;
        let r = rng.unit();
        if r < 0.22 {
            let i = rng.below(self.row.len());
            self.row[i].key = if rng.unit() < 0.1 { usize::MAX } else { rng.below(cx.catalog.len()) };
            self.row[i].ev = 0;
            if self.row[i].key != usize::MAX && scaler_of(cx.catalog[self.row[i].key]).is_some() && b.events > 0 {
                self.row[i].ev = (b.events / 4).min(1 + rng.below(b.events as usize) as u32);
            }
        } else if r < 0.30 {
            let (i, j) = (rng.below(self.row.len()), rng.below(self.row.len()));
            self.row.swap(i, j);
        } else if r < 0.38 {
            let i = rng.below(self.row.len());
            self.row[i].ed = if self.row[i].ed == 0 || rng.unit() < 0.3 { [1u8, 2, 3, 4][rng.below(4)] } else { 0 };
        } else if r < 0.46 {
            let i = rng.below(self.row.len());
            let cur = self.row[i].ev;
            self.row[i].ev = match rng.below(4) {
                0 => cur.saturating_add(1 + rng.below(8) as u32),
                1 => cur.saturating_sub(1 + rng.below(8) as u32),
                2 => cur.saturating_mul(2).max(1),
                _ => cur / 2,
            };
            if b.events == 0 {
                self.row[i].ev = 0;
            }
        } else if r < 0.70 {
            let i = rng.below(self.cards.len());
            let c = &mut self.cards[i];
            match rng.below(5) {
                0 => c.rank = 2 + rng.below(13) as u8,
                1 => c.suit = rng.below(4) as u8,
                2 => c.enh = if c.enh == 0 || rng.unit() < 0.5 { rng.below(9) as u8 } else { 0 },
                3 => c.ed = if c.ed == 0 || rng.unit() < 0.5 { rng.below(4) as u8 } else { 0 },
                _ => c.seal = if c.seal == 0 || rng.unit() < 0.5 { rng.below(5) as u8 } else { 0 },
            }
        } else if r < 0.82 {
            // duplicate one card onto another slot (builds identical-card hands)
            let (i, j) = (rng.below(self.cards.len()), rng.below(self.cards.len()));
            self.cards[j] = self.cards[i];
        } else if r < 0.88 {
            // copy the whole modification pattern of one card to all cards of its rank
            let i = rng.below(self.cards.len());
            let src = self.cards[i];
            for c in self.cards.iter_mut() {
                if c.rank == src.rank {
                    *c = src;
                }
            }
        } else if r < 0.92 {
            let h = rng.below(12);
            let h2 = rng.below(12);
            if rng.unit() < 0.5 {
                self.levels[h] += 1 + rng.below(5) as u32;
            } else if self.levels[h] > 0 {
                let m = 1 + rng.below(self.levels[h] as usize) as u32;
                self.levels[h] -= m;
                if rng.unit() < 0.5 {
                    self.levels[h2] += m;
                }
            }
        } else if r < 0.96 {
            let h = rng.below(12);
            if rng.unit() < 0.5 {
                self.planets[h] += 1 + rng.below(1 + (b.planets as usize / 4).max(1)) as u32;
            } else if self.planets[h] > 0 {
                let m = 1 + rng.below(self.planets[h] as usize) as u32;
                self.planets[h] -= m;
                if rng.unit() < 0.5 {
                    self.planets[rng.below(12)] += m;
                }
            }
        } else if r < 0.975 {
            self.obs = !self.obs;
        } else if r < 0.985 {
            self.plasma = !self.plasma;
        } else if r < 0.99 {
            self.last = !self.last;
        } else {
            self.deck_n = if rng.unit() < 0.5 { self.deck_n + 1 + rng.below(6) } else { self.deck_n.saturating_sub(1 + rng.below(6)) };
        }
    }
}

/// Greedy repair: shave an infeasible genome down to the budget.
pub fn repair(g: &mut Genome, cx: &Ctx, rng: &mut Rng) {
    let b = &cx.b;
    for _ in 0..200 {
        if g.feasible(cx) {
            return;
        }
        // trim planets / levels / events / deck copies first (cheap resources)
        let psum: u32 = g.planets.iter().sum();
        if psum > b.planets {
            let h = (0..12).filter(|&i| g.planets[i] > 0).nth(rng.below(g.planets.iter().filter(|&&p| p > 0).count().max(1))).unwrap_or(0);
            g.planets[h] -= 1.min(g.planets[h]);
            continue;
        }
        if psum > FREE_PLANETS && !g.has_perkeo(cx) {
            let h = rng.below(12);
            g.planets[h] = g.planets[h].saturating_sub(1 + g.planets[h] / 2);
            continue;
        }
        let lsum: u32 = g.levels.iter().sum();
        if lsum > b.levels {
            let h = rng.below(12);
            g.levels[h] = g.levels[h].saturating_sub(1 + rng.below(3) as u32);
            continue;
        }
        if g.obs && !b.obs {
            g.obs = false;
            continue;
        }
        if g.plasma && !b.plasma {
            g.plasma = false;
            continue;
        }
        let ev: u64 = g
            .row
            .iter()
            .filter(|j| j.key != usize::MAX)
            .map(|j| j.ev as u64 * ev_weight(cx.catalog[j.key]))
            .sum();
        if ev > b.events as u64 {
            let i = rng.below(g.row.len());
            g.row[i].ev /= 2;
            continue;
        }
        let mut capped = false;
        for j in g.row.iter_mut().filter(|j| j.key != usize::MAX) {
            let cap = ev_cap(cx.catalog[j.key]);
            if j.ev > cap {
                j.ev = cap;
                capped = true;
            }
        }
        if capped {
            continue;
        }
        let legends: Vec<usize> = (0..g.row.len())
            .filter(|&i| g.row[i].key != usize::MAX && LEGENDS.contains(&cx.catalog[g.row[i].key]))
            .collect();
        if legends.len() > b.max_legend {
            let i = legends[rng.below(legends.len())];
            g.row[i].key = usize::MAX;
            g.row[i].ed = 0;
            g.row[i].ev = 0;
            continue;
        }
        if !b.dupj {
            let mut seen: HashSet<usize> = HashSet::new();
            let mut fixed = false;
            for j in g.row.iter_mut() {
                if j.key != usize::MAX && !seen.insert(j.key) {
                    j.key = usize::MAX;
                    j.ed = 0;
                    j.ev = 0;
                    fixed = true;
                }
            }
            if fixed {
                continue;
            }
        }
        let ed = g.row.iter().filter(|j| j.key != usize::MAX && j.ed != 0).count();
        let n_j = g.row.iter().filter(|j| j.key != usize::MAX).count();
        let neg = g.row.iter().filter(|j| j.key != usize::MAX && j.ed == 4).count();
        if ed > b.jedit || n_j > b.slots + neg || n_j > b.max_total {
            let cand: Vec<usize> = (0..g.row.len()).filter(|&i| g.row[i].key != usize::MAX && g.row[i].ed != 0).collect();
            if !cand.is_empty() {
                let i = cand[rng.below(cand.len())];
                g.row[i].ed = 0;
            } else {
                let cand: Vec<usize> = (0..g.row.len()).filter(|&i| g.row[i].key != usize::MAX).collect();
                let i = cand[rng.below(cand.len())];
                g.row[i].key = usize::MAX;
            }
            continue;
        }
        // card side: strip modifications or deck copies
        if g.deck_n > 0 && rng.unit() < 0.5 {
            g.deck_n -= 1;
            continue;
        }
        let i = rng.below(g.cards.len());
        let c = &mut g.cards[i];
        match rng.below(4) {
            0 => c.enh = 0,
            1 => c.ed = 0,
            2 => c.seal = 0,
            _ => {
                // break a duplicate by changing the rank/suit
                c.rank = 2 + rng.below(13) as u8;
                c.suit = rng.below(4) as u8;
            }
        }
    }
}

pub struct Found {
    pub l: f64,
    pub g: Genome,
}

pub fn anneal(cx: &Ctx, seed: u64, deadline: Instant, evals: &mut u64) -> Found {
    let mut ws = Ws::new();
    let mut rng = Rng(seed);
    let mut global: Option<Found> = None;
    while Instant::now() < deadline {
        let mut cur = Genome::random(cx, &mut rng);
        repair(&mut cur, cx, &mut rng);
        let mut cur_l = ws.l(&cur.to_board(cx, "x"));
        let iters = 6000usize;
        let t0 = 3.0f64;
        let t1 = 0.03f64;
        let mut best = Found { l: cur_l, g: cur.clone() };
        for it in 0..iters {
            if it % 256 == 0 && Instant::now() >= deadline {
                break;
            }
            let t = t0 * (t1 / t0).powf(it as f64 / iters as f64);
            let mut cand = cur.clone();
            let nm = 1 + (rng.unit() < 0.3) as usize + (rng.unit() < 0.1) as usize;
            for _ in 0..nm {
                cand.mutate(cx, &mut rng);
            }
            if !cand.feasible(cx) {
                repair(&mut cand, cx, &mut rng);
                if !cand.feasible(cx) {
                    continue;
                }
            }
            let l = ws.l(&cand.to_board(cx, "x"));
            *evals += 1;
            let d = l - cur_l;
            if d >= 0.0 || (l.is_finite() && rng.unit() < (d / t).exp()) || (l.is_infinite() && l > 0.0) {
                cur = cand;
                cur_l = l;
                if cur_l > best.l {
                    best = Found { l: cur_l, g: cur.clone() };
                }
            }
        }
        if global.as_ref().map(|g| best.l > g.l).unwrap_or(true) {
            global = Some(best);
        }
    }
    global.unwrap()
}

/// Run `threads` annealers for `secs` seconds; return all per-thread winners
/// sorted by score descending.
pub fn run_budget(b: &Budget, secs: u64, threads: usize, seed: u64) -> (Vec<Found>, u64) {
    let cx = Arc::new(Ctx::new(b.clone()));
    let out: Arc<Mutex<Vec<Found>>> = Arc::new(Mutex::new(Vec::new()));
    let total = Arc::new(Mutex::new(0u64));
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut hs = Vec::new();
    for t in 0..threads {
        let cx = cx.clone();
        let out = out.clone();
        let total = total.clone();
        hs.push(std::thread::spawn(move || {
            let mut ev = 0u64;
            let f = anneal(&cx, seed.wrapping_add(t as u64 * 7919), deadline, &mut ev);
            out.lock().unwrap().push(f);
            *total.lock().unwrap() += ev;
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    let mut v = std::mem::take(&mut *out.lock().unwrap());
    v.sort_by(|a, b| b.l.partial_cmp(&a.l).unwrap());
    let n = *total.lock().unwrap();
    (v, n)
}

pub fn describe(cx: &Ctx, g: &Genome) -> String {
    g.to_board(cx, "found").to_spec()
}

pub fn _hand_types() -> [HandType; 12] {
    HAND_TYPES
}

pub fn _ls(p: &balatro_engine::preview::PlayPreview) -> f64 {
    log_score(p)
}
