//! Reachability from play: how many antes of the simulator's OWN shop / pack
//! economy does it take until the pieces of an engine have merely been
//! OFFERED (a lower bound: no money limit, hindsight buying, every pack
//! opened and skipped, optional rerolls per shop)?
//!
//! Method: drive real runs (all content unlocked, Red deck, White stake) through
//! `Game` itself with every blind cleared by a one-card play against a 1-chip
//! requirement (the shop RNG streams advance exactly as in play; nothing is
//! bought, so pools stay full: an optimistic availability model). At each shop
//! record the shop jokers (+edition), the voucher, and the full contents of both
//! boosters (opened and skipped), with `rerolls` extra rerolls first.

use balatro_engine::content;
use balatro_engine::game::{Game, State};
use balatro_engine::item_gen::Edition;
use std::collections::{BTreeMap, HashMap, HashSet};

pub struct Sighting {
    /// piece key -> the ante of every sighting, in order
    pub seen: HashMap<String, Vec<i32>>,
    /// ante -> count of negative-edition jokers offered (shop + buffoon packs)
    pub neg_jokers: Vec<u32>,
    pub poly_jokers: Vec<u32>,
    /// ante -> number of Celestial packs offered
    pub celestial_packs: Vec<u32>,
    /// ante -> Planet cards offered inside Celestial packs
    pub planets_offered: Vec<u32>,
    pub shops: u32,
}

fn unlocked() -> HashSet<String> {
    let mut s = HashSet::new();
    for t in [content::JOKERS, content::TAROTS, content::PLANETS, content::SPECTRALS, content::VOUCHERS] {
        for c in t {
            s.insert(c.key.to_string());
        }
    }
    s
}

/// One run's sightings up to `antes` (inclusive), `rerolls` rerolls per shop.
pub fn run_seed(seed: &str, antes: i32, rerolls: u32) -> Sighting {
    let mut g = Game::new_run_unlocked(seed, unlocked());
    let mut s = Sighting {
        seen: HashMap::new(),
        neg_jokers: vec![0; antes as usize + 2],
        poly_jokers: vec![0; antes as usize + 2],
        celestial_packs: vec![0; antes as usize + 2],
        planets_offered: vec![0; antes as usize + 2],
        shops: 0,
    };
    let mut guard = 0;
    while g.ante <= antes && guard < 400 {
        guard += 1;
        match g.state {
            State::BlindSelect => {
                g.select_blind();
                if g.state != State::SelectingHand {
                    continue;
                }
                if let Some(b) = g.blind.as_mut() {
                    b.chips = 0.0;
                }
                g.play(vec![0]);
            }
            State::RoundEval => {
                let ante = g.ante;
                g.cash_out();
                if g.state == State::Shop {
                    observe_shop(&mut g, &mut s, ante.min(antes), rerolls);
                    g.end_shop();
                }
            }
            State::Shop => {
                let ante = g.ante.min(antes);
                observe_shop(&mut g, &mut s, ante, rerolls);
                g.end_shop();
            }
            State::GameOver => break,
            _ => break,
        }
    }
    s
}

fn note(s: &mut Sighting, key: &str, ante: i32) {
    s.seen.entry(key.to_string()).or_default().push(ante);
}

fn observe_shop(g: &mut Game, s: &mut Sighting, ante: i32, rerolls: u32) {
    s.shops += 1;
    let a = ante as usize;
    for r in 0..=rerolls {
        if r > 0 {
            g.dollars = 1e9;
            if !g.reroll() {
                break;
            }
        }
        let shop = g.shop.clone().unwrap();
        for c in &shop.jokers {
            note(s, &c.center_key, ante);
            if c.center_key.starts_with("j_") {
                match c.edition {
                    Some(Edition::Negative) => s.neg_jokers[a] += 1,
                    Some(Edition::Polychrome) => s.poly_jokers[a] += 1,
                    _ => {}
                }
            }
        }
        if r == 0 {
            if let Some(v) = &shop.voucher {
                note(s, &v.center_key, ante);
                // a player buys the ante voucher (money not modelled): it
                // unlocks the tier-2 voucher (Telescope -> Observatory, ...)
                g.dollars = 1e9;
                g.buy_voucher();
            }
            for i in (0..shop.boosters.len()).rev() {
                g.dollars = 1e9;
                let key = shop.boosters[i].center_key.clone();
                note(s, &key, ante);
                let celestial = key.contains("celestial");
                if celestial {
                    s.celestial_packs[a] += 1;
                }
                if !g.buy_pack(i) {
                    continue;
                }
                // The Soul: take it (a legendary joker), record which one, sell it
                let soul_idx = g.pack.as_ref().and_then(|p| p.cards.iter().position(|it| it.card.center_key == "c_soul"));
                if let Some(si) = soul_idx {
                    while !g.jokers.is_empty() {
                        g.sell_joker(0);
                    }
                    if g.pack_pick(si, vec![]) {
                        if let Some(j) = g.joker_meta.last() {
                            let k = j.key.clone();
                            note(s, &k, ante);
                        }
                    }
                }
                if let Some(p) = g.pack.as_ref() {
                    for it in &p.cards {
                        note(s, &it.card.center_key, ante);
                        if it.card.front_key.is_some() {
                            // Standard-pack playing cards: count the useful modifiers
                            note(s, "pc_any", ante);
                            if let Some(sl) = it.seal {
                                note(s, &format!("pc_seal_{:?}", sl), ante);
                            }
                            if let Some(e) = it.card.edition {
                                note(s, &format!("pc_edition_{:?}", e), ante);
                            }
                            if it.card.center_key != "c_base" {
                                note(s, &format!("pc_{}", it.card.center_key), ante);
                            }
                        }
                        if celestial && it.card.center_key.starts_with("c_") {
                            s.planets_offered[a] += 1;
                        }
                        if it.card.center_key.starts_with("j_") {
                            match it.card.edition {
                                Some(Edition::Negative) => s.neg_jokers[a] += 1,
                                Some(Edition::Polychrome) => s.poly_jokers[a] += 1,
                                _ => {}
                            }
                        }
                    }
                }
                if g.state == State::PackOpen {
                    g.pack_skip();
                }
            }
        }
    }
}

pub struct Summary {
    pub n: usize,
    pub per_seed: Vec<Sighting>,
}

pub fn run_many(n: usize, antes: i32, rerolls: u32, threads: usize, tag: &str) -> Summary {
    let per: Vec<std::sync::Mutex<Vec<(usize, Sighting)>>> =
        (0..threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    std::thread::scope(|sc| {
        for t in 0..threads {
            let per = &per;
            sc.spawn(move || {
                let mut i = t;
                while i < n {
                    let s = run_seed(&format!("REACH{tag}{i:05}"), antes, rerolls);
                    per[t].lock().unwrap().push((i, s));
                    i += threads;
                }
            });
        }
    });
    let mut all: Vec<(usize, Sighting)> = Vec::new();
    for m in per {
        all.extend(m.into_inner().unwrap());
    }
    all.sort_by_key(|x| x.0);
    Summary { n, per_seed: all.into_iter().map(|x| x.1).collect() }
}

impl Summary {
    /// P(piece offered at least once by ante A) for each A in `at`.
    pub fn p_by(&self, key: &str, at: &[i32]) -> Vec<f64> {
        at.iter()
            .map(|&a| {
                self.per_seed
                    .iter()
                    .filter(|s| s.seen.get(key).map(|v| v.first().map(|&f| f <= a).unwrap_or(false)).unwrap_or(false))
                    .count() as f64
                    / self.n as f64
            })
            .collect()
    }
    /// Ante of the `need`-th sighting of `key` in one run (i32::MAX = never).
    fn nth(s: &Sighting, key: &str, need: usize) -> i32 {
        s.seen.get(key).and_then(|v| v.get(need - 1)).copied().unwrap_or(i32::MAX)
    }
    /// 10th / 50th / 90th percentile ante at which ALL `(key, count)` pieces
    /// have been offered (None when that percentile never completes).
    pub fn set_ante(&self, pieces: &[(&str, usize)]) -> (Option<i32>, Option<i32>, Option<i32>) {
        let mut v: Vec<i32> = self
            .per_seed
            .iter()
            .map(|s| pieces.iter().map(|(k, c)| Self::nth(s, k, *c)).max().unwrap_or(0))
            .collect();
        v.sort_unstable();
        let q = |p: f64| {
            let x = v[((v.len() as f64 - 1.0) * p) as usize];
            if x == i32::MAX { None } else { Some(x) }
        };
        (q(0.1), q(0.5), q(0.9))
    }
    /// Per-seed ante at which ALL `(key, count)` pieces have been offered
    /// (`i32::MAX` = never within the simulated antes).
    pub fn set_antes(&self, pieces: &[(&str, usize)]) -> Vec<i32> {
        self.per_seed
            .iter()
            .map(|s| pieces.iter().map(|(k, c)| Self::nth(s, k, *c)).max().unwrap_or(0))
            .collect()
    }
    /// Mean sightings of `key` per ante over antes lo..=hi.
    pub fn rate(&self, key: &str, lo: i32, hi: i32) -> f64 {
        let mut tot = 0usize;
        for s in &self.per_seed {
            if let Some(v) = s.seen.get(key) {
                tot += v.iter().filter(|&&a| a >= lo && a <= hi).count();
            }
        }
        tot as f64 / self.n as f64 / (hi - lo + 1) as f64
    }
    pub fn mean_per_ante(&self, f: impl Fn(&Sighting) -> &Vec<u32>, ante_lo: usize, ante_hi: usize) -> f64 {
        let mut tot = 0.0;
        for s in &self.per_seed {
            tot += f(s)[ante_lo..=ante_hi].iter().sum::<u32>() as f64;
        }
        tot / self.n as f64 / (ante_hi - ante_lo + 1) as f64
    }
}

pub fn _unused() -> BTreeMap<i32, i32> {
    BTreeMap::new()
}
