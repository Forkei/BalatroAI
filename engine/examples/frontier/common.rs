//! Shared helpers of the frontier study: workspace game, scoring, joker-order
//! search, ablation.

use balatro_engine::card::Edition;
use balatro_engine::frontier::{log_score, Board, JokerSpec};
use balatro_engine::game::Game;
use balatro_engine::preview::PlayPreview;

pub const LN10_MAX: f64 = 308.254; // log10(f64::MAX)

pub struct Ws {
    pub g: Game,
}
impl Ws {
    pub fn new() -> Ws {
        Ws { g: Board::workspace() }
    }
    /// Best play of the board (luck-free preview, every card multiset subset).
    pub fn best(&mut self, b: &Board) -> (PlayPreview, Vec<usize>) {
        b.best_play(&mut self.g)
    }
    /// log10 of (chips * mult) of the best play; +inf when the product is inf.
    pub fn l(&mut self, b: &Board) -> f64 {
        let (p, _) = self.best(b);
        log_score(&p)
    }
    pub fn played(&mut self, b: &Board) -> PlayPreview {
        b.score_played(&mut self.g)
    }
}

/// Every permutation of `0..n` (Heap's algorithm), n <= 8.
pub fn perms(n: usize) -> Vec<Vec<usize>> {
    fn rec(k: usize, a: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if k == 1 {
            out.push(a.clone());
            return;
        }
        rec(k - 1, a, out);
        for i in 0..k - 1 {
            if k % 2 == 0 {
                a.swap(i, k - 1);
            } else {
                a.swap(0, k - 1);
            }
            rec(k - 1, a, out);
        }
    }
    let mut a: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    if n == 0 {
        return vec![vec![]];
    }
    rec(n, &mut a, &mut out);
    out
}

/// Best joker order of the board's multiset (brute force, n <= 7 jokers).
pub fn best_order(ws: &mut Ws, b: &Board) -> (Board, f64) {
    let n = b.jokers.len();
    let mut best = (b.clone(), ws.l(b));
    if n <= 1 {
        return best;
    }
    for p in perms(n) {
        let mut c = b.clone();
        c.jokers = p.iter().map(|&i| b.jokers[i].clone()).collect();
        let l = ws.l(&c);
        if l > best.1 {
            best = (c, l);
        }
    }
    best
}

/// Fill the row up to `n` jokers with the best single candidate at each step
/// (greedy, order re-optimised each time).
pub fn fill_row(ws: &mut Ws, b: &Board, n: usize, cands: &[&str]) -> Board {
    let mut cur = b.clone();
    while cur.jokers.len() < n {
        let mut best: Option<(Board, f64)> = None;
        for key in cands {
            // no duplicate jokers (the shop does not offer them without Ring Master)
            if cur.jokers.iter().any(|j| j.key == *key) {
                continue;
            }
            let mut c = cur.clone();
            c.jokers.push(JokerSpec::new(key));
            let (c2, l) = best_order(ws, &c);
            if best.as_ref().map(|x| l > x.1).unwrap_or(true) {
                best = Some((c2, l));
            }
        }
        cur = best.unwrap().0;
    }
    cur
}

/// One-piece-at-a-time ablation: `(label, log10 of the best play without it)`.
/// Pieces: each joker (row compacts), each distinct card modification class
/// (all steel -> none, all red seals -> none, ...), hand levels, held planets,
/// Observatory, joker editions, scaling state.
pub fn ablations(ws: &mut Ws, b: &Board) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    let mut base = b.clone();
    // re-optimise the order after removing a joker (fair: a removal may allow a
    // better arrangement), but report both
    for i in 0..b.jokers.len() {
        let mut c = b.clone();
        let removed = c.jokers.remove(i);
        // rows of <= 7 jokers get their order re-optimised, longer rows keep
        // the champion's order (n! is too many)
        let l = if c.jokers.len() <= 6 { best_order(ws, &c).1 } else { ws.l(&c) };
        out.push((format!("- joker {} ({})", removed.key, i + 1), l));
    }
    // card classes
    use balatro_engine::card::{Enhancement, Seal};
    let all = |bd: &Board| -> Vec<balatro_engine::card::Card> { bd.hand.iter().chain(bd.deck.iter()).cloned().collect() };
    let mut enhs: Vec<Enhancement> = Vec::new();
    let mut eds: Vec<Edition> = Vec::new();
    let mut seals: Vec<Seal> = Vec::new();
    for c in all(b) {
        if c.enhancement != Enhancement::None && !enhs.contains(&c.enhancement) {
            enhs.push(c.enhancement);
        }
        if let Some(e) = c.edition && !eds.contains(&e) {
            eds.push(e);
        }
        if let Some(s) = c.seal && !seals.contains(&s) {
            seals.push(s);
        }
    }
    for e in enhs {
        let mut c = b.clone();
        for card in c.hand.iter_mut().chain(c.deck.iter_mut()) {
            if card.enhancement == e {
                card.enhancement = Enhancement::None;
            }
        }
        out.push((format!("- all {:?} cards -> plain", e), ws.l(&c)));
    }
    for e in eds {
        let mut c = b.clone();
        for card in c.hand.iter_mut().chain(c.deck.iter_mut()) {
            if card.edition == Some(e) {
                card.edition = None;
            }
        }
        out.push((format!("- all {:?} card editions", e), ws.l(&c)));
    }
    for s in seals {
        let mut c = b.clone();
        for card in c.hand.iter_mut().chain(c.deck.iter_mut()) {
            if card.seal == Some(s) {
                card.seal = None;
            }
        }
        out.push((format!("- all {:?} seals", s), ws.l(&c)));
    }
    if !b.levels.is_empty() {
        let mut c = b.clone();
        c.levels.clear();
        out.push(("- hand levels (all level 1)".into(), ws.l(&c)));
    }
    if !b.planets.is_empty() {
        let mut c = b.clone();
        c.planets.clear();
        out.push(("- held planets".into(), ws.l(&c)));
    }
    if b.plasma {
        let mut c = b.clone();
        c.plasma = false;
        out.push(("- Plasma Deck".into(), ws.l(&c)));
    }
    if b.observatory {
        let mut c = b.clone();
        c.observatory = false;
        out.push(("- Observatory voucher".into(), ws.l(&c)));
    }
    if b.jokers.iter().any(|j| j.edition.is_some()) {
        let mut c = b.clone();
        for j in c.jokers.iter_mut() {
            j.edition = None;
        }
        out.push(("- all joker editions".into(), ws.l(&c)));
    }
    if b.jokers.iter().any(|j| j.x_mult.is_some() || j.mult.is_some()) {
        let mut c = b.clone();
        for j in c.jokers.iter_mut() {
            j.x_mult = None;
            j.mult = None;
        }
        out.push(("- scaling state (jokers at base)".into(), ws.l(&c)));
    }
    base.name = b.name.clone();
    out
}

pub fn fmt_l(l: f64) -> String {
    if l.is_infinite() || l >= LN10_MAX {
        "OVERFLOW (naneinf)".to_string()
    } else {
        format!("{:.2}", l)
    }
}
