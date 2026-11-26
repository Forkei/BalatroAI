//! Boards built around one position-specific joker (see `targeted_board`).

use super::*;

/// kind 0 = Raised Fist with tied lowest ranks (and Mime / Baron / Shoot the Moon / Steel /
/// red seals around it), kind 1 = Photograph over a face-card play with per-card xMult and
/// +mult sources, kind 2 = Hanging Chad + Photograph together.
pub fn targeted_board(r: &mut Rng, i: usize, kind: usize) -> Option<Board> {
    let mut g = Game::new_run_deck_staked(&format!("COT{i}"), None, unlocked(), 1, 0);
    g.joker_slots = 8;
    g.select_blind();
    if g.state != State::SelectingHand {
        return None;
    }
    let mut cards: Vec<Card> = Vec::new();
    let mk = |r: &mut Rng, idx: usize, id: i32, enh: Enhancement| {
        let mut c = random_card(r, idx);
        c.id = id;
        c.enhancement = enh;
        c.edition = None;
        c.seal = None;
        c
    };
    let n;
    match kind {
        0 => {
            for j in ["j_raised_fist", "j_mime", "j_baron", "j_shoot_the_moon", "j_joker"] {
                if j == "j_raised_fist" || r.chance(55) {
                    g.debug_add_joker(j, None);
                }
            }
            n = 2;
            let rank = 8 + r.below(5) as i32;
            cards.push(mk(r, 0, rank, Enhancement::None));
            cards.push(mk(r, 1, rank, Enhancement::None));
            let low = 2 + r.below(4) as i32;
            let nties = 2 + r.below(2);
            for t in 0..nties {
                let enh = [Enhancement::None, Enhancement::Steel, Enhancement::Glass, Enhancement::Mult][r.below(4)];
                let mut c = mk(r, 2 + t, low, enh);
                if r.chance(45) {
                    c.seal = Some(Seal::Red);
                }
                if r.chance(15) {
                    c.debuff = true;
                }
                cards.push(c);
            }
            for t in 0..(1 + r.below(2)) {
                let id = [12, 13][r.below(2)];
                let enh = [Enhancement::None, Enhancement::Steel][r.below(2)];
                let mut c = mk(r, 6 + t, id, enh);
                if r.chance(30) {
                    c.seal = Some(Seal::Red);
                }
                cards.push(c);
            }
        }
        1 | 2 => {
            let mut keys: Vec<&str> = vec!["j_photograph"];
            if kind == 2 {
                keys.push("j_hanging_chad");
            }
            let extra = [
                "j_smiley", "j_scholar", "j_triboulet", "j_sock_and_buskin", "j_hack", "j_idol", "j_ancient",
                "j_pareidolia", "j_greedy_joker", "j_walkie_talkie",
            ];
            for _ in 0..(1 + r.below(3)) {
                keys.push(extra[r.below(extra.len())]);
            }
            for k in keys {
                g.debug_add_joker(k, None);
            }
            n = 3 + r.below(3);
            let ranks = [10, 11, 12, 13, 14, 9, 8];
            for t in 0..n {
                let id = ranks[t.min(ranks.len() - 1)];
                let enh = [
                    Enhancement::None,
                    Enhancement::Glass,
                    Enhancement::Mult,
                    Enhancement::Bonus,
                    Enhancement::Steel,
                    Enhancement::Lucky,
                ][r.below(6)];
                let mut c = mk(r, t, id, enh);
                if r.chance(30) {
                    c.edition = Some(Edition::Polychrome);
                }
                if r.chance(20) {
                    c.seal = Some(Seal::Red);
                }
                cards.push(c);
            }
            for t in 0..r.below(3) {
                let id = 2 + r.below(5) as i32;
                cards.push(mk(r, 10 + t, id, Enhancement::None));
            }
        }
        _ => unreachable!(),
    }
    let hand_len = cards.len();
    // shuffle the hand order, keep track of the played cards (the first n built)
    let mut idx: Vec<usize> = (0..hand_len).collect();
    for k in (1..hand_len).rev() {
        let j = r.below(k + 1);
        idx.swap(k, j);
    }
    let shuffled: Vec<Card> = idx.iter().map(|&o| cards[o]).collect();
    let mut pos: Vec<usize> = (0..hand_len).filter(|&k| idx[k] < n).collect();
    pos.sort_unstable();
    g.hand = shuffled;
    for h in HAND_TYPES.iter() {
        if r.chance(25) {
            g.levels.level_up(*h, 1 + r.below(4) as i32);
        }
    }
    g.hands_left = 1 + r.below(4) as u32;
    g.discards_left = r.below(4) as u32;
    g.dollars = r.below(30) as f64;
    g.idol_card = Some((13, Suit::Spades));
    g.ancient_suit = Some(Suit::Hearts);
    g.blind.as_mut().unwrap().chips = [400.0, 1000.0, 3000.0, 1e9][r.below(4)];
    g.chips = 0.0;
    Some(Board { g, pos })
}

/// Misses against brute force on targeted boards of `kind`; returns
/// (boards, order-sensitive boards, misses). `strict` also asserts that an order that
/// was already optimal is left alone.
pub fn run_targeted(count: usize, seed: u64, kind: usize, strict: bool) -> (usize, usize, usize) {
    let mut r = Rng(seed);
    let (mut boards, mut sensitive, mut misses) = (0usize, 0usize, 0usize);
    let mut i = 0usize;
    while boards < count {
        i += 1;
        let Some(b) = targeted_board(&mut r, i, kind) else { continue };
        if b.pos.is_empty() || b.pos.len() > 5 {
            continue;
        }
        let Some(sol) = b.g.best_card_order(&b.pos) else { continue };
        let (bf, _) = brute(&b.g, &b.pos);
        boards += 1;
        let base = b.g.preview_play(&b.pos, PreviewMode::LuckFree);
        if better(&bf, &base) {
            sensitive += 1;
        }
        let mut g2 = b.g.clone();
        assert!(g2.apply_card_order(&b.pos, &sol.order));
        let seated = g2.preview_play(&b.pos, PreviewMode::LuckFree);
        if !same_objective(&seated, &bf) {
            misses += 1;
        }
        if strict && !better(&bf, &base) && sol.changed {
            panic!("targeted board {i}: changed an order that was already optimal");
        }
    }
    (boards, sensitive, misses)
}
