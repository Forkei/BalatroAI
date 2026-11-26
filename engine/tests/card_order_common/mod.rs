#![allow(dead_code, unused_imports)]
//! Shared by card_order.rs and card_order_teeth.rs: random boards and the brute force.
//!
//! `Game::best_card_order` must return, for every board and every chosen play, an
//! arrangement whose luck-free preview is the best of ALL orders of the played cards
//! times ALL orders of the held cards, under the objective "clears the blind, then
//! score, then dollars, then the unarranged order". The brute force below
//! enumerates every played order (n!) and every held order (m!), seats each through
//! `Game::apply_card_order`'s permutation and previews it with `preview_play`, so it
//! shares nothing with the solver except the preview itself (which
//! `card_order_parity.rs` proves equal to the real game under any arrangement).
//!
//! Boards are random: random jokers (a weighted pool of the order-relevant ones plus
//! every other joker), random cards with enhancements / editions / seals / Stones,
//! random levels, dollars, probabilities, hands left, blind size, sometimes a boss.

use balatro_engine::card::{Card, Edition, Enhancement, Seal, Suit};
use balatro_engine::card_order::CardOrder;
use balatro_engine::content;
use balatro_engine::deck::{rank_from_letter, suit_from_letter};
use balatro_engine::game::{Game, State};
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_engine::preview::{PlayPreview, PreviewMode};
use balatro_engine::scoring::BossState;
use std::collections::HashSet;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn chance(&mut self, pct: usize) -> bool {
        self.below(100) < pct
    }
}

pub fn unlocked() -> HashSet<String> {
    content::JOKERS.iter().map(|j| j.key.to_string()).collect()
}

const RICH_POOL: &[&str] = &[
    "j_hanging_chad", "j_photograph", "j_raised_fist", "j_baron", "j_shoot_the_moon", "j_mime",
    "j_triboulet", "j_smiley", "j_scholar", "j_fibonacci", "j_even_steven", "j_odd_todd",
    "j_greedy_joker", "j_lusty_joker", "j_bloodstone", "j_idol", "j_ancient", "j_walkie_talkie",
    "j_onyx_agate", "j_hack", "j_sock_and_buskin", "j_pareidolia", "j_dusk", "j_splash",
    "j_blueprint", "j_brainstorm", "j_scary_face", "j_arrowhead", "j_hiker", "j_midas_mask",
    "j_vampire", "j_reserved_parking", "j_blackboard", "j_ticket", "j_business",
];

const POS_POOL: &[&str] = &[
    "j_hanging_chad", "j_photograph", "j_raised_fist", "j_baron", "j_shoot_the_moon", "j_mime",
    "j_triboulet", "j_smiley", "j_scholar", "j_hack", "j_sock_and_buskin", "j_pareidolia",
    "j_blueprint", "j_brainstorm", "j_bloodstone", "j_idol", "j_ancient", "j_fibonacci",
    "j_even_steven", "j_odd_todd", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker",
    "j_gluttenous_joker", "j_dusk", "j_selzer", "j_hiker", "j_walkie_talkie", "j_onyx_agate",
    "j_arrowhead", "j_scary_face", "j_splash", "j_midas_mask", "j_vampire", "j_bull",
    "j_blackboard", "j_four_fingers", "j_shortcut", "j_smeared", "j_lucky_cat", "j_wee",
    "j_reserved_parking", "j_business", "j_ticket", "j_rough_gem", "j_joker", "j_cavendish",
];

pub fn random_card(r: &mut Rng, idx: usize) -> Card {
    const RANKS: &[u8] = b"23456789TJQKA";
    const SUITS: &[u8] = b"SHCD";
    let mut c = Card::new(
        rank_from_letter(RANKS[r.below(13)] as char),
        suit_from_letter(SUITS[r.below(4)] as char),
    );
    c.unique_val = 1.0 - (idx as f64 + 1.0) / 1603301.0;
    c.sort_id = 5000 + idx as u64;
    if r.chance(35) {
        c.enhancement = match r.below(8) {
            0 => Enhancement::Bonus,
            1 => Enhancement::Mult,
            2 => Enhancement::Wild,
            3 => Enhancement::Glass,
            4 => Enhancement::Steel,
            5 => Enhancement::Gold,
            6 => Enhancement::Lucky,
            _ => {
                if r.chance(30) {
                    Enhancement::Stone
                } else {
                    Enhancement::Bonus
                }
            }
        };
    }
    if r.chance(20) {
        c.edition = Some(match r.below(3) {
            0 => Edition::Foil,
            1 => Edition::Holo,
            _ => Edition::Polychrome,
        });
    }
    if r.chance(18) {
        c.seal = Some(match r.below(4) {
            0 => Seal::Red,
            1 => Seal::Gold,
            2 => Seal::Blue,
            _ => Seal::Purple,
        });
    }
    c
}

pub struct Board {
    pub g: Game,
    pub pos: Vec<usize>,
}

pub fn random_board(r: &mut Rng, seed_i: usize, allow_face_down: bool) -> Option<Board> {
    random_board_in(r, seed_i, allow_face_down, false)
}

/// `rich`: the board is a Rich get Richer state (`chips_dollar_cap`): the money is drawn small, so the cap bites.
pub fn random_board_in(r: &mut Rng, seed_i: usize, allow_face_down: bool, rich: bool) -> Option<Board> {
    let mut g = if rich {
        let def = balatro_engine::challenge::challenge_by_id("c_rich_1").unwrap();
        Game::new_run_challenge_cfg(def, &format!("CO{seed_i}"), None, unlocked(), HashSet::new(), 1)
    } else {
        Game::new_run_deck_staked(&format!("CO{seed_i}"), None, unlocked(), 1, 0)
    };
    g.joker_slots = 8;
    g.select_blind();
    if g.state != State::SelectingHand {
        return None;
    }
    // half the boards are "order rich": jokers drawn from the order-relevant pool and a
    // played set that forms a pair / flush / straight so that several cards score
    let rich = r.chance(50);
    let nj = if rich { 1 + r.below(5) } else { r.below(6) };
    // a third of the rich boards are built to be order sensitive: a per-card xMult source,
    // a per-card +mult source and a position / held / retrigger joker
    if rich && r.chance(35) {
        const XM: &[&str] = &["j_triboulet", "j_idol", "j_ancient", "j_bloodstone", "j_photograph"];
        const PM: &[&str] = &["j_smiley", "j_scholar", "j_fibonacci", "j_even_steven", "j_odd_todd", "j_greedy_joker", "j_walkie_talkie", "j_onyx_agate", "j_scary_face"];
        const OT: &[&str] = &["j_hanging_chad", "j_sock_and_buskin", "j_hack", "j_baron", "j_shoot_the_moon", "j_raised_fist", "j_mime", "j_pareidolia", "j_dusk"];
        for pool in [XM, PM, OT] {
            g.debug_add_joker(pool[r.below(pool.len())], None);
        }
    }
    for _ in 0..nj {
        let key = if rich {
            RICH_POOL[r.below(RICH_POOL.len())].to_string()
        } else if r.chance(75) {
            POS_POOL[r.below(POS_POOL.len())].to_string()
        } else {
            content::JOKERS[r.below(content::JOKERS.len())].key.to_string()
        };
        g.debug_add_joker(&key, None);
    }
    // hand: n played + m held with m <= 4
    let n = 1 + r.below(5);
    let m = if n == 5 { r.below(4) } else { r.below(5) };
    let hand_len = (n + m).max(n);
    let mut cards: Vec<Card> = (0..hand_len).map(|i| random_card(r, i)).collect();
    // distinct (rank, suit, enhancement) is not required: unique_val keeps them apart
    if allow_face_down {
        for c in cards.iter_mut() {
            c.face_down = r.chance(12);
        }
    }
    if rich {
        const RANKS: &[u8] = b"23456789TJQKA";
        let k = n.min(5);
        match r.below(3) {
            0 => {
                // a rank group
                let rank = rank_from_letter(RANKS[r.below(13)] as char);
                let gsz = 2 + r.below(3);
                for c in cards.iter_mut().take(k.min(gsz)) {
                    c.id = rank;
                }
            }
            1 => {
                let suit = suit_from_letter(b"SHCD"[r.below(4)] as char);
                for c in cards.iter_mut().take(k) {
                    c.suit = suit;
                }
            }
            _ => {
                let start = 2 + r.below(9) as i32;
                for (i, c) in cards.iter_mut().take(k).enumerate() {
                    c.id = (start + i as i32).min(14);
                }
            }
        }
        // the first k cards carry the effects: make most of them special
        for c in cards.iter_mut().take(k) {
            if r.chance(60) && c.enhancement == Enhancement::None {
                c.enhancement = [Enhancement::Glass, Enhancement::Mult, Enhancement::Bonus, Enhancement::Steel, Enhancement::Lucky][r.below(5)];
            }
            if r.chance(25) && c.edition.is_none() {
                c.edition = Some(Edition::Polychrome);
            }
        }
        // rank-ties among the held cards so Raised Fist has a choice to make
        if cards.len() > k + 1 && r.chance(50) {
            let id = cards[k].id;
            for c in cards.iter_mut().skip(k + 1).take(2) {
                c.id = id;
            }
        }
        // shuffle so that the played slots are the first n after the sort below
    }
    g.hand = cards;
    if r.chance(15) {
        // a boss with a per-card or hand-level effect
        let keys = ["bl_club", "bl_goad", "bl_head", "bl_window", "bl_plant", "bl_flint", "bl_arm"];
        let key = keys[r.below(keys.len())];
        g.blind.as_mut().unwrap().boss = Some(BossState::new(key));
        let (smeared, pareidolia) = (false, false);
        let _ = (smeared, pareidolia);
        let boss = g.blind.as_ref().unwrap().boss.clone().unwrap();
        for c in g.hand.iter_mut() {
            boss.debuff_card(c, false, false);
        }
    }
    for h in HAND_TYPES.iter() {
        if r.chance(25) {
            let lv = 1 + r.below(6) as i32;
            g.levels.level_up(*h, lv);
        }
    }
    g.hands_left = 1 + r.below(4) as u32;
    g.discards_left = r.below(4) as u32;
    g.dollars = if rich { [0, 1, 2, 4, 7, 12, 20, 33, 60, 150][r.below(10)] as f64 } else { (r.below(30)) as f64 };
    g.prob_normal = if r.chance(15) { 2.0 } else { 1.0 };
    g.idol_card = Some((1 + r.below(13) as i32 + 1, [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][r.below(4)]));
    g.ancient_suit = Some([Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][r.below(4)]);
    // blind size around what these boards score so that "clears" flips sometimes
    g.blind.as_mut().unwrap().chips = [50.0, 150.0, 400.0, 1000.0, 3000.0, 1e9][r.below(6)];
    g.chips = 0.0;
    // the play: the structured first n slots on rich boards, else n random slots
    let mut slots: Vec<usize> = (0..hand_len).collect();
    if !rich {
        for i in (1..slots.len()).rev() {
            slots.swap(i, r.below(i + 1));
        }
    } else {
        // scatter: the played set is still the first n cards, but the hand order
        // (the baseline arrangement) is shuffled so that no luck of order decides
        for i in (1..hand_len).rev() {
            let j = r.below(i + 1);
            g.hand.swap(i, j);
            slots.swap(i, j);
        }
        // slots[k] = original index now at k; the played cards are original 0..n
        let mut at: Vec<usize> = (0..hand_len).filter(|&k| slots[k] < n).collect();
        at.sort_unstable();
        slots = at.into_iter().chain((0..hand_len).filter(|&k| slots[k] >= n)).collect();
    }
    let mut pos: Vec<usize> = slots[..n].to_vec();
    pos.sort_unstable();
    Some(Board { g, pos })
}

pub fn perms(n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut a: Vec<usize> = (0..n).collect();
    fn rec(k: usize, a: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if k == a.len() {
            out.push(a.clone());
            return;
        }
        for i in k..a.len() {
            a.swap(k, i);
            rec(k + 1, a, out);
            a.swap(k, i);
        }
    }
    rec(0, &mut a, &mut out);
    out
}

/// Objective key: (clears, score, dollars); NaN ranks last.
pub fn same_objective(a: &PlayPreview, b: &PlayPreview) -> bool {
    let eq = |x: f64, y: f64| (x.is_nan() && y.is_nan()) || x == y;
    a.clears_blind == b.clears_blind && eq(a.score, b.score) && eq(a.dollars, b.dollars)
}

pub fn better(a: &PlayPreview, b: &PlayPreview) -> bool {
    if a.clears_blind != b.clears_blind {
        return a.clears_blind;
    }
    let k = |x: f64| if x.is_nan() { f64::NEG_INFINITY } else { x };
    if k(a.score) != k(b.score) {
        return k(a.score) > k(b.score);
    }
    k(a.dollars) > k(b.dollars)
}

/// Brute force over every played order and every held order. Returns the best
/// preview and the number of orders tried.
pub fn brute(g: &Game, pos: &[usize]) -> (PlayPreview, usize) {
    let n = pos.len();
    let held: Vec<usize> = (0..g.hand.len()).filter(|i| !pos.contains(i)).collect();
    let mut g2 = g.clone();
    let mut best: Option<PlayPreview> = None;
    let mut tried = 0usize;
    for pp in perms(n) {
        for hh in perms(held.len()) {
            let mut hand = g.hand.clone();
            for (k, &slot) in pos.iter().enumerate() {
                hand[slot] = g.hand[pos[pp[k]]];
            }
            for (k, &slot) in held.iter().enumerate() {
                hand[slot] = g.hand[held[hh[k]]];
            }
            g2.hand = hand;
            let pv = g2.preview_play(pos, PreviewMode::LuckFree);
            tried += 1;
            if best.as_ref().is_none_or(|b| better(&pv, b)) {
                best = Some(pv);
            }
        }
    }
    (best.unwrap(), tried)
}

#[derive(Default, Debug)]
pub struct Features {
    /// order-sensitive boards that own Hanging Chad / Photograph / Raised Fist
    pub hc: usize,
    pub photo: usize,
    pub rf: usize,
    /// boards where only the held order matters / only the played order matters
    pub held_only: usize,
    pub played_only: usize,
}

pub fn run_boards(count: usize, seed: u64, allow_fd: bool) -> (usize, usize, usize, usize, usize, f64) {
    run_boards_f(count, seed, allow_fd).0
}

pub fn run_boards_f(
    count: usize,
    seed: u64,
    allow_fd: bool,
) -> ((usize, usize, usize, usize, usize, f64), Features) {
    run_boards_in(count, seed, allow_fd, false)
}

pub fn run_boards_in(
    count: usize,
    seed: u64,
    allow_fd: bool,
    rich: bool,
) -> ((usize, usize, usize, usize, usize, f64), Features) {
    let mut feats = Features::default();
    let mut r = Rng(seed);
    let (mut boards, mut sensitive, mut misses, mut one_eval, mut tie_violations) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut sum_evals = 0usize;
    let mut i = 0usize;
    while boards < count {
        i += 1;
        let Some(b) = random_board_in(&mut r, i, allow_fd, rich) else { continue };
        let g = &b.g;
        let Some(sol) = g.best_card_order(&b.pos) else { continue };
        let (bf, _tried) = brute(g, &b.pos);
        boards += 1;
        sum_evals += sol.evals as usize;
        if sol.evals == 1 {
            one_eval += 1;
        }
        // the solver's preview must be what the seated order really previews as
        let mut g2 = g.clone();
        assert!(g2.apply_card_order(&b.pos, &sol.order), "solver returned an unseatable order");
        let seated = g2.preview_play(&b.pos, PreviewMode::LuckFree);
        assert!(
            same_objective(&seated, &sol.preview),
            "board {i}: reported preview {:?} but the seated order previews as {:?}",
            sol.preview.score,
            seated.score
        );
        let base = g.preview_play(&b.pos, PreviewMode::LuckFree);
        assert!(same_objective(&base, &sol.baseline), "board {i}: baseline mismatch");
        let strictly = better(&bf, &base);
        if strictly {
            sensitive += 1;
            let has = |k: &str| g.jokers.iter().any(|j| j.kind.key() == k);
            feats.hc += has("j_hanging_chad") as usize;
            feats.photo += has("j_photograph") as usize;
            feats.rf += has("j_raised_fist") as usize;
            // which part of the arrangement carries the gain? play only the played part / held part
            let n = b.pos.len();
            let mut gp = g.clone();
            let ord_played_only = CardOrder {
                played: sol.order.played.clone(),
                held: (0..g.hand.len()).filter(|i| !b.pos.contains(i)).collect(),
            };
            let _ = n;
            assert!(gp.apply_card_order(&b.pos, &ord_played_only));
            let pp = gp.preview_play(&b.pos, PreviewMode::LuckFree);
            let mut gh = g.clone();
            let ord_held_only = CardOrder { played: b.pos.clone(), held: sol.order.held.clone() };
            assert!(gh.apply_card_order(&b.pos, &ord_held_only));
            let ph = gh.preview_play(&b.pos, PreviewMode::LuckFree);
            if better(&pp, &base) && !better(&ph, &base) {
                feats.played_only += 1;
            }
            if better(&ph, &base) && !better(&pp, &base) {
                feats.held_only += 1;
            }
        }
        if !same_objective(&seated, &bf) {
            misses += 1;
            eprintln!(
                "MISS board {i}: solver {} / {} / {:?}, brute force {} / {} / {:?}, base {}; jokers {:?}; hand {:?}; pos {:?}",
                seated.score, seated.dollars, seated.clears_blind, bf.score, bf.dollars, bf.clears_blind, base.score,
                g.jokers.iter().map(|j| j.kind.key()).collect::<Vec<_>>(),
                g.hand.iter().map(|c| (c.id, c.suit, c.enhancement, c.edition, c.seal)).collect::<Vec<_>>(),
                b.pos
            );
        }
        // ties go to the unarranged order
        if !strictly && sol.changed {
            tie_violations += 1;
        }
    }
    ((boards, sensitive, misses, one_eval, tie_violations, sum_evals as f64 / boards as f64), feats)
}


pub mod targeted;
pub use targeted::*;
