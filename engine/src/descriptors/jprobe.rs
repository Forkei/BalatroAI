//! L1 joker probes: the engine's own `calculate_joker_at` over a fixed battery
//! of synthetic scoring contexts. No `Game`, no real RNG: every draw is
//! answered by the stateless preview generator
//! ([`BalatroRng::new_preview`]).
//!
//! # Luck
//!
//! Each battery is run twice: with `prob_normal = 1` ("luck-free", the preview
//! convention - a Bloodstone / Lucky effect does NOT trigger) and with
//! `prob_normal = 1e9` ("luck-certain" - every `random < p/odds` gate opens).
//! The descriptor columns describe the luck-CERTAIN response (so a
//! Bloodstone is not inert), `luck_gated` marks every joker whose response
//! differs between the two, and `luck_p` is the trigger probability measured
//! by scanning `prob_normal` over a grid and taking the first value `k` that
//! triggers in the preview (the draw is the largest value the real generator
//! can return, so the event fires iff `k >= odds`): `p = 1/k`.
//!
//! # Column scale
//!
//! See [`super::enc`]. Per-context responses are reduced as documented at each
//! `put` below; "gain" is the natural-log relative score gain at a reference
//! 100-chip x 10-mult hand ([`super::gain`]).

use super::{enc_chips, enc_count, enc_dollars, enc_gain, enc_mult, enc_xmult, gain, Rec};
use crate::card::{Card, Enhancement, Suit};
use crate::hand_eval::{evaluate_poker_hand, EvalContext, HandKinds, HandType, HAND_TYPES};
use crate::jokers::{
    calculate_joker_at, CardArea, HandInfo, Joker, JokerContext, JokerEffect, JokerGlobals,
};
use crate::jokers_wave5::{calculate_dollar_bonus, RoundEndState};
use crate::rng::BalatroRng;

/// `prob_normal` of the luck-certain battery.
pub const P_CERTAIN: f64 = 1.0e9;
/// Grid scanned for the odds of a luck gate (`p = 1/k`).
pub(crate) const ODDS_GRID: [f64; 21] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 50.0, 100.0,
    200.0, 500.0, 1000.0, 5000.0, 1.0e6,
];

pub(crate) const SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
pub(crate) const SUIT_NAMES: [&str; 4] = ["spades", "hearts", "clubs", "diamonds"];
pub(crate) const ENHS: [Enhancement; 8] = [
    Enhancement::Bonus,
    Enhancement::Mult,
    Enhancement::Wild,
    Enhancement::Glass,
    Enhancement::Steel,
    Enhancement::Stone,
    Enhancement::Gold,
    Enhancement::Lucky,
];
pub(crate) const ENH_NAMES: [&str; 8] =
    ["bonus", "mult", "wild", "glass", "steel", "stone", "gold", "lucky"];
const RANK_NAMES: [&str; 13] =
    ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"];

pub(crate) fn card(rank: i32, suit: Suit) -> Card {
    Card::new(rank, suit)
}

/// A played hand plus the cards still held, with the derived scoring set
/// exactly as `evaluate_play_boss` builds it (top group + Stone cards).
pub(crate) struct Play {
    pub cards: Vec<Card>,
    pub held: Vec<Card>,
    pub kinds: HandKinds,
    pub scoring: Vec<usize>,
    pub text: HandType,
}

impl Play {
    pub fn new(cards: Vec<Card>, held: Vec<Card>) -> Play {
        let results = evaluate_poker_hand(&cards, EvalContext::default());
        let text = results.top.expect("non-empty play");
        let kinds = HandKinds::from(&results);
        let mut scoring: Vec<usize> = results.groups(text)[0].clone();
        for (i, c) in cards.iter().enumerate() {
            if c.enhancement == Enhancement::Stone && !scoring.contains(&i) {
                scoring.push(i);
            }
        }
        scoring.sort_unstable();
        Play { cards, held, kinds, scoring, text }
    }
    pub fn info(&self) -> HandInfo<'_> {
        HandInfo {
            full_hand: &self.cards,
            scoring: &self.scoring,
            text: self.text,
            results: &self.kinds,
            held: &self.held,
        }
    }
}

/// The 12 canonical plays (one per hand type, level 1, no faces unless the
/// hand forces them) with a mixed-colour held pair `[3C, 8H]`.
pub(crate) fn canon(h: HandType) -> Play {
    use Suit::*;
    let c = card;
    let cards: Vec<Card> = match h {
        HandType::HighCard => vec![c(2, Spades), c(4, Hearts), c(7, Clubs), c(9, Diamonds), c(13, Spades)],
        HandType::Pair => vec![c(7, Spades), c(7, Hearts), c(2, Clubs), c(4, Diamonds), c(9, Spades)],
        HandType::TwoPair => vec![c(7, Spades), c(7, Hearts), c(4, Clubs), c(4, Diamonds), c(9, Spades)],
        HandType::ThreeOfAKind => vec![c(7, Spades), c(7, Hearts), c(7, Clubs), c(4, Diamonds), c(9, Spades)],
        HandType::Straight => vec![c(5, Spades), c(6, Hearts), c(7, Clubs), c(8, Diamonds), c(9, Spades)],
        HandType::Flush => vec![c(2, Spades), c(4, Spades), c(7, Spades), c(9, Spades), c(3, Spades)],
        HandType::FullHouse => vec![c(7, Spades), c(7, Hearts), c(7, Clubs), c(4, Diamonds), c(4, Spades)],
        HandType::FourOfAKind => vec![c(7, Spades), c(7, Hearts), c(7, Clubs), c(7, Diamonds), c(4, Spades)],
        HandType::StraightFlush => vec![c(5, Spades), c(6, Spades), c(7, Spades), c(8, Spades), c(9, Spades)],
        HandType::FiveOfAKind => vec![c(7, Spades), c(7, Hearts), c(7, Clubs), c(7, Diamonds), c(7, Spades)],
        HandType::FlushHouse => vec![c(7, Hearts), c(7, Hearts), c(7, Hearts), c(4, Hearts), c(4, Hearts)],
        HandType::FlushFive => vec![c(7, Hearts), c(7, Hearts), c(7, Hearts), c(7, Hearts), c(7, Hearts)],
    };
    Play::new(cards, vec![c(3, Clubs), c(8, Hearts)])
}

/// Resolved response of one joker to one context.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Resp {
    pub chips: f64,
    pub mult: f64,
    /// Multiplier (1.0 = none).
    pub x: f64,
    pub dollars: f64,
    pub reps: f64,
    pub level_up: bool,
    pub creates: bool,
    pub perma: f64,
    pub destroys_self: bool,
    pub some: bool,
}

impl Default for Resp {
    fn default() -> Self {
        Resp {
            chips: 0.0,
            mult: 0.0,
            x: 1.0,
            dollars: 0.0,
            reps: 0.0,
            level_up: false,
            creates: false,
            perma: 0.0,
            destroys_self: false,
            some: false,
        }
    }
}

impl Resp {
    /// Any observable consequence.
    pub fn live(&self) -> bool {
        self.chips != 0.0
            || self.mult != 0.0
            || self.x != 1.0
            || self.dollars != 0.0
            || self.reps > 0.0
            || self.level_up
            || self.creates
            || self.perma != 0.0
            || self.destroys_self
    }
    pub fn gain(&self) -> f64 {
        gain(self.chips, self.mult, self.x)
    }
    pub(crate) fn from_main(e: &Option<JokerEffect>) -> Resp {
        let Some(e) = e else { return Resp::default() };
        Resp {
            chips: e.chip_mod,
            mult: e.mult_mod,
            x: if e.x_mult_mod != 0.0 { e.x_mult_mod } else { 1.0 },
            dollars: e.dollars + e.p_dollars,
            creates: e.create_consumable.is_some() || e.copy_first_played,
            level_up: e.level_up,
            some: true,
            ..Default::default()
        }
    }
    fn from_ind_play(e: &Option<JokerEffect>) -> Resp {
        let Some(e) = e else { return Resp::default() };
        Resp {
            chips: e.chips,
            mult: e.mult,
            x: if e.x_mult != 0.0 { e.x_mult } else { 1.0 },
            dollars: e.dollars + e.p_dollars,
            perma: e.perma_bonus_add,
            creates: e.create_consumable.is_some(),
            some: true,
            ..Default::default()
        }
    }
    fn from_ind_hand(e: &Option<JokerEffect>) -> Resp {
        let Some(e) = e else { return Resp::default() };
        Resp {
            chips: e.chips,
            mult: e.mult + e.h_mult,
            x: if e.x_mult != 0.0 { e.x_mult } else { 1.0 },
            dollars: e.dollars + e.p_dollars,
            creates: e.create_consumable.is_some(),
            some: true,
            ..Default::default()
        }
    }
    fn from_rep(e: &Option<JokerEffect>) -> Resp {
        let Some(e) = e else { return Resp::default() };
        Resp { reps: e.repetitions as f64, some: true, ..Default::default() }
    }
    fn from_other(e: &Option<JokerEffect>) -> Resp {
        let Some(e) = e else { return Resp::default() };
        Resp {
            chips: e.chip_mod,
            mult: e.mult_mod,
            x: if e.x_mult_mod != 0.0 { e.x_mult_mod } else { 1.0 },
            some: true,
            ..Default::default()
        }
    }
    fn from_flow(e: &Option<JokerEffect>) -> Resp {
        let Some(e) = e else { return Resp::default() };
        Resp {
            dollars: e.dollars + e.p_dollars,
            creates: e.create_consumable.is_some()
                || e.riff_raff
                || e.create_stone_card
                || e.create_cert_card
                || e.perkeo_copy
                || e.invisible_duplicate
                || e.add_double_tag,
            destroys_self: e.self_destruct,
            some: true,
            ..Default::default()
        }
    }
}

/// Baseline joker-state globals: a typical mid-round state in which most
/// conditional jokers are NOT firing (conditions are explored by the
/// dependency variants).
pub(crate) fn base_globals(prob: f64) -> JokerGlobals {
    JokerGlobals {
        joker_count: 1,
        discards_left: 3,
        hands_left: 4,
        scoring_hand_played: 1,
        smeared: false,
        dollars: 10.0,
        deck_count: 44,
        starting_deck_size: 52,
        playing_cards_count: 52,
        joker_slots: 5,
        consumable_slots: 2,
        prob_normal: prob,
        ancient_suit: Some(Suit::Hearts),
        castle_suit: Some(Suit::Hearts),
        idol: Some((12, Suit::Hearts)),
        mail_rank: Some(12),
        hand_played_counts: [1; 12],
        hand_visible: [true; 12],
        scoring_played_this_round: 1,
        ante: 3,
        ..Default::default()
    }
}

/// `Before` then `JokerMain` on a fresh joker, like `evaluate_play_boss`.
/// Returns the main-hook response and the Before-hook one.
fn main_resp(key: &str, play: &Play, g: &JokerGlobals) -> (Resp, Resp) {
    let Some(j) = Joker::by_key(key) else { return Default::default() };
    let mut js = vec![j];
    let mut rng = BalatroRng::new_preview();
    let b = calculate_joker_at(&mut js, 0, &JokerContext::Before { hand: &play.info() }, g, &mut rng);
    let before = Resp::from_main(&b);
    let m = calculate_joker_at(&mut js, 0, &JokerContext::JokerMain { hand: &play.info() }, g, &mut rng);
    (Resp::from_main(&m), before)
}

fn ind_play(key: &str, play: &Play, scoring_slot: usize, g: &JokerGlobals) -> Resp {
    let Some(j) = Joker::by_key(key) else { return Default::default() };
    let mut js = vec![j];
    let mut rng = BalatroRng::new_preview();
    let other = &play.cards[play.scoring[scoring_slot]];
    let e = calculate_joker_at(
        &mut js,
        0,
        &JokerContext::Individual { hand: &play.info(), area: CardArea::Play, other_card: other },
        g,
        &mut rng,
    );
    Resp::from_ind_play(&e)
}

fn ind_hand(key: &str, play: &Play, held_idx: usize, g: &JokerGlobals) -> Resp {
    let Some(j) = Joker::by_key(key) else { return Default::default() };
    let mut js = vec![j];
    let mut rng = BalatroRng::new_preview();
    let e = calculate_joker_at(
        &mut js,
        0,
        &JokerContext::Individual {
            hand: &play.info(),
            area: CardArea::Hand,
            other_card: &play.held[held_idx],
        },
        g,
        &mut rng,
    );
    Resp::from_ind_hand(&e)
}

fn rep_play(key: &str, play: &Play, scoring_slot: usize, g: &JokerGlobals) -> Resp {
    let Some(j) = Joker::by_key(key) else { return Default::default() };
    let mut js = vec![j];
    let mut rng = BalatroRng::new_preview();
    let idx = play.scoring[scoring_slot];
    let e = calculate_joker_at(
        &mut js,
        0,
        &JokerContext::Repetition {
            hand: &play.info(),
            area: CardArea::Play,
            other_card: &play.cards[idx],
            card_has_effects: false,
            is_first_scoring: scoring_slot == 0,
        },
        g,
        &mut rng,
    );
    Resp::from_rep(&e)
}

fn rep_held(key: &str, play: &Play, g: &JokerGlobals) -> Resp {
    let Some(j) = Joker::by_key(key) else { return Default::default() };
    let mut js = vec![j];
    let mut rng = BalatroRng::new_preview();
    let e = calculate_joker_at(
        &mut js,
        0,
        &JokerContext::Repetition {
            hand: &play.info(),
            area: CardArea::Hand,
            other_card: &play.held[0],
            card_has_effects: true,
            is_first_scoring: false,
        },
        g,
        &mut rng,
    );
    Resp::from_rep(&e)
}

fn other_resp(key: &str, other_key: &str, g: &JokerGlobals) -> Resp {
    let (Some(j), Some(o)) = (Joker::by_key(key), Joker::by_key(other_key)) else {
        return Default::default();
    };
    // Observer in slot 0, observed card in slot 1 (the loop in
    // evaluate_play_boss visits `other_idx` = every joker slot in turn).
    let mut js = vec![j, o.clone()];
    let mut rng = BalatroRng::new_preview();
    let e = calculate_joker_at(
        &mut js,
        0,
        &JokerContext::OtherJoker { other: &o, other_idx: 1 },
        g,
        &mut rng,
    );
    Resp::from_other(&e)
}

fn flow_resp(key: &str, ctx: &JokerContext, g: &JokerGlobals) -> Resp {
    let Some(mut j) = Joker::by_key(key) else { return Default::default() };
    j.sort_id = 1;
    let mut js = vec![j];
    let mut rng = BalatroRng::new_preview();
    let e = calculate_joker_at(&mut js, 0, ctx, g, &mut rng);
    Resp::from_flow(&e)
}

/// Rank classes of the held / retrigger columns: low (2-5), mid (6-9), ten,
/// jack, queen, king, ace.
pub(crate) const RANK_CLASS: [&str; 7] = ["low", "mid", "ten", "jack", "queen", "king", "ace"];
pub(crate) fn rank_class(rank: i32) -> usize {
    match rank {
        2..=5 => 0,
        6..=9 => 1,
        10 => 2,
        11 => 3,
        12 => 4,
        13 => 5,
        _ => 6,
    }
}

/// Everything one battery measures for one luck mode. Fixed layout.
pub(crate) struct Cases {
    pub hands: Vec<(Resp, Resp)>, // 12 x (main, before)
    pub todo_miss: Resp,          // To Do List's paid hand is another type
    pub small2: Resp,
    pub small5: Resp,
    pub small1: Resp,
    pub big5: Resp,
    /// 13 ranks x 4 suits: a rank column is lit only if EVERY suit fires, so a
    /// suit-keyed joker does not look rank-keyed (and vice versa below).
    pub rank: Vec<Vec<Resp>>,
    /// 4 suits x 2 ranks (4 and 7): lit only if both ranks fire.
    pub suit: Vec<Vec<Resp>>,
    /// 8 enhancements x {4,7} x {Spades,Hearts}.
    pub enh: Vec<Vec<Resp>>,
    pub first: Resp,      // first scoring card is a face
    pub second: Resp,     // second scoring card is a face (first also face)
    pub lucky_trig: Resp, // lucky card whose roll paid
    pub lucky_plain: Resp, // same card, no roll paid
    pub tgt_match: Resp,  // rotating-target card matches the round's target
    pub tgt_miss: Resp,
    pub held_rank: Vec<Resp>, // 13
    pub held_steel: Resp,
    pub rep_rank: Vec<Vec<Resp>>, // 13 x 4 suits
    pub rep_first: Resp,
    pub rep_second: Resp,
    pub rep_final: Resp,
    pub rep_held: Resp,
    pub other: Vec<Resp>, // rarity 1..4
    pub eor: Resp,        // end of round (win)
    pub eor_boss: Resp,
    pub booster: Resp,
    pub setblind: Resp,
    pub setblind_boss: Resp,
    pub sell: Resp,
    pub discard: Resp,
    pub after: Resp,
}

fn g_for_card(prob: f64, c: &Card) -> JokerGlobals {
    let mut g = base_globals(prob);
    // Rotating-target jokers (Idol, Ancient, Castle, Mail) are probed with the
    // target set to the probed card so they light up for every rank / suit;
    // `c_target_gated` says whether a mismatching target silences them.
    g.idol = Some((c.id, c.suit));
    g.ancient_suit = Some(c.suit);
    g.castle_suit = Some(c.suit);
    g.mail_rank = Some(c.id);
    g
}

/// A pair `[x, y]` of the card (and a different-suit twin), scoring both.
fn pair_of(c: Card) -> Play {
    let mut d = c;
    d.enhancement = Enhancement::None;
    d.lucky_trigger = false;
    d.suit = if c.suit == Suit::Spades { Suit::Hearts } else { Suit::Spades };
    Play::new(vec![c, d], vec![card(3, Suit::Clubs), card(8, Suit::Hearts)])
}

fn probe_card(key: &str, prob: f64, c: Card) -> Resp {
    let p = pair_of(c);
    ind_play(key, &p, 0, &g_for_card(prob, &c))
}

/// `Before` + `JokerMain` with To Do List's paid hand preset to `todo`.
fn main_resp_todo(key: &str, play: &Play, g: &JokerGlobals, todo: HandType) -> (Resp, Resp) {
    let Some(mut j) = Joker::by_key(key) else { return Default::default() };
    j.to_do_hand = Some(todo);
    let mut js = vec![j];
    let mut rng = BalatroRng::new_preview();
    let b = calculate_joker_at(&mut js, 0, &JokerContext::Before { hand: &play.info() }, g, &mut rng);
    let before = Resp::from_main(&b);
    let m = calculate_joker_at(&mut js, 0, &JokerContext::JokerMain { hand: &play.info() }, g, &mut rng);
    (Resp::from_main(&m), before)
}

pub(crate) fn run_cases(key: &str, prob: f64) -> Cases {
    let g0 = base_globals(prob);
    // To Do List pays when the played hand equals its (random) target: probe
    // with the target = the played hand, and once with a mismatching target.
    let hands: Vec<(Resp, Resp)> = HAND_TYPES
        .iter()
        .map(|&h| main_resp_todo(key, &canon(h), &g0, h))
        .collect();
    let todo_miss = main_resp_todo(key, &canon(HandType::Pair), &g0, HandType::HighCard).0;
    // Hand-size dependence: same hand type with fewer cards.
    let p2 = Play::new(
        vec![card(7, Suit::Spades), card(7, Suit::Hearts)],
        vec![card(3, Suit::Clubs), card(8, Suit::Hearts)],
    );
    let p1 = Play::new(vec![card(13, Suit::Spades)], vec![card(3, Suit::Clubs), card(8, Suit::Hearts)]);
    let small2 = main_resp(key, &p2, &g0).0;
    let small1 = main_resp(key, &p1, &g0).0;
    let small5 = main_resp(key, &canon(HandType::Pair), &g0).0;
    let big5 = main_resp(key, &canon(HandType::HighCard), &g0).0;

    let mut rank = Vec::new();
    for r in 2..=14 {
        rank.push(SUITS.iter().map(|&s| probe_card(key, prob, card(r, s))).collect());
    }
    let mut suit = Vec::new();
    for s in SUITS {
        suit.push([4, 7].iter().map(|&r| probe_card(key, prob, card(r, s))).collect());
    }
    let mut enh = Vec::new();
    for e in ENHS {
        let mut v = Vec::new();
        for s in [Suit::Spades, Suit::Hearts] {
            for r in [4, 7] {
                let mut c = card(r, s);
                c.enhancement = e;
                v.push(probe_card(key, prob, c));
            }
        }
        enh.push(v);
    }
    // First / second scoring card being a face (Photograph, Hanging Chad ...);
    // both cards share a suit so a suit joker does not look position-keyed.
    let kk = Play::new(
        vec![card(13, Suit::Spades), card(13, Suit::Spades)],
        vec![card(3, Suit::Clubs), card(8, Suit::Hearts)],
    );
    let first = ind_play(key, &kk, 0, &g_for_card(prob, &kk.cards[0]));
    let second = ind_play(key, &kk, 1, &g_for_card(prob, &kk.cards[1]));
    let mut lc = card(7, Suit::Spades);
    lc.enhancement = Enhancement::Lucky;
    lc.lucky_trigger = true;
    let lp = {
        let mut p = pair_of(lc);
        p.cards[0].lucky_trigger = true;
        p
    };
    let lucky_trig = ind_play(key, &lp, 0, &g_for_card(prob, &lc));
    let mut lc2 = lc;
    lc2.lucky_trigger = false;
    let lp2 = pair_of(lc2);
    let lucky_plain = ind_play(key, &lp2, 0, &g_for_card(prob, &lc2));
    // Target gating: card 7 of Spades vs round target (8 of Hearts / Hearts / 8).
    let tp = pair_of(card(7, Suit::Spades));
    let mut gm = base_globals(prob);
    gm.idol = Some((7, Suit::Spades));
    gm.ancient_suit = Some(Suit::Spades);
    gm.castle_suit = Some(Suit::Spades);
    gm.mail_rank = Some(7);
    let tgt_match = ind_play(key, &tp, 0, &gm);
    let mut gx = base_globals(prob);
    gx.idol = Some((8, Suit::Hearts));
    gx.ancient_suit = Some(Suit::Hearts);
    gx.castle_suit = Some(Suit::Hearts);
    gx.mail_rank = Some(8);
    let tgt_miss = ind_play(key, &tp, 0, &gx);

    // Held-card contexts: the probed card is the ONLY held card (so it is the
    // lowest, as Raised Fist needs).
    let pair = canon(HandType::Pair);
    let mut held_rank = Vec::new();
    for r in 2..=14 {
        let p = Play::new(pair.cards.clone(), vec![card(r, Suit::Spades)]);
        held_rank.push(ind_hand(key, &p, 0, &g0));
    }
    let mut sc = card(7, Suit::Spades);
    sc.enhancement = Enhancement::Steel;
    let sp = Play::new(pair.cards.clone(), vec![sc]);
    let held_steel = ind_hand(key, &sp, 0, &g0);

    // Retriggers: scored card of each rank; first/second slot; final hand.
    let mut rep_rank = Vec::new();
    for r in 2..=14 {
        rep_rank.push(
            SUITS
                .iter()
                .map(|&s| {
                    let c = card(r, s);
                    let p = pair_of(c);
                    rep_play(key, &p, 0, &g_for_card(prob, &c))
                })
                .collect(),
        );
    }
    let rep_first = rep_play(key, &pair, 0, &g0);
    let rep_second = rep_play(key, &pair, 1, &g0);
    let mut gl = base_globals(prob);
    gl.hands_left = 0;
    let rep_final = rep_play(key, &pair, 0, &gl);
    let rep_held_r = rep_held(key, &pair, &g0);

    let others: Vec<Resp> = ["j_joker", "j_stencil", "j_dna", "j_caino"]
        .iter()
        .map(|o| other_resp(key, o, &g0))
        .collect();

    let eor = flow_resp(key, &JokerContext::EndOfRound { game_over: false, boss_defeated: false }, &g0);
    let eor_boss = flow_resp(key, &JokerContext::EndOfRound { game_over: false, boss_defeated: true }, &g0);
    let booster = flow_resp(key, &JokerContext::OpenBooster, &g0);
    let setblind = flow_resp(key, &JokerContext::SettingBlind { boss: false }, &g0);
    let setblind_boss = flow_resp(key, &JokerContext::SettingBlind { boss: true }, &g0);
    let sell = flow_resp(key, &JokerContext::SellingSelf, &g0);
    let disc_cards = [card(7, Suit::Clubs)];
    let discard = flow_resp(
        key,
        &JokerContext::Discard { other_card: &disc_cards[0], full_hand: &disc_cards, is_last: true },
        &g0,
    );
    let after = flow_resp(key, &JokerContext::After { hand: &pair.info() }, &g0);

    Cases {
        hands,
        todo_miss,
        small2,
        small5,
        small1,
        big5,
        rank,
        suit,
        enh,
        first,
        second,
        lucky_trig,
        lucky_plain,
        tgt_match,
        tgt_miss,
        held_rank,
        held_steel,
        rep_rank,
        rep_first,
        rep_second,
        rep_final,
        rep_held: rep_held_r,
        other: others,
        eor,
        eor_boss,
        booster,
        setblind,
        setblind_boss,
        sell,
        discard,
        after,
    }
}

fn all_live(v: &[Resp]) -> bool {
    !v.is_empty() && v.iter().all(|r| r.live())
}
fn all_reps(v: &[Resp]) -> bool {
    !v.is_empty() && v.iter().all(|r| r.reps > 0.0)
}

impl Cases {
    /// Every response in a fixed order (for luck-gate comparison).
    pub fn all(&self) -> Vec<Resp> {
        let mut v = Vec::new();
        for (m, b) in &self.hands {
            v.push(*m);
            v.push(*b);
        }
        v.extend([self.todo_miss, self.small2, self.small5, self.small1, self.big5]);
        for x in self.rank.iter().chain(&self.suit).chain(&self.enh).chain(&self.rep_rank) {
            v.extend(x.iter().copied());
        }
        v.extend([self.first, self.second, self.lucky_trig, self.lucky_plain, self.tgt_match, self.tgt_miss]);
        v.extend(self.held_rank.iter().copied());
        v.push(self.held_steel);
        v.extend([self.rep_first, self.rep_second, self.rep_final, self.rep_held]);
        v.extend(self.other.iter().copied());
        v.extend([
            self.eor,
            self.eor_boss,
            self.booster,
            self.setblind,
            self.setblind_boss,
            self.sell,
            self.discard,
            self.after,
        ]);
        v
    }
}

/// Dependence variants: (name, low state, high state).
type Mutator = fn(&mut JokerGlobals, &mut Vec<Card>);
struct Dep {
    name: &'static str,
    low: Mutator,
    high: Mutator,
}

fn deps() -> Vec<Dep> {
    vec![
        Dep { name: "discards_left", low: |g, _| g.discards_left = 0, high: |g, _| g.discards_left = 3 },
        Dep { name: "hands_left", low: |g, _| g.hands_left = 0, high: |g, _| g.hands_left = 4 },
        Dep { name: "dollars", low: |g, _| g.dollars = 0.0, high: |g, _| g.dollars = 40.0 },
        Dep { name: "deck_count", low: |g, _| g.deck_count = 0, high: |g, _| g.deck_count = 52 },
        Dep { name: "joker_count", low: |g, _| g.joker_count = 1, high: |g, _| g.joker_count = 5 },
        Dep {
            name: "hand_played_count",
            low: |g, _| g.scoring_hand_played = 1,
            high: |g, _| {
                g.scoring_hand_played = 10;
                g.hand_played_counts = [10; 12];
            },
        },
        Dep {
            name: "hand_played_this_round",
            low: |g, _| {
                g.scoring_played_this_round = 1;
                g.hands_played_this_round = 0;
            },
            high: |g, _| {
                g.scoring_played_this_round = 3;
                g.hands_played_this_round = 2;
            },
        },
        Dep { name: "tarots_used", low: |g, _| g.tarot_used_total = 0, high: |g, _| g.tarot_used_total = 10 },
        Dep { name: "skips", low: |g, _| g.skips = 0, high: |g, _| g.skips = 5 },
        Dep {
            name: "enhanced_cards",
            low: |g, _| g.enhanced_cards_count = 0,
            high: |g, _| g.enhanced_cards_count = 20,
        },
        Dep { name: "stone_cards", low: |g, _| g.stone_tally = 0, high: |g, _| g.stone_tally = 8 },
        Dep { name: "steel_cards", low: |g, _| g.steel_tally = 0, high: |g, _| g.steel_tally = 8 },
        Dep {
            name: "deck_below_52",
            low: |g, _| g.playing_cards_count = 52,
            high: |g, _| g.playing_cards_count = 28,
        },
        Dep {
            name: "hands_played_total",
            low: |g, _| g.hands_played_total = 0,
            high: |g, _| g.hands_played_total = 5,
        },
        Dep {
            name: "held_black",
            low: |_, h| *h = vec![card(3, Suit::Hearts), card(8, Suit::Diamonds)],
            high: |_, h| *h = vec![card(3, Suit::Clubs), card(8, Suit::Spades)],
        },
        Dep {
            name: "discards_used",
            low: |g, _| g.discards_used = 0,
            high: |g, _| g.discards_used = 3,
        },
        Dep {
            name: "held_count",
            low: |_, h| h.clear(),
            high: |_, h| *h = vec![card(3, Suit::Clubs), card(8, Suit::Hearts), card(5, Suit::Clubs), card(9, Suit::Hearts)],
        },
    ]
}

/// A straight of the same shape with (10-A) or without (9-K) an Ace.
fn ace_straight(ace: bool) -> Play {
    use Suit::*;
    let ranks: [i32; 5] = if ace { [10, 11, 12, 13, 14] } else { [9, 10, 11, 12, 13] };
    let suits = [Spades, Hearts, Clubs, Diamonds, Spades];
    let cards = ranks.iter().zip(suits).map(|(&r, s)| card(r, s)).collect();
    Play::new(cards, vec![card(3, Clubs), card(8, Hearts)])
}

/// Plays that exercise conditions the 12 canonical hands do not: an ace-high
/// straight with faces (Superposition), a lone card, a 2-card pair, a
/// 3-card trips, a 4-suit scoring hand with a face.
fn extra_plays() -> Vec<Play> {
    use Suit::*;
    let held = vec![card(3, Clubs), card(8, Hearts)];
    vec![
        Play::new(vec![card(10, Spades), card(11, Hearts), card(12, Clubs), card(13, Diamonds), card(14, Spades)], held.clone()),
        Play::new(vec![card(14, Spades)], held.clone()),
        Play::new(vec![card(13, Spades), card(13, Hearts)], held.clone()),
        Play::new(vec![card(7, Spades), card(7, Hearts), card(7, Clubs)], held.clone()),
        Play::new(vec![card(13, Spades), card(13, Hearts), card(13, Clubs), card(13, Diamonds), card(2, Spades)], held),
    ]
}

/// Result of scanning the canonical + extra plays under one state mutation.
struct Scan {
    gain: f64,
    resp: Resp,
    creates: bool,
    level_up: bool,
}

fn scan_hands(key: &str, prob: f64, m: Option<Mutator>) -> Scan {
    let mut out = Scan { gain: f64::NEG_INFINITY, resp: Resp::default(), creates: false, level_up: false };
    let plays: Vec<Play> = HAND_TYPES.iter().map(|&h| canon(h)).chain(extra_plays()).collect();
    for mut p in plays {
        let mut g = base_globals(prob);
        if let Some(m) = m {
            m(&mut g, &mut p.held);
        }
        let (r, b) = main_resp_todo(key, &p, &g, p.text);
        out.creates |= r.creates || b.creates;
        out.level_up |= b.level_up;
        let gn = r.gain();
        if gn > out.gain {
            out.gain = gn;
            out.resp = r;
        }
    }
    out
}

/// Smallest `k` of [`ODDS_GRID`] at which the response of some context differs
/// from the luck-free one when `prob_normal = k` (preview RNG); `None` if no
/// context ever differs.
fn luck_odds(key: &str, free: &[Resp]) -> Option<f64> {
    for &k in ODDS_GRID.iter() {
        let c = run_cases(key, k).all();
        if c.iter().zip(free).any(|(a, b)| a != b) {
            return Some(k);
        }
    }
    None
}

/// Number of preview-RNG draws requested by the luck-free battery (any draw,
/// gated or not: Misprint's randint counts).
fn draws_requested(key: &str) -> u32 {
    let Some(j) = Joker::by_key(key) else { return 0 };
    let mut js = vec![j];
    let mut rng = BalatroRng::new_preview();
    let g = base_globals(1.0);
    let pair = canon(HandType::Pair);
    let _ = calculate_joker_at(&mut js, 0, &JokerContext::Before { hand: &pair.info() }, &g, &mut rng);
    let _ = calculate_joker_at(&mut js, 0, &JokerContext::JokerMain { hand: &pair.info() }, &g, &mut rng);
    for r in 2..=14 {
        let c = card(r, Suit::Spades);
        let p = pair_of(c);
        let _ = calculate_joker_at(
            &mut js,
            0,
            &JokerContext::Individual { hand: &p.info(), area: CardArea::Play, other_card: &p.cards[0] },
            &g,
            &mut rng,
        );
        let _ = calculate_joker_at(
            &mut js,
            0,
            &JokerContext::Individual { hand: &p.info(), area: CardArea::Hand, other_card: &p.cards[1] },
            &g,
            &mut rng,
        );
    }
    for ctx in [
        JokerContext::EndOfRound { game_over: false, boss_defeated: false },
        JokerContext::OpenBooster,
        JokerContext::SettingBlind { boss: false },
    ] {
        let _ = calculate_joker_at(&mut js, 0, &ctx, &g, &mut rng);
    }
    rng.preview_draws()
}

/// Copy semantics: does a joker in slot 0 reproduce the response of a
/// reference joker to its right (Blueprint) / to its left (Brainstorm)?
fn copies(key: &str) -> (bool, bool) {
    let Some(j) = Joker::by_key(key) else { return (false, false) };
    let mut r = Joker::by_key("j_joker").unwrap();
    r.mult = 123.0; // a value no other joker returns
    let pair = canon(HandType::Pair);
    let g = base_globals(1.0);
    let main_of = |js: &mut Vec<Joker>, i: usize| -> f64 {
        let mut rng = BalatroRng::new_preview();
        calculate_joker_at(js, i, &JokerContext::JokerMain { hand: &pair.info() }, &g, &mut rng)
            .map(|e| e.mult_mod)
            .unwrap_or(0.0)
    };
    let mut right = vec![j.clone(), r.clone()];
    let mut left = vec![r.clone(), j.clone()];
    let to_right = main_of(&mut right, 0) == 123.0;
    let to_left = main_of(&mut left, 1) == 123.0;
    (to_right, to_left)
}

/// The end-of-round dollar bonus (`calculate_dollar_bonus`) of a fresh joker.
fn dollar_bonus(key: &str, s: RoundEndState) -> f64 {
    Joker::by_key(key).and_then(|j| calculate_dollar_bonus(&j, &s)).unwrap_or(0.0)
}

/// Neutral round-end state: one discard used (Delayed Gratification silent),
/// no planets, no nines.
pub(crate) fn neutral_round_end() -> RoundEndState {
    RoundEndState { discards_used: 1, discards_left: 3, planets_used: 0, nine_tally: 0 }
}

/// Emit the L1 columns of one joker.
pub fn probe_joker(key: &str, r: &mut Rec) {
    let free = run_cases(key, 1.0);
    let cert = run_cases(key, P_CERTAIN);
    let free_all = free.all();
    let gated = free_all.iter().zip(cert.all()).any(|(a, b)| *a != b);
    let odds = if gated { luck_odds(key, &free_all) } else { None };
    let draws = draws_requested(key);

    // ---- hand response (luck-certain, canonical level-1 hands, baseline state)
    let n = 12.0;
    let mean = |f: &dyn Fn(&Resp) -> f64| cert.hands.iter().map(|(m, _)| f(m)).sum::<f64>() / n;
    let maxv = |f: &dyn Fn(&Resp) -> f64, init: f64| {
        cert.hands.iter().map(|(m, _)| f(m)).fold(init, f64::max)
    };
    r.put("hand", "h_chips_mean", enc_chips(mean(&|m| m.chips)));
    r.put("hand", "h_mult_mean", enc_mult(mean(&|m| m.mult)));
    r.put("hand", "h_xmult_mean", enc_xmult(mean(&|m| m.x)));
    r.put("hand", "h_dollars_mean", enc_dollars(mean(&|m| m.dollars)));
    r.put("hand", "h_chips_max", enc_chips(maxv(&|m| m.chips, 0.0)));
    r.put("hand", "h_mult_max", enc_mult(maxv(&|m| m.mult, 0.0)));
    r.put("hand", "h_xmult_max", enc_xmult(maxv(&|m| m.x, 1.0)));
    for (i, h) in HAND_TYPES.iter().enumerate() {
        let (m, b) = &cert.hands[i];
        r.flag("hand", format!("h_fires_{}", h.name().to_lowercase().replace(' ', "_")), m.live() || b.level_up);
    }
    // Hand-size dependence: same hand type with fewer cards.
    let g_small = (cert.small2.gain() - cert.small5.gain() + cert.small1.gain() - cert.big5.gain()) / 2.0;
    r.put("hand", "d_played_cards", enc_gain(-g_small));
    r.flag("hand", "h_target_gated", cert.hands[HandType::Pair.index()].0.live() && !cert.todo_miss.live());
    // Potential: the best the joker does over all plays and every dependence
    // variant's low or high state ("what it gives when it is on"); also whether
    // any variant makes it create a consumable / level a hand up.
    let base_scan = scan_hands(key, P_CERTAIN, None);
    let mut pot = Scan { gain: base_scan.gain, resp: base_scan.resp, creates: base_scan.creates, level_up: base_scan.level_up };
    let dep_list = deps();
    let mut dep_vals = Vec::new();
    let (mut dollars_lo_creates, mut dollars_hi_creates) = (false, false);
    for d in &dep_list {
        let lo = scan_hands(key, P_CERTAIN, Some(d.low));
        let hi = scan_hands(key, P_CERTAIN, Some(d.high));
        pot.creates |= lo.creates || hi.creates;
        pot.level_up |= lo.level_up || hi.level_up;
        if lo.gain > pot.gain {
            pot.gain = lo.gain;
            pot.resp = lo.resp;
        }
        if hi.gain > pot.gain {
            pot.gain = hi.gain;
            pot.resp = hi.resp;
        }
        dep_vals.push(hi.gain - lo.gain);
        if d.name == "dollars" {
            dollars_lo_creates = lo.creates;
            dollars_hi_creates = hi.creates;
        }
    }
    r.flag("hand", "h_levels_up_hand", pot.level_up);
    r.flag("hand", "h_creates_on_hand", pot.creates);
    // WHEN a creator fires (the trigger condition, which the response size
    // cannot show): needs low money (Vagabond, card.lua:3743), needs money
    // (none today), or needs an Ace among the played cards (Superposition,
    // card.lua:3762). The ace test compares an ace-high straight with the
    // same-shape straight without an ace, at the baseline state.
    r.flag("hand", "h_creates_low_dollars", dollars_lo_creates && !dollars_hi_creates);
    r.flag("hand", "h_creates_high_dollars", dollars_hi_creates && !dollars_lo_creates);
    {
        let g = base_globals(P_CERTAIN);
        let with_ace = ace_straight(true);
        let without = ace_straight(false);
        let c_a = main_resp_todo(key, &with_ace, &g, with_ace.text);
        let c_n = main_resp_todo(key, &without, &g, without.text);
        let cr = |p: &(Resp, Resp)| p.0.creates || p.1.creates;
        r.flag("hand", "h_creates_needs_ace", cr(&c_a) && !cr(&c_n));
    }
    r.put("hand", "pot_chips", enc_chips(pot.resp.chips));
    r.put("hand", "pot_mult", enc_mult(pot.resp.mult));
    r.put("hand", "pot_xmult", enc_xmult(pot.resp.x));
    r.put("hand", "pot_dollars", enc_dollars(pot.resp.dollars));
    r.put("hand", "pot_gain", enc_gain(pot.gain.max(0.0)));

    // ---- per scored card (a rank / suit / enhancement column is lit only when
    // the condition fires independently of the other two properties)
    let reps = |v: &Vec<Resp>| v[0];
    let rank_hit: Vec<bool> = cert.rank.iter().map(|v| all_live(v)).collect();
    let suit_hit: Vec<bool> = cert.suit.iter().map(|v| all_live(v)).collect();
    let enh_hit: Vec<bool> = cert.enh.iter().map(|v| all_live(v)).collect();
    let mut fired: Vec<Resp> = Vec::new();
    for (i, h) in rank_hit.iter().enumerate() {
        if *h {
            fired.push(reps(&cert.rank[i]));
        }
    }
    for (i, h) in suit_hit.iter().enumerate() {
        if *h {
            fired.push(reps(&cert.suit[i]));
        }
    }
    for (i, h) in enh_hit.iter().enumerate() {
        if *h {
            fired.push(reps(&cert.enh[i]));
        }
    }
    let nf = fired.len().max(1) as f64;
    let favg = |f: &dyn Fn(&Resp) -> f64| fired.iter().map(|x| f(x)).sum::<f64>() / nf;
    r.put("card", "c_chips", enc_chips(favg(&|x| x.chips)));
    r.put("card", "c_mult", enc_mult(favg(&|x| x.mult)));
    r.put("card", "c_xmult", enc_xmult(1.0 + favg(&|x| x.x - 1.0)));
    r.put("card", "c_dollars", enc_dollars(favg(&|x| x.dollars)));
    for (i, name) in RANK_NAMES.iter().enumerate() {
        r.flag("card", format!("c_rank_{name}"), rank_hit[i]);
    }
    for (i, name) in SUIT_NAMES.iter().enumerate() {
        r.flag("card", format!("c_suit_{name}"), suit_hit[i]);
    }
    for (i, name) in ENH_NAMES.iter().enumerate() {
        r.flag("card", format!("c_enh_{name}"), enh_hit[i]);
    }
    r.flag("card", "c_first_face_only", cert.first.live() && !cert.second.live());
    r.flag("card", "c_lucky_trigger", cert.lucky_trig.live() && !cert.lucky_plain.live());
    r.flag("card", "c_target_gated", cert.tgt_match.live() && !cert.tgt_miss.live());
    let any_ind = cert.rank.iter().chain(&cert.suit).chain(&cert.enh).flatten();
    r.flag("card", "c_perma_bonus", any_ind.clone().any(|x| x.perma != 0.0));
    r.flag("card", "c_creates", any_ind.clone().any(|x| x.creates));

    // ---- held cards
    let held_fired: Vec<&Resp> = cert.held_rank.iter().chain([&cert.held_steel]).filter(|x| x.live()).collect();
    let nh = held_fired.len().max(1) as f64;
    r.put("held", "k_mult", enc_mult(held_fired.iter().map(|x| x.mult).sum::<f64>() / nh));
    r.put("held", "k_xmult", enc_xmult(1.0 + held_fired.iter().map(|x| x.x - 1.0).sum::<f64>() / nh));
    r.put("held", "k_dollars", enc_dollars(held_fired.iter().map(|x| x.dollars).sum::<f64>() / nh));
    for (ci, name) in RANK_CLASS.iter().enumerate() {
        let any = (2..=14).any(|rk| rank_class(rk) == ci && cert.held_rank[(rk - 2) as usize].live());
        r.flag("held", format!("k_rank_{name}"), any);
    }

    // ---- retriggers
    let rep_cnt: Vec<f64> = cert
        .rep_rank
        .iter()
        .map(|v| v[0])
        .chain([cert.rep_first, cert.rep_second, cert.rep_final, cert.rep_held])
        .filter(|x| x.reps > 0.0)
        .map(|x| x.reps)
        .collect();
    r.put(
        "retrig",
        "r_count",
        enc_count(if rep_cnt.is_empty() { 0.0 } else { rep_cnt.iter().sum::<f64>() / rep_cnt.len() as f64 }),
    );
    for (ci, name) in RANK_CLASS.iter().enumerate() {
        let any = (2..=14).any(|rk| rank_class(rk) == ci && all_reps(&cert.rep_rank[(rk - 2) as usize]));
        r.flag("retrig", format!("r_rank_{name}"), any);
    }
    r.flag("retrig", "r_first_only", cert.rep_first.reps > 0.0 && cert.rep_second.reps == 0.0);
    r.flag("retrig", "r_final_hand", cert.rep_final.reps > 0.0 && cert.rep_first.reps == 0.0);
    r.flag("retrig", "r_held", cert.rep_held.reps > 0.0);

    // ---- other-joker interaction and copying
    for (i, nm) in ["common", "uncommon", "rare", "legendary"].iter().enumerate() {
        r.flag("joker", format!("o_boosts_{nm}"), cert.other[i].live());
    }
    r.put("joker", "o_xmult", enc_xmult(cert.other.iter().map(|x| x.x).fold(1.0, f64::max)));
    let (cr, cl) = copies(key);
    r.flag("joker", "o_copies_right", cr);
    r.flag("joker", "o_copies_left", cl);

    // ---- state dependence (gain of the high state minus gain of the low state)
    for (d, v) in dep_list.iter().zip(&dep_vals) {
        r.put("dep", format!("d_{}", d.name), enc_gain(*v));
    }
    // End-of-round dollar bonus dependences (RoundEndState inputs).
    let ne = neutral_round_end();
    r.put("dep", "dd_base", enc_dollars(dollar_bonus(key, ne)));
    r.put(
        "dep",
        "dd_planets_used",
        enc_dollars(dollar_bonus(key, RoundEndState { planets_used: 3, ..ne }) - dollar_bonus(key, ne)),
    );
    r.put(
        "dep",
        "dd_nines",
        enc_dollars(dollar_bonus(key, RoundEndState { nine_tally: 4, ..ne }) - dollar_bonus(key, ne)),
    );
    r.put(
        "dep",
        "dd_no_discards_used",
        enc_dollars(dollar_bonus(key, RoundEndState { discards_used: 0, ..ne }) - dollar_bonus(key, ne)),
    );

    // ---- flow-context quick bits (full flows are in jflow; these are the
    // direct JokerContext responses, used for luck and for agreement tests)
    r.flag("ctx", "x_eor_destroys_self", cert.eor.destroys_self || cert.eor_boss.destroys_self);
    r.flag("ctx", "x_eor_creates", cert.eor.creates);
    r.put("ctx", "x_eor_dollars", enc_dollars(cert.eor.dollars));
    r.flag("ctx", "x_booster_creates", cert.booster.creates);
    r.flag("ctx", "x_setblind_creates", cert.setblind.creates || cert.setblind_boss.creates);
    r.flag("ctx", "x_sell_effect", cert.sell.live());
    r.put("ctx", "x_discard_dollars", enc_dollars(cert.discard.dollars));
    r.flag("ctx", "x_after_destroys_self", cert.after.destroys_self);

    // ---- luck
    r.flag("luck", "luck_gated", gated);
    r.put("luck", "luck_p", odds.map(|k| 1.0 / k).unwrap_or(0.0));
    r.flag("luck", "luck_random_amount", draws > 0 && !gated);
    r.flag("luck", "luck_draws", draws > 0);
}
