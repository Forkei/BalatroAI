//! L2 joker probes: drive a real [`Game`] through the flows the joker
//! contexts belong to and diff what changed against a baseline run in which
//! the probed joker is replaced by a plain `j_joker` filler.
//!
//! Every flow runs on a throw-away game from the fixed seed
//! ([`super::PROBE_SEED`]) with a constructed hand; only RNG-insensitive
//! aggregates are read (counts, money, parameters, joker value), and the luck
//! gates are held shut (`prob_normal = 0`) or open (`1e9`) so a result never
//! depends on a roll.
//!
//! * [`Flow`] is one context: add to deck, blind start (small / boss), plays,
//!   discards, round end (win / boss / loss), sell, skip, reroll, pack, use a
//!   consumable, end shop.
//! * [`Snap`] is the observable state; a flow's effect is
//!   `(after - before)[with joker] - (after - before)[baseline]`.
//! * Scaling ("state after N triggers"): each repeatable flow is run once and
//!   five times; the joker's own *value* (best-hand log gain, sell value, end
//!   of round dollar bonus), computed under FIXED neutral globals so that it
//!   only moves when the joker's own state moves, is measured before and
//!   after.
//! * Rule changers (Four Fingers, Shortcut, Smeared, Splash, Pareidolia,
//!   Showman, Astronomer) are probed by evaluating hands / reading the
//!   engine's own flags with the joker on the board.

use super::jprobe::{base_globals, canon, neutral_round_end, Resp};
use super::{enc_dollars, enc_gain, Rec};
use crate::card::{Card, Enhancement, Suit};
use crate::game::{BlindState, Game, State};
use crate::hand_eval::{evaluate_poker_hand, EvalContext, HandType, HAND_TYPES};
use crate::item_gen::{card_cost, center_cost, GenCard};
use crate::jokers::{calculate_joker_at, JokerContext};
use crate::jokers_wave5::calculate_dollar_bonus;
use crate::preview::PreviewMode;
use crate::rng::BalatroRng;
use std::collections::HashMap;
use std::sync::Mutex;

pub const P_OPEN: f64 = 1.0e9;
pub const P_SHUT: f64 = 0.0;
const S3: f64 = 3.0;

// ---------------------------------------------------------------------------
// Observable state.
// ---------------------------------------------------------------------------

const FIELDS: [&str; 27] = [
    "dollars",
    "eval_dollars",
    "hand_size",
    "hands_reset",
    "discards_reset",
    "hands_left",
    "discards_left",
    "joker_slots",
    "cons_slots",
    "n_jokers",
    "n_cons",
    "n_cards",
    "n_enh",
    "n_gold",
    "perma_sum",
    "level_sum",
    "interest",
    "bankrupt",
    "free_rerolls",
    "reroll_cost",
    "prob",
    "n_tags",
    "boss_disabled",
    "blind_chips",
    "sell_total",
    "game_over",
    "showman",
];
const N: usize = FIELDS.len();
fn fi(name: &str) -> usize {
    FIELDS.iter().position(|f| *f == name).unwrap_or_else(|| panic!("no field {name}"))
}

/// Value of one joker under neutral globals: best-hand log gain and the raw
/// components behind it, sell value, end-of-round dollar bonus.
#[derive(Clone, Copy, Debug, Default)]
pub struct Jv {
    pub gain: f64,
    pub chips: f64,
    pub mult: f64,
    pub x: f64,
    pub sell: f64,
    pub dollar: f64,
}

#[derive(Clone, Debug)]
struct Snap {
    v: [f64; N],
    /// Value of the watched joker; `None` if it is not on the board.
    jv: Option<Jv>,
}

fn all_cards(g: &Game) -> impl Iterator<Item = &Card> {
    g.deck.cards.iter().chain(g.hand.iter()).chain(g.discard_pile.iter())
}

/// Own-state value of `g.jokers[idx]`. `refresh` re-derives Swashbuckler's
/// externally set mult from the other jokers' sell values (a state dependence,
/// probed separately), otherwise the joker is read as it sits.
fn jvalue(g: &Game, idx: usize, refresh: bool) -> Jv {
    let gc;
    let g2: &Game = if refresh {
        let mut t = g.clone();
        t.refresh_swashbuckler();
        gc = t;
        &gc
    } else {
        g
    };
    let mut j = g2.jokers[idx].clone();
    if !refresh && j.kind.key() == "j_swashbuckler" {
        // Its mult is derived from the OTHER jokers' sell values by the game
        // (a state dependence, probed through `d_other_sell_value`).
        j.mult = 0.0;
    }
    let gl = base_globals(1.0);
    let mut best = (f64::NEG_INFINITY, Resp::default());
    for &h in HAND_TYPES.iter() {
        let p = canon(h);
        let mut js = vec![j.clone()];
        let mut rng = BalatroRng::new_preview();
        let e = calculate_joker_at(&mut js, 0, &JokerContext::JokerMain { hand: &p.info() }, &gl, &mut rng);
        let r = Resp::from_main(&e);
        if r.gain() > best.0 {
            best = (r.gain(), r);
        }
    }
    Jv {
        gain: best.0,
        chips: best.1.chips,
        mult: best.1.mult,
        x: best.1.x,
        sell: g2.joker_sell_value(idx),
        dollar: calculate_dollar_bonus(&j, &neutral_round_end()).unwrap_or(0.0),
    }
}

fn snap(g: &Game, watch: Option<&str>) -> Snap {
    let mut v = [0.0; N];
    v[fi("dollars")] = g.dollars;
    v[fi("eval_dollars")] = g.round_eval_dollars;
    v[fi("hand_size")] = g.hand_size as f64;
    v[fi("hands_reset")] = g.round_resets_hands as f64;
    v[fi("discards_reset")] = g.round_resets_discards as f64;
    v[fi("hands_left")] = g.hands_left as f64;
    v[fi("discards_left")] = g.discards_left as f64;
    v[fi("joker_slots")] = g.joker_slots as f64;
    v[fi("cons_slots")] = g.consumable_slots as f64;
    v[fi("n_jokers")] = g.jokers.len() as f64;
    v[fi("n_cons")] = g.consumables.len() as f64;
    v[fi("n_cards")] = all_cards(g).count() as f64;
    v[fi("n_enh")] = all_cards(g).filter(|c| c.enhancement != Enhancement::None).count() as f64;
    v[fi("n_gold")] = all_cards(g).filter(|c| c.enhancement == Enhancement::Gold).count() as f64;
    v[fi("perma_sum")] = all_cards(g).map(|c| c.perma_bonus).sum();
    v[fi("level_sum")] = HAND_TYPES.iter().map(|&h| g.levels.get(h).level as f64).sum();
    v[fi("interest")] = g.interest_amount;
    v[fi("bankrupt")] = g.bankrupt_at;
    v[fi("free_rerolls")] = g.free_rerolls as f64;
    v[fi("reroll_cost")] = g.reroll_cost;
    v[fi("prob")] = g.prob_normal;
    v[fi("n_tags")] = g.tags.len() as f64;
    v[fi("boss_disabled")] = g
        .blind
        .as_ref()
        .and_then(|b| b.boss.as_ref())
        .map(|b| if b.disabled { 1.0 } else { 0.0 })
        .unwrap_or(0.0);
    v[fi("blind_chips")] = g.blind.as_ref().map(|b| b.chips).unwrap_or(0.0);
    v[fi("sell_total")] = (0..g.jokers.len().min(g.joker_meta.len()))
        .map(|i| g.joker_sell_value(i))
        .sum::<f64>()
        + (0..g.consumables.len()).map(|i| g.consumable_sell_value(i)).sum::<f64>();
    v[fi("game_over")] = if g.state == State::GameOver { 1.0 } else { 0.0 };
    v[fi("showman")] = if g.item_ctx.showman { 1.0 } else { 0.0 };
    let jv = watch
        .and_then(|k| g.jokers.iter().position(|j| j.kind.key() == k))
        .map(|i| jvalue(g, i, false));
    Snap { v, jv }
}

// ---------------------------------------------------------------------------
// Flows.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Flow {
    Add,
    BlindSmall,
    BlindBoss,
    BlindSmallFull,
    BlindBossFull,
    PlaySingle6,
    PlayFacePair,
    PlayEnhFive,
    PlayHeartsFlush,
    PlayPair7,
    PlayTwoPair,
    PlayStraight,
    Play4Cards,
    PlayTwos,
    PlayLucky,
    PlayGlass,
    PlayMixed,
    BossPlay,
    DiscardOne,
    DiscardFaces,
    EndSmall,
    EndBoss,
    LossSave,
    SellSelf,
    SellSelfBoss,
    SellOther,
    Skip,
    Reroll,
    PackSkip,
    UsePlanet,
    UseTarot,
    UseHangedGlass,
    UseHangedFace,
    UseFamiliar,
    EndShop,
    Rounds,
}

const ALL_FLOWS: [Flow; 36] = [
    Flow::Add,
    Flow::BlindSmall,
    Flow::BlindBoss,
    Flow::BlindSmallFull,
    Flow::BlindBossFull,
    Flow::PlaySingle6,
    Flow::PlayFacePair,
    Flow::PlayEnhFive,
    Flow::PlayHeartsFlush,
    Flow::PlayPair7,
    Flow::PlayTwoPair,
    Flow::PlayStraight,
    Flow::Play4Cards,
    Flow::PlayTwos,
    Flow::PlayLucky,
    Flow::PlayGlass,
    Flow::PlayMixed,
    Flow::BossPlay,
    Flow::DiscardOne,
    Flow::DiscardFaces,
    Flow::EndSmall,
    Flow::EndBoss,
    Flow::LossSave,
    Flow::SellSelf,
    Flow::SellSelfBoss,
    Flow::SellOther,
    Flow::Skip,
    Flow::Reroll,
    Flow::PackSkip,
    Flow::UsePlanet,
    Flow::UseTarot,
    Flow::UseHangedGlass,
    Flow::UseHangedFace,
    Flow::UseFamiliar,
    Flow::EndShop,
    Flow::Rounds,
];

/// Flows whose point is a luck roll or a dollar-side effect of one: excluded
/// from the field-level luck-gate comparison (their joker-value gating is
/// still counted).
fn luck_by_design(f: Flow) -> bool {
    matches!(f, Flow::PlayLucky | Flow::PlayGlass)
}

pub(crate) fn c(rank: i32, suit: Suit) -> Card {
    let mut k = Card::new(rank, suit);
    k.unique_val = 1.0 - rank as f64 / 1603301.0;
    k
}
pub(crate) fn en(rank: i32, suit: Suit, e: Enhancement) -> Card {
    let mut k = c(rank, suit);
    k.enhancement = e;
    k
}

/// Neutral non-face cards that pad a constructed hand to 8.
fn pad(n: usize) -> Vec<Card> {
    use Suit::*;
    [c(3, Clubs), c(5, Diamonds), c(8, Hearts), c(9, Spades), c(4, Clubs), c(6, Diamonds), c(10, Hearts), c(3, Spades)]
        .into_iter()
        .take(n)
        .collect()
}

pub(crate) fn hand_with(front: Vec<Card>) -> Vec<Card> {
    let n = front.len();
    let mut h = front;
    h.extend(pad(8usize.saturating_sub(n)));
    // Unique creation ids: consumables that destroy by `sort_id` (Hanged Man)
    // would otherwise take every id-0 card with them.
    for (i, k) in h.iter_mut().enumerate() {
        k.sort_id = 900_000 + i as u64;
    }
    h
}

/// The cards played by a play flow, or `None` if the flow is not a play.
fn play_cards(f: Flow) -> Option<Vec<Card>> {
    use Suit::*;
    Some(match f {
        Flow::PlaySingle6 => vec![c(6, Spades)],
        Flow::PlayFacePair => vec![c(13, Hearts), c(13, Spades)],
        Flow::PlayEnhFive => vec![
            en(7, Spades, Enhancement::Bonus),
            en(7, Hearts, Enhancement::Mult),
            en(7, Clubs, Enhancement::Wild),
            en(7, Diamonds, Enhancement::Steel),
            en(7, Spades, Enhancement::Gold),
        ],
        Flow::PlayHeartsFlush => vec![c(14, Hearts), c(13, Hearts), c(12, Hearts), c(11, Hearts), c(9, Hearts)],
        Flow::PlayPair7 => vec![c(7, Spades), c(7, Hearts)],
        Flow::PlayTwoPair => vec![c(7, Spades), c(7, Hearts), c(4, Clubs), c(4, Diamonds)],
        Flow::PlayStraight => vec![c(5, Spades), c(6, Hearts), c(7, Clubs), c(8, Diamonds), c(9, Spades)],
        Flow::Play4Cards => vec![c(7, Spades), c(7, Hearts), c(2, Clubs), c(9, Diamonds)],
        Flow::PlayTwos => vec![c(2, Spades), c(2, Hearts)],
        Flow::PlayLucky => vec![en(7, Spades, Enhancement::Lucky), en(7, Hearts, Enhancement::Lucky)],
        Flow::PlayGlass => vec![en(7, Spades, Enhancement::Glass), c(7, Hearts)],
        Flow::BossPlay => vec![c(13, Spades)],
        Flow::LossSave => vec![c(14, Hearts), c(13, Hearts), c(12, Hearts), c(11, Hearts), c(9, Hearts)],
        _ => return None,
    })
}

pub(crate) fn add_jokers(g: &mut Game, key: Option<&str>) {
    g.debug_add_joker(key.unwrap_or("j_joker"), None);
    g.debug_add_joker("j_joker", None);
    // To Do List draws its paid hand at random when created: pin it (a rotating
    // target, like the Idol's card in `pin_targets`) so no result depends on the seed.
    for j in g.jokers.iter_mut() {
        if j.to_do_hand.is_some() {
            j.to_do_hand = Some(HandType::Pair);
        }
    }
}

/// No room left: creators (Riff-raff, Cartomancer, ...) cannot create, so what
/// remains is the joker's own parameter effect (no randomly created joker or
/// card can leak into hands / discards / hand size).
pub(crate) fn fill_slots(g: &mut Game) {
    g.joker_slots = g.jokers.len() as i64;
    while g.consumables.len() < g.consumable_slots {
        g.debug_add_consumable("c_pluto");
    }
}

/// Round-target values the Lua rotates each round (Idol, Ancient, Castle,
/// Mail-In Rebate) pinned to cards the probe flows use, so they are "on".
fn pin_targets(g: &mut Game) {
    g.idol_card = Some((7, Suit::Spades));
    g.mail_rank_id = Some(7);
    g.ancient_suit = Some(Suit::Spades);
    g.castle_suit = Some(Suit::Clubs);
}

pub(crate) fn boss_game(prob: f64, boss: &str) -> Game {
    let mut g = Game::new_run_forced_boss(&super::probe_seed(), Some(boss));
    g.prob_normal = prob;
    g.dollars = 30.0;
    g.boss = boss.to_string();
    g.blind_states = [BlindState::Defeated, BlindState::Defeated, BlindState::Upcoming];
    pin_targets(&mut g);
    g
}

pub(crate) fn plain_game(prob: f64) -> Game {
    let mut g = Game::new_run(&super::probe_seed());
    g.prob_normal = prob;
    g.dollars = 30.0;
    pin_targets(&mut g);
    g
}

/// Leave BlindSelect for the shop through a real round end.
pub(crate) fn to_shop(g: &mut Game) {
    g.select_blind();
    g.chips = g.blind.as_ref().unwrap().chips;
    g.end_round();
    g.cash_out();
}

/// Build the flow's start state with the joker (or filler) installed.
fn setup(f: Flow, key: Option<&str>, prob: f64) -> Game {
    match f {
        Flow::BlindSmallFull => {
            let mut g = plain_game(prob);
            add_jokers(&mut g, key);
            fill_slots(&mut g);
            g
        }
        Flow::BlindBossFull => {
            let mut g = boss_game(prob, "bl_wall");
            add_jokers(&mut g, key);
            fill_slots(&mut g);
            g
        }
        Flow::Add | Flow::BlindSmall | Flow::Skip | Flow::Rounds => {
            let mut g = plain_game(prob);
            if f != Flow::Add {
                add_jokers(&mut g, key);
            } else {
                g.debug_add_joker("j_joker", None); // the neighbour; the probed card is added by act
            }
            g
        }
        Flow::BlindBoss => {
            let mut g = boss_game(prob, "bl_wall");
            add_jokers(&mut g, key);
            g
        }
        Flow::EndBoss | Flow::SellSelfBoss => {
            let mut g = boss_game(prob, "bl_wall");
            g.select_blind();
            add_jokers(&mut g, key);
            g
        }
        Flow::BossPlay => {
            let mut g = boss_game(prob, "bl_psychic");
            g.select_blind();
            add_jokers(&mut g, key);
            g.blind.as_mut().unwrap().chips = 1.0e9;
            g
        }
        Flow::SellSelf | Flow::SellOther | Flow::Reroll | Flow::PackSkip | Flow::EndShop => {
            let mut g = plain_game(prob);
            to_shop(&mut g);
            g.dollars = 60.0;
            add_jokers(&mut g, key);
            if f == Flow::EndShop {
                g.debug_add_consumable("c_pluto");
            }
            if f == Flow::SellSelf {
                // A matured Invisible Joker (card.lua:2371: sells into a copy
                // after 2 rounds); harmless for every other joker.
                g.jokers[0].invis_rounds = 2;
            }
            g
        }
        _ => {
            // Hand-state flows: round started, jokers installed afterwards so
            // blind-start effects do not mix in.
            let mut g = plain_game(prob);
            g.select_blind();
            add_jokers(&mut g, key);
            if play_cards(f).is_some() || matches!(f, Flow::DiscardOne | Flow::DiscardFaces | Flow::PlayMixed) {
                // Keep the blind uncleared so only the flow itself happens; the
                // loss flow needs a wall the flush reaches 25% of but not 100%.
                g.blind.as_mut().unwrap().chips = 1.0e9;
            }
            if f == Flow::LossSave {
                // The wall is set to ~3.3x the play's own score WITH the probed
                // joker on the board, so every joker loses the round but only
                // a Mr. Bones sees chips >= 25% of the blind.
                arm(f, &mut g);
                let sc = g.preview_play(&[0, 1, 2, 3, 4], PreviewMode::LuckFree).score;
                g.blind.as_mut().unwrap().chips = (sc / 0.3).ceil().max(100.0);
            }
            g
        }
    }
}

/// Reset the hand-bound parts of a flow so it can be repeated.
fn arm(f: Flow, g: &mut Game) {
    if g.state != State::SelectingHand {
        return;
    }
    g.hands_left = g.hands_left.max(4);
    g.discards_left = g.discards_left.max(3);
    if let Some(front) = play_cards(f) {
        g.hand = hand_with(front);
    }
    match f {
        Flow::DiscardOne => g.hand = hand_with(vec![c(7, Suit::Clubs)]),
        Flow::DiscardFaces => g.hand = hand_with(vec![c(13, Suit::Spades), c(12, Suit::Hearts), c(11, Suit::Clubs)]),
        Flow::UseHangedGlass => {
            g.hand = hand_with(vec![en(7, Suit::Spades, Enhancement::Glass), en(7, Suit::Hearts, Enhancement::Glass)])
        }
        Flow::UseHangedFace => g.hand = hand_with(vec![c(13, Suit::Spades), c(7, Suit::Hearts)]),
        Flow::UseFamiliar | Flow::UsePlanet | Flow::UseTarot => g.hand = hand_with(vec![c(7, Suit::Spades)]),
        _ => {}
    }
    if f == Flow::LossSave {
        g.hands_left = 1;
    }
}

/// Perform the flow's action once.
fn act(f: Flow, g: &mut Game, key: Option<&str>) {
    if f == Flow::PlayMixed {
        // Two Pairs then a lone card: the lone card is NOT the most-played hand
        // (Obelisk) and a different type from the last hand (Mouth-style).
        for sub in [Flow::PlayPair7, Flow::PlayPair7, Flow::PlaySingle6] {
            act(sub, g, key);
        }
        return;
    }
    arm(f, g);
    if let Some(front) = play_cards(f) {
        let n = front.len();
        g.play((0..n).collect());
        return;
    }
    match f {
        Flow::Add => g.debug_add_joker(key.unwrap_or("j_joker"), None),
        Flow::BlindSmall | Flow::BlindBoss | Flow::BlindSmallFull | Flow::BlindBossFull => g.select_blind(),
        Flow::DiscardOne => g.discard(vec![0]),
        Flow::DiscardFaces => g.discard(vec![0, 1, 2]),
        Flow::EndSmall | Flow::EndBoss => {
            g.chips = g.blind.as_ref().unwrap().chips;
            g.end_round();
        }
        Flow::SellSelf | Flow::SellSelfBoss => {
            g.sell_joker(0);
        }
        Flow::SellOther => {
            g.sell_joker(1);
        }
        Flow::Skip => g.skip_blind(),
        Flow::Reroll => {
            g.reroll();
        }
        Flow::PackSkip => {
            // Open the first pack, then skip it.
            if g.state == State::Shop && g.shop.as_ref().is_some_and(|s| !s.boosters.is_empty()) {
                g.dollars = g.dollars.max(60.0);
                if g.buy_pack(0) {
                    g.pack_skip();
                }
            }
        }
        Flow::UsePlanet => use_consumable(g, "c_pluto", vec![]),
        Flow::UseTarot => use_consumable(g, "c_hermit", vec![]),
        Flow::UseHangedGlass => use_consumable(g, "c_hanged_man", vec![0, 1]),
        Flow::UseHangedFace => use_consumable(g, "c_hanged_man", vec![0]),
        Flow::UseFamiliar => use_consumable(g, "c_familiar", vec![]),
        Flow::EndShop => g.end_shop(),
        Flow::Rounds => {
            // One whole round cycle: blind, win, cash out, leave the shop.
            if g.state == State::BlindSelect {
                g.select_blind();
                g.chips = g.blind.as_ref().unwrap().chips;
                g.end_round();
                g.cash_out();
                g.end_shop();
            }
        }
        _ => {}
    }
}

fn use_consumable(g: &mut Game, key: &str, targets: Vec<usize>) {
    g.debug_add_consumable(key);
    let i = g.consumables.len() - 1;
    g.use_consumable(i, targets);
}

/// One flow run: snapshot before / after `n` acts.
fn run(f: Flow, key: Option<&str>, prob: f64, n: usize) -> (Snap, Snap) {
    let mut g = setup(f, key, prob);
    arm(f, &mut g);
    let before = snap(&g, key);
    for _ in 0..n {
        act(f, &mut g, key);
    }
    let after = snap(&g, key);
    (before, after)
}

/// `with - baseline` change of every field for a flow (the joker's effect).
#[derive(Clone, Debug, Default)]
pub struct Eff {
    pub d: Vec<f64>,
    /// Raw with-joker and baseline deltas (diagnostics).
    pub with: Vec<f64>,
    pub base: Vec<f64>,
    /// Own-value change of the probed joker over the flow; `None` if the
    /// joker left the board (or was never watched).
    pub dv: Option<Jv>,
    pub v0: Option<Jv>,
}

type BaseKey = (Flow, u64, usize, String);
static BASE: Mutex<Option<HashMap<BaseKey, Vec<f64>>>> = Mutex::new(None);

fn deltas(b: &Snap, a: &Snap) -> Vec<f64> {
    (0..N).map(|i| a.v[i] - b.v[i]).collect()
}

fn baseline(f: Flow, prob: f64, n: usize) -> Vec<f64> {
    let key = (f, prob.to_bits(), n, super::probe_seed());
    {
        let mut m = BASE.lock().unwrap();
        if let Some(v) = m.get_or_insert_with(HashMap::new).get(&key) {
            return v.clone();
        }
    }
    let (b, a) = run(f, None, prob, n);
    let d = deltas(&b, &a);
    BASE.lock().unwrap().as_mut().unwrap().insert(key, d.clone());
    d
}

pub fn effect(f: Flow, key: &str, prob: f64, n: usize) -> Eff {
    let (b, a) = run(f, Some(key), prob, n);
    let w = deltas(&b, &a);
    let base = baseline(f, prob, n);
    let d: Vec<f64> = w.iter().zip(&base).map(|(x, y)| x - y).collect();
    let dv = match (b.jv, a.jv) {
        (Some(x), Some(y)) => Some(Jv {
            gain: y.gain - x.gain,
            chips: y.chips - x.chips,
            mult: y.mult - x.mult,
            x: y.x - x.x,
            sell: y.sell - x.sell,
            dollar: y.dollar - x.dollar,
        }),
        _ => None,
    };
    Eff { d, with: w, base, dv, v0: b.jv }
}

impl Eff {
    fn f(&self, name: &str) -> f64 {
        self.d[fi(name)]
    }
    fn gain(&self) -> f64 {
        self.dv.map(|j| j.gain).unwrap_or(0.0)
    }
}

/// Scaling triggers `(column name, flow, acts, repeatable)`.
const TRIGGERS: [(&str, Flow, usize, bool); 26] = [
    ("play_pair", Flow::PlayPair7, 1, true),
    ("play_face_pair", Flow::PlayFacePair, 1, true),
    ("play_two_pair", Flow::PlayTwoPair, 1, true),
    ("play_straight", Flow::PlayStraight, 1, true),
    ("play_flush", Flow::PlayHeartsFlush, 1, true),
    ("play_4_cards", Flow::Play4Cards, 1, true),
    ("play_twos", Flow::PlayTwos, 1, true),
    ("play_lucky", Flow::PlayLucky, 1, true),
    ("play_glass", Flow::PlayGlass, 1, true),
    ("play_single", Flow::PlaySingle6, 1, true),
    ("play_mixed", Flow::PlayMixed, 1, true),
    ("discard", Flow::DiscardOne, 1, true),
    ("discard_faces", Flow::DiscardFaces, 1, true),
    ("discard_x25", Flow::DiscardOne, 25, false),
    ("sell_other", Flow::SellOther, 1, false),
    ("use_planet", Flow::UsePlanet, 1, true),
    ("use_tarot", Flow::UseTarot, 1, true),
    ("use_hanged_glass", Flow::UseHangedGlass, 1, true),
    ("destroy_face", Flow::UseHangedFace, 1, true),
    ("add_cards", Flow::UseFamiliar, 1, true),
    ("skip_blind", Flow::Skip, 1, false),
    ("reroll", Flow::Reroll, 1, true),
    ("skip_pack", Flow::PackSkip, 1, true),
    ("round_end", Flow::EndSmall, 1, false),
    ("boss_end", Flow::EndBoss, 1, false),
    ("rounds_x6", Flow::Rounds, 6, false),
];

fn signed(x: f64, s: f64) -> f64 {
    super::enc(x, s)
}

/// Largest-magnitude value of `name` over `flows` (keeps its sign).
fn pick(eff: &HashMap<Flow, Eff>, flows: &[Flow], name: &str) -> f64 {
    let mut best = 0.0f64;
    for f in flows {
        let v = eff[f].f(name);
        if v.abs() > best.abs() {
            best = v;
        }
    }
    best
}

/// Emit the L2 columns of one joker.
pub fn flow_joker(key: &str, r: &mut Rec) {
    let open: HashMap<Flow, Eff> = ALL_FLOWS.iter().map(|&f| (f, effect(f, key, P_OPEN, 1))).collect();
    let shut: HashMap<Flow, Eff> = ALL_FLOWS.iter().map(|&f| (f, effect(f, key, P_SHUT, 1))).collect();

    // ---- add to deck: standing parameters
    let a = &open[&Flow::Add];
    r.put("add", "a_hand_size", signed(a.f("hand_size"), S3));
    r.put("add", "a_hands", signed(a.f("hands_reset"), S3));
    r.put("add", "a_discards", signed(a.f("discards_reset"), S3));
    r.put("add", "a_joker_slots", signed(a.f("joker_slots"), S3));
    r.put("add", "a_cons_slots", signed(a.f("cons_slots"), S3));
    r.put("add", "a_interest", signed(a.f("interest"), S3));
    r.put("add", "a_bankrupt", signed(a.f("bankrupt"), 20.0));
    r.put("add", "a_free_rerolls", signed(a.f("free_rerolls"), S3));
    r.put("add", "a_reroll_cost", signed(a.f("reroll_cost"), 5.0));
    // Oops! All 6s doubles `prob_normal`: measured at 1, so the delta is
    // `factor - 1` and the column is `ln(factor)`.
    r.put("add", "a_prob_ln", (1.0 + effect(Flow::Add, key, 1.0, 1).f("prob")).max(1e-9).ln());

    // ---- rule changers, probed through the engine's own rule flags
    rules(key, r);

    // ---- blind start (small or boss; whichever acts)
    // Creation counts come from the open-slot runs, parameter effects (hands,
    // discards, hand size, money, boss) from the slot-full runs where nothing
    // random can be created.
    let bl = [Flow::BlindSmall, Flow::BlindBoss];
    let blf = [Flow::BlindSmallFull, Flow::BlindBossFull];
    let bbf = &open[&Flow::BlindBossFull];
    r.put("blind", "b_hands", signed(pick(&open, &blf, "hands_left"), S3));
    r.put("blind", "b_discards", signed(pick(&open, &blf, "discards_left"), S3));
    r.put("blind", "b_dollars", enc_dollars(pick(&open, &blf, "dollars")));
    r.put("blind", "b_jokers", signed(pick(&open, &bl, "n_jokers"), S3));
    r.put("blind", "b_cons", signed(pick(&open, &bl, "n_cons"), S3));
    r.put("blind", "b_cards", signed(pick(&open, &bl, "n_cards"), S3));
    r.put("blind", "b_hand_size", signed(pick(&open, &blf, "hand_size"), S3));
    r.flag("blind", "b_boss_disabled", bbf.f("boss_disabled") > 0.0);
    r.put("blind", "b_blind_chips", signed(bbf.f("blind_chips") / 1000.0, S3));
    r.put(
        "blind",
        "b_value_gain",
        enc_gain(open[&Flow::BlindSmallFull].gain().max(bbf.gain())),
    );

    // ---- plays: side effects beyond the L1 score response
    let plays = [
        Flow::PlaySingle6,
        Flow::PlayFacePair,
        Flow::PlayEnhFive,
        Flow::PlayHeartsFlush,
        Flow::PlayPair7,
        Flow::BossPlay,
    ];
    r.put("play", "p_cons", signed(pick(&open, &plays, "n_cons"), S3));
    r.put("play", "p_cards", signed(pick(&open, &plays, "n_cards"), S3));
    r.put("play", "p_enh", signed(pick(&open, &plays, "n_enh"), S3));
    r.put("play", "p_gold", signed(pick(&open, &plays, "n_gold"), S3));
    r.put("play", "p_perma", signed(pick(&open, &plays, "perma_sum"), 100.0));
    r.put("play", "p_levels", signed(pick(&open, &plays, "level_sum"), S3));
    r.put("play", "p_dollars", enc_dollars(pick(&open, &plays, "dollars")));
    r.put("play", "p_jokers", signed(pick(&open, &plays, "n_jokers"), S3));
    r.flag("play", "p_boss_trigger_pays", open[&Flow::BossPlay].f("dollars") > 0.0);
    r.flag("play", "p_single_first_hand", {
        let s = &open[&Flow::PlaySingle6];
        s.f("n_cards") != 0.0 || s.f("n_cons") != 0.0
    });

    // ---- discards
    let ds = [Flow::DiscardOne, Flow::DiscardFaces];
    r.put("disc", "dc_dollars", enc_dollars(pick(&open, &ds, "dollars")));
    r.put("disc", "dc_cards", signed(pick(&open, &ds, "n_cards"), S3));
    r.put("disc", "dc_levels", signed(pick(&open, &ds, "level_sum"), S3));
    r.put("disc", "dc_cons", signed(pick(&open, &ds, "n_cons"), S3));
    r.put("disc", "dc_hand_size", signed(pick(&open, &ds, "hand_size"), S3));

    // ---- round end
    let eo = [Flow::EndSmall, Flow::EndBoss];
    let (es, eb) = (&open[&Flow::EndSmall], &open[&Flow::EndBoss]);
    r.put("eor", "e_dollars", enc_dollars(pick(&open, &eo, "eval_dollars")));
    r.put("eor", "e_dollars_boss_extra", enc_dollars(eb.f("eval_dollars") - es.f("eval_dollars")));
    r.put("eor", "e_sell_total", signed(pick(&open, &eo, "sell_total"), 10.0));
    r.put("eor", "e_jokers", signed(pick(&open, &eo, "n_jokers"), S3));
    r.put("eor", "e_hand_size", signed(pick(&open, &eo, "hand_size"), S3));
    r.put("eor", "e_cons", signed(pick(&open, &eo, "n_cons"), S3));
    r.put("eor", "e_cards", signed(pick(&open, &eo, "n_cards"), S3));
    r.flag("eor", "e_saves_from_loss", open[&Flow::LossSave].f("game_over") < 0.0);

    // ---- sell
    let (sa, sb) = (&open[&Flow::SellSelf], &open[&Flow::SellSelfBoss]);
    // The sold card's own sell value is the baseline's difference of sell values.
    let own = {
        let gx = setup(Flow::SellSelf, Some(key), P_OPEN);
        let gb = setup(Flow::SellSelf, None, P_OPEN);
        gx.joker_sell_value(0) - gb.joker_sell_value(0)
    };
    r.put("sell", "s_dollars", enc_dollars(sa.f("dollars") - own));
    r.put("sell", "s_tags", signed(sa.f("n_tags"), S3));
    r.put("sell", "s_jokers", signed(sa.f("n_jokers"), S3));
    r.put("sell", "s_cons", signed(sa.f("n_cons"), S3));
    r.flag("sell", "s_boss_disabled", sb.f("boss_disabled") > 0.0);

    // ---- other flows
    let sk = &open[&Flow::Skip];
    r.put("misc", "k_skip_tags", signed(sk.f("n_tags"), S3));
    r.put("misc", "k_skip_dollars", enc_dollars(sk.f("dollars")));
    let rr = &open[&Flow::Reroll];
    r.put("misc", "k_reroll_dollars", enc_dollars(rr.f("dollars")));
    r.put("misc", "k_reroll_free", signed(rr.f("free_rerolls"), S3));
    let pk = &open[&Flow::PackSkip];
    r.put("misc", "k_pack_cons", signed(pk.f("n_cons"), S3));
    r.put("misc", "k_pack_dollars", enc_dollars(pk.f("dollars")));
    let es2 = &open[&Flow::EndShop];
    r.put("misc", "k_endshop_cons", signed(es2.f("n_cons"), S3));
    r.put("misc", "k_endshop_slots", signed(es2.f("cons_slots"), S3));
    let up = &open[&Flow::UsePlanet];
    r.put("misc", "k_planet_dollars", enc_dollars(up.f("dollars")));
    r.put("misc", "k_planet_levels", signed(up.f("level_sum"), S3));
    r.put("misc", "k_tarot_cons", signed(open[&Flow::UseTarot].f("n_cons"), S3));
    r.put("misc", "k_hanged_cards", signed(open[&Flow::UseHangedGlass].f("n_cards"), S3));

    // ---- expiry: leaves the board by itself (luck gates shut)
    let rounds = effect(Flow::Rounds, key, P_SHUT, 6);
    r.flag("eor", "x_expires_rounds", rounds.dv.is_none());
    r.put("eor", "x_rounds_hand_size", signed(rounds.f("hand_size"), S3));
    let plays = effect(Flow::PlayPair7, key, P_SHUT, 25);
    r.flag("play", "x_expires_plays", plays.dv.is_none());

    // ---- luck in flows: some field (outside the luck-by-design flows) or the
    // joker's own value differs between shut and open gates
    let mut flow_gated = false;
    for f in ALL_FLOWS {
        let (o, s) = (&open[&f], &shut[&f]);
        let fields = o.d.iter().zip(&s.d).any(|(x, y)| (x - y).abs() > 1e-9);
        let value = (o.gain() - s.gain()).abs() > 1e-9
            || (o.dv.map(|j| j.dollar).unwrap_or(0.0) - s.dv.map(|j| j.dollar).unwrap_or(0.0)).abs() > 1e-9;
        if (fields && !luck_by_design(f)) || value {
            flow_gated = true;
        }
    }
    r.flag("luck", "luck_gated_flow", flow_gated);

    // ---- scaling: change of the joker's own value per trigger
    let mut curve = (0.0f64, 0.0f64); // (trigger delta, 5-trigger mean delta) of the dominant component
    let mut best_sell = 0.0f64;
    let mut best_dollar = 0.0f64;
    let mut grows = false;
    let mut decays = false;
    // Component (chips / mult / xmult) the strongest scaling trigger moves.
    let mut kind: (f64, [f64; 3]) = (0.0, [0.0; 3]);
    for (name, f, n, repeatable) in TRIGGERS {
        let x1 = effect(f, key, P_OPEN, n);
        let g1 = x1.gain();
        r.put("scale", format!("s_{name}"), enc_gain(g1));
        if let Some(dv) = x1.dv {
            if g1.abs() > kind.0 {
                kind = (g1.abs(), [dv.chips, dv.mult, dv.x]);
            }
            if dv.sell.abs() > best_sell.abs() {
                best_sell = dv.sell;
            }
            if dv.dollar.abs() > best_dollar.abs() {
                best_dollar = dv.dollar;
            }
            grows |= g1 > 1e-9 || dv.sell > 1e-9 || dv.dollar > 1e-9;
            decays |= g1 < -1e-9 || dv.sell < -1e-9 || dv.dollar < -1e-9;
            if repeatable {
                // Dominant raw component (chips, mult or x - 1) of the delta.
                let comps = [dv.chips, dv.mult, dv.x];
                let (k, mx) = comps
                    .iter()
                    .enumerate()
                    .fold((0, 0.0f64), |a, (i, v)| if v.abs() > a.1.abs() { (i, *v) } else { a });
                if mx.abs() > curve.0.abs() {
                    let x5 = effect(f, key, P_OPEN, 5);
                    let d5 = x5.dv.map(|j| [j.chips, j.mult, j.x][k]).unwrap_or(0.0);
                    curve = (mx, d5 / 5.0);
                }
            }
        }
    }
    r.put("scale", "s_sell_value", signed(best_sell, 5.0));
    r.put("scale", "s_dollar_bonus", enc_dollars(best_dollar));
    // Which component the scaling moves, by its share of the log gain.
    let comp_gain = [
        super::gain(kind.1[0], 0.0, 1.0).abs(),
        super::gain(0.0, kind.1[1], 1.0).abs(),
        if kind.1[2] != 0.0 { (1.0 + kind.1[2]).max(1e-9).ln().abs() } else { 0.0 },
    ];
    let top = comp_gain.iter().cloned().fold(0.0f64, f64::max);
    for (i, nm) in ["chips", "mult", "xmult"].iter().enumerate() {
        r.flag("scale", format!("s_kind_{nm}"), top > 0.0 && comp_gain[i] == top);
    }
    r.flag("scale", "s_grows", grows);
    r.flag("scale", "s_decays", decays);
    // Linearity of the strongest growth trigger: per-trigger delta over five
    // triggers relative to the first (0 = perfectly linear).
    let cv = if curve.0 != 0.0 { curve.1 / curve.0 - 1.0 } else { 0.0 };
    r.put("scale", "s_curve", cv.clamp(-1.0, 1.0));
    // Other jokers' sell values feed this joker (Swashbuckler).
    r.put("dep", "d_other_sell_value", enc_gain(other_sell_dep(key)));
}

/// Gain change of the slot-0 joker when another joker's sell value rises by 20
/// (the game re-derives Swashbuckler's mult from it before every read).
fn other_sell_dep(key: &str) -> f64 {
    let mut g = plain_game(P_OPEN);
    g.select_blind();
    add_jokers(&mut g, Some(key));
    let lo = jvalue(&g, 0, true).gain;
    if let Some(m) = g.joker_meta.get_mut(1) {
        m.extra_value += 20.0;
    }
    let hi = jvalue(&g, 0, true).gain;
    hi - lo
}

fn planet_card(s: &mut Game) -> GenCard {
    let cost = card_cost(&s.item_ctx, center_cost("c_pluto"), None);
    let seq = s.item_ctx.next_seq();
    GenCard {
        center_key: "c_pluto".into(),
        front_key: None,
        edition: None,
        cost,
        todo_pick: None,
        eternal: false,
        perishable: false,
        rental: false,
        seq,
        couponed: false,
    }
}

/// Rule-changer probes: hand evaluation under the engine's own `EvalContext`,
/// the scoring set, and the flags the game derives from owned jokers.
fn rules(key: &str, r: &mut Rec) {
    use Suit::*;
    let mut g = plain_game(1.0);
    g.select_blind();
    g.debug_add_joker(key, None);
    let ctx: EvalContext = g.eval_ctx();
    let top = |cards: &[Card]| evaluate_poker_hand(cards, ctx).top;
    // Four Fingers: four spades + an off-suit card is a Flush.
    let four = [c(2, Spades), c(4, Spades), c(7, Spades), c(9, Spades), c(3, Hearts)];
    r.flag("rule", "rule_four_fingers", top(&four) == Some(HandType::Flush));
    // Shortcut: a straight with single-rank gaps.
    let gap = [c(2, Spades), c(4, Hearts), c(5, Clubs), c(6, Diamonds), c(8, Spades)];
    r.flag("rule", "rule_shortcut", top(&gap) == Some(HandType::Straight));
    // Smeared: hearts and diamonds count as one suit.
    let red = [c(2, Hearts), c(4, Diamonds), c(7, Hearts), c(9, Diamonds), c(3, Hearts)];
    r.flag("rule", "rule_smeared", top(&red) == Some(HandType::Flush));
    // Splash: every played card scores.
    g.hand = hand_with(vec![c(7, Spades), c(7, Hearts), c(2, Clubs), c(4, Diamonds), c(9, Spades)]);
    let pv = g.preview_play(&[0, 1, 2, 3, 4], PreviewMode::LuckFree);
    r.flag("rule", "rule_splash", pv.scoring_mask.count_ones() == 5);
    let gl = g.joker_globals(&[]);
    r.flag("rule", "rule_pareidolia", gl.pareidolia);
    r.flag("rule", "rule_showman", g.item_ctx.showman);
    // Astronomer: a Planet card in the shop costs nothing.
    let mut s = plain_game(1.0);
    to_shop(&mut s);
    s.dollars = 60.0;
    let pc = planet_card(&mut s);
    if let Some(shop) = s.shop.as_mut() {
        if shop.jokers.is_empty() {
            shop.jokers.push(pc);
        } else {
            shop.jokers[0] = pc;
        }
    }
    s.debug_add_joker(key, None);
    let free = s.shop.as_ref().and_then(|sh| sh.jokers.first()).map(|c| c.cost == 0).unwrap_or(false);
    r.flag("rule", "rule_planets_free", free);
}
