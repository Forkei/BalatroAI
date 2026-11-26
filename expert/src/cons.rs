//! Consumables: which to use, on what, and when to hold.
//!
//! One function, [`plan`], answers "if I used this card now, would I, and on
//! which hand cards?". The shop uses it for held cards, the round-start rule for
//! tarots on the dealt hand, and the booster rules to rank the cards of an open
//! pack (a pack pick uses the card at once, so picking = using).
//!
//! Human rationale per family (sources: the card texts in `content.rs`; general
//! guides such as games.gg's economy primer for Hermit / Temperance timing, and
//! the usual advice to thin the deck and focus one suit):
//! * Planets always level up, so always use them (value = the engine's own
//!   score change from one more level on the deck's reference hands).
//! * Hermit doubles money up to $20: use when there is money to double.
//!   Temperance pays the jokers' total sell value: use when it is worth a reroll.
//! * Enhancement tarots go on the cards most likely to be played again: high
//!   rank, the deck's main suit, not already enhanced.
//! * Suit tarots only when they convert OFF-suit cards into the main suit.
//! * Death copies its rightmost target onto the other: only if the rightmost
//!   card is clearly better (the hand is sorted high to low, so that is rare).
//! * Hanged Man thins the worst cards while the deck is big enough.
//! * Spectrals with a clear upside only; the gambles (Ankh, Hex, Ectoplasm,
//!   Ouija, Sigil) are never used.

use crate::cx::Cx;
use crate::params::P;
use crate::view::calc::{self, Edit};
use crate::view::HandCard;
use balatro_engine::card::{Enhancement, Suit};
use balatro_engine::consumables::{highlight_limits, planet_hand};
use balatro_engine::game::State;

pub struct UsePlan {
    pub targets: Vec<usize>,
    pub value: f64,
}

/// Deck profile from the public full-deck multiset.
pub struct Profile {
    pub suit: [usize; 4],
    pub main: Suit,
    pub rank: [usize; 15],
}

fn suit_ix(s: Suit) -> usize {
    match s {
        Suit::Spades => 0,
        Suit::Hearts => 1,
        Suit::Clubs => 2,
        Suit::Diamonds => 3,
    }
}
const SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];

pub fn profile(cx: &Cx) -> Profile {
    let mut suit = [0usize; 4];
    let mut rank = [0usize; 15];
    for c in cx.v.full_deck() {
        if c.is_stone() {
            continue;
        }
        suit[suit_ix(c.suit)] += 1;
        rank[c.id as usize] += 1;
    }
    let mut best = 0;
    for i in 0..4 {
        if suit[i] > suit[best] {
            best = i;
        }
    }
    Profile { suit, main: SUITS[best], rank }
}

/// How much a hand card is worth keeping / enhancing: rank, main-suit fit,
/// what it already carries.
pub fn card_value(c: &HandCard, pr: &Profile) -> f64 {
    if c.face_down {
        return -9.0;
    }
    if c.enh == Enhancement::Stone {
        return -2.0;
    }
    let mut v = c.chips() / 11.0 * 1.5;
    if c.suit == pr.main {
        v += 1.0;
    }
    if pr.rank[c.rank as usize] >= 4 {
        v += 0.4;
    }
    if c.enh != Enhancement::None {
        v += 0.9;
    }
    if c.edition.is_some() {
        v += 1.0;
    }
    if c.seal.is_some() {
        v += 1.0;
    }
    v += c.perma / 30.0;
    v
}

fn free_joker_slot(cx: &Cx) -> bool {
    cx.v.jokers().len() < cx.v.joker_slots()
}

/// Level-up value of a planet's hand type (cached per board).
fn planet_value(cx: &mut Cx, key: &str) -> Option<f64> {
    let h = planet_hand(key)?;
    crate::jokerval::refresh(cx);
    if let Some(&x) = cx.mem.planet_values.get(&h.index()) {
        return Some(x);
    }
    let base = cx.mem.base_value.or_else(|| calc::board_value(&cx.v, &[]));
    cx.mem.base_value = base;
    let after = calc::board_value(&cx.v, &[Edit::Level(h, 1)]);
    let mut x = match (base, after) {
        (Some(b), Some(a)) => cx.p.f(P::DollarPerLn) * (a - b),
        _ => 0.0,
    };
    // Commit to a main hand: levels on the hand type the run already plays most
    // are worth more than the same ln-gain spread over types it rarely plays
    // (they compound with the discards and jokers built around it).
    let total = cx.v.hands_played_total().max(1) as f64;
    let share = cx.v.levels().get(h).played as f64 / total;
    x *= 1.0 + cx.p.f(P::PlanetFocus) * share;
    // A level is permanent board power, like a joker: the jokers' dollars per
    // ln-gain grow `CalcAnteGain` per ante (late antes need score), and
    // `PlanetAnteGain` gives planets that share of the same growth.
    let pag = cx.p.f(P::PlanetAnteGain);
    if pag > 0.0 {
        x *= 1.0 + pag * cx.p.f(P::CalcAnteGain) * (cx.v.ante() - 1).max(0) as f64;
    }
    cx.mem.planet_values.insert(h.index(), x);
    Some(x)
}

/// The planets a Celestial pack can show now (card texts / `get_current_pool`):
/// the nine base planets, a secret hand's planet (Planet X, Ceres, Eris) only
/// once that hand has been played, and never a planet that already exists in
/// the run (held in a consumable slot or on the shop shelf).
pub fn celestial_pool(cx: &Cx) -> Vec<&'static str> {
    use balatro_engine::hand_eval::HandType;
    let shop_keys: Vec<String> = cx.v.shop().map(|s| s.jokers.iter().map(|c| c.center_key.clone()).collect()).unwrap_or_default();
    balatro_engine::content::PLANETS
        .iter()
        .map(|c| c.key)
        .filter(|k| match planet_hand(k) {
            Some(h @ (HandType::FiveOfAKind | HandType::FlushHouse | HandType::FlushFive)) => cx.v.levels().get(h).played > 0,
            Some(_) => true,
            None => false,
        })
        .filter(|k| !cx.v.consumables().iter().any(|c| c.key == *k) && !shop_keys.iter().any(|s| s == k))
        .collect()
}

/// Telescope's forced first card: the planet of the most played visible hand
/// (strict `>` in hand order, as the game picks it); `None` before any hand.
fn telescope_planet(cx: &Cx) -> Option<&'static str> {
    if !cx.v.has_voucher("v_telescope") {
        return None;
    }
    let mut best = None;
    let mut tally = 0u32;
    for &h in balatro_engine::hand_eval::HAND_TYPES.iter() {
        let hl = cx.v.levels().get(h);
        if hl.visible && hl.played > tally {
            best = Some(h);
            tally = hl.played;
        }
    }
    let h = best?;
    balatro_engine::content::PLANETS.iter().map(|c| c.key).find(|k| planet_hand(k) == Some(h))
}

/// Expected total value of the `choose` best planets of a Celestial pack that
/// shows `size` distinct planets drawn uniformly from [`celestial_pool`]
/// (exact: every equally likely subset is enumerated; the pool has at most 12
/// planets). Telescope fixes the first card. Values are [`planet_gain`].
pub fn celestial_pack_ev(cx: &mut Cx, size: usize, choose: usize) -> f64 {
    let pool = celestial_pool(cx);
    let forced = telescope_planet(cx);
    let forced_val = forced.map(|k| planet_gain(cx, k));
    let rest: Vec<f64> = pool.iter().filter(|k| Some(**k) != forced).map(|k| planet_gain(cx, k)).collect();
    let draw = size.saturating_sub(forced.is_some() as usize).min(rest.len());
    let m = rest.len();
    let (mut sum, mut n) = (0.0, 0u64);
    let mut picks: Vec<f64> = Vec::with_capacity(size);
    for mask in 0u32..(1u32 << m) {
        if mask.count_ones() as usize != draw {
            continue;
        }
        picks.clear();
        picks.extend(forced_val);
        picks.extend((0..m).filter(|i| mask >> i & 1 == 1).map(|i| rest[i]));
        picks.sort_by(|a, b| b.partial_cmp(a).unwrap());
        sum += picks.iter().take(choose).sum::<f64>();
        n += 1;
    }
    if n == 0 { 0.0 } else { sum / n as f64 }
}

/// Value of one planet (used for shop buys and packs as well).
pub fn planet_gain(cx: &mut Cx, key: &str) -> f64 {
    planet_value(cx, key).unwrap_or(0.0) + 1.0
}

/// Plan the use of consumable `key`. `hand_visible`: a hand is dealt (round or
/// Arcana / Spectral pack). `bounds`: the env's (min, max) targets when the card
/// sits in a slot, `None` for a pack card (limits come from the card).
pub fn plan(cx: &mut Cx, key: &str, hand_visible: bool, bounds: Option<(i32, i32)>) -> Option<UsePlan> {
    let hand = cx.v.hand();
    let n = hand.len().min(8);
    let usable = |i: usize, c: &HandCard| i < n && !c.face_down && !c.debuff;
    let lim = highlight_limits(key);
    let (lo, hi) = match (bounds, lim) {
        (Some((l, h)), _) if l >= 0 => (l.max(0) as usize, h.max(0) as usize),
        (_, Some((mx, mn))) => (mn, mx),
        _ => (0, 0),
    };
    let plain = |value: f64| Some(UsePlan { targets: vec![], value });

    // ---- planets and Black Hole ------------------------------------------
    if planet_hand(key).is_some() {
        return plain(planet_gain(cx, key));
    }
    match key {
        "c_black_hole" => return plain(30.0),
        "c_hermit" => {
            let d = cx.v.dollars();
            return (d >= cx.p.f(P::HermitMinMoney)).then(|| UsePlan { targets: vec![], value: d.min(20.0) * 0.8 });
        }
        "c_temperance" => {
            let s: f64 = (0..cx.v.jokers().len()).map(|i| cx.v.joker_sell_value(i)).sum();
            return (s >= 4.0).then(|| UsePlan { targets: vec![], value: s.min(50.0) * 0.7 });
        }
        "c_judgement" | "c_soul" => {
            return free_joker_slot(cx).then(|| UsePlan { targets: vec![], value: if key == "c_soul" { 25.0 } else { 8.0 } });
        }
        "c_wraith" => {
            return (free_joker_slot(cx) && cx.v.dollars() < 9.0)
                .then(|| UsePlan { targets: vec![], value: 6.0 });
        }
        "c_wheel_of_fortune" => {
            return cx.v.jokers().iter().any(|j| j.edition.is_none()).then(|| UsePlan { targets: vec![], value: 4.0 });
        }
        "c_high_priestess" | "c_emperor" => {
            let free = cx.v.consumable_slots().saturating_sub(cx.v.consumables().len().saturating_sub(1));
            return (free >= 1).then(|| UsePlan { targets: vec![], value: 3.0 });
        }
        "c_immolate" => {
            return (hand_visible && hand.len() > 5 && cx.v.full_deck().len() as f64 >= cx.p.f(P::DeckThinMin) + 5.0)
                .then(|| UsePlan { targets: vec![], value: 8.0 });
        }
        "c_grim" => return (hand_visible && hand.len() > 1).then(|| UsePlan { targets: vec![], value: 4.0 }),
        "c_familiar" => return (hand_visible && hand.len() > 1).then(|| UsePlan { targets: vec![], value: 3.5 }),
        "c_incantation" => return (hand_visible && hand.len() > 1).then(|| UsePlan { targets: vec![], value: 3.0 }),
        // gambles and effects the bot cannot judge: never
        "c_ankh" | "c_hex" | "c_ectoplasm" | "c_ouija" | "c_sigil" | "c_fool" | "c_strength"
        | "c_tower" => return None,
        _ => {}
    }
    // ---- everything below needs hand targets -----------------------------
    if !hand_visible || hi == 0 || lo > hi {
        return None;
    }
    let pr = profile(cx);
    let mut cand: Vec<(usize, f64)> = hand
        .iter()
        .enumerate()
        .filter(|(i, c)| usable(*i, c))
        .map(|(i, c)| (i, card_value(c, &pr)))
        .collect();
    let take = |mut c: Vec<(usize, f64)>, k: usize| -> Vec<usize> {
        c.truncate(k);
        let mut t: Vec<usize> = c.into_iter().map(|(i, _)| i).collect();
        t.sort_unstable();
        t
    };
    // enhancement tarots: best plain cards
    let enhance = |key: &str| -> Option<f64> {
        Some(match key {
            "c_empress" => 4.0,
            "c_justice" => 3.5,
            "c_heirophant" => 3.0,
            "c_chariot" => 3.0,
            "c_devil" => 2.5,
            "c_magician" | "c_lovers" => 2.0,
            "c_aura" => 3.5,
            "c_cryptid" => 3.5,
            "c_deja_vu" => 4.0,
            "c_talisman" => 3.0,
            "c_medium" => 2.0,
            "c_trance" => 1.5,
            _ => return None,
        })
    };
    if let Some(val) = enhance(key) {
        let seal_or_ed = matches!(key, "c_aura" | "c_cryptid" | "c_deja_vu" | "c_talisman" | "c_medium" | "c_trance");
        cand.retain(|(i, _)| {
            let c = &hand[*i];
            if seal_or_ed {
                (key != "c_aura" || c.edition.is_none()) && (key == "c_aura" || key == "c_cryptid" || c.seal.is_none())
            } else {
                c.enh == Enhancement::None
            }
        });
        cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let k = hi.min(cand.len());
        if k < lo.max(1) {
            return None;
        }
        // single-target spectrals take exactly one; tarots take up to the limit
        let k = if seal_or_ed { 1 } else { k };
        return Some(UsePlan { targets: take(cand, k), value: val });
    }
    match key {
        "c_star" | "c_moon" | "c_sun" | "c_world" => {
            let s = match key {
                "c_star" => Suit::Diamonds,
                "c_moon" => Suit::Clubs,
                "c_sun" => Suit::Hearts,
                _ => Suit::Spades,
            };
            if s != pr.main || cx.p.f(P::SuitTarot) <= 0.0 {
                return None;
            }
            cand.retain(|(i, _)| hand[*i].suit != s);
            cand.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let k = hi.min(cand.len());
            (k >= 2).then(|| UsePlan { targets: take(cand, k), value: 3.0 })
        }
        "c_death" => {
            // rightmost target is the source: need a pair a < b with b better
            let mut best: Option<(usize, usize, f64)> = None;
            for a in 0..n {
                for b in a + 1..n {
                    if !usable(a, &hand[a]) || !usable(b, &hand[b]) {
                        continue;
                    }
                    let g = card_value(&hand[b], &pr) - card_value(&hand[a], &pr);
                    if best.map(|x| g > x.2).unwrap_or(true) {
                        best = Some((a, b, g));
                    }
                }
            }
            best.filter(|x| x.2 >= 1.0).map(|(a, b, g)| UsePlan { targets: vec![a, b], value: g })
        }
        "c_hanged_man" => {
            if (cx.v.full_deck().len() as f64) <= cx.p.f(P::DeckThinMin) {
                return None;
            }
            cand.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let worst: Vec<(usize, f64)> = cand.into_iter().filter(|x| x.1 < 0.9).take(hi).collect();
            (!worst.is_empty()).then(|| UsePlan { targets: take(worst, hi), value: 2.0 })
        }
        _ => None,
    }
}

/// Use-threshold of a consumable key: tarots / planets vs spectrals.
pub fn use_min(cx: &Cx, key: &str) -> f64 {
    if key.starts_with("c_") && balatro_engine::consumables::consumable_set(key)
        == Some(balatro_engine::consumables::ConsumableSet::Spectral)
    {
        cx.p.f(P::SpectralUseMin)
    } else {
        cx.p.f(P::TarotUseMin)
    }
}

/// First held consumable worth using now. `in_round`: SelectingHand (targets
/// allowed); otherwise only untargeted cards are used.
pub fn best_held_use(cx: &mut Cx, in_round: bool) -> Option<(usize, UsePlan)> {
    let n = cx.v.consumables().len().min(4);
    let mut best: Option<(usize, UsePlan)> = None;
    for i in 0..n {
        if !cx.legal.consumable_use[i] {
            continue;
        }
        let key = cx.v.consumables()[i].key.clone();
        let b = cx.legal.use_target_bounds[i];
        let targeted = b[1] > 0;
        if targeted && !in_round {
            continue;
        }
        let hand_visible = in_round && cx.v.state() == State::SelectingHand;
        if let Some(pl) = plan(cx, &key, hand_visible, Some((b[0], b[1]))) {
            if pl.value >= use_min(cx, &key) && pl.targets.len() as i32 >= b[0].max(0) && pl.targets.len() as i32 <= b[1].max(0)
                && best.as_ref().map(|x| pl.value > x.1.value).unwrap_or(true)
            {
                best = Some((i, pl));
            }
        }
    }
    best
}
