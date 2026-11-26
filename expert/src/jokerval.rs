//! Joker valuation: the engine as the calculator plus written knowledge for what
//! an immediate score cannot see.
//!
//! `value(offer) = DollarPerLn * [board(with offer) - board(now)] + unseen(offer)`
//!
//! `board(.)` is the engine's hand-independent macro objective: the weighted mean
//! ln-score of reference hands (every hand type the PUBLIC deck can form, with
//! the deck's real enhancements / editions / seals, weighted by how often the run
//! played that type plus a prior), maximised over the joker order. It therefore
//! "does what a person does": reads the card, asks what it does for the hands my
//! deck and levels actually make, and seats it where it multiplies best. The
//! `unseen` part (`knowledge.rs` classes x `P` magnitudes) adds what that cannot
//! see: income, growth, hand size / discards, saves, penalties.
//!
//! Owned jokers get the same number computed as the loss from removing them, so
//! a swap compares like with like.

use crate::cx::Cx;
use crate::economy::horizon;
use crate::knowledge::{decay_life, econ_dynamic, is_inert, joker_info, score_kind, shop_state_flattered};
use crate::params::P;
use crate::view::calc::{self, Edit};
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_engine::item_gen::Edition as GenEdition;

/// Order-independent signature of everything the cached values depend on.
pub fn board_sig(cx: &Cx) -> u64 {
    let v = &cx.v;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut mix = |x: u64| {
        h = (h ^ x).wrapping_mul(0x0000_0100_0000_01B3);
        h ^= h >> 31;
    };
    let mut js = 0u64;
    for j in v.jokers() {
        let mut x = j.sort_id ^ ((j.edition.map(|e| e as u64 + 1).unwrap_or(0)) << 40);
        for b in j.kind.key().bytes() {
            x = (x ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
        js = js.wrapping_add(x.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    }
    mix(js);
    for t in HAND_TYPES.iter() {
        let l = v.levels().get(*t);
        mix(l.level as u64 | ((l.played as u64) << 16));
    }
    mix(v.draw_pile_len() as u64 + 1000 * v.hand_len() as u64);
    mix(v.ante() as u64);
    h | 1
}

/// Refresh the caches when the board changed.
pub fn refresh(cx: &mut Cx) {
    let s = board_sig(cx);
    if cx.mem.sig != s {
        cx.mem.sig = s;
        cx.mem.invalidate();
    }
}

fn base_value(cx: &mut Cx) -> Option<f64> {
    refresh(cx);
    if cx.mem.base_value.is_none() {
        cx.mem.base_value = calc::board_value(&cx.v, &[]);
    }
    cx.mem.base_value
}

/// Per-joker unseen value in dollars (see module docs).
pub fn unseen(cx: &Cx, key: &str, perishable: bool, rental: bool) -> f64 {
    let info = joker_info(key);
    let v = &cx.v;
    let p = cx.p;
    let h = horizon(cx);
    let mut econ = info.econ as f64;
    if matches!(key, "j_cloud_9" | "j_to_the_moon" | "j_satellite" | "j_rocket" | "j_egg") {
        let nines = v.full_deck().iter().filter(|c| c.id == 9 && !c.is_stone()).count();
        econ += econ_dynamic(key, nines, v.dollars(), v.interest_cap(), v.planets_used(), v.bosses_beaten());
    }
    let econ_fade = (1.0 - p.f(P::EconFade) * (v.ante() - 1).max(0) as f64).clamp(0.1, 1.0);
    let mut val = econ * h * p.f(P::EconWeight) * econ_fade;
    let fade = (1.0 - p.f(P::ScaleDecay) * (v.ante() - 2).max(0) as f64).clamp(0.2, 1.0);
    let mut growth = match info.scale {
        1 => p.f(P::ScaleLv1),
        2 => p.f(P::ScaleLv2),
        3 => p.f(P::ScaleLv3),
        _ => 0.0,
    } * fade;
    if perishable {
        growth *= p.f(P::PerishFrac);
    }
    val += growth;
    val += match info.util {
        1 => p.f(P::UtilLv1),
        2 => p.f(P::UtilLv2),
        3 => p.f(P::UtilLv3),
        n if n < 0 => -p.f(P::BadPenalty) * (-n) as f64,
        _ => 0.0,
    };
    if rental {
        val -= p.f(P::RentalDollars) * h * 0.8;
    }
    if score_kind(key) == 2 {
        val += p.f(P::XmultBonus);
    }
    val
}

/// Dollars per unit of ln-score gain, growing with the ante.
pub fn calc_scale(cx: &Cx) -> f64 {
    cx.p.f(P::DollarPerLn) * (1.0 + cx.p.f(P::CalcAnteGain) * (cx.v.ante() - 1).max(0) as f64)
}

/// Factor on the calculator part of a joker's value for what the shop-state
/// calculation cannot see: decay (only the rounds it will still be there count,
/// over the horizon; `DecayWeight`) and a flattering shop state (Banner, Blue
/// Joker; `ShopStateFrac`). 1 with both parameters at their neutral values.
pub fn calc_factor(cx: &Cx, key: &str) -> f64 {
    let mut f = 1.0;
    if let Some(life) = decay_life(key) {
        let keep = (life / horizon(cx)).min(1.0);
        f *= 1.0 - cx.p.f(P::DecayWeight) * (1.0 - keep);
    }
    if shop_state_flattered(key) {
        f *= cx.p.f(P::ShopStateFrac);
    }
    if score_kind(key) == 1 {
        f *= (1.0 - cx.p.f(P::FlatFade) * (cx.v.ante() - 1).max(0) as f64).max(0.3);
    }
    f
}

/// Dollar value of ADDING a joker to the board (price not subtracted).
pub fn offer_value(
    cx: &mut Cx,
    key: &str,
    edition: Option<GenEdition>,
    eternal: bool,
    perishable: bool,
    rental: bool,
) -> f64 {
    if is_inert(key) {
        return -1.0e9;
    }
    let ck = format!("{key}|{:?}|{}{}{}", edition, eternal as u8, perishable as u8, rental as u8);
    refresh(cx);
    if let Some(&x) = cx.mem.cand_values.get(&ck) {
        return x;
    }
    let base = base_value(cx);
    let edit = Edit::AddJoker { key: key.to_string(), edition, eternal, perishable, rental };
    let after = calc::board_value(&cx.v, &[edit]);
    let mut calc_part = match (base, after) {
        (Some(b), Some(a)) => calc_scale(cx) * (a - b),
        // No reference hand (tiny deck): the calculator is silent.
        _ => 0.0,
    };
    if perishable {
        calc_part *= cx.p.f(P::PerishFrac);
    }
    let cf = calc_factor(cx, key);
    if cf != 1.0 {
        calc_part *= cf;
    }
    let val = calc_part + unseen(cx, key, perishable, rental);
    cx.mem.cand_values.insert(ck, val);
    val
}

/// Dollar value of every owned joker (marginal contribution + unseen), slot order.
pub fn owned_values(cx: &mut Cx) -> Vec<f64> {
    refresh(cx);
    if let Some(v) = &cx.mem.owned_values {
        return v.clone();
    }
    let base = base_value(cx);
    let n = cx.v.jokers().len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (key, per, rent) = {
            let j = &cx.v.jokers()[i];
            (j.kind.key(), j.perishable, j.rental)
        };
        let after = calc::board_value(&cx.v, &[Edit::SellJoker(i)]);
        let mut calc_part = match (base, after) {
            (Some(b), Some(a)) => calc_scale(cx) * (b - a),
            _ => 0.0,
        };
        let cf = calc_factor(cx, key);
        if cf != 1.0 {
            calc_part *= cf;
        }
        let expired = cx.v.jokers()[i].perishable && cx.v.jokers()[i].perish_tally == 0;
        let val = if expired { -5.0 } else { calc_part + unseen(cx, key, per, rent) };
        out.push(val);
    }
    cx.mem.owned_values = Some(out.clone());
    out
}

/// The sellable owned joker with the lowest value, if any: (slot, value).
pub fn weakest_sellable(cx: &mut Cx) -> Option<(usize, f64)> {
    let vals = owned_values(cx);
    (0..vals.len())
        .filter(|&i| i < cx.legal.joker_sell.len() && cx.legal.joker_sell[i])
        .map(|i| (i, vals[i]))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
}

/// Geometric-mean score of a typical clean play of the current board (cached).
pub fn typical(cx: &mut Cx) -> f64 {
    base_value(cx).map(f64::exp).unwrap_or(0.0)
}
