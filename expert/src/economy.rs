//! Money, time horizon and build adequacy.
//!
//! Human rationale: interest pays $1 per $5 held up to a cap, so cash kept at a
//! round's end is a small guaranteed return; early on a joker is worth more than
//! interest (the run is decided by how fast the board grows), later the cap is
//! worth keeping, and in the last rounds money has no future so it is spent.
//! Build adequacy is the question a player asks before skipping or spending:
//! "does my board beat what is coming?".

use crate::cx::Cx;
use crate::params::P;
use crate::view::{calc, PublicView};
use crate::knowledge::boss_pace;
use balatro_engine::game::{BlindKind, BlindState};

/// Blinds still to play this ante plus all the blinds of the later antes up to
/// the winning one.
pub fn rounds_left(v: &PublicView) -> f64 {
    let live = v
        .blind_states()
        .iter()
        .filter(|s| matches!(s, BlindState::Select | BlindState::Upcoming | BlindState::Current))
        .count() as f64;
    live + 3.0 * (v.win_ante() - v.ante()).max(0) as f64
}

/// Rounds over which income / growth is counted.
pub fn horizon(cx: &Cx) -> f64 {
    rounds_left(&cx.v).min(cx.p.f(P::HorizonCap)).max(1.0)
}

/// Dollars to keep after shopping (interest bracket multiples), fading out when
/// the run is nearly over.
pub fn reserve(cx: &mut Cx) -> f64 {
    let v = cx.v;
    if v.no_interest() {
        return 0.0;
    }
    let mut r = (cx.p.f(P::ReserveBase) + cx.p.f(P::ReservePerAnte) * (v.ante() - 1).max(0) as f64)
        .min(v.interest_cap());
    let fade = cx.p.f(P::ReserveLateRounds);
    let rl = rounds_left(&v);
    if fade > 0.0 && rl < fade {
        r *= rl / fade;
    }
    // A board that cannot beat what is coming gains nothing from interest:
    // spend (jokers, rerolls, packs) while the run is still alive.
    let spend = cx.p.f(P::AdeqSpend);
    if spend > 0.0 && r > 0.0 {
        let typical = crate::jokerval::typical(cx);
        let ad = adequacy_of_blind(cx, typical, BlindKind::Boss);
        r *= (ad / spend).clamp(0.0, 1.0);
    }
    (r / 5.0).floor() * 5.0
}

/// Requirement of the next blind to be played (Small / Big / Boss on deck).
pub fn next_requirement(v: &PublicView) -> f64 {
    requirement_of(v, v.blind_on_deck())
}

/// Chip requirement of this ante's `kind` blind.
pub fn requirement_of(v: &PublicView, kind: BlindKind) -> f64 {
    v.requirements().chips[kind as usize]
}

/// The boss whose rules apply to `kind` right now: only the Boss blind, and
/// only once the game has shown which boss it is (a boss that is not yet
/// revealed cannot be planned for).
pub fn boss_of(v: &PublicView, kind: BlindKind) -> Option<String> {
    if kind != BlindKind::Boss {
        return None;
    }
    v.boss_state().map(|b| b.key.clone()).or_else(|| v.boss_key().map(|k| k.to_string()))
}

/// Build adequacy against a requirement: the typical clean-play score times the
/// hands in a round times the share of hands that land it, over the
/// requirement. `>= 1` means the board is expected to clear it.
pub fn adequacy(cx: &Cx, typical: f64, req: f64) -> f64 {
    adequacy_vs(cx, typical, req, None)
}

/// [`adequacy`] against a blind played under boss `boss`: the hands the boss
/// leaves (The Needle: one) and its pace factor ([`boss_pace`], weighted by
/// `BossPace`) replace the plain "hands in a round x `HitFactor`". Ignoring the
/// boss let the ESP rate a board 1.98 adequate (on average) on the 63 White
/// games it lost to the Needle, with up to $129 unspent.
pub fn adequacy_vs(cx: &Cx, typical: f64, req: f64, boss: Option<&str>) -> f64 {
    if req <= 0.0 {
        return 99.0;
    }
    let hpr = cx.v.hands_per_round() as f64;
    let (hands, hit) = match boss {
        Some(k) => {
            let (h, f) = boss_pace(k);
            let h = h.map(|h| h as f64).unwrap_or(hpr);
            (hpr + cx.p.f(P::BossHands) * (h - hpr), 1.0 - cx.p.f(P::BossPace) * (1.0 - f))
        }
        None => (hpr, 1.0),
    };
    typical * hands.max(1.0) * cx.p.f(P::HitFactor) * hit / req
}

/// Adequacy of a typical play against this ante's `kind` blind, boss-aware.
pub fn adequacy_of_blind(cx: &Cx, typical: f64, kind: BlindKind) -> f64 {
    let boss = boss_of(&cx.v, kind);
    adequacy_vs(cx, typical, requirement_of(&cx.v, kind), boss.as_deref())
}

/// Adequacy of the CURRENT board against `req` (one macro evaluation).
pub fn board_adequacy(cx: &Cx, req: f64) -> f64 {
    let typical = calc::typical_score(&cx.v, &[]);
    adequacy(cx, typical, req)
}

/// Adequacy of the CURRENT board against the blind being played, with that
/// blind's boss rules.
pub fn board_adequacy_in_play(cx: &Cx) -> f64 {
    let typical = calc::typical_score(&cx.v, &[]);
    let boss = cx.v.boss_state().map(|b| b.key.clone());
    adequacy_vs(cx, typical, cx.v.blind_chips(), boss.as_deref())
}
