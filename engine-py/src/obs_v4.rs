//! Observation v4 (docs/V4_DESIGN.md section 3, phases A and B; implemented
//! subset "v4.0"): the six appended float fields `sub_play`, `g_pv`, `shop_x`,
//! `pack_x`, `jokers_x`, `g_x`.
//!
//! Fairness contract of every column written here:
//! * a pure function of what the player sees or can compute from it; it never
//!   reads, advances or clones an RNG stream (the score preview is the engine's
//!   stateless `PreviewMode::LuckFree`);
//! * ZERO (not stale) when not applicable;
//! * face-down hand cards: a candidate play that contains a face-down card gets
//!   NO preview (all-zero row with `pv_ok = 0`), because the previewed score
//!   would reveal the hidden identity; so does every play while a face-down
//!   card stays in hand AND could change the score (a held-card joker, or a
//!   Steel card in the deck: `PlayPreview::held_hidden_matters`, decided from
//!   public information only). A hidden card that cannot matter leaves the
//!   other plays visible. `precise_facedown = false` restores the strict
//!   rule (any held face-down card blanks every row). The action mask still
//!   allows all of those plays.
//! * rows are in WINDOW slots (`core::HandPerm`): with a Cerulean Bell card
//!   forced outside the window the row of window subset `r` previews the real
//!   cards `perm(r)`.
//!
//! Called from `EnvCore::fill_obs` only when `EnvConfig::obs_version == 4`;
//! with version 3 these fields are never touched (they stay zero).

use crate::core::{EnvCore, ObsMut};
use crate::spec::*;
use balatro_engine::card::{Enhancement, Seal, Suit};
use balatro_engine::content;
use balatro_engine::game::{BlindKind, BlindState, State, RENTAL_RATE};
use balatro_engine::item_gen::center_set;
use balatro_engine::jokers::Joker;
use balatro_engine::jokers_wave5::{calculate_dollar_bonus, on_round_end, RoundEndState};
use balatro_engine::preview::{rows_for_hand, PlayPreview, Subset, SUBSETS};
use std::cell::RefCell;

thread_local! {
    /// Per-thread scratch for `Game::preview_subsets_into` (no allocation once
    /// warm). The preview is computed ONCE per observation and only in
    /// SelectingHand.
    static PV_BUF: RefCell<Vec<PlayPreview>> = const { RefCell::new(Vec::new()) };
}

/// `log2(1 + max(x, 0)) / 16`, finite for every f64 (score overflow in
/// endless play must not poison the observation with inf/NaN).
#[inline]
pub fn lg16(x: f64) -> f32 {
    let x = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0e300) };
    ((1.0 + x).log2() / 16.0) as f32
}

/// [`lg16`] for a blind requirement: NaN (ante >= 39, requirement overflowed and
/// `inf % inf` is NaN) is "never clearable", so it saturates HIGH like +inf
/// rather than reading as 0.
#[inline]
pub fn lg16_req(x: f64) -> f32 {
    if x.is_nan() { lg16(f64::INFINITY) } else { lg16(x) }
}

/// True when `x` is outside the range the log columns represent exactly: NaN or
/// above 1e300 (the clamp of [`lg16`] / [`slog`]). Drives `PV_OVERFLOW`.
#[inline]
fn beyond(x: f64) -> bool {
    !(x <= 1.0e300)
}

/// Direct-mapped memo of `lg16` for one preview fill. The 218 rows of a hand
/// repeat the same few chips / mult / score values (kickers change nothing), and
/// a libm `log2` per value is a measurable share of the row writing. Exact: a
/// hit returns the value `lg16` computed for the same bits.
struct LgMemo {
    keys: [u64; 128],
    vals: [f32; 128],
}

impl LgMemo {
    #[inline]
    fn new() -> LgMemo {
        LgMemo { keys: [u64::MAX; 128], vals: [0.0; 128] }
    }

    #[inline]
    fn lg16(&mut self, x: f64) -> f32 {
        let bits = x.to_bits();
        // Finite non-negative f64s never have all 64 bits set, so MAX = empty.
        let slot = (bits.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as usize;
        if self.keys[slot] == bits {
            return self.vals[slot];
        }
        let v = lg16(x);
        if x >= 0.0 {
            self.keys[slot] = bits;
            self.vals[slot] = v;
        }
        v
    }
}

/// `sign(d) * log2(1 + |d|) / div`.
#[inline]
fn slog(d: f64, div: f64) -> f32 {
    let d = if d.is_nan() { 0.0 } else { d.clamp(-1.0e300, 1.0e300) };
    if d == 0.0 {
        0.0
    } else {
        (d.signum() * (1.0 + d.abs()).log2() / div) as f32
    }
}

fn is_joker_key(key: &str) -> bool {
    center_set(key) == Some("Joker")
}

/// Fill all six v4 fields. Every slice of `o` must be zeroed on entry.
pub fn fill_v4(env: &EnvCore, o: &mut ObsMut<'_>) {
    let g = &env.game;
    if g.state == State::GameOver {
        // Zero (not stale) everywhere in a finished game.
        return;
    }
    fill_stickers(env, o);
    fill_jokers_x(env, o);
    fill_g_x(env, o);
    fill_preview_and_pace(env, o);
}

// ---------------------------------------------------------------------------
// shop_x / pack_x: stake stickers on offered jokers
// ---------------------------------------------------------------------------

fn fill_stickers(env: &EnvCore, o: &mut ObsMut<'_>) {
    let g = &env.game;
    if let Some(shop) = &g.shop {
        for (i, c) in shop.jokers.iter().take(MAX_SHOP_CARDS).enumerate() {
            if is_joker_key(&c.center_key) {
                let r = &mut o.shop_x[i * F_SHOP_X..(i + 1) * F_SHOP_X];
                r[SX_ETERNAL] = c.eternal as u8 as f32;
                r[SX_PERISHABLE] = c.perishable as u8 as f32;
                r[SX_RENTAL] = c.rental as u8 as f32;
            }
        }
    }
    if let Some(pack) = &g.pack {
        for (i, item) in pack.cards.iter().take(MAX_PACK).enumerate() {
            let c = &item.card;
            if is_joker_key(&c.center_key) {
                let r = &mut o.pack_x[i * F_SHOP_X..(i + 1) * F_SHOP_X];
                r[SX_ETERNAL] = c.eternal as u8 as f32;
                r[SX_PERISHABLE] = c.perishable as u8 as f32;
                r[SX_RENTAL] = c.rental as u8 as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// jokers_x: hidden per-joker state shown on the card
// ---------------------------------------------------------------------------

/// Loyalty Card `every` (game.lua j_loyalty_card extra = {Xmult = 4, every = 5}).
const LOYALTY_EVERY: i64 = 5;

/// What the Loyalty Card text shows: `ability.loyalty_remaining` (card.lua:332
/// sets it to `every` at creation; card.lua:3633 recomputes
/// `(every-1-(hands_played-hands_played_at_create)) % (every+1)` with the
/// PRE-increment `hands_played` on every scoring hand, so between hands the
/// displayed value corresponds to `n = hands_played_total - at_create` hands
/// already scored: `(every - n) mod (every+1)`; `n = 0` gives `every`, the
/// creation value). The text reads "Active!" at 0, and the X4 fires on the
/// NEXT scoring hand (the engine fires when the recomputed value equals
/// `every`, i.e. one hand after the display reached 0).
pub fn loyalty_display(hands_played_total: u32, hands_played_at_create: u32) -> i64 {
    let n = hands_played_total.saturating_sub(hands_played_at_create) as i64;
    (LOYALTY_EVERY - n).rem_euclid(LOYALTY_EVERY + 1)
}

fn fill_jokers_x(env: &EnvCore, o: &mut ObsMut<'_>) {
    let g = &env.game;
    let n = g.jokers.len().min(env.joker_cap());
    if n == 0 {
        return;
    }
    // Card tallies shown on Driver's License / Steel / Stone Joker / Cloud 9.
    let mut tallies: Option<[usize; 4]> = None; // enhanced, steel, stone, nines
    for i in 0..n {
        let j = &g.jokers[i];
        let meta = g.joker_meta.get(i);
        if meta.is_some_and(|m| m.placeholder) {
            continue; // inert stand-in: its real state is not modeled
        }
        let key: &str = meta.map(|m| m.key.as_str()).unwrap_or_else(|| j.kind.key());
        let row = if i < MAX_JOKERS {
            &mut o.jokers_x[i * F_JOKER_X..(i + 1) * F_JOKER_X]
        } else {
            let r = X5_JOKERS_X + (i - MAX_JOKERS) * F_JOKER_X;
            &mut o.x5[r..r + F_JOKER_X]
        };
        match key {
            "j_loyalty_card" => {
                row[JX_LOYALTY] = loyalty_display(g.hands_played_total, j.hands_played_at_create)
                    as f32
                    / (LOYALTY_EVERY + 1) as f32;
            }
            "j_invisible" => {
                row[JX_INVIS_ROUNDS] = j.invis_rounds as f32 / 2.0;
                row[JX_INVIS_READY] = (j.invis_rounds >= 2) as u8 as f32;
            }
            "j_todo_list" => {
                if let Some(h) = j.to_do_hand {
                    row[JX_TODO_HAND] = (h.index() + 1) as f32 / 12.0;
                }
            }
            "j_blueprint" | "j_brainstorm" => {
                // card.lua:4225-4238: Brainstorm copies G.jokers.cards[1],
                // Blueprint the card to its right; compatible iff the target
                // exists, is not the copier itself and its center is
                // blueprint_compat.
                let target = if key == "j_brainstorm" { Some(0) } else { Some(i + 1) };
                let ok = target
                    .filter(|&t| t < g.jokers.len() && t != i)
                    .map(|t| {
                        let tk: &str = g
                            .joker_meta
                            .get(t)
                            .map(|m| m.key.as_str())
                            .unwrap_or_else(|| g.jokers[t].kind.key());
                        content::JOKERS
                            .iter()
                            .find(|c| c.key == tk)
                            .is_some_and(|c| c.blueprint_compat)
                    })
                    .unwrap_or(false);
                row[JX_COPY_COMPAT] = ok as u8 as f32;
            }
            "j_drivers_license" | "j_steel_joker" | "j_stone" | "j_cloud_9" => {
                let t = tallies.get_or_insert_with(|| {
                    let mut t = [0usize; 4];
                    for c in g
                        .deck
                        .cards
                        .iter()
                        .chain(g.hand.iter())
                        .chain(g.discard_pile.iter())
                    {
                        if c.enhancement != Enhancement::None {
                            t[0] += 1;
                        }
                        if c.enhancement == Enhancement::Steel {
                            t[1] += 1;
                        }
                        if c.is_stone() {
                            t[2] += 1;
                        }
                        // get_id: a (non-vampired) Stone card has no rank.
                        if !(c.is_stone() && !c.vampired) && c.id == 9 {
                            t[3] += 1;
                        }
                    }
                    t
                });
                let v = match key {
                    "j_drivers_license" => t[0],
                    "j_steel_joker" => t[1],
                    "j_stone" => t[2],
                    _ => t[3],
                };
                row[JX_TALLY] = v as f32 / 16.0;
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// g_x: game-level extras
// ---------------------------------------------------------------------------

fn suit_idx(s: Suit) -> usize {
    crate::core::suit_index(s)
}

/// Is a joker with this key owned, or offered in the open shop / open pack (the
/// real game prints the roll target on such a card)?
pub(crate) fn joker_visible(env: &EnvCore, key: &str) -> bool {
    let g = &env.game;
    if g.jokers.iter().enumerate().any(|(i, j)| {
        g.joker_meta
            .get(i)
            .map(|m| m.key == key)
            .unwrap_or_else(|| j.kind.key() == key)
    }) {
        return true;
    }
    let in_shop = g
        .shop
        .as_ref()
        .is_some_and(|s| s.jokers.iter().take(MAX_SHOP_CARDS).any(|c| c.center_key == key));
    let in_pack = g
        .pack
        .as_ref()
        .is_some_and(|p| p.cards.iter().take(MAX_PACK).any(|it| it.card.center_key == key));
    in_shop || in_pack
}

/// The blind whose payout the projection is about, as (kind, reward $).
fn payout_blind(env: &EnvCore) -> Option<(BlindKind, f64)> {
    let g = &env.game;
    if let Some(bl) = &g.blind {
        return Some((bl.kind, bl.dollars));
    }
    let kind = env.blind_on_deck();
    let d = match kind {
        BlindKind::Small => 3.0,
        BlindKind::Big => 4.0,
        BlindKind::Boss => content::BLINDS
            .iter()
            .find(|b| b.key == g.boss)
            .map(|b| b.dollars as f64)
            .unwrap_or(5.0),
    };
    // `no_blind_reward[type]`: the Red stake's Small blind and the challenge rules
    // (`Game::no_blind_reward`, blind.lua:84).
    let d = if g.no_blind_reward(kind) { 0.0 } else { d };
    Some((kind, d))
}

/// Projected end-of-round payout (dollars) if the blind in play (SelectingHand)
/// or on deck (BlindSelect / Shop / PackOpen) is beaten. RoundEval reports the
/// pending `round_eval_dollars` exactly.
///
/// No non-mutating path exists in the engine (`Game::end_round` mutates and
/// is private), so this replays its money lines (game.rs end_round /
/// state_events.lua:1135-1208) from public state: blind reward (only if
/// beaten), `money_per_hand` per hand left (one hand is consumed by the
/// clearing play in SelectingHand), `money_per_discard`, per-joker round-end
/// dollars (`calculate_dollar_bonus`), the Investment tag after a boss, and
/// interest on the dollars left after rental upkeep and held Gold cards.
/// Not modeled: Blue Seal consumables, Anaglyph's Double Tag, Egg/Gift sell
/// value growth (none of them pays dollars at round end).
fn projected_payout(env: &EnvCore) -> f64 {
    let g = &env.game;
    match g.state {
        State::GameOver => return 0.0,
        State::RoundEval => return g.round_eval_dollars,
        _ => {}
    }
    let Some((kind, blind_dollars)) = payout_blind(env) else {
        return 0.0;
    };
    let live = g.state == State::SelectingHand;
    // The clearing play consumes one hand.
    let hands = g.hands_left.saturating_sub(1);
    let mut d = blind_dollars;
    // The hands row is skipped by the challenge rule `no_extra_hand_money` (state_events.lua:1165).
    if !g.challenge_rule("no_extra_hand_money") {
        d += hands as f64 * g.money_per_hand;
    }
    if let (true, Some(mpd)) = (g.discards_left > 0, g.money_per_discard) {
        d += g.discards_left as f64 * mpd;
    }
    // Joker round-end dollars.
    let nine_tally = if g.jokers.iter().any(|j| j.kind.key() == "j_cloud_9") {
        g.deck
            .cards
            .iter()
            .chain(g.hand.iter())
            .chain(g.discard_pile.iter())
            .filter(|c| !(c.is_stone() && !c.vampired) && c.id == 9)
            .count() as u32
    } else {
        0
    };
    let res = RoundEndState {
        discards_used: if live { g.discards_used } else { 0 },
        discards_left: g.discards_left,
        planets_used: g.planets_used.len() as u32,
        nine_tally,
    };
    // end_round order (game.rs): the end-of-round joker pass runs first (Rocket
    // upgrades its payout after a boss, only if not debuffed AT THAT MOMENT),
    // then perishable tallies tick and every boss-inflicted joker debuff is
    // cleared (a perishable joker whose tally reached 0 stays debuffed), and
    // only then do the joker dollar bonuses pay.
    let mut js: Vec<Joker> = g.jokers.clone();
    on_round_end(&mut js, kind == BlindKind::Boss);
    for j in &mut js {
        if j.perishable && j.perish_tally > 0 {
            j.perish_tally -= 1;
        }
        j.debuff = j.perishable && j.perish_tally == 0;
    }
    for j in &js {
        if let Some(b) = calculate_dollar_bonus(j, &res) {
            d += b;
        }
    }
    if kind == BlindKind::Boss {
        d += 25.0
            * g.tags
                .iter()
                .filter(|t| !t.triggered && t.key == "tag_investment")
                .count() as f64;
    }
    // Interest base: rental upkeep comes out and held Gold cards pay first.
    let mut base = g.dollars - RENTAL_RATE * g.jokers.iter().filter(|j| j.rental).count() as f64;
    if live {
        // Each Mime (copies included) repeats a held card's end-of-round effect.
        let mimes = balatro_engine::preview::mime_retriggers(&g.jokers) as f64;
        for c in &g.hand {
            // A face-down card's enhancement is hidden: unknown cards are not
            // counted (the projection is a lower bound there).
            if !c.face_down && !c.debuff && c.enhancement == Enhancement::Gold {
                base += 3.0 * (1.0 + if c.seal == Some(Seal::Red) { 1.0 } else { 0.0 } + mimes);
            }
        }
    }
    if base >= 5.0 && !g.no_interest {
        d += g.interest_amount * (base / 5.0).floor().min(g.interest_cap / 5.0);
    }
    d
}

fn fill_g_x(env: &EnvCore, o: &mut ObsMut<'_>) {
    let g = &env.game;
    let x = &mut *o.g_x;
    let st = (g.stake.clamp(1, 8) - 1) as usize;
    x[GX_STAKE + st] = 1.0;
    // `all_eternal` (a challenge rule): every joker the shop makes is eternal.
    x[GX_ETERNAL_ON] = (g.item_ctx.enable_eternals_in_shop || g.item_ctx.all_eternal) as u8 as f32;
    x[GX_PERISHABLE_ON] = g.item_ctx.enable_perishables_in_shop as u8 as f32;
    x[GX_RENTAL_ON] = g.item_ctx.enable_rentals_in_shop as u8 as f32;
    // Stake ladder is cumulative (game.lua:2049-2059): Red+ Small pays $0,
    // Blue+ one fewer discard.
    // (`no_blind_reward(Small)` is that rule, plus the challenges' own `no_reward` entries.)
    x[GX_SMALL_NO_PAY] = g.no_blind_reward(BlindKind::Small) as u8 as f32;
    x[GX_ONE_LESS_DISCARD] = (g.stake >= 5) as u8 as f32;

    // Roll targets of The Idol / Mail-In Rebate / Ancient Joker / Castle. The
    // real game prints them on the joker card, so they are emitted only when
    // such a joker is owned or offered. `None` = no valid card: the Lua keeps
    // its Ace-of-Spades defaults (common_events.lua:2271-2325).
    if joker_visible(env, "j_idol") {
        let (rank, suit) = g.idol_card.unwrap_or((14, Suit::Spades));
        x[GX_IDOL_RANK] = (rank - 1) as f32 / 13.0;
        x[GX_IDOL_SUIT] = (suit_idx(suit) + 1) as f32 / 4.0;
    }
    if joker_visible(env, "j_mail") {
        x[GX_MAIL_RANK] = (g.mail_rank_id.unwrap_or(14) - 1) as f32 / 13.0;
    }
    if joker_visible(env, "j_ancient") {
        x[GX_ANCIENT_SUIT] = (suit_idx(g.ancient_suit.unwrap_or(Suit::Spades)) + 1) as f32 / 4.0;
    }
    if joker_visible(env, "j_castle") {
        x[GX_CASTLE_SUIT] = (suit_idx(g.castle_suit.unwrap_or(Suit::Spades)) + 1) as f32 / 4.0;
    }

    x[GX_PAYOUT] = (((1.0 + projected_payout(env).max(0.0).min(1.0e300)).log2()) / 8.0) as f32;

    if !g.no_interest && g.interest_cap > 0.0 {
        let d = g.dollars;
        if d < g.interest_cap {
            x[GX_TO_INTEREST] = ((5.0 - d.max(0.0).rem_euclid(5.0)) / 5.0) as f32;
        }
        x[GX_ABOVE_CAP] = (((d - g.interest_cap).max(0.0)) / 25.0).min(1.0) as f32;
    }
    x[GX_RENT_DUE] = (RENTAL_RATE * g.jokers.iter().filter(|j| j.rental).count() as f64 / 10.0) as f32;
}

// ---------------------------------------------------------------------------
// sub_play + g_pv
// ---------------------------------------------------------------------------

fn fill_preview_and_pace(env: &EnvCore, o: &mut ObsMut<'_>) {
    let g = &env.game;
    let pv = &mut *o.g_pv;
    let hands_round_live = g.state == State::SelectingHand;

    // ---- blind schedule (valid in every non-final state) ----
    let mut req = g.blind_requirements();
    if env.config.is_v5() && !req.boss_known && matches!(g.state, State::Shop | State::PackOpen) {
        // Revision 5: the shop right after a boss falls shows the next ante's
        // boss (Run Info > Blinds); its requirement is known.
        let mult = content::BLINDS
            .iter()
            .find(|b| b.key == g.boss)
            .map(|p| p.mult)
            .unwrap_or(2.0);
        req.chips[2] = balatro_engine::game::get_blind_amount(g.ante, g.scaling)
            * mult
            * g.ante_scaling as f64;
        req.boss_known = true;
    }
    pv[PV_L_REQ_SMALL] = lg16_req(req.chips[0]);
    pv[PV_L_REQ_BIG] = lg16_req(req.chips[1]);
    pv[PV_L_REQ_BOSS] = lg16_req(req.chips[2]);
    pv[PV_BOSS_KNOWN] = req.boss_known as u8 as f32;
    // Large-number flags: all stay 0 while every value is <= 1e300.
    let mut overflow = req.chips.iter().any(|&c| beyond(c)) || beyond(g.chips);
    let mut req_nan = req.chips.iter().any(|c| c.is_nan());
    if let Some(b) = &g.blind {
        overflow |= beyond(b.chips);
        req_nan |= b.chips.is_nan();
    }
    let live_blind = |s: BlindState| {
        s != BlindState::Defeated && s != BlindState::Skipped && s != BlindState::Hide
    };
    let mut ante_left = 0.0f64;
    let mut blinds_left = 0u32;
    for i in 0..3 {
        if live_blind(g.blind_states[i]) {
            blinds_left += 1;
            let cur = hands_round_live
                && g.blind_states[i] == BlindState::Current
                && g.blind.as_ref().is_some_and(|b| b.kind as usize == i);
            ante_left += match (&g.blind, cur) {
                (Some(b), true) => b.chips,
                _ => req.chips[i],
            };
        }
    }
    if hands_round_live {
        ante_left -= g.chips;
    }
    // NaN (a NaN requirement or NaN round chips): the ante can never be cleared.
    pv[PV_L_ANTE_LEFT] = lg16(if ante_left.is_nan() { f64::INFINITY } else { ante_left.max(0.0) });
    pv[PV_BLINDS_LEFT] = blinds_left as f32 / 3.0;
    if hands_round_live {
        pv[PV_HANDS_LEFT] = g.hands_left as f32 / 4.0;
        pv[PV_DISCARDS_LEFT] = g.discards_left as f32 / 4.0;
        pv[PV_HANDS_PLAYED] = g.hands_played_this_round as f32 / 4.0;
        pv[PV_DISCARDS_USED] = g.discards_used as f32 / 4.0;
        if let Some(bl) = &g.blind {
            // `chips - blind >= 0` is false for NaN and for inf - inf: the round
            // cannot be cleared, i.e. infinitely far from it (not 0 = cleared).
            let gap = bl.chips - g.chips;
            let remaining = if gap.is_nan() { f64::INFINITY } else { gap.max(0.0) };
            pv[PV_L_REMAINING] = lg16(remaining);
            pv[PV_L_PACE] = lg16(remaining / g.hands_left.max(1) as f64);
        }
    }
    pv[PV_JOKER_MOVES] = env.joker_moves as f32 / 4.0;

    pv[PV_OVERFLOW] = overflow as u8 as f32;
    pv[PV_REQ_NAN] = req_nan as u8 as f32;

    // ---- exact score preview (once, SelectingHand only) ----
    if !(hands_round_live && env.config.preview) {
        return;
    }
    // FACE-DOWN RULE shortcut: with a face-down card in hand every subset either
    // plays it or holds it. Strict rule: every row is zero, nothing to compute.
    // Precise rule: only when the hidden card can change the score; rows that
    // do not contain it are shown otherwise.
    let any_face_down = g.hand.iter().any(|c| c.face_down);
    if any_face_down && !env.config.precise_facedown {
        return;
    }
    let perm = env.hand_perm();
    PV_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        if perm.is_identity() {
            if env.config.auto_card_order {
                g.preview_subsets_best_order_into(&mut buf);
            } else {
                g.preview_subsets_into(&mut buf);
            }
        } else {
            // Window slots != real slots (Cerulean Bell card brought into the
            // window): preview the REAL cards behind every window row. The
            // score of a play is a function of the card set (played ascending
            // by real position, the rest held in real order), exactly what
            // `Game::play` does with the same real positions.
            let n = rows_for_hand(g.hand.len());
            let real: Vec<Subset> = SUBSETS[..n]
                .iter()
                .map(|s| {
                    Subset::from_positions(&perm.real_sorted(&s.to_vec()))
                        .expect("window rows map to valid real subsets")
                })
                .collect();
            if env.config.auto_card_order {
                g.preview_subset_list_best_order(&real, &mut buf);
            } else {
                g.preview_subset_list(&real, &mut buf);
            }
            buf.resize(N_SUB, PlayPreview::default());
        }
        let mut any_ok = false;
        let mut best: Option<(f64, usize)> = None; // (score, row)
        let mut n_clear = 0u32;
        let mut any_luck = false;
        let mut memo = LgMemo::new();
        let mut pv_overflow = false;
        let mut pv_nan_score = false;
        for (i, p) in buf.iter().enumerate().take(N_SUB) {
            // FACE-DOWN RULE: no preview if a played card or any held card is
            // face down (the number would encode the hidden identity).
            let hidden_held = if env.config.precise_facedown {
                p.held_hidden_matters
            } else {
                p.held_face_down
            };
            if !p.valid || p.played_face_down || hidden_held {
                continue;
            }
            any_ok = true;
            pv_overflow |= beyond(p.score) || beyond(p.chips) || beyond(p.mult);
            pv_nan_score |= p.score.is_nan();
            let row = &mut o.sub_play[i * F_SUB_PLAY..(i + 1) * F_SUB_PLAY];
            row[SP_OK] = 1.0;
            row[SP_TYPE] = p.hand.index() as f32;
            row[SP_L_SCORE] = memo.lg16(p.score);
            row[SP_L_CHIPS] = memo.lg16(p.chips);
            row[SP_L_MULT] = memo.lg16(p.mult);
            row[SP_DOLLARS] = slog(p.dollars - p.tooth_cost, 4.0);
            row[SP_N_SCORING] = p.scoring_mask.count_ones() as f32 / 5.0;
            row[SP_N_PLAYED] = SUBSETS[i].len as f32 / 5.0;
            row[SP_CLEARS] = p.clears_blind as u8 as f32;
            row[SP_REJECTED] = p.debuffed_hand as u8 as f32;
            row[SP_LUCK] = p.luck_dependent as u8 as f32;
            row[SP_OX_ZEROES] = p.ox_zeroes_dollars as u8 as f32;
            n_clear += p.clears_blind as u32;
            any_luck |= p.luck_dependent;
            if best.map_or(true, |(s, _)| p.score > s || s.is_nan()) {
                best = Some((p.score, i));
            }
        }
        if pv_overflow {
            pv[PV_OVERFLOW] = 1.0;
        }
        if pv_nan_score {
            pv[PV_NAN_SCORE] = 1.0;
        }
        if any_ok {
            pv[PV_VALID] = 1.0;
            let (score, bi) = best.unwrap();
            pv[PV_BEST_L_SCORE] = lg16(score);
            pv[PV_BEST_TYPE] = buf[bi].hand.index() as f32;
            // normalised by the ORIGINAL 218 rows (bit-identical for hands of
            // <= 8 cards); capped so a 9-10 card hand stays in [0, 1].
            pv[PV_N_CLEAR] = (n_clear as f32 / N_SUB_BASE as f32).min(1.0);
            pv[PV_ANY_LUCK] = any_luck as u8 as f32;
        }
    });
}
