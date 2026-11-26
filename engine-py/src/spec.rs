//! Fixed observation / action layout constants (ENV_SPEC.md).
//!
//! Everything here is STATIC: shapes, feature-column meanings and the
//! action-type numbering never change at runtime (docs/ENV_SPEC.md
//! non-negotiable #1 — no re-enumeration, fixed padded shapes).

// ---------------------------------------------------------------------------
// Entity capacities (padded shapes)
// ---------------------------------------------------------------------------

pub const MAX_HAND: usize = 16;
/// Hand slots the play / discard head addresses (the engine's static subset
/// table, `balatro_engine::preview::SUBSET_SLOTS`). Hand cards at slot >=
/// `HAND_WINDOW` are visible but cannot be played or discarded; see
/// `core::HandPerm` for the one exception (the Cerulean Bell's forced card).
pub const HAND_WINDOW: usize = balatro_engine::preview::SUBSET_SLOTS;
/// Slots of the ORIGINAL window (hands of at most this many cards see the
/// observation / mask / action layout they always saw).
pub const BASE_WINDOW: usize = balatro_engine::preview::BASE_SLOTS;
pub const MAX_JOKERS: usize = 10;
pub const MAX_CONS: usize = 4;
/// Shop rows: 6 card slots (shop_joker_max is 2, Overstock x2 -> 4; two
/// rows of headroom), then 1 voucher row, then 2 booster rows.
pub const MAX_SHOP_CARDS: usize = 6;
pub const SHOP_VOUCHER_ROW: usize = MAX_SHOP_CARDS; // 6
/// Voucher-Tag vouchers (`ShopState::extra_vouchers`) are shown in the card
/// rows no real shop fills (<= 4 cards: Overstock Plus), rows 4 and 5.
pub const SHOP_EXTRA_VOUCHER_ROW0: usize = 4;
pub const N_EXTRA_VOUCHER_ROWS: usize = 2;
pub const SHOP_PACK_ROW0: usize = MAX_SHOP_CARDS + 1; // 7
pub const N_SHOP: usize = MAX_SHOP_CARDS + 1 + 2; // 9
pub const N_PACKS: usize = 2;
pub const MAX_PACK: usize = 5;

// ---------------------------------------------------------------------------
// Card token feature columns (hand + pack rows share this layout)
// ---------------------------------------------------------------------------

pub const C_RANK: usize = 0; // one-hot 13 (id 2..14 -> col 0..12)
pub const C_SUIT: usize = 13; // one-hot 4 (Spades, Hearts, Clubs, Diamonds)
pub const C_ENH: usize = 17; // enhancement id 0..8 (0 = none)
pub const C_ED: usize = 18; // edition id 0..4 (0 = none)
pub const C_SEAL: usize = 19; // seal id 0..4 (0 = none)
pub const C_PRESENT: usize = 20;
pub const C_DEBUFF: usize = 21;
pub const C_FACE_DOWN: usize = 22;
pub const C_FORCED: usize = 23; // Cerulean Bell forced_selection
pub const C_PLAYED_ANTE: usize = 24;
pub const C_PERMA: usize = 25; // perma_bonus, log2-scaled
pub const F_CARD: usize = 26;

// ---------------------------------------------------------------------------
// Joker token feature columns (identity id lives in `jokers_id`)
// ---------------------------------------------------------------------------

pub const J_PRESENT: usize = 0;
pub const J_RARITY: usize = 1; // 1..4 raw
pub const J_SELL: usize = 2; // sell value, log2-scaled
pub const J_ED: usize = 3; // edition id 0..4
pub const J_ETERNAL: usize = 4;
pub const J_PERISH: usize = 5;
pub const J_RENTAL: usize = 6;
pub const J_DEBUFF: usize = 7;
pub const J_MULT: usize = 8; // mutable ability scalars, log2-scaled
pub const J_TMULT: usize = 9;
pub const J_TCHIPS: usize = 10;
pub const J_XMULT: usize = 11;
pub const J_CHIPS: usize = 12;
pub const J_EXTRA: usize = 13;
pub const J_POS: usize = 14; // slot index / MAX_JOKERS (trigger order)
pub const J_PERISH_TALLY: usize = 15; // perish_tally / PERISHABLE_ROUNDS (0 when not perishable)
pub const F_JOKER: usize = 16;

// ---------------------------------------------------------------------------
// Consumable-effect feature block (obs-v3)
// ---------------------------------------------------------------------------
//
// Shared per-consumable effect features, populated from
// `balatro_engine::consumables::effect_features`. Appended to the held-
// consumable token (`CO_EFFECT`) and the shop token (`S_EFFECT`), and emitted
// as the standalone `pack_effect` array (`MAX_PACK * F_CE`) for pack cards.
// All-zero for non-consumable rows (jokers / playing cards / vouchers / packs).
pub const CE_REMOVE: usize = 0; // remove_card_count / 5 (cards destroyed)
pub const CE_ADD: usize = 1; // add_card_count / 5 (cards created)
pub const CE_PLANET: usize = 2; // levels a poker hand (Planet / Black Hole)
pub const CE_MONEY: usize = 3; // grants dollars (0/1)
pub const CE_MONEY_AMT: usize = 4; // log2 of dollars granted (cap)
pub const CE_TARGET: usize = 5; // requires hand-card target(s) (0/1)
pub const F_CE: usize = 6;

// ---------------------------------------------------------------------------
// Consumable token feature columns
// ---------------------------------------------------------------------------

pub const CO_PRESENT: usize = 0;
pub const CO_NEG: usize = 1;
pub const CO_SELL: usize = 2; // log2-scaled
pub const CO_EFFECT: usize = 3; // F_CE effect block
pub const F_CONS: usize = CO_EFFECT + F_CE; // 9

// ---------------------------------------------------------------------------
// Shop token feature columns
// ---------------------------------------------------------------------------

pub const S_PRESENT: usize = 0;
pub const S_KIND: usize = 1; // one-hot 5: joker, consumable, playing card, voucher, pack
pub const S_COST: usize = 6; // log2-scaled
pub const S_ED: usize = 7; // edition id 0..4
pub const S_EFFECT: usize = 8; // F_CE effect block (consumable rows only)
pub const F_SHOP: usize = S_EFFECT + F_CE; // 14

pub const SHOP_KIND_JOKER: usize = 0;
pub const SHOP_KIND_CONSUMABLE: usize = 1;
pub const SHOP_KIND_PLAYING_CARD: usize = 2;
pub const SHOP_KIND_VOUCHER: usize = 3;
pub const SHOP_KIND_PACK: usize = 4;

// ---------------------------------------------------------------------------
// Deck-remaining summary
// ---------------------------------------------------------------------------

/// 52 counts over the DRAW PILE, index = suit_index*13 + (rank_id - 2)
/// (suit order: Spades, Hearts, Clubs, Diamonds — card.rs enum order).
pub const DECK_REMAINING: usize = 52;
/// Aux counts over the draw pile + zone sizes:
/// [0] n_deck, [1] n_hand, [2] n_discard,
/// [3..11] enhancement counts (Bonus, Mult, Wild, Glass, Steel, Stone, Gold, Lucky),
/// [11..15] seal counts (Gold, Red, Blue, Purple),
/// [15..19] edition counts (Foil, Holo, Polychrome, Negative).
pub const DECK_AUX: usize = 19;
/// obs v2 H1: up to this many MODIFIED unseen cards (draw pile + face-down hand)
/// emitted as full card tokens (`F_CARD` layout, face-up, canonically sorted so
/// no draw order leaks). Gives the rank<->enhancement/seal/edition JOINT a human
/// deck-view shows; plain cards stay in the `deck_remaining` histogram. Same pool
/// as the fold, so joint tokens and `deck_aux` marginals stay consistent.
pub const MAX_DECK_MODS: usize = 40;

// ---------------------------------------------------------------------------
// Global vector layout
// ---------------------------------------------------------------------------

pub const G_STATE: usize = 0; // one-hot 6: BlindSelect, SelectingHand, RoundEval, Shop, PackOpen, GameOver
pub const G_BLIND_ON_DECK: usize = 6; // one-hot 3: Small, Big, Boss
pub const G_HAS_BLIND: usize = 9;
pub const G_BLIND_KIND: usize = 10; // one-hot 3 (current blind)
pub const G_BLIND_CHIPS: usize = 13; // log2
pub const G_BLIND_DOLLARS: usize = 14;
pub const G_CHIPS: usize = 15; // round score, log2
pub const G_CHIPS_RATIO: usize = 16; // chips / blind chips, clamped [0, 2]
pub const G_ANTE: usize = 17; // ante / goal ante (the goal is the game's win ante, 8, unless `goal_ante` is set)
pub const G_ANTE_LOG: usize = 18;
pub const G_ROUND: usize = 19; // log2
pub const G_WIN_ANTE: usize = 20; // goal ante / 8 (1.0 at the default goal)
pub const G_DOLLARS: usize = 21; // log2, signed
pub const G_BANKRUPT_AT: usize = 22; // log2, signed
pub const G_INTEREST_AMOUNT: usize = 23;
pub const G_INTEREST_CAP: usize = 24; // / 25
pub const G_INTEREST_BRACKET: usize = 25; // floor(clamp(dollars,0,cap)/5) / 5
pub const G_HANDS_LEFT: usize = 26;
pub const G_DISCARDS_LEFT: usize = 27;
pub const G_HAND_SIZE: usize = 28; // / MAX_HAND
pub const G_HAND_COUNT: usize = 29; // / MAX_HAND
pub const G_JOKER_SLOTS: usize = 30; // / MAX_JOKERS
pub const G_JOKER_COUNT: usize = 31;
pub const G_JOKER_FREE: usize = 32;
pub const G_CONS_SLOTS: usize = 33; // / MAX_CONS
pub const G_CONS_COUNT: usize = 34;
pub const G_DECK_LEN: usize = 35; // / 52
pub const G_DISCARD_LEN: usize = 36; // / 52
pub const G_REROLL_COST: usize = 37; // log2
pub const G_FREE_REROLLS: usize = 38;
pub const G_BLIND_STATES: usize = 39; // 3 x one-hot 6 (Select,Upcoming,Current,Defeated,Skipped,Hide)
pub const G_HAND_LEVELS: usize = 57; // 12 x [level log2, chips log2, mult log2, played log2, played_this_round, visible]
pub const G_HAND_LEVELS_STRIDE: usize = 6;
pub const G_VOUCHERS: usize = 129; // owned bitmask, VOUCHERS content order (32)
pub const G_TAGS: usize = 161; // active tag counts, TAGS content order (24)
pub const G_TAG_SMALL: usize = 185; // one-hot 24 (skip tag on the Small blind)
pub const G_TAG_BIG: usize = 209; // one-hot 24
pub const G_PACK_KIND: usize = 233; // one-hot 5: Arcana, Celestial, Spectral, Standard, Buffoon
pub const G_PACK_CHOICES: usize = 238; // / 2
pub const G_PACK_COUNT: usize = 239; // / MAX_PACK
pub const G_MOST_PLAYED: usize = 240; // one-hot 12 (HAND_TYPES order)
pub const G_LAST_HAND: usize = 252; // one-hot 12
pub const G_HANDS_PLAYED_TOTAL: usize = 264; // log2
pub const G_SKIPS: usize = 265;
pub const G_UNUSED_DISCARDS: usize = 266; // log2
pub const G_ROUND_EVAL_DOLLARS: usize = 267; // log2
pub const G_PROB_NORMAL: usize = 268;
pub const G_TAROT_USED: usize = 269; // log2
pub const G_PLANETS_USED: usize = 270; // / 12
pub const G_ECTO_MINUS: usize = 271;
pub const G_TEMP_HANDSIZE: usize = 272;
pub const G_ANTE_SCALING: usize = 273;
pub const G_STAKE: usize = 274; // / 8
pub const G_BOSS_ACTIVE: usize = 275;
pub const G_BOSS_DISABLED: usize = 276;
pub const G_BOSS_TRIGGERED: usize = 277;
pub const G_BOSS_SUIT: usize = 278; // one-hot 4 debuff suit (S,H,C,D)
pub const G_BOSS_FACE: usize = 282;
pub const G_BOSS_HSIZE_GE: usize = 283; // h_size_ge / 5 (The Psychic)
pub const G_BOSS_SHOWDOWN: usize = 284;
/// Unlock-availability observable (domain randomization, `unlock_mode`):
/// a bit per content.rs-locked joker (JOKERS with `unlocked == false`, in
/// array/`order` order), 1.0 iff that joker is unlocked THIS episode. A human
/// knows what they have unlocked; the agent must too (else it cannot reason
/// about holding out for a joker like Blueprint). Fresh -> all zero, Full ->
/// all one, Random -> the sampled subset.
pub const N_UNLOCKABLE: usize = 45;
pub const G_UNLOCK_MASK: usize = 285; // N_UNLOCKABLE bits
pub const G_UNLOCK_FRACTION: usize = G_UNLOCK_MASK + N_UNLOCKABLE; // 330, scalar
// ---- obs v2 additions (appended; v1 global indices 0..=330 unchanged) ----
/// Per-hand-type "locked now" flag (obs v2 F1): 1.0 iff playing HAND_TYPES[i]
/// at this moment would score 0 under the active boss (The Eye already-used
/// type / The Mouth locked-in type). Fair — the human sees these greyed out.
pub const G_HANDTYPE_LOCKED: usize = G_UNLOCK_FRACTION + 1; // 331
pub const G_HANDTYPE_LOCKED_LEN: usize = 12; // HAND_TYPES order
/// Boss-restricts-hand-types flag (obs v2 F3): 1.0 iff the active/on-deck boss
/// is a hand-type-restricting boss (Eye/Mouth), so the net can generalize
/// G_HANDTYPE_LOCKED instead of memorizing two boss ids.
pub const G_BOSS_RESTRICTS_HT: usize = G_HANDTYPE_LOCKED + G_HANDTYPE_LOCKED_LEN; // 343
/// Selected-deck (Back) one-hot: 15 slots (b_red … b_erratic), matching
/// `content::BACKS[0..15]`. Deck identity is fair public info (the human picks
/// the deck at run start). APPENDED after the obs-v1/v2 block so a checkpoint
/// trained on the old GLOBAL_LEN=344 zero-pads cleanly into these columns
/// (see the warm-start shim). Old v1 global indices 0..=343 are unchanged.
pub const G_DECK_ID: usize = G_BOSS_RESTRICTS_HT + 1; // 344
pub const G_DECK_ID_LEN: usize = 15;
pub const GLOBAL_LEN: usize = G_DECK_ID + G_DECK_ID_LEN; // 359

/// `global_ids` entries (int64, 0 = none, ids are 1-based):
/// [0] boss id for this ante (index into BLINDS + 1),
/// [1] current blind id (index into BLINDS + 1),
/// [2] next shop voucher id (index into VOUCHERS + 1),
/// [3] open pack catalog id (global center catalog).
pub const GID_BOSS: usize = 0;
pub const GID_BLIND: usize = 1;
pub const GID_VOUCHER: usize = 2;
pub const GID_PACK: usize = 3;
pub const GLOBAL_IDS_LEN: usize = 4;

// ---------------------------------------------------------------------------
// Action types (ENV_SPEC.md numbering). 16 is reserved and always masked: the real
// game's hand arrangement (a drag order that lasts until the next draw and decides the
// scoring order) is modelled by the engine (`Game::rearrange_hand`) and delegated to it
// through the `auto_card_order` / `ordered_targets` config keys, not exposed as an action.
// 17 is `reroll_boss` and 18 is `reach`, both legal only at obs_version 5.
// `N_ACTION_TYPES` is just a constant: a new type takes the next index.
// ---------------------------------------------------------------------------

pub const A_SELECT_BLIND: usize = 0;
pub const A_SKIP_BLIND: usize = 1;
pub const A_PLAY: usize = 2;
pub const A_DISCARD: usize = 3;
pub const A_SELL_JOKER: usize = 4;
pub const A_SELL_CONSUMABLE: usize = 5;
pub const A_USE_CONSUMABLE: usize = 6;
pub const A_MOVE_JOKER: usize = 7;
pub const A_BUY: usize = 8;
pub const A_BUY_AND_USE: usize = 9;
pub const A_REROLL: usize = 10;
pub const A_OPEN_PACK: usize = 11;
pub const A_PICK_PACK_CARD: usize = 12;
pub const A_SKIP_PACK: usize = 13;
pub const A_CASH_OUT: usize = 14;
pub const A_END_SHOP: usize = 15;
pub const A_REARRANGE_HAND: usize = 16; // reserved, always illegal
/// Pay $10 and redraw the ante's boss (the blind-select screen's Reroll Boss
/// button; Director's Cut once per ante, Retcon unlimited). Takes no
/// arguments. Always masked below obs_version 5.
pub const A_REROLL_BOSS: usize = 17;
/// Bring a held card into the play / discard window (revision 5): swap the card
/// at window-space slot `a_tgt[0]` (outside the window) with the card at window
/// slot `a_tgt[1]`. Pure arrangement of what the policy addresses, no game
/// effect; legal only in SelectingHand with a hand of more than `HAND_WINDOW`
/// cards, at most `REACH_MAX` times in a row. Always masked below revision 5.
pub const A_REACH: usize = 18;
pub const N_ACTION_TYPES: usize = 19;
/// Reach actions allowed in a row (the arrangement is undone by any other
/// action): a 5-card play needs at most five cards brought in.
pub const REACH_MAX: usize = 5;

// ---------------------------------------------------------------------------
// Observation v4 additions (docs/V4_DESIGN.md section 3, phases A and B)
//
// Everything below is APPENDED to the packed float buffer (after `global`);
// the v3 fields keep their exact layout and content. With `obs_version = 3`
// (the default) all of it is zero. Every new column is a pure function of what
// the player can see or compute, never reads or advances an RNG stream, and is
// ZERO (not stale) when not applicable.
// ---------------------------------------------------------------------------

pub const OBS_VERSION_3: u8 = 3;
pub const OBS_VERSION_4: u8 = 4;
pub const OBS_VERSION_5: u8 = 5;

/// `sub_play` rows = the play subsets of the nested table (same order as the
/// action head): the original 218 rows over slots 0..8, then the rows containing
/// slot 8 and slot 9 (637 for the 10-slot window).
pub const N_SUB: usize = balatro_engine::preview::N_SUBSETS;
/// The rows of the original table; `g_pv[PV_N_CLEAR]` is still normalised by it.
pub const N_SUB_BASE: usize = balatro_engine::preview::N_SUBSETS_BASE;
/// `sub_play` columns (per candidate play subset, luck-free exact preview).
pub const SP_OK: usize = 0; // preview shown (valid selection, nothing face-down involved)
pub const SP_TYPE: usize = 1; // HandType::index() 0..11, exact small integer
pub const SP_L_SCORE: usize = 2; // log2(1+score)/16
pub const SP_L_CHIPS: usize = 3; // log2(1+chips)/16
pub const SP_L_MULT: usize = 4; // log2(1+mult)/16
pub const SP_DOLLARS: usize = 5; // sign(d)*log2(1+|d|)/4, d = play dollars - Tooth cost
pub const SP_N_SCORING: usize = 6; // popcount(scoring_mask)/5
pub const SP_N_PLAYED: usize = 7; // cards played/5
pub const SP_CLEARS: usize = 8; // round chips + score >= blind chips
pub const SP_REJECTED: usize = 9; // boss rejects the play (Eye/Mouth/Psychic)
pub const SP_LUCK: usize = 10; // a luck draw was requested (real score may differ)
pub const SP_OX_ZEROES: usize = 11; // The Ox: dollars set to 0
pub const F_SUB_PLAY: usize = 12;

/// `g_pv` columns (global preview / pace block).
pub const PV_VALID: usize = 0; // SelectingHand and >= 1 row has SP_OK
pub const PV_BEST_L_SCORE: usize = 1; // best l_score over SP_OK rows
pub const PV_BEST_TYPE: usize = 2; // HandType::index() of the best row
pub const PV_L_REMAINING: usize = 3; // log2(1+max(0,blind-chips))/16
pub const PV_L_PACE: usize = 4; // log2(1+remaining/max(1,hands_left))/16
pub const PV_N_CLEAR: usize = 5; // rows that clear / 218, capped at 1
pub const PV_ANY_LUCK: usize = 6; // any luck_dependent among SP_OK rows
pub const PV_L_REQ_SMALL: usize = 7; // log2(1+chips)/16 of the Small / Big / Boss of this ante
pub const PV_L_REQ_BIG: usize = 8;
pub const PV_L_REQ_BOSS: usize = 9;
pub const PV_BOSS_KNOWN: usize = 10; // Game::blind_requirements().boss_known
pub const PV_L_ANTE_LEFT: usize = 11; // log2(1+chips still needed this ante)/16
pub const PV_BLINDS_LEFT: usize = 12; // blinds not yet defeated/skipped /3
pub const PV_HANDS_LEFT: usize = 13; // /4
pub const PV_DISCARDS_LEFT: usize = 14; // /4
pub const PV_HANDS_PLAYED: usize = 15; // this round /4 (SelectingHand only)
pub const PV_DISCARDS_USED: usize = 16; // this round /4 (SelectingHand only)
pub const PV_JOKER_MOVES: usize = 17; // consecutive move_joker actions /4 (MOVE BUDGET)
/// Large-number flags (endless play, the development log "Endless and huge
/// numbers"). All three are ZERO for every value a normal run produces
/// (everything <= 1e300), so no existing observation value changes.
pub const PV_OVERFLOW: usize = 18; // a score-like value was NaN or > 1e300 (the log columns saturate)
pub const PV_REQ_NAN: usize = 19; // a blind requirement of this ante is NaN (ante >= 39: never clearable)
pub const PV_NAN_SCORE: usize = 20; // some previewed play scores NaN (inf * 0): playing it poisons the round
pub const G_PV_LEN: usize = 24; // 21..23 reserved zeros

/// `shop_x` / `pack_x`: per shop / pack row holding a JOKER.
pub const SX_ETERNAL: usize = 0;
pub const SX_PERISHABLE: usize = 1;
pub const SX_RENTAL: usize = 2;
pub const F_SHOP_X: usize = 4; // col 3 reserved zero

/// `jokers_x`: hidden per-joker state a human reads off the card.
pub const JX_LOYALTY: usize = 0; // loyalty_remaining as shown on the card / (every+1)
pub const JX_INVIS_ROUNDS: usize = 1; // invis_rounds / 2
pub const JX_INVIS_READY: usize = 2; // duplicates on sell (invis_rounds >= 2)
pub const JX_TODO_HAND: usize = 3; // (To Do List target HandType::index()+1)/12, 0 = none
pub const JX_COPY_COMPAT: usize = 4; // Blueprint/Brainstorm: the copied joker is blueprint_compat
pub const JX_TALLY: usize = 5; // count/16 for Driver's License / Steel / Stone Joker / Cloud 9
pub const F_JOKER_X: usize = 8; // 6, 7 reserved zeros

/// `g_x` columns (game-level extras).
pub const GX_STAKE: usize = 0; // one-hot 8 (stake 1..8)
pub const GX_ETERNAL_ON: usize = 8;
pub const GX_PERISHABLE_ON: usize = 9;
pub const GX_RENTAL_ON: usize = 10;
pub const GX_SMALL_NO_PAY: usize = 11; // stake >= 2
pub const GX_ONE_LESS_DISCARD: usize = 12; // stake >= 5
pub const GX_IDOL_RANK: usize = 13; // (rank id - 1)/13, Ace = 1.0
pub const GX_IDOL_SUIT: usize = 14; // (suit index + 1)/4, suits S,H,C,D
pub const GX_MAIL_RANK: usize = 15;
pub const GX_ANCIENT_SUIT: usize = 16;
pub const GX_CASTLE_SUIT: usize = 17;
pub const GX_PAYOUT: usize = 18; // log2(1+projected end-of-round $)/8
pub const GX_TO_INTEREST: usize = 19; // $ to the next interest bracket /5
pub const GX_ABOVE_CAP: usize = 20; // $ above the interest cap /25, clamped to 1
pub const GX_RENT_DUE: usize = 21; // rental upkeep due per round /10
pub const G_X_LEN: usize = 40; // 22..39 reserved zeros

/// sign(x) * log2(1 + |x|) — the ENV_SPEC scaling for unbounded scalars.
///
/// SATURATING: finite inputs (the whole double range, |x| up to 1.8e308 gives
/// at most 1024) are bit-identical to the plain formula; `+-inf` saturates to
/// `+-l2(f64::MAX)` = `+-1024`, NaN maps to 0 (a NaN carries no magnitude; the
/// `PV_OVERFLOW` flag marks it). Never returns inf or NaN.
#[inline]
pub fn l2(x: f64) -> f32 {
    if x == 0.0 || x.is_nan() {
        0.0
    } else {
        (x.signum() * (1.0 + x.abs().min(f64::MAX)).log2()) as f32
    }
}

/// [`l2`] for a blind requirement: NaN (ante >= 39, where `get_blind_amount`
/// overflows to inf and then `inf % inf` is NaN) means "can never be cleared",
/// so it saturates HIGH like +inf instead of reading as 0.
#[inline]
pub fn l2_req(x: f64) -> f32 {
    if x.is_nan() { l2(f64::INFINITY) } else { l2(x) }
}

/// `ln(1 + max(x, 0))`, finite for every f64: NaN -> 0, +inf -> `ln(1 + f64::MAX)`
/// (709.78). Bit-identical to `(1.0 + x.max(0.0)).ln()` for every non-infinite x.
#[inline]
pub fn ln1p_sat(x: f64) -> f64 {
    let x = if x.is_nan() { 0.0 } else { x.clamp(0.0, f64::MAX) };
    (1.0 + x).ln()
}

// ---------------------------------------------------------------------------
// Env revision 5 additions (the development log section 21)
//
// Revision 5 = revision 4 plus: the 16 tier-2 vouchers and the 5 discoverable
// skip tags reachable through `unlock_mode`; a boss-reroll action; the next
// ante's boss and skip tags visible in the post-boss shop; the Orbital tag's
// hand; rank / suit / enhancement / edition / seal of shop playing cards; a
// shop To Do List's hand; Hiker chips and the other board columns in the deck
// view, a longer modified-card list; the discard pile's composition; the
// Psychic and Aura masks as the real game has them. All of it lives in TWO new
// float arrays (`g_r5`, `tok_r5`) and in reserved columns of v4 arrays, so the
// v3 / v4 arrays keep their width and (with obs_version 3 or 4) their content.
// Every size below is a constant: widths are derived, never repeated.
// ---------------------------------------------------------------------------

/// Locked tier-2 vouchers (content.rs VOUCHERS with `unlocked == false`, in
/// array order): the unlock sampling of obs_version 5 draws a subset of them.
pub const N_UNLOCKABLE_VOUCHERS: usize = 16;
/// Skip tags whose pool entry needs a discovered center (`TAG_REQUIRES`).
pub const N_DISCOVERABLE_TAGS: usize = 5;
/// Rows of the modified-card list that do not fit `MAX_DECK_MODS` (`tok_r5`).
pub const MAX_DECK_MODS_X: usize = 72;

/// `g_r5` columns.
pub const R5_VOUCHER_UNLOCK: usize = 0; // N_UNLOCKABLE_VOUCHERS bits: tier-2 voucher unlocked this episode
pub const R5_TAG_DISCOVERED: usize = R5_VOUCHER_UNLOCK + N_UNLOCKABLE_VOUCHERS; // N_DISCOVERABLE_TAGS bits
pub const R5_OWN_DIRECTORS: usize = R5_TAG_DISCOVERED + N_DISCOVERABLE_TAGS; // Director's Cut redeemed
pub const R5_OWN_RETCON: usize = R5_OWN_DIRECTORS + 1; // Retcon redeemed (unlimited rerolls)
pub const R5_BOSS_REROLLED: usize = R5_OWN_RETCON + 1; // the ante's boss was rerolled already
pub const R5_BOSS_REROLL_AVAIL: usize = R5_BOSS_REROLLED + 1; // a voucher still allows a reroll this ante (money aside)
pub const R5_ORBITAL_SMALL: usize = R5_BOSS_REROLL_AVAIL + 1; // one-hot 12 (HAND_TYPES order): the hand the Small blind's Orbital tag levels
pub const R5_ORBITAL_BIG: usize = R5_ORBITAL_SMALL + 12; // one-hot 12: the Big blind's
pub const R5_DECK_MODS_TOTAL: usize = R5_ORBITAL_BIG + 12; // log2(1 + modified cards in the unseen pool) / 8
pub const R5_DECK_MODS_OVERFLOW: usize = R5_DECK_MODS_TOTAL + 1; // modified cards past both lists / 16, capped at 1
pub const R5_DISCARD_REMAINING: usize = 64; // DECK_REMAINING counts over the discard pile (cards the player has seen)
pub const R5_DISCARD_AUX: usize = R5_DISCARD_REMAINING + DECK_REMAINING; // DECK_AUX counts + zone sizes over the same cards
pub const G_R5_LEN: usize = R5_DISCARD_AUX + DECK_AUX; // 135
const _: () = assert!(R5_DECK_MODS_OVERFLOW < R5_DISCARD_REMAINING);

/// `tok_r5` rows (each `F_CARD` wide): the shop's rows (rank / suit /
/// enhancement / edition / seal of a playing card on offer), then the
/// modified-card list past `MAX_DECK_MODS`.
pub const R5T_SHOP0: usize = 0;
pub const R5T_DECK_X0: usize = N_SHOP;
pub const R5T_ROWS: usize = N_SHOP + MAX_DECK_MODS_X;

/// `shop_x` / `pack_x` column 3 (reserved zero below revision 5): the target
/// hand of an offered To Do List, `(HandType::index() + 1) / 12`, 0 = none.
pub const SX_TODO_HAND: usize = 3;

// ---------------------------------------------------------------------------
// Env revision 5: reach and capacity (the development log section 22)
//
// The real game lets the player hold any number of hand cards (hand-size
// stacks, Juggle Tags), jokers and consumables (Negative editions add slots)
// and highlight any five of the held cards. Revisions 3 and 4 show 16 hand
// tokens, 10 jokers, 4 consumables and two Voucher-Tag voucher rows and
// address a 10-slot play window; they keep doing so, bit for bit. Revision 5
// raises the capacities below and appends the rows past the old ones in ONE
// new float array `x5`, one id array `x5_id`, one mask array `mask_x5` and one
// bounds array (`use_target_bounds_x5`), so every v3 / v4 array keeps its width.
// All sizes are constants; Python reads the offsets from `env_spec()["X5"]`.
// ---------------------------------------------------------------------------

/// Hand tokens / mask entries at revision 5.
pub const MAX_HAND_R5: usize = 32;
pub const MAX_JOKERS_R5: usize = 24;
pub const MAX_CONS_R5: usize = 16;
/// Voucher-Tag vouchers shown at revision 5 (the first `N_EXTRA_VOUCHER_ROWS`
/// in the old shop rows 4 and 5, the others in `x5` shop rows).
pub const MAX_EXTRA_VOUCHERS_R5: usize = 8;

/// Rows of each entity kind that live in `x5` (past the old capacity).
pub const HAND_X5: usize = MAX_HAND_R5 - MAX_HAND;
pub const JOK_X5: usize = MAX_JOKERS_R5 - MAX_JOKERS;
pub const CONS_X5: usize = MAX_CONS_R5 - MAX_CONS;
pub const VOUCH_X5: usize = MAX_EXTRA_VOUCHERS_R5 - N_EXTRA_VOUCHER_ROWS;

/// `x5` float offsets (row-major blocks).
pub const X5_HAND: usize = 0; // HAND_X5 x F_CARD: hand tokens 16..32 (window-space order)
pub const X5_JOKERS: usize = X5_HAND + HAND_X5 * F_CARD; // JOK_X5 x F_JOKER
pub const X5_JOKERS_X: usize = X5_JOKERS + JOK_X5 * F_JOKER; // JOK_X5 x F_JOKER_X
pub const X5_CONS: usize = X5_JOKERS_X + JOK_X5 * F_JOKER_X; // CONS_X5 x F_CONS
pub const X5_SHOP: usize = X5_CONS + CONS_X5 * F_CONS; // VOUCH_X5 x F_SHOP: the vouchers past the two old rows
pub const X5_G: usize = X5_SHOP + VOUCH_X5 * F_SHOP; // X5_G_LEN global columns
pub const X5_G_LEN: usize = 8;
pub const X5_LEN: usize = X5_G + X5_G_LEN;

/// `x5` global columns (offsets inside the X5_G block).
pub const X5G_REACH_LEFT: usize = 0; // reach actions left in this stretch / REACH_MAX
pub const X5G_OUTSIDE: usize = 1; // held cards outside the play window / 16
pub const X5G_CLIP_HAND: usize = 2; // hand cards past MAX_HAND_R5 / 8 (not shown, not addressable)
pub const X5G_CLIP_JOKERS: usize = 3; // jokers past MAX_JOKERS_R5 / 8
pub const X5G_CLIP_CONS: usize = 4; // consumables past MAX_CONS_R5 / 8
pub const X5G_CLIP_VOUCHERS: usize = 5; // Voucher-Tag vouchers past MAX_EXTRA_VOUCHERS_R5 / 8
// 6, 7 reserved zeros

/// `x5_id` offsets (i64 catalog ids, 0 = none).
pub const X5I_JOKERS: usize = 0; // JOK_X5
pub const X5I_CONS: usize = X5I_JOKERS + JOK_X5; // CONS_X5
pub const X5I_SHOP: usize = X5I_CONS + CONS_X5; // VOUCH_X5
pub const X5_ID_LEN: usize = X5I_SHOP + VOUCH_X5;

/// `mask_x5` offsets (u8 0/1): the legality masks of the rows past the old
/// capacity, in the same order as the base masks.
pub const MX5_CARD: usize = 0; // HAND_X5: window-space hand slots 16..32 selectable
pub const MX5_FORCED: usize = MX5_CARD + HAND_X5; // HAND_X5
pub const MX5_JOKER_SELL: usize = MX5_FORCED + HAND_X5; // JOK_X5
pub const MX5_JOKER_MOVE: usize = MX5_JOKER_SELL + JOK_X5; // JOK_X5
pub const MX5_CONS_SELL: usize = MX5_JOKER_MOVE + JOK_X5; // CONS_X5
pub const MX5_CONS_USE: usize = MX5_CONS_SELL + CONS_X5; // CONS_X5
pub const MX5_SHOP_BUY: usize = MX5_CONS_USE + CONS_X5; // VOUCH_X5: buy the voucher in x5 shop row r (Buy index N_SHOP + r)
pub const MASK_X5_LEN: usize = MX5_SHOP_BUY + VOUCH_X5;

/// Build goals (`crate::build`, docs/BUILD_GOALS.md): the `g_build` observation field, one column
/// per hand type in `HAND_TYPES` order, 1.0 on the episode's current build goal (all zero = no goal).
pub const G_BUILD_LEN: usize = 12;
