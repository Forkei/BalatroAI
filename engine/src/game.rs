//! Game loop: blinds, rounds, money, ante progression, win/loss.
//!
//! References:
//! - get_blind_amount — misc_functions.lua:919-954
//! - Blind:set_blind chips = amount * mult * ante_scaling — blind.lua:107
//! - end_round — state_events.lua:87-268 (game-over check, boss ante-up at
//!   :248, blind_states 'Defeated' + boss voucher redraw at :258-268)
//! - evaluate_round money — state_events.lua:1135-1208
//! - cash_out — button_callbacks.lua:2912-2956 (hands/discards reset,
//!   'cashout' shuffle, boss-defeat tag redraw, reset_blinds)
//! - reset_blinds — common_events.lua:2326-2336
//! - new round deal — state_events.lua:344 ('nr'..ante shuffle) + 355-377
//! - boss effects — blind.lua (set_blind :78, press_play :464, modify_hand
//!   :510, debuff_hand :519, drawn_to_hand :572, stay_flipped :605,
//!   debuff_card :624, disable :356); scoring-time hooks live in
//!   scoring::evaluate_play_boss, per-boss state in scoring::BossState
//! - skip_blind + tags — button_callbacks.lua:2740-2782, tag.lua (all 24
//!   tags; see `game/tags.rs`), boss rerolls (Boss Tag, Director's Cut,
//!   Retcon: `Game::reroll_boss`)
//!
//! - shop actions — buy_from_shop (button_callbacks.lua:2404), sell_card
//!   (:2318 + card.lua:1590), reroll_shop (:2855 +
//!   calculate_reroll_cost common_events.lua:2263), voucher redeem
//!   (card.lua:1813/:1880), pack buy = Card:open cost only (card.lua:1681,
//!   opening deferred to the consumables track)
//!
//! Integration pass (all wired): setting_blind / first_hand_drawn /
//! buying_card / selling_self / selling_card / reroll_shop / ending_shop /
//! using_consumeable / open_booster / skipping_booster /
//! playing_card_added joker contexts; consumable inventory + use/sell/
//! buy-and-use; booster packs open with real contents (all five kinds).
//!
//! Wave-7 flow jokers (final wave) are wired here: Luchador (SellingSelf →
//! `disable_boss`), Chicot / Ceremonial Dagger (SettingBlind → boss disable /
//! slice-right), Invisible Joker (round counter + SellingSelf duplication),
//! Perkeo (EndingShop negative consumable copy), To Do List (round-end
//! re-roll of its paid hand).
//!
//! Still-unmodeled joker contexts: skip_blind (Throwback scores via its
//! x_mult update mirror without it), debuffed_hand (Matador).

use crate::card::{Card, Enhancement, Seal};
use crate::consumables::{self, CanUseState, ConsumableEnv, JokerSnap, UseOutcome};
use crate::deck::{rank_from_letter, sort_hand_desc, suit_from_letter, Deck};
use crate::hand_eval::{evaluate_poker_hand, EvalContext, HandKinds, HandType};
use crate::item_gen::{
    card_cost, card_removed, center_cost, center_display_name, center_set, create_card,
    create_card_for_shop, front_keys, get_new_boss, get_next_tag_key, get_next_voucher_key,
    poll_edition, shop_close, shop_pack_cards, shop_voucher_card, Area, CreateCardArgs, GameCtx,
    GenCard, ShopState, BOOSTERS,
};
use crate::jokers::{self, CardArea, CreateConsumable, HandInfo, Joker, JokerContext, JokerEffect, JokerGlobals};
use crate::rng::BalatroRng;
use crate::scoring::{evaluate_play_boss, BossState, HandLevels, PlayResult, RoundState};

mod tags;
pub use tags::{tag_is_modeled, MODELED_TAGS};

/// `get_blind_amount(ante)` — misc_functions.lua:919 (scaling 1 = White/Red
/// stake; scaling 2/3 are Green/Purple+ stakes).
/// `G.GAME.perishable_rounds` (game.lua:1914): rounds a perishable joker
/// stays active before it debuffs.
pub const PERISHABLE_ROUNDS: u32 = 5;
/// `G.GAME.rental_rate` (game.lua:1915): dollars a rental joker costs at each
/// round end (card.lua:2271-2275).
pub const RENTAL_RATE: f64 = 3.0;

/// Lua's `a % b` on doubles as LuaJIT computes it (lj_vm_foldarith / BC_MODVV):
/// `a - floor(a/b)*b`. Differs from Rust's `%` (C `fmod`, exact) for `|a| >
/// 2^53`-ish magnitudes (the product rounds) and for infinite operands:
/// `5 % inf` is NaN here (`0*inf`), `5.0 % INFINITY` is 5 in Rust; `inf % x`
/// and `x % 0` are NaN in both.
pub fn lua_mod(a: f64, b: f64) -> f64 {
    a - (a / b).floor() * b
}

/// `math.floor(math.log10(x) - 1)` (misc_functions.lua:928).
pub fn lua_floor_log10_minus1(x: f64) -> f64 {
    (x.log10() - 1.0).floor()
}

/// Lua's `x ^ y` as LuaJIT evaluates it (interpreter and JIT agree, checked
/// 20000/20000 on random operands): an integer-valued `y` that fits an `i32`
/// goes through `lj_vm_powi` -- right-to-left binary exponentiation
/// (`r *= x` on each set bit, `x *= x` each step; `1 / x^|y|` for negative
/// `y`) -- everything else through C `pow`. The two differ by up to a few ulp
/// for `x^n` with large `n`. In `get_blind_amount` that is invisible for
/// `(b + (k*c)^d)^c` (the 2-significant-digit truncation absorbs it) but fatal
/// for the granularity `10^floor(log10(amount) - 1)`: libm `pow(10, e)` differs
/// from LuaJIT's `10^e` for 252 of the 309 exponents 0..=308 (first at e = 23),
/// and `f64::powf` there moved every requirement from ante 21 (scaling 1).
pub fn lua_pow(x: f64, y: f64) -> f64 {
    let k = y as i32; // saturating; NaN -> 0
    if k as f64 == y && !y.is_nan() {
        let mut n = k.unsigned_abs();
        let mut base = x;
        let mut r = 1.0_f64;
        while n > 0 {
            if n & 1 == 1 {
                r *= base;
            }
            base *= base;
            n >>= 1;
        }
        return if k < 0 { 1.0 / r } else { r };
    }
    x.powf(y)
}

/// `10^e` as Lua's `^`.
pub fn lua_pow10(e: f64) -> f64 {
    lua_pow(10.0, e)
}

/// The end-of-round / play-end test `G.GAME.chips - G.GAME.blind.chips >= 0`
/// (state_events.lua:96 and :1139, game.lua:3196, blind.lua:400). NOT the same
/// as `chips >= blind`: with `chips == blind == inf` the subtraction is NaN and
/// the test is false; with a NaN on either side it is false.
pub fn round_cleared(chips: f64, blind_chips: f64) -> bool {
    chips - blind_chips >= 0.0
}

pub fn get_blind_amount(ante: i32, scaling: u8) -> f64 {
    let amounts: [f64; 8] = match scaling {
        2 => [300., 900., 2600., 8000., 20000., 36000., 60000., 100000.],
        3 => [300., 1000., 3200., 9000., 25000., 60000., 110000., 200000.],
        _ => [300., 800., 2000., 5000., 11000., 20000., 35000., 50000.],
    };
    if ante < 1 {
        return 100.0;
    }
    if ante <= 8 {
        return amounts[(ante - 1) as usize];
    }
    let k = 0.75_f64;
    let a = amounts[7];
    let b = 1.6_f64;
    let c = (ante - 8) as f64;
    let d = 1.0 + 0.2 * c;
    let amount = (a * lua_pow(b + lua_pow(k * c, d), c)).floor();
    // amount - amount % 10^(floor(log10(amount)) - 1)
    let granularity = lua_pow10(lua_floor_log10_minus1(amount));
    amount - lua_mod(amount, granularity)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    BlindSelect,
    SelectingHand,
    RoundEval,
    Shop,
    /// A booster pack is open (G.STATES.*_PACK); `Game::pack` holds its
    /// contents. `pack_pick` / `pack_skip` return to Shop.
    PackOpen,
    GameOver,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlindKind {
    Small,
    Big,
    Boss,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlindState {
    Select,
    Upcoming,
    Current,
    Defeated,
    Skipped,
    Hide,
}

#[derive(Clone, Debug)]
pub struct CurrentBlind {
    pub kind: BlindKind,
    /// P_BLINDS key ("bl_small", "bl_big", or the boss key).
    pub key: String,
    pub chips: f64,
    pub dollars: f64,
    pub mult: f64,
    /// Boss-effect state (None for Small/Big).
    pub boss: Option<BossState>,
}

/// A skip tag on the run (`Tag` class, tag.lua). Only the fields the
/// implemented tag effects need.
#[derive(Clone, Debug)]
pub struct Tag {
    /// P_TAGS key ("tag_skip", ...).
    pub key: String,
    /// `self.triggered` — consumed tags are pruned after each pass.
    pub triggered: bool,
    /// Orbital Tag's chosen hand (tag.lua:104-113, from
    /// `G.GAME.orbital_choices[ante][blind_type]`).
    pub orbital_hand: Option<HandType>,
}

/// Purchase/sell metadata for one owned joker — the slice of `Card` state
/// (`base_cost` card.lua:335, `extra_value` card.lua:382) that the sell-value
/// and cost math reads. Kept in a Vec parallel to `Game::jokers` (same
/// length, same slot order; jokers.rs owns the `Joker` struct itself and is
/// not extended here).
#[derive(Clone, Debug)]
pub struct JokerMeta {
    /// Center key as bought ("j_joker", ...). For placeholder jokers this
    /// preserves the real key for state dumps.
    pub key: String,
    /// `center.cost` (0 stands for the `center.cost or 1` default).
    pub base_cost: i64,
    /// Purchase edition (mirrors `Joker::edition`; item_gen terms for the
    /// cost math).
    pub edition: Option<crate::item_gen::Edition>,
    /// `ability.extra_value`. Gift Card (the only writer besides Egg) is
    /// deferred; Egg's accumulator lives in `Joker::chips` (jokers_wave5)
    /// and `joker_sell_value` reads it from there.
    pub extra_value: f64,
    /// True when `Joker::by_key` has no implementation for `key`: the slot
    /// holds an inert stand-in (kind `j_joker` with `mult = 0` — its only
    /// effect branch adds `mult`, so it contributes nothing) that occupies
    /// a joker slot, counts for `joker_count`, and can be sold. The real
    /// joker's gameplay effects are NOT modeled.
    pub placeholder: bool,
}

/// One owned consumable in `G.consumeables.cards` (slot order).
#[derive(Clone, Debug)]
pub struct OwnedConsumable {
    /// Center key ("c_fool", ...).
    pub key: String,
    /// Negative edition (raises `consumable_slots` while owned) — only
    /// reachable through deferred content (Perkeo); kept for the slot math.
    pub negative: bool,
    /// `ability.extra_value` (Gift Card adds $1/round).
    pub extra_value: f64,
    /// `Card.sort_id` — creation order (card.lua:24). Perkeo's
    /// `pseudorandom_element(G.consumeables.cards)` sorts by it, so it — not
    /// the slot — decides the pick. 0 = unassigned (test-built): ties fall
    /// back to slot order.
    pub sort_id: u64,
}

/// One card inside an open booster pack.
#[derive(Clone, Debug)]
pub struct PackItem {
    /// The generated card (consumable / joker / playing card).
    pub card: GenCard,
    /// Standard-pack seal ('stdseal' roll).
    pub seal: Option<Seal>,
}

/// An open booster pack (Card:open, card.lua:1681-1812).
#[derive(Clone, Debug)]
pub struct PackState {
    /// P_CENTERS key of the opened pack ("p_arcana_normal_1", ...).
    pub key: String,
    /// Booster kind: "Arcana" / "Celestial" / "Spectral" / "Standard" /
    /// "Buffoon".
    pub kind: &'static str,
    /// `G.GAME.pack_choices` remaining.
    pub choices_left: u32,
    /// Contents still on the table (G.pack_cards).
    pub cards: Vec<PackItem>,
    /// Arcana/Spectral packs deal the hand while open
    /// (game.lua:3375/3428 → draw_from_deck_to_hand); it returns to the
    /// deck at pack end (G.FUNCS.end_consumeable →
    /// draw_from_hand_to_deck).
    pub hand_dealt: bool,
    /// `G.GAME.PACK_INTERRUPT` — the state the pack was opened from
    /// (`Shop` for a bought pack, `BlindSelect` for a Charm / Meteor /
    /// Ethereal / Standard / Buffoon tag pack, button_callbacks.lua:2204).
    /// `finish_pack` returns to it (end_consumeable, :2596-2598).
    pub interrupt: State,
}

#[derive(Clone, Debug)]
pub struct Game {
    pub rng: BalatroRng,
    pub deck: Deck,
    /// `G.GAME.starting_deck_size = #G.playing_cards` (game.lua:2375), set
    /// once at run start from the built deck (40 on Abandoned, 52 otherwise).
    /// Erosion reads it (card.lua:3894).
    pub starting_deck_size: usize,
    pub hand: Vec<Card>,
    pub discard_pile: Vec<Card>,
    /// G.jokers.cards, slot order.
    pub jokers: Vec<Joker>,
    pub levels: HandLevels,
    pub state: State,

    pub dollars: f64,
    /// Round score (G.GAME.chips).
    pub chips: f64,
    pub ante: i32,
    pub round: i32,
    pub hands_left: u32,
    pub discards_left: u32,
    pub hands_played_this_round: u32,
    /// G.GAME.current_round.discards_used (The House / The Serpent read it).
    pub discards_used: u32,
    /// G.GAME.hands_played — run-total plays (Handy Tag).
    pub hands_played_total: u32,
    pub unused_discards: u32,
    /// G.GAME.skips (Skip Tag reads it).
    pub skips: u32,

    /// `G.hand.config.real_card_limit`: the hand size as a plain SIGNED number
    /// (cardarea.lua:98). Buying, selling and consuming move it by plain arithmetic,
    /// so it can sit below zero and come back. What the game DEALS to and tests is
    /// `G.hand.config.card_limit = max(0, real_card_limit)` (cardarea.lua:99):
    /// [`Game::hand_limit`]. Section 29.24 of the development log.
    pub hand_size: i64,
    pub round_resets_hands: u32,
    pub round_resets_discards: u32,

    pub blind_states: [BlindState; 3], // Small, Big, Boss
    pub blind_on_deck: BlindKind,
    pub blind: Option<CurrentBlind>,
    /// Item-generation context (pools, ownership, boss history).
    pub item_ctx: GameCtx,
    /// This ante's boss key (G.GAME.round_resets.blind_choices.Boss).
    pub boss: String,
    /// Next shop voucher (G.GAME.current_round.voucher).
    pub voucher: String,
    /// Skip tags for Small/Big (G.GAME.round_resets.blind_tags).
    pub tag_small: String,
    pub tag_big: String,
    /// Open shop contents while in State::Shop.
    pub shop: Option<ShopState>,
    /// Money earned at round eval, applied at cash_out
    /// (G.GAME.current_round.dollars).
    pub round_eval_dollars: f64,

    /// G.GAME.current_round.most_played_poker_hand — starts High Card
    /// (game.lua:1964), recomputed at the end of every boss round
    /// (state_events.lua:130-137). The Ox keys on it.
    pub most_played: HandType,
    /// Active skip tags (G.GAME.tags).
    pub tags: Vec<Tag>,
    /// `G.GAME.round_resets.temp_reroll_cost` (D6 Tag sets it to 0 for the
    /// shop it fires in; cleared at the round end, state_events.lua:271).
    pub temp_reroll_cost: Option<f64>,
    /// `G.GAME.round_resets.boss_rerolled` — set by any boss reroll (Boss
    /// Tag, Director's Cut, Retcon), cleared when the ante's boss is
    /// redrawn (reset_blinds, common_events.lua:2334). Director's Cut allows
    /// one paid reroll per ante; Retcon ignores it.
    pub boss_rerolled: bool,
    /// Preview / env-selection rule, NOT game state: when true (the default) the
    /// selection rules the exact preview mirrors (`preview::Selectability`) raise
    /// the minimum play size to The Psychic's 5 whenever the hand can satisfy it
    /// (the env's play mask of obs_version 3 and 4); when false a smaller play is
    /// a selectable play that scores 0, as in the real game (blind.lua:519-527).
    /// Env revision 5 sets it false. Changes nothing the game itself does.
    pub psychic_steer: bool,
    /// `G.GAME.shop_free` — a Coupon Tag already fired this shop
    /// (tag.lua:'shop_final_pass'); reset at each cash_out.
    pub shop_free: bool,
    /// `G.GAME.shop_d6ed` — a D6 Tag already fired this shop; reset at each
    /// cash_out.
    pub shop_d6ed: bool,
    /// G.GAME.round_resets.temp_handsize (Juggle Tag), undone at round end
    /// (state_events.lua:270).
    pub temp_handsize: usize,
    /// Chicot disabling The Manacle in the `setting_blind` pass (the nested event of card.lua:2495): the
    /// explicit `draw_from_deck_to_hand(1)` of `Blind:disable` runs AFTER the deck's shuffle event and
    /// tests the limit as it is with the Manacle's -1 landed and its +1 not yet. Holds that limit until
    /// `select_blind` has shuffled (the development log 29.24, Review).
    manacle_setting_draw: Option<usize>,
    /// `G.hand.config.last_poll_size` (cardarea.lua:243-251), challenge Luxury Tax
    /// (`minus_hand_size_per_X_dollar`): `floor(dollars / X)` as of the last poll, 0 at the start.
    /// See [`Game::luxury_sync`].
    lux_last: i64,
    /// Luxury Tax only: the money of a Faceless Joker's discard, applied after the refill.
    discard_late_dollars: f64,
    /// Number of `blind_reset_refresh` calls so far (a play compares it before and after: the played cards sit
    /// outside deck / hand / discard while the play is scored).
    refresh_calls: u32,
    /// Amber Acorn (blind.lua:190-205): the three shuffles of G.jokers are queued events, they run after the synchronous
    /// `setting_blind` joker pass (see `Game::acorn_shuffle`).
    acorn_pending: bool,
    /// `G.GAME.orbital_choices[ante]` for Small/Big/Boss — drawn from the
    /// 'orbital' stream the first time each ante's blind-select screen is
    /// built (UI_definitions.lua:1506-1516).
    pub orbital_choices: [HandType; 3],
    orbital_ante: i32,
    /// Every ante whose three orbital hands were drawn, with the hands. The
    /// real game stores them per ante (`orbital_choices[ante]`) and draws an
    /// ante's hands only once, so when Hieroglyph / Petroglyph lower the ante
    /// mid-run the earlier ante's stored hands come back and the 'orbital'
    /// stream is not touched again (UI_definitions.lua:1505-1516).
    orbital_history: Vec<(i32, [HandType; 3])>,
    /// G.FORCE_BOSS (common_events.lua:2347): every boss draw returns this
    /// key without consuming the 'boss' stream or bumping bosses_used.
    pub force_boss: Option<String>,

    pub win_ante: i32,
    pub won: bool,
    /// `G.GAME.stake` (1 = White … 8 = Gold). Set once at start_run
    /// (game.lua:2049-2059); the ladder modifiers derived from it are applied
    /// to the fields below (scaling, item_ctx enable_* flags, starting
    /// discards, Small-blind reward).
    pub stake: u8,
    /// `G.GAME.modifiers.scaling` (1/2/3): the blind score-requirement table
    /// selector (misc_functions.lua:919-954). White/Red = 1, Green–Blue = 2,
    /// Purple+ = 3. Distinct from `ante_scaling` (the Plasma-deck multiplier).
    pub scaling: u8,
    /// `starting_params.ante_scaling` — the Plasma-deck blind-chip multiplier
    /// (=1 for Red deck). NOT the score-table selector (that is `scaling`).
    pub ante_scaling: u8,
    pub interest_amount: f64,
    pub interest_cap: f64,
    pub next_card_index: u64,

    /// `G.GAME.bankrupt_at` (game.lua:1922) — the floor `dollars` may reach
    /// when buying/rerolling; Credit Card shifts it by -20 (card.lua:593).
    pub bankrupt_at: f64,
    /// `G.GAME.current_round.reroll_cost` (calculate_reroll_cost,
    /// common_events.lua:2263-2269).
    pub reroll_cost: f64,
    /// `G.GAME.current_round.reroll_cost_increase`.
    reroll_cost_increase: f64,
    /// `G.GAME.round_resets.reroll_cost` (base 5, game.lua:2153-2157;
    /// Reroll Surplus/Glut lower it).
    pub round_resets_reroll_cost: f64,
    /// `G.GAME.current_round.free_rerolls` (Chaos the Clown).
    pub free_rerolls: i64,
    /// `G.jokers.config.card_limit` (5 base; Antimatter and negative-edition
    /// jokers raise it, card.lua:630-640 / 1950-1956). SIGNED: every later write is a plain
    /// `+1` / `-1` / `= 0` (never `change_size`), so a challenge that sets the limit to 0
    /// (Jokerless; Typecast at ante 4) followed by the loss of a Negative joker gives -1
    /// (card.lua:694), and a Negative joker taken at 0 slots gives +1 (card.lua:630-640).
    pub joker_slots: i64,
    /// Purchase metadata parallel to `jokers`. Jokers pushed directly into
    /// `jokers` by tests carry no meta; every meta-aware path degrades to
    /// the old behavior (sell value 0, no add_to_deck effects) for them.
    pub joker_meta: Vec<JokerMeta>,

    // ---- integration pass: consumables / packs / probabilities ----
    /// `G.consumeables.cards`, slot order.
    pub consumables: Vec<OwnedConsumable>,
    /// `G.consumeables.config.card_limit` (2 base; Crystal Ball +1,
    /// negative consumables +1 while owned).
    pub consumable_slots: usize,
    /// `G.GAME.probabilities.normal` (Oops! All 6s doubles every entry;
    /// `normal` is the only one the base game reads).
    pub prob_normal: f64,
    /// True while `use_consumable` runs: `Card:use_consumeable` parks the game
    /// in PLAY_TAROT (card.lua:1043+ `G.STATE = G.STATES.PLAY_TAROT`), so a
    /// hand-size gain from a joker it creates draws nothing (cardarea.lua:100).
    pub in_consumable_use: bool,
    /// `G.GAME.consumeable_usage_total.tarot` (Fortune Teller).
    pub tarot_used_total: u32,
    /// Distinct Planet keys ever used (`G.GAME.consumeable_usage` filtered
    /// to set == 'Planet' — Satellite counts them).
    pub planets_used: std::collections::BTreeSet<String>,
    /// `G.GAME.last_tarot_planet` (The Fool's copy target).
    pub last_tarot_planet: Option<String>,
    /// `G.GAME.ecto_minus` (Ectoplasm's growing hand-size cost).
    pub ecto_minus: u32,
    /// `G.GAME.last_hand_played` (Blue Seal's planet pick).
    pub last_hand_played: Option<HandType>,
    /// `G.GAME.current_round.idol_card` (reset_idol_card,
    /// common_events.lua:2271-2286): (rank id, suit); None = no valid card
    /// (all-stone deck) → the Ace-of-Spades default.
    pub idol_card: Option<(i32, crate::card::Suit)>,
    /// `G.GAME.current_round.mail_card.id` (reset_mail_rank).
    pub mail_rank_id: Option<i32>,
    /// `G.GAME.current_round.ancient_card.suit` (reset_ancient_card —
    /// each roll excludes the previous suit).
    pub ancient_suit: Option<crate::card::Suit>,
    /// `G.GAME.current_round.castle_card.suit` (reset_castle_card).
    pub castle_suit: Option<crate::card::Suit>,
    /// Open booster pack while in `State::PackOpen`.
    pub pack: Option<PackState>,

    /// Selected Back (deck) identity: index into `content::BACKS`
    /// (0 = b_red … 14 = b_erratic). Drives the observation's deck one-hot
    /// and records which `apply_to_run` (back.lua:174-278) was applied at
    /// start_run. Red (0) is the baseline.
    pub deck_id: u8,
    /// `G.GAME.modifiers.money_per_hand or 1` (state_events.lua:1166-1168) —
    /// dollars per hand left at round eval. Green deck sets 2.
    pub money_per_hand: f64,
    /// `G.GAME.modifiers.money_per_discard` (state_events.lua:1170-1173) —
    /// dollars per discard left at round eval, only paid when set AND
    /// discards_left > 0. `None` = unset (base decks pay nothing). Green sets 1.
    pub money_per_discard: Option<f64>,
    /// `G.GAME.modifiers.no_interest` (state_events.lua:1191) — Green deck
    /// suppresses the per-$5 interest payout.
    pub no_interest: bool,
    /// The challenge this run plays and the rules it carries (`G.GAME.challenge`,
    /// `G.GAME.modifiers`, `no_blind_reward`, `joker_rate = 0`; game.lua:2063-2125), or `None`
    /// for a plain run. The ONE place the challenge rules live: `ChallengeRules` parses the
    /// custom rules as the Lua dispatch does and stores them; a rule that changes play reads it
    /// from here. The start parameters the challenge replaces (`rules.modifiers`), the
    /// restrictions (`item_ctx.banned_keys`), the deck and the kit are applied at construction
    /// and need no later read.
    pub challenge: Option<crate::challenge::ChallengeRules>,
}

/// Order key of one Joker/consumable candidate for `pseudorandom_element` /
/// `pseudoshuffle`: its `sort_id` (creation order, card.lua:24 - see
/// misc_functions.lua:206-217, :253-268). With the `legacy_slot_order`
/// feature (diagnostic only: reproduces the pre-sort_id engine, where slot
/// order stood in for creation order) it is the slot index instead.
#[inline]
fn pick_key(sort_id: u64, slot: usize) -> u64 {
    if cfg!(feature = "legacy_slot_order") {
        slot as u64
    } else {
        sort_id
    }
}

/// Sort `pool` (slot indices of one card area) into the order
/// `pseudorandom_element` indexes with `math.random`: ascending `sort_id`
/// (ties - only reachable for cards with an unassigned id 0 - keep slot
/// order).
fn creation_sorted(kind: &'static str, pool: &mut [usize], sort_id_of: impl Fn(usize) -> u64) {
    #[cfg(feature = "pick_trace")]
    let slot_order = pool.to_vec();
    pool.sort_by_key(|&slot| (pick_key(sort_id_of(slot), slot), slot));
    #[cfg(feature = "pick_trace")]
    crate::pick_trace::note(
        kind,
        slot_order != pool,
        &slot_order.iter().map(|&s| sort_id_of(s)).collect::<Vec<_>>(),
    );
    #[cfg(not(feature = "pick_trace"))]
    let _ = kind;
}

/// A playing card sitting in the shop or in an opened Standard pack is already
/// a constructed `Card`: its `sort_id` (the deck counter, `next_card_index`) is
/// fixed at creation and the later buy/pick keeps it. Stamp it now, in creation
/// order. With the `legacy_playing_card_ids` feature (diagnostic only) the id is
/// instead assigned when the card enters the deck (the pre-fix behavior).
fn stamp_playing_card(next_card_index: &mut u64, gc: &mut GenCard) {
    if gc.front_key.is_some() && !cfg!(feature = "legacy_playing_card_ids") {
        *next_card_index += 1;
        gc.seq = *next_card_index;
    }
}

impl Game {
    /// Fresh Red-deck White-stake run (Game:start_run minus item draws —
    /// boss/voucher/tags come from item_gen).
    pub fn new_run(seed: &str) -> Game {
        Game::new_run_forced_boss(seed, None)
    }

    /// `new_run` on a profile with unlocks beyond the fresh-profile
    /// defaults: every key in `unlocked_extra` passes the pool
    /// `unlocked ~= false` gate (the real game applies meta.jkr's
    /// `unlocked` section to `P_CENTERS` at boot, before any run starts,
    /// so it must be injected before the start_run item draws below).
    pub fn new_run_unlocked(
        seed: &str,
        unlocked_extra: std::collections::HashSet<String>,
    ) -> Game {
        Game::new_run_profile(seed, unlocked_extra, std::collections::HashSet::new())
    }

    /// `new_run_unlocked` but forcing every boss blind to `force` (testing /
    /// targeted training on a specific boss; `None` = normal boss draw).
    pub fn new_run_unlocked_forced(
        seed: &str,
        force: Option<&str>,
        unlocked_extra: std::collections::HashSet<String>,
    ) -> Game {
        Game::new_run_cfg(seed, force, unlocked_extra, std::collections::HashSet::new(), 1)
    }

    /// `new_run_unlocked_forced` at an arbitrary stake (1 = White … 8 = Gold).
    /// Applies the full stake-modifier ladder (game.lua:2049-2059).
    pub fn new_run_staked(
        seed: &str,
        force: Option<&str>,
        unlocked_extra: std::collections::HashSet<String>,
        stake: u8,
    ) -> Game {
        Game::new_run_cfg(seed, force, unlocked_extra, std::collections::HashSet::new(), stake)
    }

    /// `new_run_unlocked` plus the profile's *discovered* set (meta.jkr
    /// `discovered` section, applied to `P_CENTERS.*.discovered` at boot).
    /// Discoveries gate the Tag pool's `requires` entries
    /// (tag_rare/negative/foil/holo/polychrome need their center
    /// discovered — common_events.lua get_current_pool Tag arm), so they
    /// must be injected before the start_run tag draws.
    pub fn new_run_profile(
        seed: &str,
        unlocked_extra: std::collections::HashSet<String>,
        discovered: std::collections::HashSet<String>,
    ) -> Game {
        Game::new_run_cfg(seed, None, unlocked_extra, discovered, 1)
    }

    /// `new_run` with G.FORCE_BOSS set (common_events.lua:2347): every boss
    /// selection returns `force` without touching the 'boss' RNG stream or
    /// the bosses_used tallies. Used by boss parity fixtures.
    pub fn new_run_forced_boss(seed: &str, force: Option<&str>) -> Game {
        Game::new_run_cfg(
            seed,
            force,
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
            1,
        )
    }

    fn new_run_cfg(
        seed: &str,
        force: Option<&str>,
        unlocked_extra: std::collections::HashSet<String>,
        discovered: std::collections::HashSet<String>,
        stake: u8,
    ) -> Game {
        Game::new_run_cfg_deck(seed, force, unlocked_extra, discovered, stake, 0, None, None)
    }

    /// `new_run_unlocked_forced` at an arbitrary stake AND deck. `deck` is an
    /// index into `content::BACKS` (0 = b_red … 14 = b_erratic). Applies the
    /// stake-modifier ladder (game.lua:2049-2059) then the Back's
    /// `apply_to_run` (back.lua:174-278). All 15 Backs are built and certified
    /// (the scalar, starting-inventory and deck-construction / RNG ones).
    pub fn new_run_deck_staked(
        seed: &str,
        force: Option<&str>,
        unlocked_extra: std::collections::HashSet<String>,
        stake: u8,
        deck_idx: u8,
    ) -> Game {
        Game::new_run_cfg_deck(
            seed,
            force,
            unlocked_extra,
            std::collections::HashSet::new(),
            stake,
            deck_idx,
            None,
            None,
        )
    }

    /// `new_run_deck_staked` that starts the run holding `kit` — the real
    /// game's Challenge-mode start for jokers / consumables / vouchers /
    /// starting money (see `crate::start_kit` for the order of operations
    /// and what is mirrored). An empty kit is a plain start, bit for bit.
    pub fn new_run_kit(
        seed: &str,
        force: Option<&str>,
        unlocked_extra: std::collections::HashSet<String>,
        stake: u8,
        deck_idx: u8,
        kit: &crate::start_kit::StartKit,
    ) -> Game {
        Game::new_run_cfg_deck(
            seed,
            force,
            unlocked_extra,
            std::collections::HashSet::new(),
            stake,
            deck_idx,
            Some(kit),
            None,
        )
    }

    /// The general constructor: a run at `stake` with deck `deck_idx`,
    /// optionally holding `kit`, on a profile with `unlocked_extra` unlocks
    /// (jokers and vouchers that pass the pool's `unlocked ~= false` gate) and
    /// `discovered` centers (the tag pool's `requires` gate). The other
    /// `new_run_*` constructors are this one with an empty profile part.
    pub fn new_run_profile_deck(
        seed: &str,
        force: Option<&str>,
        unlocked_extra: std::collections::HashSet<String>,
        discovered: std::collections::HashSet<String>,
        stake: u8,
        deck_idx: u8,
        kit: Option<&crate::start_kit::StartKit>,
    ) -> Game {
        Game::new_run_cfg_deck(seed, force, unlocked_extra, discovered, stake, deck_idx, kit, None)
    }

    /// A real challenge run, as `G.FUNCS.start_challenge_run` starts it
    /// (button_callbacks.lua:1847-1850): stake 1 (White), the Challenge Deck (`b_challenge`,
    /// index 15, 3 discards), the challenge's `rules.modifiers`, kit (jokers, consumables,
    /// vouchers, pinned), restrictions and deck, on a fresh profile. The order of the Lua's
    /// `start_run` challenge branch is in `crate::challenge`; the rules of `rules.custom` are
    /// parsed and stored in [`Game::challenge`] (see [`crate::challenge::ChallengeRules`]).
    pub fn new_run_challenge(def: &'static crate::challenge::ChallengeDef, seed: &str) -> Game {
        Game::new_run_challenge_cfg(
            def,
            seed,
            None,
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
            1,
        )
    }

    /// [`Game::new_run_challenge`] looked up by id (`c_rich_1`, ...). Panics on an unknown id.
    pub fn new_run_challenge_id(id: &str, seed: &str) -> Game {
        let def = crate::challenge::challenge_by_id(id)
            .unwrap_or_else(|| panic!("unknown challenge id {id:?}"));
        Game::new_run_challenge(def, seed)
    }

    /// The general challenge constructor: `force` is `G.FORCE_BOSS` (it ignores the challenge's
    /// banned bosses, as in the Lua: common_events.lua:2347 runs before the ban filter),
    /// `unlocked_extra` / `discovered` the profile, `stake` 1 in the real game (`start_run`
    /// accepts any stake with a challenge, so the oracle can test the others).
    pub fn new_run_challenge_cfg(
        def: &'static crate::challenge::ChallengeDef,
        seed: &str,
        force: Option<&str>,
        unlocked_extra: std::collections::HashSet<String>,
        discovered: std::collections::HashSet<String>,
        stake: u8,
    ) -> Game {
        Game::new_run_cfg_deck(
            seed,
            force,
            unlocked_extra,
            discovered,
            stake,
            crate::challenge::CHALLENGE_DECK_IDX,
            None,
            Some(def),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_run_cfg_deck(
        seed: &str,
        force: Option<&str>,
        unlocked_extra: std::collections::HashSet<String>,
        discovered: std::collections::HashSet<String>,
        stake: u8,
        deck_idx: u8,
        kit: Option<&crate::start_kit::StartKit>,
        challenge: Option<&'static crate::challenge::ChallengeDef>,
    ) -> Game {
        assert!((1..=8).contains(&stake), "stake must be 1..=8, got {stake}");
        if challenge.is_some() {
            assert!(
                deck_idx == crate::challenge::CHALLENGE_DECK_IDX && kit.is_none(),
                "a challenge run is on the Challenge Deck and brings its own kit"
            );
        } else {
            assert!(deck_idx < 15, "deck must be 0..=14, got {deck_idx}");
        }
        // The challenge's own kit (jokers incl. `pinned`, consumables, vouchers): the Lua queues
        // them from `args.challenge` (game.lua:2067-2100). The start money is a modifier below.
        let challenge_kit_owned = challenge.map(crate::challenge::challenge_kit);
        let kit = challenge_kit_owned.as_ref().or(kit);
        let deck_key = crate::content::BACKS
            .get(deck_idx as usize)
            .map(|b| b.key)
            .unwrap_or("b_red");
        let mut rng = BalatroRng::new(seed);
        // Deck-construction Backs (Abandoned/Checkered) change the starting
        // composition; all others build the plain 52. The 'shuffle' stream is
        // seeded by key alone, so the permutation is composition-independent
        // for the 52-card decks (Checkered = Red permutation, suits relabelled)
        // and correctly differs for the 40-card Abandoned deck.
        let (mut deck, next_card_index) = if let Some(def) = challenge {
            // game.lua:2328-2375: the challenge's card list (or the filtered 52), sorted by the
            // full proto string, created in that order. Draws no seeded RNG.
            crate::challenge::build_challenge_deck(def, 0)
        } else if deck_key == "b_erratic" {
            // Erratic randomizes rank+suit of all 52 cards via the dedicated
            // 'erratic' pseudorandom stream (deck.rs). The stream is
            // independent of the boss/voucher/tag draws below, so building
            // here (before those draws) is RNG-neutral.
            Deck::erratic(&mut rng, 0)
        } else {
            Deck::for_deck(deck_key, 0)
        };
        // start_run shuffles once with the default 'shuffle' stream
        // (game.lua:2383) before the first round's 'nr' shuffle.
        deck.shuffle(&mut rng, "shuffle");
        // start_run item draws, exact order (game.lua:2177-2180):
        // boss, voucher, Small tag, Big tag.
        let mut item_ctx = GameCtx::new();
        item_ctx.unlocked_extra = unlocked_extra;
        item_ctx.discovered = discovered;
        // Challenge restrictions (game.lua:2127-2148): every banned card (and `ids` member), tag
        // and blind key. Written before the boss / voucher / tag draws below, which read the
        // set (`get_new_boss`, `get_next_voucher_key`, `get_next_tag_key`).
        let challenge_rules = challenge.map(crate::challenge::ChallengeRules::parse);
        if let Some(def) = challenge {
            for k in crate::challenge::banned_keys(def) {
                item_ctx.banned_keys.insert(k.to_string());
            }
        }
        // `rules.custom` that live in the item context (game.lua:2107-2125): `no_shop_jokers` is
        // `G.GAME.joker_rate = 0` (the Joker interval of `create_card_for_shop` is then empty),
        // `all_eternal` is read by `create_card`.
        if let Some(r) = &challenge_rules {
            if r.joker_rate_zero {
                item_ctx.joker_rate = 0.0;
            }
            if r.has("all_eternal") {
                item_ctx.all_eternal = true;
            }
        }
        // Stake-modifier ladder (game.lua:2049-2059). These flags gate joker
        // sticker generation in `create_card`; setting them here (before the
        // start_run item draws below) is RNG-neutral — boss/voucher/tag draws
        // do not read them, and no shop/pack joker is created yet.
        item_ctx.enable_eternals_in_shop = stake >= 4; // Black
        item_ctx.enable_perishables_in_shop = stake >= 7; // Orange
        item_ctx.enable_rentals_in_shop = stake >= 8; // Gold
        // Green sets scaling=2, Purple OVERWRITES to 3 (not additive).
        let scaling: u8 = if stake >= 6 {
            3
        } else if stake >= 3 {
            2
        } else {
            1
        };
        // Deck (Back) modifiers — applied on TOP of the game's base
        // starting_params (init_game_object: hands=4, discards=3, dollars=4,
        // hand_size=8, joker_slots=5, consumable_slots=2, ante_scaling=1).
        // back.lua:apply_to_run runs AFTER the stake ladder (game.lua:2061);
        // every field below is additive, so the two commute. All 15 Backs are
        // wired: the scalar parameters are applied here, the deck composition of
        // Abandoned/Checkered at the deck build above, the starting inventory
        // (vouchers, consumables) of Magic/Nebula/Ghost/Zodiac below.
        let mut d_hands: i32 = 0;
        let mut d_discards: i32 = 0;
        let mut d_dollars: f64 = 0.0;
        let mut d_joker_slots: i32 = 0;
        let mut d_hand_size: i32 = 0;
        let mut d_cons_slots: i32 = 0;
        let mut deck_ante_scaling: u8 = 1;
        let mut money_per_hand: f64 = 1.0;
        let mut money_per_discard: Option<f64> = None;
        // `G.GAME.modifiers.no_interest` (the Green deck's `no_interest`, or the challenge rule).
        let mut no_interest = challenge_rules.as_ref().is_some_and(|r| r.has("no_interest"));
        // Tier-2 starting-inventory decks apply vouchers (Card:apply_to_run,
        // back.lua:176-180/232-238) BEFORE the boss/voucher/tag draws below —
        // used_vouchers gates the voucher pool (item_gen::cull_center), so the
        // draws differ from Red. Voucher gameplay effects that alter later shop
        // generation (rates, shop size) are mirrored on item_ctx. Starting
        // consumables (back.lua:184-196) are materialized after construction.
        let mut deck_vouchers: Vec<&str> = Vec::new();
        let mut starting_consumables: Vec<&str> = Vec::new();
        match deck_key {
            "b_red" => d_discards += 1,   // {"discards":1}
            "b_blue" => d_hands += 1,     // {"hands":1}
            "b_yellow" => d_dollars += 10.0, // {"dollars":10}
            "b_black" => {
                // {"hands":-1,"joker_slot":1}
                d_hands -= 1;
                d_joker_slots += 1;
            }
            "b_painted" => {
                // {"hand_size":2,"joker_slot":-1}
                d_hand_size += 2;
                d_joker_slots -= 1;
            }
            "b_green" => {
                // {"extra_hand_bonus":2,"extra_discard_bonus":1,"no_interest":true}
                money_per_hand = 2.0;
                money_per_discard = Some(1.0);
                no_interest = true;
            }
            "b_plasma" => deck_ante_scaling = 2, // {"ante_scaling":2}
            "b_magic" => {
                // {"voucher":"v_crystal_ball","consumables":["c_fool","c_fool"]}
                // Crystal Ball (Card:apply_to_run, card.lua:1912-1916):
                // consumable card_limit +1. Two Fool tarots start in inventory.
                deck_vouchers.push("v_crystal_ball");
                d_cons_slots += 1;
                starting_consumables.push("c_fool");
                starting_consumables.push("c_fool");
            }
            "b_nebula" => {
                // {"voucher":"v_telescope","consumable_slot":-1}. Telescope's
                // apply_to_run is a no-op (card.lua:1910-1911); the slot
                // delta comes from the Back config directly.
                deck_vouchers.push("v_telescope");
                d_cons_slots -= 1;
            }
            "b_ghost" => {
                // {"spectral_rate":2,"consumables":["c_hex"]}. spectral_rate
                // set on item_ctx below; one Hex spectral starts in inventory.
                starting_consumables.push("c_hex");
            }
            "b_zodiac" => {
                // {"vouchers":["v_tarot_merchant","v_planet_merchant","v_overstock_norm"]}
                // Tarot/Planet Merchant: rate = 4*extra (extra=2.4 → 9.6,
                // card.lua:1890-1898). Overstock: change_shop_size(+1)
                // (card.lua:1885-1888).
                deck_vouchers.push("v_tarot_merchant");
                deck_vouchers.push("v_planet_merchant");
                deck_vouchers.push("v_overstock_norm");
                item_ctx.tarot_rate = 9.6;
                item_ctx.planet_rate = 9.6;
                item_ctx.shop_joker_max += 1;
            }
            // b_anaglyph: empty config; boss-defeat Double Tag hook lives in
            // end_round. b_erratic: deck build handled above.
            _ => {}
        }
        // Redeemed deck vouchers gate the pool BEFORE the start-of-run draws.
        for v in &deck_vouchers {
            item_ctx.used_vouchers.insert(v.to_string());
        }
        // Kit vouchers are marked used synchronously too (game.lua:2092), so
        // the first shop voucher below is drawn without them (their effects
        // are applied later, as events: `Game::apply_start_kit`).
        if let Some(kit) = kit {
            for v in &kit.vouchers {
                item_ctx.used_vouchers.insert(v.clone());
            }
        }
        if deck_key == "b_ghost" {
            item_ctx.spectral_rate = 2.0;
        }
        // Blue stake (>=5): starting_params.discards -= 1. Base discards=3;
        // Red deck adds +1 via d_discards.
        let mut discards_base: u32 =
            (3 + d_discards - if stake >= 5 { 1 } else { 0 }).max(0) as u32;
        let mut hands_base: u32 = (4 + d_hands).max(0) as u32;
        // The kit's starting-money delta stands for the challenge modifier
        // `dollars` (game.lua:2104), which replaces starting_params.dollars.
        let mut dollars_start: f64 = 4.0 + d_dollars + kit.map_or(0.0, |k| k.dollars);
        // The CardArea is created with `starting_params.hand_size` (8, +2 Painted) and
        // `real_card_limit` starts equal to it: no clamp, a later change_size is plain arithmetic.
        let mut hand_size_start: i64 = 8 + d_hand_size as i64;
        let mut joker_slots_start: i64 = (5 + d_joker_slots).max(0) as i64;
        let mut cons_slots_start: usize = (2 + d_cons_slots).max(0) as usize;
        let mut reroll_cost_start: f64 = 5.0;
        // A challenge's `rules.modifiers` REPLACE `starting_params[id]` (game.lua:2104), after the
        // stake ladder and the Back's `apply_to_run`: a challenge that sets `discards` erases
        // Blue stake's -1, one that sets `dollars` the Yellow deck's +10. Every use of the
        // parameters (CardArea limits, `round_resets`, the start money) comes after this.
        if let Some(def) = challenge {
            for m in def.modifiers {
                assert!(
                    crate::challenge::SUPPORTED_MODIFIERS.contains(&m.id),
                    "challenge {}: rules.modifiers {:?} is not modelled",
                    def.id,
                    m.id
                );
                match m.id {
                    "dollars" => dollars_start = m.value,
                    "hands" => hands_base = m.value.max(0.0) as u32,
                    "discards" => discards_base = m.value.max(0.0) as u32,
                    "joker_slots" => joker_slots_start = m.value as i64,
                    "hand_size" => hand_size_start = m.value as i64,
                    "consumable_slots" => cons_slots_start = m.value.max(0.0) as usize,
                    "reroll_cost" => reroll_cost_start = m.value,
                    _ => unreachable!(),
                }
            }
        }
        let boss = match force {
            Some(key) => key.to_string(),
            None => get_new_boss(&mut rng, &mut item_ctx).to_string(),
        };
        let voucher = get_next_voucher_key(&mut rng, &item_ctx, false).to_string();
        let tag_small = get_next_tag_key(&mut rng, &item_ctx, "").to_string();
        let tag_big = get_next_tag_key(&mut rng, &item_ctx, "").to_string();
        let mut game = Game {
            rng,
            starting_deck_size: deck.cards.len(),
            deck,
            hand: Vec::new(),
            discard_pile: Vec::new(),
            jokers: Vec::new(),
            levels: HandLevels::default(),
            state: State::BlindSelect,
            dollars: dollars_start, // starting_params.dollars (+Yellow deck)
            chips: 0.0,
            ante: 1,
            round: 0,
            // game.lua:2381-2382: set at start_run, before any blind.
            hands_left: hands_base,
            discards_left: discards_base,
            hands_played_this_round: 0,
            discards_used: 0,
            hands_played_total: 0,
            unused_discards: 0,
            skips: 0,
            hand_size: hand_size_start,
            round_resets_hands: hands_base,       // base 4 (±deck)
            round_resets_discards: discards_base, // base 3 +Red, −Blue-stake
            blind_states: [BlindState::Select, BlindState::Upcoming, BlindState::Upcoming],
            blind_on_deck: BlindKind::Small,
            blind: None,
            item_ctx,
            boss,
            voucher,
            tag_small,
            tag_big,
            shop: None,
            round_eval_dollars: 0.0,
            most_played: HandType::HighCard, // game.lua:1964
            tags: Vec::new(),
            temp_reroll_cost: None,
            boss_rerolled: false,
            psychic_steer: true,
            shop_free: false,
            shop_d6ed: false,
            temp_handsize: 0,
            manacle_setting_draw: None,
            lux_last: 0,
            discard_late_dollars: 0.0,
            refresh_calls: 0,
            acorn_pending: false,
            orbital_choices: [HandType::HighCard; 3],
            // Sentinel: a Hieroglyph kit starts at ante 0, which must still draw.
            orbital_ante: i32::MIN,
            orbital_history: Vec::new(),
            force_boss: force.map(str::to_string),
            win_ante: 8,
            won: false,
            stake,
            scaling,
            ante_scaling: deck_ante_scaling,
            interest_amount: 1.0,
            interest_cap: 25.0,
            next_card_index,
            bankrupt_at: 0.0,
            reroll_cost: reroll_cost_start, // base_reroll_cost (game.lua:2155-2157)
            reroll_cost_increase: 0.0,
            round_resets_reroll_cost: reroll_cost_start,
            free_rerolls: 0,
            joker_slots: joker_slots_start,
            joker_meta: Vec::new(),
            consumables: Vec::new(),
            consumable_slots: cons_slots_start, // game.lua:1893 (±deck)
            prob_normal: 1.0,    // game.lua:1929 probabilities.normal
            in_consumable_use: false,
            tarot_used_total: 0,
            planets_used: std::collections::BTreeSet::new(),
            last_tarot_planet: None,
            ecto_minus: 1, // `G.GAME.ecto_minus or 1` (card.lua:1502)
            last_hand_played: None,
            idol_card: None,
            mail_rank_id: None,
            ancient_suit: None,
            castle_suit: None,
            pack: None,
            deck_id: deck_idx,
            money_per_hand,
            money_per_discard,
            no_interest,
            challenge: challenge_rules,
        };
        // Tier-2 starting consumables (Magic: 2×Fool, Ghost: 1×Hex —
        // back.lua:184-196 create_card('Tarot', G.consumeables, …, v, 'deck')).
        // The forced key means no pool/edition RNG is drawn, so this is
        // RNG-neutral and its timing vs the start draws above does not matter.
        // Card:set_ability marks the center in used_jokers (find_joker domain)
        // and add_to_deck records the owned name.
        for key in &starting_consumables {
            if let Some(name) = center_display_name(key) {
                game.item_ctx.owned_names.insert(name.to_string());
            }
            crate::item_gen::mark_card_created(&mut game.item_ctx, key);
            let sort_id = game.item_ctx.next_seq();
            game.consumables.push(OwnedConsumable {
                key: key.to_string(),
                negative: false,
                extra_value: 0.0,
                sort_id,
            });
        }
        // start_run rolls the per-round joker streams once after the deck
        // shuffle (game.lua:2385-2389: reset_idol_card / reset_mail_rank /
        // ancient_card.suit=nil + reset_ancient_card / reset_castle_card).
        game.ancient_suit = None;
        game.reset_round_streams();
        // A challenge deck with enhanced cards (Fragile's glass, Medusa's stone) opens the
        // `enhancement_gate` jokers (Glass Joker, Stone Joker, ...) from the first shop and the
        // first Buffoon pack: the live deck scan of get_current_pool, cached at construction.
        if challenge.is_some() {
            game.sync_deck_enhancements();
        }
        // Challenge-start events (jokers, consumables, vouchers) run after
        // start_run returns, before the blind-select screen is built.
        if let Some(kit) = kit {
            game.apply_start_kit(kit);
        }
        // The run starts on the blind-select screen (its UI side effects
        // include the ante's 'orbital' draws).
        game.on_enter_blind_select();
        game
    }

    /// `reset_idol_card` / `reset_mail_rank` / `reset_ancient_card` /
    /// `reset_castle_card` (common_events.lua:2271-2325): rolled in that
    /// order at start_run (game.lua:2385-2389) and at every round end
    /// (state_events.lua:273-276), unconditionally — the streams advance
    /// whether or not the reader joker is owned. The card pools iterate
    /// `G.playing_cards` — every alive playing card in CREATION order
    /// (sort_id order; destroyed cards drop out) — excluding Stone cards.
    /// Public so a fair what-if world (engine-py `whatif.rs`) can re-roll the
    /// targets a player cannot see with the world's RNG; the game itself only
    /// calls it at run start and round end.
    pub fn reset_round_streams(&mut self) {
        let mut alive: Vec<(u64, i32, crate::card::Suit)> = self
            .deck
            .cards
            .iter()
            .chain(self.hand.iter())
            .chain(self.discard_pile.iter())
            .filter(|c| !c.is_stone())
            .map(|c| (c.sort_id, c.id, c.suit))
            .collect();
        alive.sort_by_key(|&(sid, _, _)| sid);
        let ante = self.ante;
        // reset_idol_card: pseudoseed('idol'..ante) over the valid cards.
        if !alive.is_empty() {
            let i = self
                .rng
                .randint(&format!("idol{ante}"), 1, alive.len() as i64) as usize
                - 1;
            self.idol_card = Some((alive[i].1, alive[i].2));
        } else {
            self.idol_card = None;
        }
        // reset_mail_rank: pseudoseed('mail'..ante).
        if !alive.is_empty() {
            let i = self
                .rng
                .randint(&format!("mail{ante}"), 1, alive.len() as i64) as usize
                - 1;
            self.mail_rank_id = Some(alive[i].1);
        } else {
            self.mail_rank_id = None;
        }
        // reset_ancient_card: pseudoseed('anc'..ante) over
        // {Spades,Hearts,Clubs,Diamonds} minus the current suit.
        {
            use crate::card::Suit;
            let pool: Vec<Suit> = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds]
                .into_iter()
                .filter(|&s| Some(s) != self.ancient_suit)
                .collect();
            let i = self
                .rng
                .randint(&format!("anc{ante}"), 1, pool.len() as i64) as usize
                - 1;
            self.ancient_suit = Some(pool[i]);
        }
        // reset_castle_card: pseudoseed('cas'..ante).
        if !alive.is_empty() {
            let i = self
                .rng
                .randint(&format!("cas{ante}"), 1, alive.len() as i64) as usize
                - 1;
            self.castle_suit = Some(alive[i].2);
        } else {
            self.castle_suit = None;
        }
    }

    /// Side effects of building the blind-select screen: the ante's three
    /// 'orbital' hand draws (UI_definitions.lua:1506-1516, replicated in
    /// tools/headless_oracle/harness.lua:263-282), the on-deck blind's
    /// 'Select' state (UI_definitions.lua:1489) and the immediate-tag
    /// pass (game.lua:3291-3292).
    fn on_enter_blind_select(&mut self) {
        self.blind_on_deck = self.compute_blind_on_deck();
        self.blind_states[self.blind_on_deck as usize] = BlindState::Select;
        if self.orbital_ante != self.ante {
            self.orbital_ante = self.ante;
            if let Some((_, stored)) = self.orbital_history.iter().find(|(a, _)| *a == self.ante) {
                // This ante's panels were built before (the ante went down
                // again): `orbital_choices[ante][type]` exists, nothing is drawn.
                self.orbital_choices = *stored;
            } else {
                let pool = self.levels.visible_hands_pairs_order();
                for choice in &mut self.orbital_choices {
                    // pseudorandom_element over a string array sorts by numeric
                    // key — i.e. keeps array order (misc_functions.lua:253-268).
                    let k = self.rng.randint("orbital", 1, pool.len() as i64) as usize - 1;
                    *choice = pool[k];
                }
                self.orbital_history.push((self.ante, self.orbital_choices));
            }
        }
        self.apply_immediate_tags();
        self.apply_new_blind_choice_tags();
    }

    /// The three 'orbital' hands (Small, Big, Boss) of the CURRENT ante as the
    /// Run Info > Blinds tab shows them (UI_definitions.lua:1506-1516 builds
    /// each blind panel and draws that panel's hand the first time it is
    /// built). Once the ante's blind-select screen has been built they are the
    /// stored `orbital_choices`; before that (the shop right after a boss falls,
    /// where the next ante's tags are already drawn and Run Info can be
    /// opened) they are the draws that screen will make, computed on a CLONE of
    /// the RNG: nothing advances, and the later real draws return the same
    /// hands (the 'orbital' stream is private to these draws; the visible-hand
    /// set cannot change between the shop and the blind-select screen).
    pub fn orbital_choices_shown(&self) -> [HandType; 3] {
        if self.orbital_ante == self.ante {
            return self.orbital_choices;
        }
        if let Some((_, stored)) = self.orbital_history.iter().find(|(a, _)| *a == self.ante) {
            return *stored;
        }
        let mut rng = self.rng.clone();
        let pool = self.levels.visible_hands_pairs_order();
        let mut out = [HandType::HighCard; 3];
        for c in &mut out {
            let k = rng.randint("orbital", 1, pool.len() as i64) as usize - 1;
            *c = pool[k];
        }
        out
    }

    /// Fix the three orbital hands of the CURRENT ante (they are public, e.g. shown in the post-boss
    /// shop at env revision 5) without touching the RNG: the blind-select screen that follows finds
    /// them stored and draws nothing. For fair what-if worlds, whose RNG is re-seeded.
    pub fn pin_orbital_choices(&mut self, hands: [HandType; 3]) {
        if self.orbital_ante == self.ante {
            return;
        }
        if let Some(e) = self.orbital_history.iter_mut().find(|(a, _)| *a == self.ante) {
            e.1 = hands;
        } else {
            self.orbital_history.push((self.ante, hands));
        }
    }

    /// True once this ante's orbital hands have been drawn (the blind-select
    /// screen of the ante has been built).
    pub fn orbital_drawn(&self) -> bool {
        self.orbital_ante == self.ante || self.orbital_history.iter().any(|(a, _)| *a == self.ante)
    }

    fn compute_blind_on_deck(&self) -> BlindKind {
        // UI_definitions.lua:1441-1444.
        let s = self.blind_states[0];
        if s != BlindState::Defeated && s != BlindState::Skipped && s != BlindState::Hide {
            return BlindKind::Small;
        }
        let b = self.blind_states[1];
        if b != BlindState::Defeated && b != BlindState::Skipped && b != BlindState::Hide {
            return BlindKind::Big;
        }
        BlindKind::Boss
    }

    /// The `enhancement_gate` cull (common_events.lua:2012-2018) scans
    /// `G.playing_cards` LIVE for the gate's enhancement center (Steel
    /// Joker, Stone Joker, Golden Ticket, Lucky Cat, Glass Joker...).
    /// Mirror it by rebuilding `item_ctx.deck_enhancements` from every
    /// playing card in the run before any pool draw can happen — Marble's
    /// stone card, tarot enhancements, Vampire strips and glass breakage
    /// all change the answer mid-run.
    fn sync_deck_enhancements(&mut self) {
        let mut set = std::collections::HashSet::new();
        for c in self
            .deck
            .cards
            .iter()
            .chain(self.hand.iter())
            .chain(self.discard_pile.iter())
        {
            let key = match c.enhancement {
                Enhancement::None => continue,
                Enhancement::Bonus => "m_bonus",
                Enhancement::Mult => "m_mult",
                Enhancement::Wild => "m_wild",
                Enhancement::Glass => "m_glass",
                Enhancement::Steel => "m_steel",
                Enhancement::Stone => "m_stone",
                Enhancement::Gold => "m_gold",
                Enhancement::Lucky => "m_lucky",
            };
            set.insert(key.to_string());
        }
        self.item_ctx.deck_enhancements = set;
    }

    /// `G.FUNCS.select_blind` + Blind:set_blind + round start deal.
    pub fn select_blind(&mut self) {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.select_blind_core();
        self.luxury_sync();
        r
    }

    fn select_blind_core(&mut self) {
        assert_eq!(self.state, State::BlindSelect);
        self.sync_deck_enhancements();
        self.blind_on_deck = self.compute_blind_on_deck();
        let kind = self.blind_on_deck;
        let (key, dollars, mult) = match kind {
            // Red stake+ (no_blind_reward.Small): the Small blind pays $0
            // (blind.lua:84). Applied at set_blind, mirroring the game.
            BlindKind::Small => ("bl_small".to_string(), 3.0, 1.0),
            BlindKind::Big => ("bl_big".to_string(), 4.0, 1.5),
            BlindKind::Boss => {
                let key = self.boss.clone();
                let proto = crate::content::BLINDS
                    .iter()
                    .find(|b| b.key == key)
                    .unwrap_or_else(|| panic!("unknown boss {key}"));
                (key, proto.dollars as f64, proto.mult)
            }
        };
        // `Blind:set_blind` (blind.lua:84): `no_blind_reward[type]` (the Red stake's Small
        // blind, the challenge rules `no_reward` / `no_reward_specific`) zeroes the payout.
        let dollars = if self.no_blind_reward(kind) { 0.0 } else { dollars };
        let idx = kind as usize;
        self.blind_states[idx] = BlindState::Current;
        let boss_state = (kind == BlindKind::Boss).then(|| BossState::new(&key));
        self.blind = Some(CurrentBlind {
            kind,
            key,
            // blind.lua:107: get_blind_amount(ante) * mult * ante_scaling.
            // `scaling` selects the score table (stake); `ante_scaling` is the
            // Plasma multiplier (=1 for Red deck). These were conflated before.
            chips: get_blind_amount(self.ante, self.scaling) * mult * self.ante_scaling as f64,
            dollars,
            mult,
            boss: boss_state,
        });
        self.round += 1;
        self.chips = 0.0;
        // new_round resets (state_events.lua:296-299) run BEFORE set_blind
        // (:333), so the Water/Needle subtractions below see fresh values.
        // hands_left keeps the max(1, ...) clamp (Hieroglyph/Troubadour can
        // depress round_resets.hands).
        self.hands_left = self.round_resets_hands.max(1);
        self.discards_left = self.round_resets_discards;
        self.hands_played_this_round = 0;
        self.discards_used = 0;
        // state_events.lua:303-305: per-hand-type played_this_round resets.
        self.levels.reset_played_this_round();
        // Shop resets in the same new_round block (state_events.lua:300-313):
        // reroll escalation rebases; free_rerolls = #find_joker('Chaos the
        // Clown') (non-debuffed copies, misc_functions.lua:903-917).
        self.reroll_cost_increase = 0.0;
        self.free_rerolls = self
            .joker_meta
            .iter()
            .zip(&self.jokers)
            .filter(|(m, j)| m.key == "j_chaos" && !j.debuff)
            .count() as i64;
        self.calculate_reroll_cost(true);

        // Blind:set_blind boss side effects (blind.lua:157-205), in source
        // order.
        if let Some(b) = self.blind.as_mut().and_then(|bl| bl.boss.as_mut()) {
            match b.name {
                "The Water" => {
                    // blind.lua:179-182.
                    b.discards_sub = self.discards_left;
                    self.discards_left = 0;
                }
                "The Needle" => {
                    // blind.lua:183-186.
                    b.hands_sub = self.round_resets_hands - 1;
                    self.hands_left -= b.hands_sub;
                }
                "The Manacle" => {
                    // blind.lua:187-189 — restored at defeat/disable.
                    self.add_hand_size(-1);
                }
                "Amber Acorn" => {
                    // blind.lua:190-205: flip every joker (no scoring effect) and QUEUE three shuffles of G.jokers
                    // with the 'aajk' stream (events: they run after the synchronous `setting_blind` joker pass,
                    // which therefore sees the jokers in their slot order: the Ceremonial Dagger slices the right
                    // neighbour BEFORE the shuffle, and the shuffle then runs over the survivors: oracle scenarios
                    // x.ch_knife_rt_acorn7..16). `legacy_acorn_order` keeps the old order (shuffle first, then the pass).
                    if self.jokers.len() > 1 {
                        if cfg!(feature = "legacy_acorn_order") {
                            self.acorn_shuffle();
                        } else {
                            self.acorn_pending = true;
                        }
                    }
                }
                _ => {}
            }
        }
        // Debuff pass over every playing card + joker (blind.lua:207-213).
        // All cards are in the deck at this point.
        self.apply_blind_debuffs();

        // Joker setting_blind pass (state_events.lua:335-337) — runs after
        // set_blind, before the deal.
        self.dispatch_setting_blind(kind == BlindKind::Boss);
        if std::mem::take(&mut self.acorn_pending) {
            crate::fix_trace("FIX:acorn_order");
            self.acorn_shuffle();
        }

        // round_start_bonus tags (game.lua:3213-3216): Juggle Tag adds
        // temp hand size before the deal (tag.lua:335-343).
        for i in 0..self.tags.len() {
            if !self.tags[i].triggered && self.tags[i].key == "tag_juggle" {
                self.tags[i].triggered = true;
                self.add_hand_size(3); // tag_juggle config h_size = 3
                self.temp_handsize += 3;
            }
        }
        self.tags.retain(|t| !t.triggered);

        // state_events.lua:344: G.deck:shuffle('nr'..ante) then deal.
        let key = format!("nr{}", self.ante);
        self.deck.shuffle(&mut self.rng, &key);
        self.state = State::SelectingHand;
        if let Some(limit_before) = self.manacle_setting_draw.take() {
            // Chicot's nested disable event (card.lua:2495) runs after the shuffle event:
            // G.FUNCS.draw_from_deck_to_hand(1) tests the limit with the Manacle's -1 landed
            // (a hand size of 1 -> 0 ends the run although the +1 follows), then deals one card.
            crate::fix_trace("FIX:manacle_disable_draws");
            if limit_before == 0 {
                crate::fix_trace("FIX:hand_size_game_over");
                self.state = State::GameOver;
                return;
            }
            if let Some(mut c) = self.deck.draw() {
                c.face_down = false;
                self.flipped_cards_roll(&mut c);
                self.hand.push(c);
                sort_hand_desc(&mut self.hand);
            }
        }
        if self.refill_hand() {
            // draw_from_deck_to_hand ended the run (hand size of zero or less):
            // `update_draw_to_hand` returns before first_hand_drawn / drawn_to_hand
            // (game.lua:3222-3224).
            return;
        }
        // first_hand_drawn pass (game.lua:3226-3231): after the first deal,
        // before Blind:drawn_to_hand — Certificate creates a sealed card.
        self.dispatch_first_hand_drawn();
        self.drawn_to_hand();
        // A deck with no card left when the blind is selected (Fragile's glass cards shatter until
        // none is left): the deal draws nothing and `update_selecting_hand` calls `end_round()` at
        // once (game.lua:3056-3058), a loss (a score of 0 is no Mr. Bones save). Oracle:
        // `tools/review24/gen_emptydeal.lua`, test `empty_deal.rs`. `legacy_empty_deal` restores the
        // stall (the player stuck in SelectingHand with an empty hand; the env's stall guard truncated).
        if !cfg!(feature = "legacy_empty_deal") && self.hand.is_empty() && self.deck.cards.is_empty() {
            crate::fix_trace("FIX:empty_deal");
            self.end_round_if_hand_exhausted();
        }
    }

    /// The `{setting_blind = true, blind}` joker loop
    /// (state_events.lua:335-337 → card.lua:2491-2601). The loop bound is
    /// evaluated once (Lua numeric for), so jokers created DURING the pass
    /// (Riff-raff / Cartomancer — their create events fire after the loop)
    /// are materialized after it, in effect order; jokers sliced by Madness
    /// mark `getting_sliced` immediately (skipping their own dispatch and
    /// later Madness picks) and dissolve after the loop.
    fn dispatch_setting_blind(&mut self, boss: bool) {
        let n0 = self.jokers.len();
        let mut sliced = vec![false; n0];
        // Post-loop creation queue, effect order: each entry is either a
        // consumable request or a riff-raff batch / marble stone / cert.
        enum Created {
            Consumable(CreateConsumable),
            RiffRaff(usize),
            Stone,
        }
        let mut created: Vec<Created> = Vec::new();
        // G.GAME.joker_buffer: Riff-raff adds its batch, Ceremonial Dagger
        // SUBTRACTS one (card.lua:2563 `joker_buffer - 1`), so it can go
        // negative: a Riff-raff to the right of a Dagger that slices a
        // neighbour sees the slot the Dagger is about to free.
        let mut pending_jokers: isize = 0;
        let mut pending_consumables = 0u32;
        let mut chicot_disable = false;
        for j in 0..n0 {
            if sliced[j] {
                // `context.setting_blind and not self.getting_sliced`
                // (card.lua:2491).
                continue;
            }
            let mut g = self.joker_globals(&[]);
            g.joker_count = (self.jokers.len() as isize + pending_jokers).max(0) as usize;
            g.consumable_pending = pending_consumables;
            let eff = jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::SettingBlind { boss },
                &g,
                &mut self.rng,
            );
            let Some(e) = eff else { continue };
            if e.destroy_random_joker {
                // Madness (card.lua:2507-2519): pool = every other joker
                // that is not eternal and not already getting_sliced;
                // pseudorandom_element('madness') sorts the pool by sort_id
                // (creation order), not slot order.
                let mut pool: Vec<usize> = (0..self.jokers.len())
                    .filter(|&i| {
                        i != j && !self.jokers[i].eternal && !sliced.get(i).copied().unwrap_or(false)
                    })
                    .collect();
                creation_sorted("madness", &mut pool, |s| self.jokers[s].sort_id);
                if !pool.is_empty() {
                    let k = self.rng.randint("madness", 1, pool.len() as i64) as usize - 1;
                    if pool[k] < sliced.len() {
                        sliced[pool[k]] = true;
                    }
                }
            }
            if e.burglar {
                // card.lua:2522-2529: ease_discard(-discards_left) then
                // ease_hands_played(+extra (3)).
                self.discards_left = 0;
                self.hands_left += 3;
            }
            if e.riff_raff {
                // card.lua:2530-2545: min(2, free slots incl. buffer).
                let free = self.joker_slots as isize - (self.jokers.len() as isize + pending_jokers);
                let n = free.clamp(0, 2) as usize;
                if n > 0 {
                    if pending_jokers < 0 {
                        crate::fix_trace("FIX:dagger_riff_buffer");
                    }
                    pending_jokers += n as isize;
                    created.push(Created::RiffRaff(n));
                }
            }
            if let Some(cc) = e.create_consumable {
                pending_consumables += 1;
                created.push(Created::Consumable(cc));
            }
            if e.create_stone_card {
                created.push(Created::Stone);
            }
            if e.slice_right {
                // Ceremonial Dagger (card.lua:2561-2570): slice the joker to
                // the RIGHT (`G.jokers.cards[my_pos+1]`) when it exists, is
                // not eternal, and is not already getting sliced; gain 2x its
                // sell value as permanent +mult.
                let r = j + 1;
                if r < n0
                    && !sliced[r]
                    && !self.jokers[r].eternal
                {
                    sliced[r] = true;
                    if !cfg!(feature = "legacy_sweep_fixes") {
                        pending_jokers -= 1;
                    }
                    let gain = self.joker_sell_value(r) * 2.0;
                    self.jokers[j].mult += gain;
                }
            }
            if e.disable_boss {
                // Chicot (card.lua:2492-2500) — disable after the pass.
                chicot_disable = true;
            }
        }
        // Sliced jokers dissolve (reverse order keeps indices valid).
        for i in (0..n0).rev() {
            if sliced[i] {
                self.destroy_joker(i);
            }
        }
        // Queued creations, effect order (the game's event queue order).
        for c in created {
            match c {
                Created::Consumable(cc) => self.create_joker_consumable(cc),
                Created::RiffRaff(n) => {
                    for _ in 0..n {
                        // create_card('Joker', G.jokers, nil, 0, ...) —
                        // _rarity = 0 forces the common pool. An earlier
                        // joker slot (Marble) may have just added a stone
                        // card, so re-sync the enhancement gates.
                        self.sync_deck_enhancements();
                        let args = CreateCardArgs {
                            rarity: Some(0.0),
                            key_append: "rif",
                            ..Default::default()
                        };
                        let card =
                            create_card(&mut self.rng, &mut self.item_ctx, "Joker", Area::Other, &args);
                        self.add_joker_from_gencard(&card);
                    }
                }
                Created::Stone => {
                    // Marble Joker (card.lua:2571-2588): random front from
                    // the 'marb_fr' stream over P_CARDS (sorted keys), a
                    // Stone card into the deck.
                    let fronts = front_keys();
                    let k = self.rng.randint("marb_fr", 1, fronts.len() as i64) as usize - 1;
                    let b = fronts[k].as_bytes();
                    self.next_card_index += 1;
                    let mut c = Card::new(
                        rank_from_letter(b[2] as char),
                        suit_from_letter(b[0] as char),
                    );
                    c.enhancement = Enhancement::Stone;
                    c.sort_id = self.next_card_index;
                    c.unique_val = 1.0 - self.next_card_index as f64 / 1603301.0;
                    self.deck.emplace_front(c);
                    // playing_card_joker_effects({true}) — Hologram.
                    self.dispatch_playing_card_added(1);
                }
            }
        }
        if chicot_disable {
            // Chicot neutralizes the boss for the round (card.lua:2492-2500).
            self.disable_boss();
        }
    }

    /// The `{first_hand_drawn = true}` joker loop (game.lua:3226-3231 →
    /// card.lua:2462-2481). Certificate's playing_card_added fires
    /// synchronously inside the branch; the card itself materializes after
    /// the loop ('cert_fr' + 'certsl' streams).
    fn dispatch_first_hand_drawn(&mut self) {
        let mut cert_cards = 0usize;
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            let eff = jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::FirstHandDrawn,
                &g,
                &mut self.rng,
            );
            if let Some(e) = eff
                && e.create_cert_card
            {
                cert_cards += 1;
                self.dispatch_playing_card_added(1);
            }
        }
        for _ in 0..cert_cards {
            let fronts = front_keys();
            let k = self.rng.randint("cert_fr", 1, fronts.len() as i64) as usize - 1;
            let b = fronts[k].as_bytes();
            self.next_card_index += 1;
            let mut c = Card::new(rank_from_letter(b[2] as char), suit_from_letter(b[0] as char));
            c.sort_id = self.next_card_index;
            c.unique_val = 1.0 - self.next_card_index as f64 / 1603301.0;
            let roll = self.rng.random("certsl");
            c.seal = Some(if roll > 0.75 {
                Seal::Red
            } else if roll > 0.5 {
                Seal::Blue
            } else if roll > 0.25 {
                Seal::Gold
            } else {
                Seal::Purple
            });
            // G.GAME.blind:debuff_card(_card) then G.hand:sort().
            let (smeared, pareidolia) = self.boss_debuff_flags();
            if let Some(b) = self.blind.as_ref().and_then(|bl| bl.boss.as_ref()) {
                b.debuff_card(&mut c, smeared, pareidolia);
            }
            self.hand.push(c);
            sort_hand_desc(&mut self.hand);
        }
    }

    /// `playing_card_joker_effects(cards)` (misc_functions.lua:1580-1584).
    fn dispatch_playing_card_added(&mut self, count: usize) {
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::PlayingCardAdded { count },
                &g,
                &mut self.rng,
            );
        }
    }

    /// Materialize a joker-created consumable (the queued create_card
    /// events in card.lua — 8 Ball '8ba', Seance 'sea', Superposition
    /// 'sup', Vagabond 'vag', Sixth Sense 'sixth', Hallucination 'hal',
    /// Cartomancer 'car', purple seal '8ba', blue seal 'blusl').
    fn create_joker_consumable(&mut self, cc: CreateConsumable) {
        let args = CreateCardArgs {
            key_append: cc.append,
            ..Default::default()
        };
        let card = create_card(&mut self.rng, &mut self.item_ctx, cc.ctype, Area::Other, &args);
        self.add_consumable_card(&card);
    }

    /// Put a generated consumable card into `G.consumeables` (emplace +
    /// add_to_deck + find_joker bookkeeping).
    fn add_consumable_card(&mut self, card: &GenCard) {
        if let Some(name) = center_display_name(&card.center_key) {
            self.item_ctx.owned_names.insert(name.to_string());
        }
        let negative = card.edition == Some(crate::item_gen::Edition::Negative);
        if negative {
            self.consumable_slots += 1; // card.lua:635-640
        }
        // The Card keeps the sort_id it was constructed with (shop -> inventory
        // buys and pack picks do not build a new Card); hand-built cards
        // (seq 0) get a fresh one.
        let sort_id = if card.seq != 0 { card.seq } else { self.item_ctx.next_seq() };
        self.consumables.push(OwnedConsumable {
            key: card.center_key.clone(),
            negative,
            extra_value: 0.0,
            sort_id,
        });
        // `Card:add_to_deck` of ANY card queues `G.GAME.blind:set_blind(nil, true, nil)` (card.lua:641): the boss's
        // debuff pass over the playing cards runs again (challenge review: a Purple Seal's Tarot under The Pillar
        // debuffs the cards played this ante that sit in the discard pile).
        self.blind_reset_refresh();
    }

    /// The `find_joker` results `Blind:debuff_card` reads: a Smeared Joker
    /// (suit colour groups, card.lua:4084) and a Pareidolia (every card is a
    /// face, card.lua:967) — debuffed ones do not count.
    fn boss_debuff_flags(&self) -> (bool, bool) {
        (
            self.has_joker("j_smeared"),
            crate::FIX_PLANT_PAREIDOLIA && self.has_joker("j_pareidolia"),
        )
    }

    /// `Blind:debuff_card` over every playing card (`G.playing_cards`:
    /// deck, hand, discard) with the active boss; a non-boss blind clears
    /// them. The playing-card half of `Blind:set_blind` (blind.lua:207-209).
    fn debuff_playing_cards(&mut self) {
        let boss = self.blind.as_ref().and_then(|bl| bl.boss.as_ref()).cloned();
        let (smeared, pareidolia) = self.boss_debuff_flags();
        let all_cards = self
            .deck
            .cards
            .iter_mut()
            .chain(self.hand.iter_mut())
            .chain(self.discard_pile.iter_mut());
        match &boss {
            Some(b) => {
                for c in all_cards {
                    b.debuff_card(c, smeared, pareidolia);
                }
            }
            None => {
                for c in all_cards {
                    c.debuff = c.perma_debuff;
                }
            }
        }
    }

    /// The three `G.jokers:shuffle('aajk')` events of Amber Acorn (blind.lua:190-205). Each `CardArea:shuffle` pre-sorts by
    /// sort_id (misc_functions.lua:206-217), so the input of every Fisher-Yates pass is the creation-ordered list whatever
    /// the slot order, and the three passes give the same permutation. Runs after the `setting_blind` joker pass: the
    /// jokers that pass sliced (Ceremonial Dagger, Madness: chosen in the UNSHUFFLED slot order) are already gone.
    fn acorn_shuffle(&mut self) {
        if self.jokers.len() < 2 {
            return;
        }
        // Shuffle an index permutation so joker_meta stays in lockstep with the joker slots.
        let mut base: Vec<usize> = (0..self.jokers.len()).collect();
        creation_sorted("amber_acorn", &mut base, |s| self.jokers[s].sort_id);
        let mut perm = base.clone();
        for _ in 0..3 {
            let mut cur = base.clone();
            self.rng.reseed_global("aajk");
            for i in (2..=cur.len()).rev() {
                let j = self.rng.global_randint(1, i as i64) as usize;
                cur.swap(i - 1, j - 1);
            }
            perm = cur;
        }
        let jokers = self.jokers.clone();
        self.jokers = perm.iter().map(|&k| jokers[k].clone()).collect();
        if self.joker_meta.len() == jokers.len() {
            let meta = self.joker_meta.clone();
            self.joker_meta = perm.iter().map(|&k| meta[k].clone()).collect();
        }
        // The area's pinned sort runs again after the shuffle (cardarea.lua:528).
        self.repin();
    }

    /// The `G.GAME.blind:set_blind(nil, true, nil)` event that every
    /// `Card:add_to_deck` / `Card:remove_from_deck` queues (card.lua:641 /
    /// :698): with `reset` set it re-runs `Blind:debuff_card` over the playing
    /// cards (blind.lua:207-209; the joker loop is skipped, `if not reset`) and
    /// nothing else. A Smeared Joker / Pareidolia arriving or leaving, or a
    /// joker (de)buffed by Crimson Heart / perishable expiry, therefore
    /// refreshes the boss's suit / face debuffs. Called after the joker list
    /// has settled; a no-op outside a boss blind (nothing to refresh: every
    /// flag is already clear).
    fn blind_reset_refresh(&mut self) {
        self.refresh_calls = self.refresh_calls.wrapping_add(1);
        if !crate::FIX_DEBUFF_REFRESH {
            return;
        }
        if self.blind.as_ref().is_some_and(|bl| bl.boss.is_some()) {
            #[cfg(feature = "pick_trace")]
            let before = self.playing_card_debuffs();
            self.debuff_playing_cards();
            #[cfg(feature = "pick_trace")]
            if before != self.playing_card_debuffs() {
                crate::fix_trace("FIX:boss_debuff_refresh");
            }
        }
    }

    /// DIAGNOSTIC (feature `pick_trace`): every playing card's debuff flag.
    #[cfg(feature = "pick_trace")]
    fn playing_card_debuffs(&self) -> Vec<bool> {
        self.deck
            .cards
            .iter()
            .chain(self.hand.iter())
            .chain(self.discard_pile.iter())
            .map(|c| c.debuff)
            .collect()
    }

    /// `Blind:debuff_card` on the hand cards at `idxs` (`None` = all of them):
    /// `set_base` / `change_suit` / `set_ability` end in it (card.lua:143 /
    /// :365 / :561).
    fn blind_debuff_hand_cards(&mut self, idxs: Option<&[usize]>) {
        if !crate::FIX_DEBUFF_REFRESH {
            return;
        }
        let Some(b) = self.blind.as_ref().and_then(|bl| bl.boss.clone()) else {
            return;
        };
        let (smeared, pareidolia) = self.boss_debuff_flags();
        #[cfg(feature = "pick_trace")]
        let before = self.playing_card_debuffs();
        match idxs {
            None => {
                for c in self.hand.iter_mut() {
                    b.debuff_card(c, smeared, pareidolia);
                }
            }
            Some(ix) => {
                for &i in ix {
                    if let Some(c) = self.hand.get_mut(i) {
                        b.debuff_card(c, smeared, pareidolia);
                    }
                }
            }
        }
        #[cfg(feature = "pick_trace")]
        if before != self.playing_card_debuffs() {
            crate::fix_trace("FIX:card_rewrite_debuff");
        }
    }

    /// `Blind:debuff_card` over all playing cards and jokers
    /// (blind.lua:207-213 / :407-412). Runs at set_blind and disable; for
    /// non-boss blinds it clears every debuff.
    fn apply_blind_debuffs(&mut self) {
        let boss = self.blind.as_ref().and_then(|bl| bl.boss.as_ref()).cloned();
        self.debuff_playing_cards();
        match &boss {
            Some(b) => {
                // Joker branch (blind.lua:647-651): Crimson Heart leaves
                // joker debuffs alone; everything else clears them via
                // set_debuff(false), which preserves an EXPIRED perishable
                // joker's debuff (card.lua:527 guard).
                if b.name != "Crimson Heart" || b.disabled {
                    self.reset_joker_debuffs();
                }
            }
            None => {
                self.reset_joker_debuffs();
            }
        }
    }

    /// `card:set_debuff(false)` on every joker (Blind:debuff_card's fallthrough
    /// / Blind:defeat): a joker that WAS debuffed gets `add_to_deck(true)`
    /// (card.lua:534-536), an expired perishable joker stays debuffed.
    fn reset_joker_debuffs(&mut self) {
        for i in 0..self.jokers.len() {
            let keep = self.jokers[i].perishable && self.jokers[i].perish_tally == 0;
            if cfg!(feature = "legacy_sweep_fixes") {
                self.jokers[i].debuff = keep;
            } else {
                let was = self.jokers[i].debuff;
                self.set_joker_debuff(i, false);
                if was && !self.jokers[i].debuff {
                    crate::fix_trace("FIX:joker_debuff_effects");
                }
            }
        }
    }

    /// `G.hand.config.card_limit`: the number of cards the game deals to the hand and
    /// the value its draw rule and the booster-skip rule test (cardarea.lua:99,
    /// state_events.lua:356-362, button_callbacks.lua:2134): the hand size floored at 0.
    pub fn hand_limit(&self) -> usize {
        self.hand_size.max(0) as usize
    }

    /// `G.hand:change_size(delta)` on `real_card_limit` (cardarea.lua:94-99): plain signed
    /// arithmetic, no wrap and no clamp (the effective limit is floored in
    /// [`Game::hand_limit`], the stored value is not). The legacy feature restores the
    /// old clamp at zero (what the usize arithmetic did in a debug build).
    fn add_hand_size(&mut self, delta: i64) {
        self.hand_size += delta;
        if self.hand_size < 0 {
            if crate::FIX_HAND_SIZE {
                crate::fix_trace("FIX:hand_size_below_zero");
            } else {
                self.hand_size = 0;
            }
        }
    }

    /// Challenge Luxury Tax (`minus_hand_size_per_X_dollar` = 5): `CardArea:update` of `G.hand` runs every
    /// frame, after the event queue (cardarea.lua:243-251, game.lua:2509 vs :2631): when
    /// `floor(dollars / X)` differs from `last_poll_size` it calls `change_size(last_poll_size -
    /// floor(dollars / X))` and stores the new value, so the hand size is `base - floor(dollars / X)`
    /// (the floor of a NEGATIVE number too: debt makes the hand bigger; at 50 dollars it is 0). The
    /// `change_size` is a queued event: `real_card_limit` changes, and a GROWTH (money fell) draws the
    /// difference at once when the hand is non-empty, the new limit exceeds 1 and the game is dealing or
    /// selecting ([`Game::hand_size_grew`]).
    ///
    /// The engine applies the poll whenever the money may have changed: before and after every action (the
    /// public actions are wrappers around `*_core`) and, inside an action, where the oracle shows the
    /// refill using the NEW limit: after a play's money landed (the payout events sit well before the draw
    /// state, so a frame polls in between), after a pack was paid. The discard is the exception: its joker
    /// payouts (Faceless Joker, Mail-In Rebate, ...) and the `DRAW_TO_HAND` state land in the same event
    /// pass, so the refill is dealt with the OLD limit and the hand ends over (or, for a loss, grown to)
    /// the new one. Verified at dt 0.1 / 1/60 and GAMESPEED 1000 / 1 (the same rows).
    pub fn luxury_sync(&mut self) {
        self.luxury_poll(true);
    }

    /// [`Game::luxury_sync`]; `growth` = false while a play is being resolved: the game is in HAND_PLAYED
    /// there, so the `change_size` event draws nothing (cardarea.lua:100 needs DRAW_TO_HAND / SELECTING_HAND)
    /// and the refill that follows fills the hand up to the new limit (found by `luxury_t_ox`: The Ox
    /// zeroes the money of a hand that is over its limit, the oracle deals ONE card, not two).
    fn luxury_poll(&mut self, growth: bool) {
        let Some(x) = self.challenge.as_ref().and_then(|c| c.num("minus_hand_size_per_X_dollar")) else {
            return;
        };
        let cur = (self.dollars / x).floor() as i64;
        if cur != self.lux_last {
            let before = self.hand_size;
            self.add_hand_size(self.lux_last - cur);
            self.lux_last = cur;
            if growth {
                self.hand_size_grew(before);
            }
        }
    }

    /// `G.FUNCS.draw_from_deck_to_hand(nil)` outside the Tarot / Spectral pack states
    /// (state_events.lua:355-376). With a hand size of zero or less and an empty hand
    /// the run ends (GAME_OVER, no end_round: Mr. Bones and the end-of-round jokers
    /// never run); otherwise `min(#deck, card_limit - #hand)` cards are drawn (a
    /// negative space draws nothing). Returns true when the run ended.
    fn refill_hand(&mut self) -> bool {
        self.draw_from_deck_to_hand(None)
    }

    /// `G.FUNCS.draw_from_deck_to_hand(e)`; `e` = a forced draw count (The Manacle's
    /// disable passes 1), which still goes through the GAME_OVER test and The Serpent.
    fn draw_from_deck_to_hand(&mut self, e: Option<usize>) -> bool {
        if crate::FIX_HAND_SIZE && self.hand_limit() == 0 && self.hand.is_empty() {
            crate::fix_trace("FIX:hand_size_game_over");
            self.state = State::GameOver;
            return true;
        }
        let deck = self.deck.cards.len() as i64;
        let mut space: i64 = match e {
            Some(n) => n as i64,
            None => deck.min(self.hand_limit() as i64 - self.hand.len() as i64),
        };
        // The Serpent (state_events.lua:363-368): once any hand or discard
        // has been used this round, every refill draws exactly
        // min(#deck, 3) cards regardless of hand space.
        let serpent = matches!(
            self.blind.as_ref().and_then(|bl| bl.boss.as_ref()),
            Some(b) if b.name == "The Serpent" && !b.disabled
        ) && (self.hands_played_this_round > 0 || self.discards_used > 0);
        if serpent {
            space = deck.min(3);
        }
        for _ in 0..space.max(0).min(deck) {
            self.draw_one_to_hand();
        }
        false
    }

    /// `draw_card(G.deck, G.hand)` for one card: the deck's top card goes to
    /// the hand (face-up unless `Blind:stay_flipped` flips it, common_events.lua
    /// :402, blind.lua:605-622) and the hand is re-sorted.
    fn draw_one_to_hand(&mut self) {
        let mut c = self.deck.draw().expect("deck non-empty");
        // Blind:stay_flipped per drawn card (common_events.lua:402,
        // blind.lua:605-622).
        c.face_down = false;
        if let Some(b) = self.blind.as_ref().and_then(|bl| bl.boss.as_ref())
            && !b.disabled
        {
            match b.name {
                "The Wheel" => {
                    // `probabilities.normal` in 7 per card, 'wheel' stream
                    // (blind.lua:608; Oops! All 6s doubles the numerator).
                    let p = if cfg!(feature = "legacy_sweep_fixes") { 1.0 } else { self.prob_normal };
                    if p != 1.0 {
                        crate::fix_trace("FIX:wheel_probabilities");
                    }
                    if self.rng.random("wheel") < p / 7.0 {
                        c.face_down = true;
                    }
                }
                "The House" => {
                    if self.hands_played_this_round == 0 && self.discards_used == 0 {
                        c.face_down = true;
                    }
                }
                "The Mark" => {
                    // `card:is_face(true)` (blind.lua:613): faces by rank,
                    // or EVERY card (stone included) under Pareidolia.
                    let pareidolia = self.jokers.iter().any(|j| j.kind.key() == "j_pareidolia" && !j.debuff);
                    if pareidolia && (c.is_stone() || !matches!(c.id, 11..=13)) {
                        crate::fix_trace("FIX:mark_pareidolia");
                    }
                    if (!c.is_stone() && matches!(c.id, 11..=13))
                        || (pareidolia && !cfg!(feature = "legacy_sweep_fixes"))
                    {
                        c.face_down = true;
                    }
                }
                "The Fish" => {
                    if b.prepped {
                        c.face_down = true;
                    }
                }
                _ => {}
            }
        }
        self.flipped_cards_roll(&mut c);
        self.hand.push(c);
        sort_hand_desc(&mut self.hand);
    }

    /// Challenge X-ray Vision (`flipped_cards` = 4): every card moved from the deck to `G.hand` by
    /// `draw_card` / `CardArea:draw_card_from` gets one more roll AFTER `Blind:stay_flipped` (so after
    /// The Wheel's own 'wheel' roll, which is always taken): `pseudorandom(pseudoseed('flipped_card')) <
    /// 1/flipped_cards` leaves it face down (cardarea.lua:600-606, common_events.lua:402-408). A plain
    /// roll, NOT scaled by `probabilities.normal` (Oops! All 6s does not touch it), taken with no boss
    /// too (the Arcana / Spectral pack deal). Cards created straight into the hand (Certificate,
    /// Familiar / Grim / Incantation, DNA, Cryptid) get none.
    fn flipped_cards_roll(&mut self, c: &mut Card) {
        let Some(n) = self.challenge.as_ref().and_then(|r| r.num("flipped_cards")) else {
            return;
        };
        if self.rng.random("flipped_card") < 1.0 / n {
            c.face_down = true;
        }
    }

    /// `CardArea:change_size(delta)` on the hand, delta > 0 mid-blind
    /// (cardarea.lua:97-110): every new slot is filled from the deck at once
    /// when the hand is non-empty, the limit exceeds 1 and the game is in
    /// DRAW_TO_HAND / SELECTING_HAND. Selling Stuntman / Merry Andy and
    /// un-debuffing a hand-size joker during a blind are the live cases.
    fn hand_size_grew(&mut self, before: i64) {
        if cfg!(feature = "legacy_sweep_fixes") {
            return;
        }
        if self.hand_size > before
            && self.hand_size > 1
            && self.state == State::SelectingHand
            && !self.in_consumable_use
            && !self.hand.is_empty()
        {
            crate::fix_trace("FIX:hand_size_draw");
            for _ in 0..(self.hand_size - before).min(self.deck.cards.len() as i64) {
                self.draw_one_to_hand();
            }
        }
    }

    /// `Blind:drawn_to_hand` (game.lua:3238, blind.lua:572-603) — runs after
    /// every draw-to-hand completes.
    fn drawn_to_hand(&mut self) {
        let Some(b) = self.blind.as_mut().and_then(|bl| bl.boss.as_mut()) else {
            return;
        };
        if !b.disabled {
            if b.name == "Cerulean Bell"
                && !self.hand.iter().any(|c| c.forced_selection)
                && !self.hand.is_empty()
            {
                // pseudorandom_element over cards sorts by sort_id
                // (misc_functions.lua:260-261).
                let mut order: Vec<usize> = (0..self.hand.len()).collect();
                order.sort_unstable_by_key(|&i| self.hand[i].sort_id);
                let k = self
                    .rng
                    .randint("cerulean_bell", 1, self.hand.len() as i64)
                    as usize
                    - 1;
                let idx = order[k];
                self.hand[idx].forced_selection = true;
                // add_to_highlighted → parse_highlighted → check-mode
                // debuff_hand on the one-card selection (blind.lua:585,
                // cardarea.lua:168) — updates blind.triggered.
                let card = self.hand[idx].clone();
                let results = evaluate_poker_hand(std::slice::from_ref(&card), EvalContext::default());
                let text = results.top.expect("single card classifies");
                let level = self.levels.get(text).level;
                let most_played = self.most_played;
                b.debuff_hand_check(1, text, level, most_played);
            }
        }
        let crimson = !b.disabled && b.name == "Crimson Heart" && b.prepped && !self.jokers.is_empty();
        b.prepped = false; // blind.lua:602
        {
            if crimson {
                // blind.lua:588-600: pool skips the currently debuffed
                // joker (unless fewer than 2), all debuffs clear, then one
                // pool member is debuffed via the 'crimson_heart' stream.
                // pseudorandom_element sorts the pool by sort_id (creation
                // order), not slot order.
                let n = self.jokers.len();
                let mut pool: Vec<usize> = (0..n)
                    .filter(|&i| !self.jokers[i].debuff || n < 2)
                    .collect();
                creation_sorted("crimson_heart", &mut pool, |s| self.jokers[s].sort_id);
                // `set_debuff(false)` on every joker, then `set_debuff(true)` on
                // the pick: both run add/remove_from_deck(true) (card.lua:526).
                self.reset_joker_debuffs();
                if !pool.is_empty() {
                    let k =
                        self.rng.randint("crimson_heart", 1, pool.len() as i64) as usize - 1;
                    if cfg!(feature = "legacy_sweep_fixes") {
                        self.jokers[pool[k]].debuff = true;
                    } else {
                        self.set_joker_debuff(pool[k], true);
                        crate::fix_trace("FIX:joker_debuff_effects");
                    }
                }
            }
        }
    }

    /// `Blind:debuff_hand(..., check=true)` for a prospective play
    /// (cardarea.lua:162-185, `G.boss_throw_hand`): false means the play
    /// would score 0 ("Not Allowed!"). The game still lets you play it.
    pub fn is_play_legal(&self, positions: &[usize]) -> bool {
        let Some(b) = self.blind.as_ref().and_then(|bl| bl.boss.as_ref()) else {
            return true;
        };
        let cards: Vec<Card> = positions.iter().map(|&i| self.hand[i].clone()).collect();
        let results = evaluate_poker_hand(&cards, EvalContext::default());
        let text = results.top.expect("non-empty play always classifies");
        !b.would_debuff_hand(cards.len(), text)
    }

    /// Play the cards at these hand positions (0-based). The game sorts
    /// highlighted cards by screen position, which equals hand order.
    pub fn play(&mut self, positions: Vec<usize>) -> PlayResult {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.play_core(positions);
        self.luxury_sync();
        r
    }

    fn play_core(&mut self, mut positions: Vec<usize>) -> PlayResult {
        let refresh_before = self.refresh_calls;
        let mut played = self.play_prologue(&mut positions);

        // hands_left is decremented before evaluate_play runs, matching
        // G.FUNCS.play_cards_from_highlighted. current_round.hands_played
        // is incremented AFTER evaluate_play (state_events.lua:524), so the
        // hooks see the pre-increment value (DNA / Sixth Sense read == 0 on
        // the round's first hand).
        self.refresh_swashbuckler();
        let mut globals = self.joker_globals(&played);
        globals.hands_played_this_round = self.hands_played_this_round - 1;
        // G.GAME.hands_played is incremented AFTER evaluate_play
        // (state_events.lua:523), so scoring hooks (Loyalty Card) read the
        // pre-increment run total.
        globals.hands_played_total = self.hands_played_total - 1;
        let round = RoundState {
            discards_left: self.discards_left,
            hands_left: self.hands_left,
            // played cards are out of all zones right now but still count
            // toward G.playing_cards tallies.
            globals,
            next_card_index: self.next_card_index,
        };
        let eval_ctx = self.eval_ctx();
        self.last_hand_played = None; // set from the result below
        let mut result = evaluate_play_boss(
            &mut played,
            &mut self.hand,
            &mut self.jokers,
            &mut self.levels,
            &mut self.rng,
            eval_ctx,
            round,
            self.blind.as_mut().and_then(|bl| bl.boss.as_mut()),
            self.most_played,
        );
        // Plasma Deck (Back:trigger_effect{context='final_scoring_step'},
        // back.lua:125-171 / state_events.lua:946-948): balance chips and mult
        // before the final multiply — chips = mult = floor((chips+mult)/2),
        // then score = floor(chips*mult). mod_chips/mod_mult are identity here
        // (no chips_dollar_cap). This runs after all edition effects, before
        // the card-destruction loop, neither of which alters chips/mult — so
        // rebalancing the returned totals reproduces the game's score exactly.
        // (Independent of Plasma's ante_scaling blind-chip multiplier.)
        if self.deck_id == 13 {
            let bal = ((result.chips + result.mult) / 2.0).floor();
            result.chips = bal;
            result.mult = bal;
            result.score = (bal * bal).floor();
        }
        // G.GAME.last_hand_played (state_events.lua:576) — Blue Seal reads
        // it at round end.
        self.last_hand_played = Some(result.hand);
        // state_events.lua:578 may have just revealed a secret hand; To Do
        // List's creation draw ranges over the visible hands (card.lua:310).
        self.sync_hand_ctx();
        self.next_card_index += result.cards_created as u64;
        // Joker-created consumables (8 Ball / Seance / Superposition /
        // Vagabond / Sixth Sense): the queued create_card events fire after
        // evaluate_play; slot gating already happened at proc time.
        for cc in &result.consumables_created {
            self.create_joker_consumable(*cc);
        }
        // After-hook self-destructs (Seltzer / Ice Cream): remove the
        // reported slots in REVERSE order so indices stay valid, keeping
        // joker_meta in lockstep (contract in PlayResult::jokers_destroyed;
        // same wiring as joker_parity_wave4.rs) — with the full
        // Card:remove bookkeeping.
        for &i in result.jokers_destroyed.iter().rev() {
            self.destroy_joker(i);
        }
        if result.ox_triggered {
            // ease_dollars(-G.GAME.dollars, true) — blind.lua:565, before
            // this play's card dollars land.
            self.dollars = 0.0;
        }
        self.chips += result.score;
        self.dollars += result.dollars;
        // Luxury Tax: the payouts of the play (and The Tooth's charge) are queued events that sit well before
        // the draw state, so the frame poll has already changed the hand size when the refill below is dealt.
        self.luxury_poll(false);

        // Challenge Double or Nothing (`debuff_played_cards`): the event after the 'after' joker pass marks
        // every card of the scoring hand `perma_debuff` (state_events.lua:1077-1084), also after a rejected
        // hand, and `Card:update` forces `debuff` from then on.
        if self.challenge_rule("debuff_played_cards") {
            for (i, card) in played.iter_mut().enumerate() {
                if result.scoring_mask & (1 << i) != 0 {
                    card.perma_debuff = true;
                    card.debuff = true;
                }
            }
        }

        // Played cards go to discard except destroyed ones (glass).
        for (i, card) in played.into_iter().enumerate() {
            if !result.destroyed.contains(&i) {
                self.discard_pile.push(card);
            }
        }
        // A card added to / removed from an area while the play was scored (a Tarot a joker made, a joker sold by an
        // effect) queued `Blind:set_blind(nil, true)`, which runs after the scoring events over EVERY playing card,
        // the played ones included (they are in `G.play`, part of `G.playing_cards`): The Pillar then debuffs the
        // cards just played (x.ch_luxury_rva #272).
        if self.refresh_calls != refresh_before {
            self.blind_reset_refresh();
        }

        if round_cleared(self.chips, self.blind.as_ref().unwrap().chips) {
            self.end_round();
        } else if self.hands_left == 0 {
            self.round_lost_or_saved(false);
        } else if self.refill_hand() {
            // DRAW_TO_HAND with a hand size of zero or less and an empty hand: GAME_OVER.
        } else {
            self.drawn_to_hand();
            self.end_round_if_hand_exhausted();
        }
        result
    }

    /// The round ends with chips below the blind: Mr. Bones may save the run,
    /// otherwise the run is over (the end_round game_over branch,
    /// state_events.lua:92-122). Shared by the last hand and by
    /// `end_round_if_hand_exhausted`.
    ///
    /// `hand_exhausted`: the round ended through `update_selecting_hand`'s
    /// empty hand + empty deck check. That check re-fires `end_round()` on
    /// every frame until the state changes, so several end_round events are
    /// queued: the first one lets Mr. Bones save the run (the joker dissolves),
    /// the next ones find it gone and end the run anyway. The oracle
    /// (`tools/review24/gen_emptyhand.lua`, scenario `bones`) shows exactly
    /// that: Bones destroyed AND game over. The engine does the same.
    fn round_lost_or_saved(&mut self, hand_exhausted: bool) {
        // Mr. Bones (card.lua:3047, state_events.lua:99-110): saves the
        // run when chips >= 25% of the blind, then destroys itself.
        let blind_chips = self.blind.as_ref().unwrap().chips;
        let bones = self
            .jokers
            .iter()
            .position(|j| j.kind.key() == "j_mr_bones" && !j.debuff);
        if let Some(i) = bones
            && crate::jokers_wave5::mr_bones_saves(self.chips, blind_chips)
            && !hand_exhausted
        {
            self.destroy_joker(i);
            // Saved rounds skip the blind reward (evaluate_round's
            // `saved` row) — end_round's chips>=blind gate handles it.
            self.end_round();
        } else {
            if hand_exhausted
                && let Some(i) = bones
                && crate::jokers_wave5::mr_bones_saves(self.chips, blind_chips)
            {
                self.destroy_joker(i);
            }
            // The end_of_round joker loop still runs on the losing
            // round (state_events.lua:99-110 precedes the game-over
            // branch at :115).
            let boss = self
                .blind
                .as_ref()
                .is_some_and(|b| b.kind == BlindKind::Boss);
            self.end_of_round_joker_pass(true, boss);
            // The same loop calls `calculate_perishable` (and `calculate_rental`) on every joker BEFORE the game-over branch
            // (state_events.lua:99-110 vs :115): the losing round still counts a perishable tally down (found by the first
            // lockstep on a fully unlocked profile: UW448BFW ended with a tally of 2 in the game, 3 in the engine;
            // the development log 29.28, oracle `tools/lockstep/gen_gameover.lua`). The RENT does not land: `ease_dollars` is an
            // event and the game-over overlay pauses the event queue before it runs (the oracle's dollars stay put, at any
            // frame length). `legacy_gameover_ticks` restores the old final state.
            if !cfg!(feature = "legacy_gameover_ticks") {
                if self.jokers.iter().any(|j| j.perishable && j.perish_tally > 0) {
                    crate::fix_trace("FIX:gameover_perishable");
                }
                self.tick_rental_perishable(0);
            }
            self.state = State::GameOver;
        }
    }

    /// `Game:update_selecting_hand` (game.lua:3056-3058): when the hand AND the
    /// deck are both empty (and nothing is mid-play) the game calls
    /// `end_round()` at once, even with hands left. That is a loss when the
    /// chips are below the blind (Mr. Bones may still save it), the round won
    /// otherwise. Reached with a small deck (Abandoned) and extra hands or
    /// discards, or when a consumable destroys the last hand cards. Called
    /// after every action that can empty the hand while selecting.
    pub(crate) fn end_round_if_hand_exhausted(&mut self) {
        if self.state != State::SelectingHand || !self.hand.is_empty() || !self.deck.cards.is_empty() {
            return;
        }
        if round_cleared(self.chips, self.blind.as_ref().unwrap().chips) {
            self.end_round();
        } else {
            self.round_lost_or_saved(true);
        }
    }

    /// Everything `play` does before scoring: sort the selection, reset the
    /// blind trigger / forced selections, move the played cards out of the
    /// hand (flagging `played_this_ante`, flipping them face up), count the
    /// hand, and run `Blind:press_play`. Returns the played cards in play
    /// order. Shared with the exact-mode score preview (`preview.rs`).
    pub(crate) fn play_prologue(&mut self, positions: &mut Vec<usize>) -> Vec<Card> {
        assert_eq!(self.state, State::SelectingHand);
        assert!(!positions.is_empty() && positions.len() <= 5);
        positions.sort_unstable();
        // play_cards_from_highlighted (state_events.lua:454-461): blind
        // trigger reset + forced selections cleared on every playing card.
        if let Some(b) = self.blind.as_mut().and_then(|bl| bl.boss.as_mut()) {
            b.triggered = false;
        }
        for c in &mut self.hand {
            c.forced_selection = false;
        }
        let mut played: Vec<Card> = positions.iter().map(|&i| self.hand[i].clone()).collect();
        // (mutable through evaluate_play_boss: Hiker/Vampire/Midas Mask)
        for c in &mut played {
            // state_events.lua:481 + play-area emplace flips face up.
            c.played_this_ante = true;
            c.face_down = false;
        }
        for &i in positions.iter().rev() {
            self.hand.remove(i);
        }
        // played_this_ante must also stick on the copy that returns to the
        // deck (The Pillar reads it next blind).
        self.hands_left -= 1;
        self.hands_played_this_round += 1;
        self.hands_played_total += 1;

        // Blind:press_play (state_events.lua:488, blind.lua:464-508) runs
        // after the played cards left the hand, before evaluate_play.
        self.press_play(played.len());
        played
    }

    /// `Blind:press_play` (blind.lua:464-508).
    pub(crate) fn press_play(&mut self, play_count: usize) {
        let mut hook_discards: Option<Vec<usize>> = None;
        let Some(b) = self.blind.as_mut().and_then(|bl| bl.boss.as_mut()) else {
            return;
        };
        if b.disabled {
            return;
        }
        match b.name {
            "The Hook" => {
                // blind.lua:466-487: pick 2 random remaining hand cards via
                // the 'hook' stream and force-discard them.
                // pseudorandom_element sorts the pool by sort_id
                // (misc_functions.lua:260-261).
                let mut pool: Vec<usize> = (0..self.hand.len()).collect();
                let mut selected: Vec<usize> = Vec::new(); // hand indices
                for i in 0..2 {
                    if self.hand.len() > i {
                        let mut order = pool.clone();
                        order.sort_unstable_by_key(|&h| self.hand[h].sort_id);
                        let k = self.rng.randint("hook", 1, order.len() as i64) as usize - 1;
                        let hand_idx = order[k];
                        pool.retain(|&h| h != hand_idx);
                        selected.push(hand_idx);
                    }
                }
                if !selected.is_empty() {
                    // discard_cards_from_highlighted(nil, true): the FULL
                    // joker discard flow fires (hook = true — Burnt skips
                    // it) but no discard is consumed
                    // (state_events.lua:383-441). The picks land in
                    // G.hand.highlighted in pick order, but the flow sorts
                    // highlighted by visual X — ascending hand order —
                    // before anything reads it (state_events.lua:392), so
                    // per-card contexts and the discard pile see hand order.
                    selected.sort_unstable();
                    hook_discards = Some(selected);
                }
                b.triggered = true;
            }
            "Crimson Heart" => {
                if !self.jokers.is_empty() {
                    b.triggered = true;
                    b.prepped = true;
                }
            }
            "The Fish" => b.prepped = true,
            "The Tooth" => {
                // blind.lua:497-507: -$1 per played card.
                self.dollars -= play_count as f64;
                b.triggered = true;
            }
            _ => {}
        }
        if let Some(selected) = hook_discards {
            let removed = self.run_discard_flow(&selected, true);
            // Same pile-order contract as discard(): cards append to the
            // discard pile in ascending hand order (the sorted highlighted
            // list, state_events.lua:392 + :420).
            let mut batch: Vec<Card> = Vec::with_capacity(selected.len());
            for &i in selected.iter().rev() {
                let mut c = self.hand.remove(i);
                c.face_down = false;
                if !removed.contains(&i) {
                    batch.push(c);
                }
            }
            batch.reverse();
            self.discard_pile.extend(batch);
        }
    }

    /// Discard the cards at these hand positions.
    pub fn discard(&mut self, positions: Vec<usize>) {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.discard_core(positions);
        self.luxury_sync();
        r
    }

    fn discard_core(&mut self, mut positions: Vec<usize>) {
        assert_eq!(self.state, State::SelectingHand);
        assert!(self.discards_left > 0);
        assert!(!positions.is_empty() && positions.len() <= 5);
        positions.sort_unstable();
        // Highlighting the selection ran parse_highlighted → check-mode
        // debuff_hand (cardarea.lua:168), which updates blind.triggered
        // for the selection. Nothing later in the discard flow rewrites
        // it, so the flag survives the discard.
        if self.blind.as_ref().is_some_and(|bl| bl.boss.is_some()) {
            let cards: Vec<Card> = positions.iter().map(|&i| self.hand[i].clone()).collect();
            let results = evaluate_poker_hand(&cards, EvalContext::default());
            let text = results.top.expect("non-empty selection classifies");
            let level = self.levels.get(text).level;
            let most_played = self.most_played;
            if let Some(b) = self.blind.as_mut().and_then(|bl| bl.boss.as_mut()) {
                b.debuff_hand_check(cards.len(), text, level, most_played);
            }
        }
        // state_events.lua:385: forced selections clear on discard too.
        for c in &mut self.hand {
            c.forced_selection = false;
        }
        // Joker discard hooks (state_events.lua:394-441) run on the
        // highlighted cards, in hand order, before they leave the hand.
        let removed_positions = self.run_discard_flow(&positions, false);
        // Cards append to the discard pile in highlighted (ascending hand)
        // order — discard_cards_from_highlighted iterates G.hand.highlighted
        // forward and each draw_card appends to G.discard
        // (state_events.lua:427-437, cardarea.lua:33-43). Removing in
        // reverse keeps the indices valid, so collect first, then restore
        // the forward order.
        let mut batch: Vec<Card> = Vec::with_capacity(positions.len());
        for &i in positions.iter().rev() {
            let mut c = self.hand.remove(i);
            c.face_down = false;
            if !removed_positions.contains(&i) {
                batch.push(c);
            }
            // Trading Card's destroyed card just dissolves (Card:remove
            // bookkeeping is playing-card-only — no used_jokers marks).
        }
        batch.reverse();
        self.discard_pile.extend(batch);
        // Challenge Golden Needle (state_events.lua:432-435): `ease_dollars(-discard_cost)` for
        // every player discard (not The Hook's forced ones, which pass `hook`), before the
        // discard counter drops. There is no money gate (`can_discard` checks only the counter
        // and the selection), so money can fall below `bankrupt_at` and below zero.
        if let Some(cost) = self.challenge.as_ref().and_then(|c| c.num("discard_cost")) {
            self.dollars -= cost;
        }
        self.discards_left -= 1;
        self.discards_used += 1;
        // Luxury Tax: the direct payouts (Mail-In Rebate, Trading Card) and the discard cost have landed and been
        // polled when the refill is dealt; a Faceless Joker's nested payout lands after it, so the hand ends
        // over the new limit (`luxury_t_discard_gain`; Mail-In Rebate: `luxury_t_mail`).
        self.luxury_sync();
        let game_over = self.refill_hand();
        let late = std::mem::take(&mut self.discard_late_dollars);
        if late != 0.0 {
            self.dollars += late;
            self.luxury_sync();
        }
        if game_over {
            return;
        }
        self.drawn_to_hand();
        self.end_round_if_hand_exhausted();
    }

    /// The joker/seal side of `G.FUNCS.discard_cards_from_highlighted`
    /// (state_events.lua:394-441): pre_discard per joker (Burnt levels the
    /// selection's hand), purple seals, per-card joker discard contexts
    /// (Faceless dollars, Ramen decay/eaten, Trading Card destroy,
    /// Mail-In Rebate...), then remove_playing_cards for destroyed cards.
    /// `hook` = The Hook's forced discards. Returns the HAND positions of
    /// cards destroyed instead of discarded.
    fn run_discard_flow(&mut self, positions: &[usize], hook: bool) -> Vec<usize> {
        let discarded: Vec<Card> = positions.iter().map(|&i| self.hand[i].clone()).collect();
        // pre_discard (state_events.lua:394-397).
        let mut level_ups = 0u32;
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            let eff = jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::PreDiscard {
                    full_hand: &discarded,
                    hook,
                },
                &g,
                &mut self.rng,
            );
            if let Some(e) = eff
                && e.level_up
            {
                level_ups += 1;
            }
        }
        if level_ups > 0 {
            // Burnt Joker (card.lua:2749-2756): level the SELECTION's hand
            // (get_poker_hand_info over the highlighted cards).
            let results = evaluate_poker_hand(&discarded, self.eval_ctx());
            let text = results.top.expect("non-empty selection classifies");
            for _ in 0..level_ups {
                self.levels.level_up(text, 1);
            }
        }
        // Per-card: purple seal first (calculate_seal({discard}),
        // state_events.lua:400), then the joker discard loop (:402-409).
        let mut destroyed_positions: Vec<usize> = Vec::new();
        let mut eaten_jokers: Vec<usize> = Vec::new();
        for (di, &pos) in positions.iter().enumerate() {
            let card = self.hand[pos].clone();
            if card.seal == Some(Seal::Purple)
                && !card.debuff
                && self.consumables.len() < self.consumable_slots
            {
                // card.lua:2254-2268 — Tarot with the (sic) '8ba' append.
                self.create_joker_consumable(CreateConsumable {
                    ctype: "Tarot",
                    append: "8ba",
                });
            }
            let mut removed = false;
            for j in 0..self.jokers.len() {
                if eaten_jokers.contains(&j) {
                    continue; // Ramen's removal event fired mid-flow
                }
                let g = self.joker_globals(&[]);
                let eff = jokers::calculate_joker_at(
                    &mut self.jokers,
                    j,
                    &JokerContext::Discard {
                        other_card: &card,
                        full_hand: &discarded,
                        is_last: di == positions.len() - 1,
                    },
                    &g,
                    &mut self.rng,
                );
                if let Some(e) = eff {
                    if e.nested_dollars && !hook && self.challenge_rule("minus_hand_size_per_X_dollar") {
                        // Luxury Tax: lands after the refill of this discard (see `discard_core`)
                        self.discard_late_dollars += e.dollars;
                    } else {
                        self.dollars += e.dollars;
                    }
                    if e.remove_card {
                        removed = true;
                    }
                    if e.self_destruct {
                        eaten_jokers.push(j);
                    }
                }
            }
            if removed {
                destroyed_positions.push(pos);
            }
        }
        // Eaten jokers (Ramen) leave play.
        eaten_jokers.sort_unstable();
        for &j in eaten_jokers.iter().rev() {
            self.destroy_joker(j);
        }
        // remove_playing_cards for the destroyed cards
        // (state_events.lua:424-428) — only when any were destroyed.
        if !destroyed_positions.is_empty() {
            let removed: Vec<Card> = destroyed_positions
                .iter()
                .map(|&i| self.hand[i].clone())
                .collect();
            for j in 0..self.jokers.len() {
                let g = self.joker_globals(&[]);
                jokers::calculate_joker_at(
                    &mut self.jokers,
                    j,
                    &JokerContext::RemovePlayingCards { removed: &removed },
                    &g,
                    &mut self.rng,
                );
            }
        }
        destroyed_positions
    }

    /// Snapshot of the game state the joker branches read (wave-6 conduit;
    /// see `JokerGlobals` field docs). `in_flight` is any played cards
    /// currently out of the hand/deck/discard zones (they still belong to
    /// `G.playing_cards`).
    pub fn joker_globals(&self, in_flight: &[Card]) -> JokerGlobals {
        let all_cards = || {
            self.deck
                .cards
                .iter()
                .chain(self.hand.iter())
                .chain(self.discard_pile.iter())
                .chain(in_flight.iter())
        };
        let mut hand_played_counts = [0u32; 12];
        for (i, &h) in crate::hand_eval::HAND_TYPES.iter().enumerate() {
            hand_played_counts[i] = self.levels.get(h).played;
        }
        JokerGlobals {
            joker_count: self.jokers.len(),
            discards_left: self.discards_left,
            hands_left: self.hands_left,
            scoring_hand_played: 0, // per-play; scoring fills it
            smeared: self.has_joker("j_smeared"),
            dollars: self.dollars,
            deck_count: self.deck.cards.len(),
            starting_deck_size: self.starting_deck_size,
            playing_cards_count: all_cards().count(),
            stone_tally: all_cards().filter(|c| c.is_stone()).count(),
            steel_tally: all_cards()
                .filter(|c| c.enhancement == crate::card::Enhancement::Steel)
                .count(),
            joker_slots: self.joker_slots,
            consumable_count: self.consumables.len(),
            consumable_slots: self.consumable_slots,
            tarot_used_total: self.tarot_used_total,
            skips: self.skips,
            hands_played_this_round: self.hands_played_this_round,
            discards_used: self.discards_used,
            // Sum over all owned jokers (jokers without purchase meta —
            // test-injected — contribute 0, the pre-shop-actions behavior).
            sell_value_total: (0..self.joker_meta.len().min(self.jokers.len()))
                .map(|i| self.joker_sell_value(i))
                .sum(),
            hand_played_counts,
            ancient_suit: self.ancient_suit,
            castle_suit: self.castle_suit,
            idol: self.idol_card,
            mail_rank: self.mail_rank_id,
            prob_normal: self.prob_normal,
            pareidolia: self.has_joker("j_pareidolia"),
            splash: self.has_joker("j_splash"),
            ante: self.ante as i64,
            // G.GAME.hands_played (Loyalty Card). Scoring overrides this with
            // the PRE-increment value; every other hook reads the current
            // run total.
            hands_played_total: self.hands_played_total,
            // Driver's License `driver_tally` — every enhanced (non-c_base)
            // playing card across all zones (card.lua:4179-4184).
            enhanced_cards_count: all_cards()
                .filter(|c| c.enhancement != crate::card::Enhancement::None)
                .count(),
            observatory: self.observatory_counts(),
            // Challenge Rich get Richer: `mod_chips` caps the chips at the dollars.
            dollar_cap: self.challenge_rule("chips_dollar_cap"),
            ..Default::default()
        }
    }

    /// Mirror the per-hand `visible` / `played` flags of `levels` into the item
    /// context: the pool gates read them (To Do List's draw range, card.lua:310;
    /// the `softlock` Planets Planet X / Ceres / Eris, which enter the Planet
    /// pool only once their hand type has `played > 0`, common_events.lua:2009).
    /// Called after every play (state_events.lua:574-578); call it again after
    /// editing `levels` directly (test / constructor code).
    pub fn sync_hand_ctx(&mut self) {
        self.item_ctx.visible_hands = self.levels.visible_hands_pairs_order().len() as i64;
        // Allocation-free in the steady state (the set only changes when a hand
        // type is first played, or when `levels` was replaced wholesale).
        for h in crate::hand_eval::HAND_TYPES {
            let played = self.levels.get(h).played > 0;
            if played != self.item_ctx.played_hands.contains(h.name()) {
                if played {
                    self.item_ctx.played_hands.insert(h.name().to_string());
                } else {
                    self.item_ctx.played_hands.remove(h.name());
                }
            }
        }
    }

    /// Planet cards held per hand type while Observatory is redeemed (u32: a u8
    /// wrapped at 256 held Planets, a Perkeo-scale hoard; see docs/NANEINF_FRONTIER.md)
    /// (card.lua:2294-2300; zero array otherwise).
    fn observatory_counts(&self) -> [u32; 12] {
        let mut out = [0u32; 12];
        if cfg!(feature = "legacy_tag_noops")
            || !self.item_ctx.used_vouchers.contains("v_observatory")
        {
            return out;
        }
        for c in &self.consumables {
            let Some(p) = crate::content::PLANETS.iter().find(|p| p.key == c.key) else {
                continue;
            };
            for &h in crate::hand_eval::HAND_TYPES.iter() {
                if p.config_json.contains(&format!("\"hand_type\":\"{}\"", h.name())) {
                    out[h.index()] += 1;
                }
            }
        }
        out
    }

    /// `next(find_joker(name))` — any non-debuffed copy of the joker owned
    /// (misc_functions.lua:903-917). Uses the kind key, so test-injected
    /// jokers count too; placeholder stand-ins (kind j_joker) never match.
    pub fn has_joker(&self, key: &str) -> bool {
        self.jokers.iter().any(|j| j.kind.key() == key && !j.debuff)
    }

    /// The `EvalContext` for the currently owned jokers (Four Fingers /
    /// Shortcut / Smeared change hand evaluation itself).
    pub fn eval_ctx(&self) -> EvalContext {
        EvalContext {
            four_fingers: self.has_joker("j_four_fingers"),
            shortcut: self.has_joker("j_shortcut"),
            smeared: self.has_joker("j_smeared"),
        }
    }

    /// Card:update mirror for Swashbuckler (card.lua:4240-4247):
    /// `ability.mult` = sum of the OTHER jokers' sell costs. Refreshed
    /// before every read site (play / state dumps).
    pub fn refresh_swashbuckler(&mut self) {
        let n = self.joker_meta.len().min(self.jokers.len());
        let total: f64 = (0..n).map(|i| self.joker_sell_value(i)).sum();
        for i in 0..n {
            if self.jokers[i].kind.key() == "j_swashbuckler" {
                self.jokers[i].mult = total - self.joker_sell_value(i);
            }
        }
    }

    /// Joker end_of_round pass (state_events.lua:99-110): Rocket upgrade,
    /// Egg/Gift value, Popcorn/Turtle Bean/Ice Cream decay, Campfire
    /// reset, Gros Michel/Cavendish extinction rolls; self-destructing
    /// jokers are removed and extinction pool flags set. In the source the
    /// loop runs BEFORE the game-over branch, so it fires on LOSSES too
    /// (`{end_of_round = true, game_over = ...}`) — the losing round still
    /// pays Egg/Gift sell value, decays Popcorn, rolls extinctions.
    fn end_of_round_joker_pass(&mut self, game_over: bool, boss_defeated: bool) {
        let mut destroyed: Vec<usize> = Vec::new();
        for i in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            let eff = self.jokers[i].calculate_joker(
                &jokers::JokerContext::EndOfRound {
                    game_over,
                    boss_defeated,
                },
                &g,
                &mut self.rng,
            );
            if let Some(e) = eff {
                if e.hand_size_delta != 0 {
                    // Turtle Bean's decay (card.lua:2903-2942) shrinks
                    // the live hand size with the joker's own bonus.
                    self.add_hand_size(e.hand_size_delta as i64);
                }
                if e.todo_reroll {
                    // To Do List (card.lua:2975-2982): re-roll the paid hand
                    // from the visible-hand pool (pairs order) EXCLUDING the
                    // current pick, via the `to_do` stream.
                    let cur = self.jokers[i].to_do_hand;
                    let pool = crate::jokers_wave7::todo_pool(
                        &self.levels.visible_hands_pairs_order(),
                        cur,
                    );
                    if !pool.is_empty() {
                        let k =
                            self.rng.randint("to_do", 1, pool.len() as i64) as usize - 1;
                        self.jokers[i].to_do_hand = Some(pool[k]);
                    }
                }
                if e.self_destruct {
                    destroyed.push(i);
                    match self.jokers[i].kind.key() {
                        // card.lua:3030/3044 — extinction pool flags.
                        "j_gros_michel" => {
                            self.item_ctx.pool_flags.insert("gros_michel_extinct".into());
                        }
                        "j_cavendish" => {
                            self.item_ctx.pool_flags.insert("cavendish_extinct".into());
                        }
                        _ => {}
                    }
                }
            }
            // Gift Card (card.lua:2993-3010): +$1 sell value on every
            // joker AND consumable — game-side (the branch reaches
            // across the whole board; blueprint-guarded like all
            // end_of_round branches). Egg keeps its whole
            // ability.extra_value in `Joker::chips` (jokers_wave5), so
            // Gift's bonus lands there for Eggs — one accumulator,
            // matching the game's single extra_value field.
            if self.jokers[i].kind.key() == "j_gift" && !self.jokers[i].debuff {
                for k in 0..self.joker_meta.len().min(self.jokers.len()) {
                    if self.joker_meta[k].key == "j_egg" {
                        self.jokers[k].chips += crate::jokers_wave5::GIFT_SELL_BONUS;
                    } else {
                        self.joker_meta[k].extra_value += crate::jokers_wave5::GIFT_SELL_BONUS;
                    }
                }
                for c in &mut self.consumables {
                    c.extra_value += crate::jokers_wave5::GIFT_SELL_BONUS;
                }
            }
        }
        for &i in destroyed.iter().rev() {
            self.destroy_joker(i);
        }
        // Rocket/Egg mutations (wave5::on_round_end covers the kinds not
        // reachable through calculate_joker's EndOfRound arm).
        crate::jokers_wave5::on_round_end(&mut self.jokers, boss_defeated);
    }

    /// The rent and the perishable countdown of the end_round joker loop (state_events.lua:100-110): `calculate_rental` is an
    /// immediate `ease_dollars(-rental_rate)` per rental joker (card.lua:2271-2275), `calculate_perishable` counts the tally
    /// down (card.lua:2278-2287) and `set_debuff()`s the joker when it reaches 0, which takes its add_to_deck effects back
    /// (card.lua:527-531). `rentals` = the rental jokers counted BEFORE the pass (a joker that eats itself still pays).
    fn tick_rental_perishable(&mut self, rentals: usize) {
        self.dollars -= RENTAL_RATE * rentals as f64;
        for i in 0..self.jokers.len() {
            if self.jokers[i].perishable && self.jokers[i].perish_tally > 0 {
                self.jokers[i].perish_tally -= 1;
                if self.jokers[i].perish_tally == 0 && !cfg!(feature = "legacy_sweep_fixes") {
                    self.set_joker_debuff(i, true);
                    crate::fix_trace("FIX:joker_debuff_effects");
                }
            }
        }
    }

    /// end_round (state_events.lua:87-268) + evaluate_round money
    /// (state_events.lua:1135-1208). `pub` only so the descriptor probe harness
    /// (`descriptors::jflow`) can run a round end in isolation; behaviour unchanged.
    pub fn end_round(&mut self) {
        self.unused_discards += self.discards_left;
        let blind = self.blind.clone().unwrap();

        // most_played_poker_hand recomputes when a BOSS round ends
        // (state_events.lua:130-137). The `_order` tie-break local is never
        // updated (initialized 100 — a source bug), so `>=` wins and the
        // LAST max in pairs order is kept.
        if blind.kind == BlindKind::Boss {
            let mut best = HandType::HighCard;
            let mut best_played = -1i64;
            for h in crate::scoring::HANDS_PAIRS_ORDER {
                let p = self.levels.get(h).played as i64;
                if p >= best_played {
                    best_played = p;
                    best = h;
                }
            }
            self.most_played = best;
        }

        // calculate_rental runs in the same per-joker loop as the end_of_round
        // calculate_joker, and a joker that eats itself in that loop (Popcorn,
        // Ice Cream, Gros Michel, Cavendish, Ramen, Turtle Bean) only dissolves
        // through a queued event: it still pays its rent this round. The rent is
        // therefore counted BEFORE the pass removes it.
        let rentals = self.jokers.iter().filter(|j| j.rental).count();
        self.end_of_round_joker_pass(false, blind.kind == BlindKind::Boss);
        // Rental / perishable dynamics — the same end_round joker loop
        // (state_events.lua:100-110): calculate_rental fires an immediate
        // ease_dollars(-rental_rate) per rental joker (card.lua:2271-2275),
        // and calculate_perishable counts down the tally (card.lua:2278-2287).
        // Both run in the joker loop BEFORE evaluate_round's interest, so the
        // rental deduction is seen by the interest calc below. (Rental fires
        // for every rental joker regardless of debuff.)
        self.tick_rental_perishable(rentals);
        // End-of-round held-card effects (state_events.lua:171-230 →
        // Card:get_end_of_round_effect, card.lua:1033-1060): gold-card
        // dollars and Blue Seal planet creation. A card with such an effect
        // is repeated by its Red Seal and by every Mime (also through a
        // Blueprint / Brainstorm copy): `reps` grows on the FIRST pass only
        // (`reps[j] == 1`), exactly as the Lua loop does.
        for hi in 0..self.hand.len() {
            let card = self.hand[hi].clone();
            let mut passes = 1usize;
            let mut j = 0usize;
            while j < passes {
                // get_end_of_round_effect: {} when debuffed.
                let gold = !card.debuff && card.enhancement == Enhancement::Gold;
                let blue_room = !card.debuff
                    && card.seal == Some(Seal::Blue)
                    && self.consumables.len() < self.consumable_slots;
                let has_effect = gold || blue_room;
                if j == 0 && !cfg!(feature = "legacy_sweep_fixes") {
                    if card.seal == Some(Seal::Red) && !card.debuff && has_effect {
                        passes += 1;
                    }
                    let hinfo = HandInfo {
                        full_hand: &[],
                        scoring: &[],
                        text: HandType::HighCard,
                        results: &HandKinds::default(),
                        held: &[],
                    };
                    for k in 0..self.jokers.len() {
                        let g = self.joker_globals(&[]);
                        let eval = jokers::calculate_joker_at(
                            &mut self.jokers,
                            k,
                            &JokerContext::Repetition {
                                hand: &hinfo,
                                area: CardArea::Hand,
                                other_card: &card,
                                card_has_effects: has_effect,
                                is_first_scoring: false,
                            },
                            &g,
                            &mut self.rng,
                        );
                        if let Some(e) = eval {
                            if e.repetitions > 0 && has_effect {
                                crate::fix_trace("FIX:mime_end_of_round");
                            }
                            passes += e.repetitions as usize;
                        }
                    }
                } else if j == 0 && card.seal == Some(Seal::Red) {
                    passes += 1; // legacy: red seal only
                }
                if gold {
                    self.dollars += 3.0; // m_gold h_dollars
                }
                if blue_room && let Some(h) = self.last_hand_played {
                    // card.lua:1040-1060: the Planet of last_hand_played,
                    // forced key with the 'blusl' append.
                    let key = crate::content::PLANETS
                        .iter()
                        .find(|c| {
                            c.config_json
                                .contains(&format!("\"hand_type\":\"{}\"", h.name()))
                        })
                        .map(|c| c.key);
                    if let Some(k) = key {
                        let args = CreateCardArgs {
                            forced_key: Some(k),
                            key_append: "blusl",
                            ..Default::default()
                        };
                        let gc = create_card(
                            &mut self.rng,
                            &mut self.item_ctx,
                            "Planet",
                            Area::Other,
                            &args,
                        );
                        self.add_consumable_card(&gc);
                    }
                }
                j += 1;
            }
        }

        // Blind:defeat (blind.lua:276-344): The Manacle returns the hand
        // slot; set_blind(nil) clears every debuff.
        if let Some(b) = &blind.boss
            && b.name == "The Manacle"
            && !b.disabled
        {
            self.add_hand_size(1);
        }
        // temp handsize from the Juggle Tag ends with the round
        // (state_events.lua:270).
        self.add_hand_size(-(self.temp_handsize as i64));
        self.temp_handsize = 0;
        if self.temp_reroll_cost.take().is_some() {
            // state_events.lua:271: temp_reroll_cost = nil; calculate_reroll_cost(true)
            self.calculate_reroll_cost(true);
        }

        // Cards return: hand -> discard, discard -> deck. Transient flags
        // reset (facing resets physically; set_blind(nil) at Blind:defeat
        // clears debuffs, blind.lua:336+650-651).
        self.discard_pile.append(&mut self.hand);
        while let Some(c) = self.discard_pile.pop() {
            self.deck.emplace_front(c);
        }
        for c in &mut self.deck.cards {
            c.debuff = c.perma_debuff;
            c.face_down = false;
            c.forced_selection = false;
        }
        // The joker debuffs as `evaluate_round` finds them: `Blind:defeat` (which clears them) is an EVENT of
        // `evaluate_round`, queued AFTER the synchronous loop that reads every joker's `calculate_dollar_bonus`,
        // which returns nothing for a debuffed joker (card.lua:1656). The Crimson Heart's pick of the last hand
        // is therefore still debuffed when the cash-out money is added up (found by the review of the challenges,
        // x.ch_five_card_rt_crimson*; `legacy_crimson_dollars` restores the old payout).
        let eval_debuffs: Vec<bool> = self.jokers.iter().map(|j| j.debuff).collect();
        // set_blind(nil) clears every boss-inflicted joker debuff, EXCEPT a
        // perishable joker whose tally reached 0 stays debuffed — Card:set_debuff
        // returns early (keeping debuff=true) when perish_tally<=0 (card.lua:527).
        self.reset_joker_debuffs();

        if blind.kind == BlindKind::Boss {
            // played_this_ante clears when the boss falls
            // (state_events.lua:264-267).
            for c in &mut self.deck.cards {
                c.played_this_ante = false;
            }
            // Challenge Typecast (state_events.lua:238-247): on every Boss that falls (also a Mr.
            // Bones save) while `round_resets.ante == modifiers.set_eternal_ante`, every joker
            // gets `set_eternal(true)` and, for `set_joker_slots_ante`, the joker area's limit is
            // ASSIGNED 0 (`card_limit = 0`, not `change_size`: it can sit below the jokers held,
            // and later +1 / -1 writes are plain arithmetic on it). Both read the ante BEFORE
            // `ease_ante(1)`, so Hieroglyph / Petroglyph bringing the ante back to 4 fires them
            // again on the next boss.
            if let Some(ch) = &self.challenge {
                let at = |id: &str| ch.num(id).is_some_and(|n| n == self.ante as f64);
                let (eternal, slots) = (at("set_eternal_ante"), at("set_joker_slots_ante"));
                if eternal {
                    for i in 0..self.jokers.len() {
                        // Card:set_eternal (card.lua:506-511): nil first, then true only for an
                        // `eternal_compat` center that is not perishable.
                        let compat = self.joker_meta.get(i).is_none_or(|m| {
                            crate::content::JOKERS
                                .iter()
                                .find(|c| c.key == m.key)
                                .is_some_and(|c| c.eternal_compat)
                        });
                        self.jokers[i].eternal = compat && !self.jokers[i].perishable;
                    }
                }
                if slots {
                    self.joker_slots = 0;
                }
            }
            // ease_ante at state_events.lua:248 runs BEFORE the voucher
            // redraw at :263, so the redraw uses the NEW ante.
            self.ante += 1;
            self.item_ctx.ante = self.ante as i64;
            if self.ante > self.win_ante {
                self.won = true;
            }
            self.voucher = get_next_voucher_key(&mut self.rng, &self.item_ctx, false).to_string();
        }

        // Per-round joker streams re-roll at round end
        // (state_events.lua:273-276) — after the voucher redraw, before
        // round eval; ante already bumped for boss rounds (ease_ante at
        // :248 runs first), matching round_resets.ante at the Lua call.
        self.reset_round_streams();

        // Blind states + eval money.
        self.blind_states[blind.kind as usize] = BlindState::Defeated;

        // Anaglyph Deck (Back:trigger_effect{context='eval'},
        // back.lua:111-120 / state_events.lua:1163): after a BOSS blind is
        // defeated (G.GAME.last_blind.boss), add a Double Tag to G.GAME.tags.
        // add_tag is RNG-neutral; fires at the start of evaluate_round,
        // before the money rows.
        if self.deck_id == 12 && blind.kind == BlindKind::Boss {
            self.add_tag(Tag {
                key: "tag_double".to_string(),
                triggered: false,
                orbital_hand: None,
            });
        }

        // evaluate_round: blind reward + hands-left money + tag eval +
        // interest (state_events.lua:1135-1208, tags at :1183-1190).
        let mut dollars = 0.0;
        if round_cleared(self.chips, blind.chips) {
            dollars += blind.dollars;
        }
        // money_per_hand (default 1; Green deck 2). state_events.lua:1166-1168.
        // The whole row is skipped by the challenge rule `no_extra_hand_money` (state_events.lua:1165),
        // which also silences the Green deck's 2 per hand.
        if self.hands_left > 0 && !self.challenge_rule("no_extra_hand_money") {
            dollars += self.hands_left as f64 * self.money_per_hand;
        }
        // money_per_discard: paid only when set AND discards remain
        // (state_events.lua:1170-1173). Green deck sets 1.
        if self.discards_left > 0 {
            if let Some(mpd) = self.money_per_discard {
                dollars += self.discards_left as f64 * mpd;
            }
        }
        // Joker dollar bonuses (state_events.lua:1175-1182), before tags.
        {
            let all: Vec<Card> = self
                .deck
                .cards
                .iter()
                .chain(self.hand.iter())
                .chain(self.discard_pile.iter())
                .cloned()
                .collect();
            let res = crate::jokers_wave5::RoundEndState {
                discards_used: self.discards_used,
                discards_left: self.discards_left,
                planets_used: self.planets_used.len() as u32,
                nine_tally: crate::jokers_wave5::nine_tally(&all),
            };
            for (ji, j) in self.jokers.iter().enumerate() {
                if let Some(d) = crate::jokers_wave5::calculate_dollar_bonus(j, &res) {
                    if !cfg!(feature = "legacy_crimson_dollars")
                        && eval_debuffs.len() == self.jokers.len()
                        && eval_debuffs[ji]
                    {
                        crate::fix_trace("FIX:crimson_dollars");
                        continue;
                    }
                    dollars += d;
                }
            }
        }
        // Investment Tag ('eval' type, tag.lua:117-130): pays when the
        // round's blind was a boss (G.GAME.last_blind.boss).
        for t in &mut self.tags {
            if !t.triggered && t.key == "tag_investment" && blind.kind == BlindKind::Boss {
                t.triggered = true;
                dollars += 25.0; // tag_investment config dollars = 25
            }
        }
        self.tags.retain(|t| !t.triggered);
        // Interest, unless the Green deck suppresses it (no_interest).
        if self.dollars >= 5.0 && !self.no_interest {
            dollars += self.interest_amount
                * ((self.dollars / 5.0).floor()).min(self.interest_cap / 5.0);
        }
        self.round_eval_dollars = dollars;
        self.state = State::RoundEval;
    }

    /// `G.FUNCS.cash_out` (button_callbacks.lua:2912-2956).
    pub fn cash_out(&mut self) {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.cash_out_core();
        self.luxury_sync();
        r
    }

    fn cash_out_core(&mut self) {
        assert_eq!(self.state, State::RoundEval);
        self.sync_deck_enhancements();
        // 'cashout' shuffle consumes its stream (button_callbacks.lua:2918).
        let key = format!("cashout{}", self.ante);
        self.deck.shuffle(&mut self.rng, &key);
        self.chips = 0.0; // ease_chips(0) — button_callbacks.lua:2948
        self.dollars += self.round_eval_dollars;
        self.round_eval_dollars = 0.0;
        // button_callbacks.lua:2930: `max(1, round_resets.hands + round_bonus.next_hands)` (next_hands is
        // always 0), the same clamp `select_blind` applies: round_resets.hands can be 0 (Golden
        // Needle's one hand with a Hieroglyph).
        if cfg!(feature = "legacy_cash_out_hands") {
            self.hands_left = self.round_resets_hands;
        } else {
            if self.round_resets_hands < 1 {
                crate::fix_trace("FIX:cash_out_hands");
            }
            self.hands_left = self.round_resets_hands.max(1);
        }
        self.discards_left = self.round_resets_discards;
        // Boss defeated: new tags (button_callbacks.lua:2949-2952) then
        // reset_blinds -> get_new_boss (common_events.lua:2326-2334).
        if self.blind_states[2] == BlindState::Defeated {
            self.tag_small = get_next_tag_key(&mut self.rng, &self.item_ctx, "").to_string();
            self.tag_big = get_next_tag_key(&mut self.rng, &self.item_ctx, "").to_string();
            self.blind_states = [
                BlindState::Upcoming,
                BlindState::Upcoming,
                BlindState::Upcoming,
            ];
            self.blind_on_deck = BlindKind::Small;
            self.boss = match &self.force_boss {
                // G.FORCE_BOSS (common_events.lua:2347): no 'boss' draw, no
                // bosses_used bump.
                Some(key) => key.clone(),
                None => get_new_boss(&mut self.rng, &mut self.item_ctx).to_string(),
            };
            self.boss_rerolled = false; // reset_blinds, common_events.lua:2334
        }
        self.blind = None;
        // Shop populates on entering SHOP state (G.UIDEF.shop +
        // create_card_for_shop draws, with the shop-affecting tag hooks).
        // button_callbacks.lua:2932-2933 clears the per-shop tag flags.
        self.shop_free = false;
        self.shop_d6ed = false;
        let shop = self.open_shop();
        self.shop = Some(shop);
        self.state = State::Shop;
    }

    /// Leave the shop (`toggle_shop`): back to blind select.
    ///
    /// `{ending_shop = true}` fires on every joker before teardown
    /// (button_callbacks.lua:2484-2487); its only consumer (Perkeo,
    /// card.lua:2412-2427) is deferred, so the dispatch is contract-only.
    pub fn end_shop(&mut self) {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.end_shop_core();
        self.luxury_sync();
        r
    }

    fn end_shop_core(&mut self) {
        assert_eq!(self.state, State::Shop);
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            let eff = jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::EndingShop,
                &g,
                &mut self.rng,
            );
            if let Some(e) = eff
                && e.perkeo_copy
                && !self.consumables.is_empty()
            {
                // Perkeo (card.lua:2413-2427): copy_card a random consumable
                // in inventory, set it Negative, add it back. The negative
                // edition raises the consumable slot limit.
                // pseudorandom_element(G.consumeables.cards) sorts by
                // sort_id (creation order), not slot order.
                let mut order: Vec<usize> = (0..self.consumables.len()).collect();
                creation_sorted("perkeo", &mut order, |s| self.consumables[s].sort_id);
                let k =
                    self.rng.randint("perkeo", 1, self.consumables.len() as i64) as usize - 1;
                let mut copy = self.consumables[order[k]].clone();
                copy.negative = true;
                copy.extra_value = 0.0;
                // copy_card constructs a new Card: fresh sort_id.
                copy.sort_id = self.item_ctx.next_seq();
                if let Some(name) = center_display_name(&copy.key) {
                    self.item_ctx.owned_names.insert(name.to_string());
                }
                self.consumable_slots += 1; // card.lua:635-640
                self.consumables.push(copy);
                self.blind_reset_refresh();
            }
        }
        if let Some(mut shop) = self.shop.take() {
            shop_close(&mut self.item_ctx, &mut shop);
        }
        self.state = State::BlindSelect;
        self.on_enter_blind_select();
    }

    /// `Blind:disable` (blind.lua:356-415). No implemented content reaches
    /// it yet (Chicot / Luchador / Director's Cut are future waves); it is
    /// exposed for them and exercised directly by the disable parity
    /// traces.
    pub fn disable_boss(&mut self) {
        let Some(b) = self.blind.as_mut().and_then(|bl| bl.boss.as_mut()) else {
            return;
        };
        if b.disabled {
            return;
        }
        b.disabled = true;
        let (name, discards_sub, hands_sub) = (b.name, b.discards_sub, b.hands_sub);
        match name {
            "The Water" => self.discards_left += discards_sub,
            "The Wheel" | "The House" | "The Mark" | "The Fish" => {
                for c in &mut self.hand {
                    c.face_down = false;
                }
            }
            "The Needle" => self.hands_left += hands_sub,
            "The Wall" => {
                let bl = self.blind.as_mut().unwrap();
                bl.chips /= 2.0;
            }
            "Cerulean Bell" => {
                for c in self
                    .hand
                    .iter_mut()
                    .chain(self.deck.cards.iter_mut())
                    .chain(self.discard_pile.iter_mut())
                {
                    c.forced_selection = false;
                }
            }
            "The Manacle" => {
                // G.hand:change_size(1) draws one card itself when the
                // hand is live (cardarea.lua:100-105), and
                // G.FUNCS.draw_from_deck_to_hand(1) draws another — the
                // hand ends up over its limit. stay_flipped is a no-op
                // (disabled), and there is no drawn_to_hand pass.
                //
                // That is the rule while a hand is live (SELECTING_HAND). The change_size
                // draw needs `real_card_limit > 1`, a non-empty hand and DRAW_TO_HAND /
                // SELECTING_HAND when its event runs (cardarea.lua:100), and the explicit
                // draw first tests the limit as it was BEFORE the queued +1 lands
                // (state_events.lua:356). Chicot at set_blind (the engine's state is
                // BlindSelect there): the draw is deferred until the deck is shuffled
                // (`manacle_setting_draw`).
                let limit_before = self.hand_limit();
                self.add_hand_size(1);
                let mut draws = 2usize;
                if crate::FIX_HAND_SIZE && self.state == State::BlindSelect {
                    self.manacle_setting_draw = Some(limit_before);
                    draws = 0;
                } else if crate::FIX_HAND_SIZE && self.state == State::SelectingHand {
                    if limit_before == 0 && self.hand.is_empty() {
                        crate::fix_trace("FIX:hand_size_game_over");
                        self.state = State::GameOver;
                        return;
                    }
                    draws = 1 + usize::from(self.hand_size > 1 && !self.hand.is_empty());
                    if draws != 2 {
                        crate::fix_trace("FIX:manacle_disable_draws");
                    }
                }
                for _ in 0..draws {
                    if let Some(mut c) = self.deck.draw() {
                        c.face_down = false;
                        self.flipped_cards_roll(&mut c);
                        self.hand.push(c);
                        sort_hand_desc(&mut self.hand);
                    }
                }
            }
            "Violet Vessel" => {
                let bl = self.blind.as_mut().unwrap();
                bl.chips /= 3.0;
            }
            _ => {}
        }
        // Debuff pass runs synchronously (blind.lua:407-412, disabled →
        // everything clears); the win-check event resolves after it.
        self.apply_blind_debuffs();
        if self.state == State::SelectingHand
            && round_cleared(self.chips, self.blind.as_ref().unwrap().chips)
        {
            self.end_round();
        }
    }

    /// `G.FUNCS.skip_blind` (button_callbacks.lua:2740-2782): mark the
    /// on-deck Small/Big blind Skipped, take its tag, then run the
    /// 'immediate' tag pass and the 'new_blind_choice' pass (a Charm /
    /// Meteor / Ethereal / Standard / Buffoon tag opens its free pack, so a
    /// skip can leave the game in `State::PackOpen`; a Boss Tag rerolls the
    /// boss). The joker `skip_blind` context (Throwback — message-only, its
    /// x_mult reads G.GAME.skips) is not dispatched.
    pub fn skip_blind(&mut self) {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.skip_blind_core();
        self.luxury_sync();
        r
    }

    fn skip_blind_core(&mut self) {
        self.sync_deck_enhancements();
        assert_eq!(self.state, State::BlindSelect);
        self.blind_on_deck = self.compute_blind_on_deck();
        let kind = self.blind_on_deck;
        assert_ne!(kind, BlindKind::Boss, "the boss blind cannot be skipped");
        self.skips += 1;
        let tag_key = match kind {
            BlindKind::Small => self.tag_small.clone(),
            _ => self.tag_big.clone(),
        };
        // Tag:set_ability (tag.lua:103-113): the Orbital tag shown on this
        // blind reads the ante's per-blind-type orbital choice.
        let orbital_hand = (tag_key == "tag_orbital").then(|| self.orbital_choices[kind as usize]);
        self.add_tag(Tag {
            key: tag_key,
            triggered: false,
            orbital_hand,
        });
        self.blind_states[kind as usize] = BlindState::Skipped;
        // blind_states[skip_to] = 'Select' + blind_on_deck = skip_to happen
        // inside G.FUNCS.skip_blind itself (button_callbacks.lua:2758-2763),
        // not via a screen rebuild.
        self.blind_on_deck = self.compute_blind_on_deck();
        self.blind_states[self.blind_on_deck as usize] = BlindState::Select;
        self.apply_immediate_tags();
        self.apply_new_blind_choice_tags();
    }

    /// `add_tag` (UI_definitions.lua:1252-1272): existing tags see a
    /// 'tag_add' context first — the Double Tag copies the incoming tag
    /// (tag.lua:320-334).
    fn add_tag(&mut self, tag: Tag) {
        let mut copies = 0usize;
        if tag.key != "tag_double" {
            for t in &mut self.tags {
                if !t.triggered && t.key == "tag_double" {
                    t.triggered = true;
                    copies += 1;
                }
            }
        }
        let copy = Tag {
            key: tag.key.clone(),
            triggered: false,
            orbital_hand: tag.orbital_hand,
        };
        self.tags.push(tag);
        for _ in 0..copies {
            self.add_tag(copy.clone());
        }
    }

    // ---------------------------------------------------------------------
    // Shop actions: buy / sell / reroll / voucher / pack.
    //
    // Joker hook points that dispatch into joker code are NOT wired yet
    // (jokers.rs is owned by another track); each action's doc lists the
    // exact context + Lua reference for the wiring pass.
    // ---------------------------------------------------------------------

    /// `calculate_reroll_cost` — common_events.lua:2263-2269
    /// (`round_resets.temp_reroll_cost` is the D6 Tag's override).
    fn calculate_reroll_cost(&mut self, skip_increment: bool) {
        if self.free_rerolls < 0 {
            self.free_rerolls = 0;
        }
        if self.free_rerolls > 0 {
            self.reroll_cost = 0.0;
            return;
        }
        if !skip_increment {
            self.reroll_cost_increase += 1.0;
        }
        self.reroll_cost =
            self.temp_reroll_cost.unwrap_or(self.round_resets_reroll_cost) + self.reroll_cost_increase;
    }

    /// `#find_joker('Astronomer') > 0` (card.lua:380): non-debuffed copies.
    fn astronomer_owned(&self) -> bool {
        self.joker_meta
            .iter()
            .zip(&self.jokers)
            .any(|(m, j)| m.key == "j_astronomer" && !j.debuff)
    }

    /// `Card:set_cost` for a shop card (card.lua:369-385): recompute from
    /// live discount/inflation, plus the Astronomer zero for Planet cards
    /// and Celestial packs (card.lua:380) and the rental `$1` (card.lua:381).
    fn shop_card_cost(&self, card: &GenCard) -> i64 {
        // `couponed` cards in the shop areas cost 0 whatever else changes
        // (card.lua:383, the last line of set_cost).
        if card.couponed {
            return 0;
        }
        let set = center_set(&card.center_key).unwrap_or("Default");
        if self.astronomer_owned()
            && (set == "Planet" || (set == "Booster" && card.center_key.contains("celestial")))
        {
            return 0;
        }
        // A rental card is $1 whenever costs are recomputed (card.lua:381, after
        // the Astronomer zero and before sell_cost / the couponed zero), so a
        // discount voucher redeemed mid-shop must not re-price it.
        if card.rental {
            return 1;
        }
        card_cost(&self.item_ctx, center_cost(&card.center_key), card.edition)
    }

    /// Challenge Inflation (`G.GAME.modifiers.inflation`): `G.GAME.inflation += 1` and a queued
    /// `set_cost()` sweep over every card, at the END of `buy_from_shop` (button_callbacks.lua:2455-2462:
    /// jokers, consumables, playing cards, buy-and-use), of `Card:redeem` (card.lua:1858-1865: shop
    /// vouchers, also the ones a Voucher Tag added) and inside `Card:open` (card.lua:1800-1807:
    /// bought AND tag-opened packs). The purchase itself is charged at the price read before the
    /// sweep. Rerolls and sales do not inflate. Owned jokers' and consumables' sell values are
    /// computed live from `item_ctx.inflation` (`joker_cost`, `consumable_sell_value`), the shop
    /// row's stored costs are swept here (coupon / rental / Astronomer prices still win,
    /// `shop_card_cost`).
    fn inflate(&mut self) {
        if self.challenge_rule("inflation") {
            self.item_ctx.inflation += 1.0;
            self.recalc_shop_costs();
        }
    }

    /// The `set_cost` sweep over `G.I.CARD` the game runs after a discount
    /// voucher redeems or Astronomer enters/leaves play (card.lua:1917-1923,
    /// :616-622). Owned-joker sell values are computed on demand
    /// (`joker_sell_value`), so only shop cards store a cost.
    fn recalc_shop_costs(&mut self) {
        let Some(mut shop) = self.shop.take() else { return };
        for c in shop
            .jokers
            .iter_mut()
            .chain(shop.voucher.iter_mut())
            .chain(shop.extra_vouchers.iter_mut())
            .chain(shop.boosters.iter_mut())
        {
            c.cost = self.shop_card_cost(c);
        }
        self.shop = Some(shop);
    }

    /// The owned joker's current cost (`Card:set_cost`) — recomputed live so
    /// later discount vouchers change resale value exactly like the game's
    /// `G.I.CARD` sweep does.
    pub fn joker_cost(&self, i: usize) -> i64 {
        // Rental jokers cost 1 flat (set_cost, card.lua:381) — overriding
        // base cost / edition / inflation / discount. sell_cost then floors to 1.
        if self.jokers.get(i).is_some_and(|j| j.rental) {
            return 1;
        }
        let Some(m) = self.joker_meta.get(i) else { return 0 };
        card_cost(&self.item_ctx, m.base_cost, m.edition)
    }

    /// `sell_cost = math.max(1, math.floor(cost/2)) + (extra_value or 0)`
    /// (card.lua:382). Egg keeps its extra_value in `Joker::chips`
    /// (jokers_wave5); the other extra_value writer (Gift Card) is deferred.
    pub fn joker_sell_value(&self, i: usize) -> f64 {
        let Some(m) = self.joker_meta.get(i) else { return 0.0 };
        let mut extra = m.extra_value;
        if m.key == "j_egg" {
            // Egg keeps its accrued sell bonus in `Joker::chips`. Index through
            // `get` so a `joker_meta` entry with no matching `jokers` slot can
            // never panic (the meta-longer-than-jokers case): the invariant is
            // jokers.len() == joker_meta.len(), but this read must not be the
            // thing that turns a transient desync into a crash.
            if let Some(j) = self.jokers.get(i) {
                extra += j.chips;
            }
        }
        (self.joker_cost(i) as f64 / 2.0).floor().max(1.0) + extra
    }

    /// Rebuild `owned_names` from the surviving jokers + consumables — the
    /// `find_joker` domain of `Card:remove` (card.lua:4741-4750).
    fn rebuild_owned_names(&mut self) {
        self.item_ctx.owned_names = self
            .joker_meta
            .iter()
            .map(|m| m.key.as_str())
            .chain(self.consumables.iter().map(|c| c.key.as_str()))
            .filter_map(center_display_name)
            .map(str::to_string)
            .collect();
    }

    /// `Card:add_to_deck` side effects that live in game state
    /// (card.lua:564-643), keyed on the bought joker. `h_size`/`d_size`
    /// values come from the game.lua prototypes (see content.rs
    /// config_json). j_oops (`prob_normal`) and j_chicot (boss disable,
    /// SettingBlind) are modelled too.
    ///
    /// `bean_left` is Turtle Bean's CURRENT hand-size bonus
    /// (`ability.extra.h_size`, card.lua:606): 5 for a fresh one, the decayed
    /// remainder when a decayed bean is un-debuffed or copied (Ankh, Invisible).
    fn joker_added_to_deck_effects(&mut self, key: &str, bean_left: f64) {
        let hs0 = self.hand_size;
        self.joker_added_effects_inner(key, bean_left);
        self.hand_size_grew(hs0);
    }

    fn joker_added_effects_inner(&mut self, key: &str, bean_left: f64) {
        match key {
            // h_size = 1 (card.lua:586-588).
            "j_juggler" => self.add_hand_size(1),
            // d_size = 1 (card.lua:589-592).
            "j_drunkard" => {
                self.round_resets_discards += 1;
                self.discards_left += 1; // ease_discard(d_size)
            }
            // d_size = 3, h_size = -1.
            "j_merry_andy" => {
                self.add_hand_size(-1);
                self.round_resets_discards += 3;
                self.discards_left += 3;
            }
            // card.lua:593-595, extra = 20.
            "j_credit_card" => self.bankrupt_at -= 20.0,
            // card.lua:601-604.
            "j_chaos" => {
                self.free_rerolls += 1;
                self.calculate_reroll_cost(true);
            }
            // card.lua:605-607, `extra.h_size` = 5 when fresh (decays each
            // round via the joker's end_of_round branch; `Joker::extra`
            // tracks the remaining bonus, which is what add_to_deck adds).
            "j_turtle_bean" => {
                let h = if crate::FIX_BEAN_READD { bean_left } else { 5.0 };
                if h != 5.0 {
                    crate::fix_trace("FIX:turtle_bean_readd");
                }
                self.add_hand_size(h as i64)
            }
            // card.lua:608-612: every probability doubles (only `normal`
            // exists in the engine).
            "j_oops" => self.prob_normal *= 2.0,
            // card.lua:613-615, extra = 1.
            "j_to_the_moon" => self.interest_amount += 1.0,
            // card.lua:616-622 — re-run set_cost over the shop.
            "j_astronomer" => self.recalc_shop_costs(),
            // card.lua:623-626, extra = {h_size = 2, h_plays = -1}.
            "j_troubadour" => {
                self.add_hand_size(2);
                self.round_resets_hands = self.round_resets_hands.saturating_sub(1);
            }
            // card.lua:627-629, extra.h_size = 2 (subtracted).
            "j_stuntman" => self.add_hand_size(-2),
            // Showman: pools allow duplicates while owned.
            "j_ring_master" => self.item_ctx.showman = true,
            _ => {}
        }
    }

    /// `Card:set_debuff(should_debuff)` on the joker in slot `i`
    /// (card.lua:526-538): a joker that enters / leaves the debuffed state
    /// while sitting in `G.jokers` runs `remove_from_deck(true)` /
    /// `add_to_deck(true)` (hand size, discards, hands, interest, ... are
    /// taken back / given again), and an EXPIRED perishable joker stays
    /// debuffed.
    pub fn set_joker_debuff(&mut self, i: usize, on: bool) {
        let j = self.jokers[i];
        let key = self
            .joker_meta
            .get(i)
            .map(|m| m.key.clone())
            .unwrap_or_else(|| j.kind.key().to_string());
        if j.perishable && j.perish_tally == 0 {
            if !j.debuff {
                self.jokers[i].debuff = true;
                self.joker_removed_from_deck_effects(&key, j.extra);
                self.blind_reset_refresh();
            }
            return;
        }
        if on != j.debuff {
            if on {
                self.joker_removed_from_deck_effects(&key, j.extra);
            } else {
                self.joker_added_to_deck_effects(&key, j.extra);
            }
            self.jokers[i].debuff = on;
            // The queued set_blind(nil, true) runs after the flag is set.
            self.blind_reset_refresh();
        }
    }

    /// TEST SUPPORT: `card:set_debuff(on)` on a joker (see `set_joker_debuff`).
    pub fn debug_set_joker_debuff(&mut self, i: usize, on: bool) {
        self.set_joker_debuff(i, on);
    }

    /// `Card:remove_from_deck` (card.lua:645-698) — inverse of the above.
    /// `bean_left` is Turtle Bean's REMAINING hand-size bonus
    /// (`ability.extra.h_size` after decay — card.lua:662-664).
    fn joker_removed_from_deck_effects(&mut self, key: &str, bean_left: f64) {
        let hs0 = self.hand_size;
        self.joker_removed_effects_inner(key, bean_left);
        self.hand_size_grew(hs0);
    }

    fn joker_removed_effects_inner(&mut self, key: &str, bean_left: f64) {
        match key {
            "j_juggler" => self.add_hand_size(-1),
            "j_drunkard" => {
                self.round_resets_discards = self.round_resets_discards.saturating_sub(1);
                // ease_discard(-1) clamps at zero (common_events.lua:116).
                self.discards_left = self.discards_left.saturating_sub(1);
            }
            "j_merry_andy" => {
                self.add_hand_size(1);
                self.round_resets_discards = self.round_resets_discards.saturating_sub(3);
                self.discards_left = self.discards_left.saturating_sub(3);
            }
            "j_credit_card" => self.bankrupt_at += 20.0,
            "j_chaos" => {
                self.free_rerolls -= 1;
                self.calculate_reroll_cost(true);
            }
            "j_turtle_bean" => self.add_hand_size(-(bean_left as i64)),
            "j_oops" => self.prob_normal /= 2.0,
            "j_to_the_moon" => self.interest_amount -= 1.0,
            "j_astronomer" => self.recalc_shop_costs(),
            "j_troubadour" => {
                self.add_hand_size(-2);
                self.round_resets_hands += 1;
            }
            "j_stuntman" => self.add_hand_size(2),
            "j_ring_master" => {
                self.item_ctx.showman = self
                    .joker_meta
                    .iter()
                    .any(|m| m.key == "j_ring_master");
            }
            _ => {}
        }
    }

    /// `G.FUNCS.buy_from_shop` (button_callbacks.lua:2404-2479) for shop
    /// slot `i`, restricted to Joker-set cards. Returns false (no state
    /// change) when the slot is missing, unaffordable, out of joker space,
    /// or holds a consumable / playing card (both deferred: they land with
    /// the consumables track).
    ///
    /// Joker hooks NOT dispatched (wiring pass): the game fires
    /// `calculate_joker({buying_card = true, card = c1})` on the bought
    /// card (button_callbacks.lua:2437) and then on every joker (:2451-2453)
    /// — the `context.buying_card` branch in card.lua:2352 is empty in
    /// vanilla, so nothing is lost today.
    pub fn buy_joker(&mut self, i: usize) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.buy_joker_core(i);
        self.luxury_sync();
        r
    }

    fn buy_joker_core(&mut self, i: usize) -> bool {
        assert_eq!(self.state, State::Shop);
        let Some(card) = self.shop.as_ref().unwrap().jokers.get(i) else {
            return false;
        };
        // G.FUNCS.can_buy (button_callbacks.lua:56): cost above
        // dollars - bankrupt_at blocks unless the card is free.
        if card.cost as f64 > self.dollars - self.bankrupt_at && card.cost > 0 {
            return false;
        }
        if center_set(&card.center_key).unwrap_or("Default") != "Joker" {
            return false;
        }
        // check_for_buy_space (button_callbacks.lua:2392-2402): negative
        // jokers get one slot of grace.
        let negative = card.edition == Some(crate::item_gen::Edition::Negative);
        if self.jokers.len() as i64 >= self.joker_slots + i64::from(negative) {
            return false;
        }
        let card = self.shop.as_mut().unwrap().jokers.remove(i);
        // Card:add_to_deck (buy_from_shop:2418) runs before the money moves.
        self.add_joker_from_gencard(&card);
        // {buying_card = true, card} on every joker (button_callbacks.lua
        // :2437 + :2451-2453) — empty branch in vanilla, dispatched for
        // fidelity.
        self.dispatch_buying_card();
        if card.cost != 0 {
            self.dollars -= card.cost as f64; // ease_dollars(-cost), :2467
        }
        self.inflate();
        true
    }

    /// Materialize a generated Joker card into `G.jokers` (shop buys, pack
    /// picks, Judgement/Soul/Wraith, Riff-raff): kind resolution with the
    /// inert-placeholder fallback, meta, negative slot, add_to_deck effects.
    fn add_joker_from_gencard(&mut self, card: &GenCard) {
        let (mut joker, placeholder) = match Joker::by_key(&card.center_key) {
            Some(j) => (j, false),
            None => {
                let mut j = Joker::new(jokers::JokerKind::Joker);
                j.mult = 0.0; // inert stand-in (see JokerMeta::placeholder)
                (j, true)
            }
        };
        joker.edition = card.edition.map(|e| match e {
            crate::item_gen::Edition::Foil => crate::card::Edition::Foil,
            crate::item_gen::Edition::Holo => crate::card::Edition::Holo,
            crate::item_gen::Edition::Polychrome => crate::card::Edition::Polychrome,
            crate::item_gen::Edition::Negative => crate::card::Edition::Negative,
        });
        // Stake stickers set at generation (common_events.lua:2134-2147).
        joker.eternal = card.eternal;
        joker.perishable = card.perishable;
        joker.rental = card.rental;
        if card.perishable {
            // set_perishable: perish_tally = G.GAME.perishable_rounds.
            joker.perish_tally = PERISHABLE_ROUNDS;
        }
        if self.joker_meta.len() == self.jokers.len() {
            self.joker_meta.push(JokerMeta {
                key: card.center_key.clone(),
                base_cost: center_cost(&card.center_key),
                edition: card.edition,
                extra_value: 0.0,
                placeholder,
            });
        }
        // The Card keeps the sort_id it was constructed with (shop/pack ->
        // G.jokers moves do not build a new Card); hand-built cards (seq 0)
        // get a fresh one.
        joker.sort_id = if card.seq != 0 { card.seq } else { self.item_ctx.next_seq() };
        // set_ability (card.lua:335): snapshot the run-total hands played;
        // Loyalty Card's loyalty_remaining counts from here.
        joker.hands_played_at_create = self.hands_played_total;
        // To Do List (card.lua:311-321): map the `to_do` draw index to the
        // concrete visible hand (shipped pairs order).
        if let Some(pick) = card.todo_pick {
            let pool = self.levels.visible_hands_pairs_order();
            if pick >= 1 && pick <= pool.len() {
                joker.to_do_hand = Some(pool[pick - 1]);
            }
            // DIAGNOSTIC: ids = [draw index, visible hands]
            #[cfg(feature = "pick_trace")]
            crate::pick_trace::note("TODO_LIST", true, &[pick as u64, pool.len() as u64]);
        }
        self.jokers.push(joker);
        self.repin();
        // The card stays materialized: its used_jokers marks survive and its
        // name enters the find_joker domain (module doc in item_gen.rs).
        if let Some(name) = center_display_name(&card.center_key) {
            self.item_ctx.owned_names.insert(name.to_string());
        }
        if card.edition == Some(crate::item_gen::Edition::Negative) {
            // card.lua:630-639: negative joker raises the card limit.
            self.joker_slots += 1;
        }
        let bean = self.jokers.last().map_or(0.0, |j| j.extra);
        self.joker_added_to_deck_effects(&card.center_key, bean);
        self.blind_reset_refresh();
    }

    /// The Challenge-start events of `Game:start_run` (game.lua:2067-2100) for
    /// a start kit: jokers (`add_joker`, then `set_eternal`), consumables
    /// (`add_joker` again), vouchers (`Card.apply_to_run`). No slot limit is
    /// checked, as in the Lua. Kit vouchers were already marked used before the
    /// start-of-run draws; this applies their effects.
    fn apply_start_kit(&mut self, kit: &crate::start_kit::StartKit) {
        for kj in &kit.jokers {
            self.debug_add_joker(&kj.key, kj.edition);
            // Card:set_eternal: only for an eternal_compat center and a
            // non-perishable card (card.lua:506-511).
            let compat = crate::content::JOKERS
                .iter()
                .find(|c| c.key == kj.key)
                .is_some_and(|c| c.eternal_compat);
            if kj.eternal && compat {
                if let Some(j) = self.jokers.last_mut() {
                    j.eternal = true;
                }
            }
            // `if v.pinned then _joker.pinned = true end` (game.lua:2073), then the joker area
            // sorts it left on the next `emplace` / frame.
            if kj.pinned {
                if let Some(j) = self.jokers.last_mut() {
                    j.pinned = true;
                }
                self.repin();
            }
        }
        for key in &kit.consumables {
            self.debug_add_consumable(key);
        }
        for key in &kit.vouchers {
            // used_vouchers already holds it (set before the start draws).
            self.apply_voucher(key);
        }
    }

    /// TEST SUPPORT: mirror of the oracle's `forge_joker(key)` — the REAL
    /// `create_card('Joker', G.jokers, ..., key, 'frg')` + add_to_deck path
    /// (every RNG draw of a pack/tag joker: edition, stickers, To Do List's
    /// poker hand), as opposed to `debug_add_joker`'s hand-built card.
    pub fn debug_forge_joker(&mut self, key: &str) {
        let args = CreateCardArgs {
            forced_key: Some(key),
            key_append: "frg",
            ..Default::default()
        };
        let card = create_card(&mut self.rng, &mut self.item_ctx, "Joker", Area::Other, &args);
        self.add_joker_from_gencard(&card);
    }

    /// TEST SUPPORT: mirror of the oracle's `add_joker(key, edition)` debug
    /// helper (common_events.lua:372-385): materialize the joker directly —
    /// used_jokers marks (set_ability), add_to_deck effects, negative slot.
    /// For To Do List, set_ability draws its poker hand from the `to_do`
    /// stream (card.lua:311-321) — replicated here over the visible-hand
    /// pool so the crafted path stays RNG-faithful.
    pub fn debug_add_joker(&mut self, key: &str, edition: Option<crate::item_gen::Edition>) {
        crate::item_gen::mark_card_created(&mut self.item_ctx, key);
        let todo_pick = if key == "j_todo_list" {
            let n = self.levels.visible_hands_pairs_order().len() as i64;
            Some(self.rng.randint("to_do", 1, n) as usize)
        } else {
            None
        };
        let gc = GenCard {
            center_key: key.to_string(),
            front_key: None,
            edition,
            cost: card_cost(&self.item_ctx, center_cost(key), edition),
            todo_pick,
            eternal: false,
            perishable: false,
            rental: false,
            // The oracle's add_joker constructs the Card right here.
            seq: self.item_ctx.next_seq(),
            couponed: false,
        };
        self.add_joker_from_gencard(&gc);
    }

    /// TEST SUPPORT: craft a playing card straight into the hand (the
    /// oracle's Card(...) + G.hand:emplace) — used by the game-actions
    /// fixtures to exercise seal flows. Appended unsorted, like emplace.
    pub fn debug_add_hand_card(
        &mut self,
        front: &str,
        enhancement: Enhancement,
        seal: Option<Seal>,
    ) {
        let b = front.as_bytes();
        self.next_card_index += 1;
        let mut c = Card::new(rank_from_letter(b[2] as char), suit_from_letter(b[0] as char));
        c.sort_id = self.next_card_index;
        c.unique_val = 1.0 - self.next_card_index as f64 / 1603301.0;
        c.enhancement = enhancement;
        c.seal = seal;
        self.hand.push(c);
    }

    /// TEST SUPPORT: a voucher granted outside the shop (Back:apply_to_run's
    /// starting-voucher path, back.lua:176-180): marks it redeemed and applies
    /// its run effect, without a shop card.
    pub fn debug_give_voucher(&mut self, key: &str) {
        self.item_ctx.used_vouchers.insert(key.to_string());
        self.apply_voucher(key);
    }

    /// TEST SUPPORT: `add_joker` for a consumable key.
    pub fn debug_add_consumable(&mut self, key: &str) {
        crate::item_gen::mark_card_created(&mut self.item_ctx, key);
        let gc = GenCard {
            center_key: key.to_string(),
            front_key: None,
            edition: None,
            cost: card_cost(&self.item_ctx, center_cost(key), None),
            todo_pick: None,
            eternal: false,
            perishable: false,
            rental: false,
            seq: self.item_ctx.next_seq(),
            couponed: false,
        };
        self.add_consumable_card(&gc);
    }

    /// The `{buying_card = true, card}` joker loop — empty in vanilla
    /// card.lua:2352 but part of the dispatch contract.
    fn dispatch_buying_card(&mut self) {
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::BuyingCard,
                &g,
                &mut self.rng,
            );
        }
    }

    /// Buy the consumable at shop slot `i` into the inventory
    /// (`G.FUNCS.buy_from_shop`, consumable arm — button_callbacks.lua
    /// :2432-2436).
    pub fn buy_consumable(&mut self, i: usize) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.buy_consumable_core(i);
        self.luxury_sync();
        r
    }

    fn buy_consumable_core(&mut self, i: usize) -> bool {
        assert_eq!(self.state, State::Shop);
        let Some(card) = self.shop.as_ref().unwrap().jokers.get(i) else {
            return false;
        };
        if card.cost as f64 > self.dollars - self.bankrupt_at && card.cost > 0 {
            return false;
        }
        if !matches!(
            center_set(&card.center_key).unwrap_or("Default"),
            "Tarot" | "Planet" | "Spectral"
        ) {
            return false;
        }
        // check_for_buy_space (button_callbacks.lua:2392-2402).
        if self.consumables.len() >= self.consumable_slots {
            return false;
        }
        let card = self.shop.as_mut().unwrap().jokers.remove(i);
        self.add_consumable_card(&card);
        self.dispatch_buying_card();
        if card.cost != 0 {
            self.dollars -= card.cost as f64;
        }
        self.inflate();
        true
    }

    /// Buy-and-use the consumable at shop slot `i` (`buy_from_shop` with
    /// id 'buy_and_use': no space check, the card never enters the
    /// inventory — button_callbacks.lua:2408/2431/2474). Only untargeted
    /// consumables are usable from the shop.
    pub fn buy_and_use_consumable(&mut self, i: usize) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.buy_and_use_consumable_core(i);
        self.luxury_sync();
        r
    }

    fn buy_and_use_consumable_core(&mut self, i: usize) -> bool {
        self.sync_deck_enhancements();
        assert_eq!(self.state, State::Shop);
        let Some(card) = self.shop.as_ref().unwrap().jokers.get(i) else {
            return false;
        };
        if card.cost as f64 > self.dollars - self.bankrupt_at && card.cost > 0 {
            return false;
        }
        let key = card.center_key.clone();
        if !matches!(
            center_set(&key).unwrap_or("Default"),
            "Tarot" | "Planet" | "Spectral"
        ) {
            return false;
        }
        // G.FUNCS.can_use_consumable gate: the card is NOT in
        // G.consumeables, so slot-creating cards need real space.
        if !self.can_use_consumable_now(&key, &[], false) {
            return false;
        }
        let card = self.shop.as_mut().unwrap().jokers.remove(i);
        // Money moves first (buy_from_shop pays, then use_card fires).
        if card.cost != 0 {
            self.dollars -= card.cost as f64;
        }
        // The inflation step sits in `buy_from_shop` itself, before `use_card` runs the effect.
        self.inflate();
        self.apply_consumable_use(&key, &[]);
        self.rebuild_owned_names();
        card_removed(&mut self.item_ctx, &key);
        true
    }

    /// Buy the playing card at shop slot `i` into the deck (Magic Trick /
    /// Illusion stock — button_callbacks.lua:2425-2431).
    pub fn buy_playing_card(&mut self, i: usize) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.buy_playing_card_core(i);
        self.luxury_sync();
        r
    }

    fn buy_playing_card_core(&mut self, i: usize) -> bool {
        assert_eq!(self.state, State::Shop);
        let Some(card) = self.shop.as_ref().unwrap().jokers.get(i) else {
            return false;
        };
        if card.cost as f64 > self.dollars - self.bankrupt_at && card.cost > 0 {
            return false;
        }
        let set = center_set(&card.center_key).unwrap_or("Default");
        if !(set == "Enhanced" || card.center_key == "c_base") {
            return false;
        }
        let card = self.shop.as_mut().unwrap().jokers.remove(i);
        let c = self.materialize_playing_card(&card, None);
        self.deck.emplace_front(c);
        // playing_card_joker_effects({c1}) — Hologram.
        self.dispatch_playing_card_added(1);
        card_removed(&mut self.item_ctx, &card.center_key);
        if card.cost != 0 {
            self.dollars -= card.cost as f64;
        }
        self.inflate();
        true
    }

    /// Build a `Card` from a generated playing card (front + enhancement
    /// center + edition + seal), assigning the next sort_id.
    fn materialize_playing_card(&mut self, gc: &GenCard, seal: Option<Seal>) -> Card {
        let front = gc.front_key.as_deref().expect("playing card has a front");
        let b = front.as_bytes();
        // The Card was constructed (and stamped) when the shop / pack was
        // filled; only hand-built GenCards (seq 0) get a fresh index here.
        let idx = if gc.seq != 0 {
            gc.seq
        } else {
            self.next_card_index += 1;
            self.next_card_index
        };
        #[cfg(feature = "pick_trace")]
        crate::pick_trace::note(
            "playing_card_creation_id",
            self.deck
                .cards
                .iter()
                .chain(self.hand.iter())
                .chain(self.discard_pile.iter())
                .any(|c| c.sort_id > idx),
            &[idx],
        );
        let mut c = Card::new(rank_from_letter(b[2] as char), suit_from_letter(b[0] as char));
        c.sort_id = idx;
        c.unique_val = 1.0 - idx as f64 / 1603301.0;
        c.enhancement = match gc.center_key.as_str() {
            "m_bonus" => Enhancement::Bonus,
            "m_mult" => Enhancement::Mult,
            "m_wild" => Enhancement::Wild,
            "m_glass" => Enhancement::Glass,
            "m_steel" => Enhancement::Steel,
            "m_stone" => Enhancement::Stone,
            "m_gold" => Enhancement::Gold,
            "m_lucky" => Enhancement::Lucky,
            _ => Enhancement::None,
        };
        c.edition = gc.edition.map(|e| match e {
            crate::item_gen::Edition::Foil => crate::card::Edition::Foil,
            crate::item_gen::Edition::Holo => crate::card::Edition::Holo,
            crate::item_gen::Edition::Polychrome => crate::card::Edition::Polychrome,
            crate::item_gen::Edition::Negative => crate::card::Edition::Negative,
        });
        c.seal = seal;
        c
    }

    /// A joker leaves play (sold / destroyed / eaten): the shared
    /// `Card:remove` chain — negative slot returns (card.lua:687-695),
    /// remove_from_deck effects, used_jokers unmark (card.lua:4741-4750).
    fn joker_leaves_play(&mut self, i: usize) -> Joker {
        let bean_left = self.jokers[i].extra;
        let joker = self.jokers.remove(i);
        let key = if i < self.joker_meta.len() {
            self.joker_meta.remove(i).key
        } else {
            joker.kind.key().to_string()
        };
        if joker.edition == Some(crate::card::Edition::Negative) {
            self.joker_slots -= 1;
        }
        // A debuffed joker already ran remove_from_deck(true) when it was
        // debuffed (`added_to_deck` is false: card.lua:645), so leaving play
        // takes nothing back a second time.
        if cfg!(feature = "legacy_sweep_fixes") || !joker.debuff {
            self.joker_removed_from_deck_effects(&key, bean_left);
        } else {
            crate::fix_trace("FIX:joker_debuff_effects");
        }
        self.rebuild_owned_names();
        card_removed(&mut self.item_ctx, &key);
        if !joker.debuff || cfg!(feature = "legacy_sweep_fixes") {
            // Card:remove_from_deck queued set_blind(nil, true) (card.lua:698);
            // a debuffed joker was already removed from the deck (no queue).
            self.blind_reset_refresh();
        }
        joker
    }

    /// A joker is destroyed in place (Madness slice, Ramen eaten, Popcorn /
    /// Turtle Bean / Ice Cream expiry, Gros Michel / Cavendish extinction,
    /// Ankh / Hex, Mr. Bones): `start_dissolve` → `Card:remove`.
    fn destroy_joker(&mut self, i: usize) {
        if self.joker_meta.len() == self.jokers.len() {
            self.joker_leaves_play(i);
        } else {
            // Test-injected jokers without purchase meta: plain removal
            // (pre-shop behavior).
            self.jokers.remove(i);
        }
    }

    /// Move the joker at slot `from` to slot `to` (drag-and-drop reorder).
    /// Pure array reorder — no RNG, no triggers (the real game just
    /// rearranges `G.jokers.cards`; order matters for scoring: left-to-right
    /// triggers, Blueprint's right-neighbor, Brainstorm's leftmost).
    /// Allowed in any non-terminal state, like the real game.
    pub fn move_joker(&mut self, from: usize, to: usize) -> bool {
        assert_ne!(self.state, State::GameOver);
        if from >= self.jokers.len() || to >= self.jokers.len() || from == to {
            return false;
        }
        let j = self.jokers.remove(from);
        self.jokers.insert(to, j);
        let mut perm: Vec<usize> = (0..self.jokers.len()).collect();
        let p = perm.remove(from);
        perm.insert(to, p);
        // Move the paired meta in lockstep. Gate on the full-length invariant
        // (jokers.len() == joker_meta.len()) — the same guard every other
        // joker mutation uses (add_joker_from_gencard, Ankh copy, Amber Acorn
        // shuffle). The old `joker_meta.len() > from` guard could reorder a
        // shorter meta and even panic on `insert(to)` when `to >= meta.len()`;
        // guarding on equal length keeps `to` in range and the two vectors
        // aligned. When they are NOT equal (only the pre-shop, meta-less
        // test-injection path) we leave meta untouched rather than corrupt it.
        if self.joker_meta.len() == self.jokers.len() {
            let m = self.joker_meta.remove(from);
            self.joker_meta.insert(to, m);
        }
        debug_assert!(
            self.joker_meta.len() == self.jokers.len() || self.joker_meta.is_empty(),
            "move_joker desynced jokers ({}) and joker_meta ({})",
            self.jokers.len(),
            self.joker_meta.len()
        );
        // The joker area re-sorts pinned jokers to the left whatever was dropped where
        // (cardarea.lua:528): a drop that the sort undoes is no move at all.
        if let Some(p) = self.repin() {
            let net: Vec<usize> = p.iter().map(|&k| perm[k]).collect();
            return net.iter().enumerate().any(|(k, &i)| k != i);
        }
        true
    }

    /// The joker area's pinned sort (`CardArea:align_cards`, cardarea.lua:528, run on every
    /// `emplace` and every frame): pinned jokers go to the left, newest (largest `sort_id`)
    /// first, everything else keeps its relative order. Keeps `joker_meta` in lockstep. Returns
    /// the permutation it applied (`p[k]` = slot the joker now at `k` came from), `None` when the
    /// order was already right (always, on a board without a pinned joker).
    pub fn repin(&mut self) -> Option<Vec<usize>> {
        if !self.jokers.iter().any(|j| j.pinned) {
            return None;
        }
        let mut idx: Vec<usize> = (0..self.jokers.len()).collect();
        idx.sort_by(|&a, &b| {
            let (ja, jb) = (&self.jokers[a], &self.jokers[b]);
            match (ja.pinned, jb.pinned) {
                (true, true) => jb.sort_id.cmp(&ja.sort_id).then(a.cmp(&b)),
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (false, false) => a.cmp(&b),
            }
        });
        if idx.iter().enumerate().all(|(k, &i)| k == i) {
            return None;
        }
        let jokers = std::mem::take(&mut self.jokers);
        self.jokers = idx.iter().map(|&i| jokers[i].clone()).collect();
        if self.joker_meta.len() == jokers.len() {
            let meta = std::mem::take(&mut self.joker_meta);
            self.joker_meta = idx.iter().map(|&i| meta[i].clone()).collect();
        }
        Some(idx)
    }

    /// Number of pinned jokers (they occupy the leftmost slots).
    pub fn pinned_count(&self) -> usize {
        self.jokers.iter().filter(|j| j.pinned).count()
    }

    pub fn sell_joker(&mut self, i: usize) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.sell_joker_core(i);
        self.luxury_sync();
        r
    }

    fn sell_joker_core(&mut self, i: usize) -> bool {
        assert_ne!(self.state, State::GameOver);
        if i >= self.jokers.len() || i >= self.joker_meta.len() {
            return false;
        }
        if self.jokers[i].eternal {
            return false;
        }
        // self:calculate_joker{selling_self = true} — card.lua:1599 (the
        // sold card may be a Blueprint copying a neighbor's branch).
        {
            let g = self.joker_globals(&[]);
            let eff = jokers::calculate_joker_at(
                &mut self.jokers,
                i,
                &JokerContext::SellingSelf,
                &g,
                &mut self.rng,
            );
            if let Some(e) = eff {
                self.apply_flow_effect(&e);
                if e.invisible_duplicate {
                    // Invisible Joker (card.lua:2371-2393): the sold joker is
                    // still in G.jokers, so the room check counts it; the
                    // duplicate is a copy of a random OTHER joker.
                    self.invisible_duplicate(i);
                }
            }
        }
        // ease_dollars(self.sell_cost) — card.lua:1608.
        self.dollars += self.joker_sell_value(i);
        // Verdant Leaf disable-on-joker-sell (card.lua:1616-1621).
        let verdant = matches!(
            self.blind.as_ref().and_then(|bl| bl.boss.as_ref()),
            Some(b) if b.name == "Verdant Leaf"
        );
        if verdant {
            self.disable_boss();
        }
        // {selling_card = true} on every OTHER joker — the sold card is
        // still in G.jokers at dispatch time (button_callbacks.lua:2321).
        self.dispatch_selling_card(Some(i));
        self.joker_leaves_play(i);
        true
    }

    /// Invisible Joker's duplication (card.lua:2371-2393): pick a random
    /// OTHER joker via the `invisible` stream and `copy_card` it. A negative
    /// source is copied WITHOUT its edition (`strip_edition`,
    /// card.lua:2383) — no slot growth; any other edition is preserved. The
    /// copy's `invis_rounds` resets to 0. Called while `sold` is still in
    /// G.jokers, so the room check counts it.
    /// `copy_card` (common_events.lua:2156) builds the copy with
    /// `new_card:set_ability(center)` BEFORE overwriting the ability with the
    /// source's, so the copy runs the center's creation draws once and throws
    /// them away: a To Do List draws its poker hand from the `to_do` stream
    /// (card.lua:311-321). The copy keeps the source's pick, but the stream
    /// has advanced.
    fn copy_card_set_ability_draws(&mut self, key: &str) {
        if key == "j_todo_list" && !cfg!(feature = "legacy_sweep_fixes") {
            let n = self.levels.visible_hands_pairs_order().len() as i64;
            self.rng.randint("to_do", 1, n);
            crate::fix_trace("FIX:copy_card_to_do_draw");
        }
    }

    fn invisible_duplicate(&mut self, sold: usize) {
        let mut pool: Vec<usize> = (0..self.jokers.len()).filter(|&x| x != sold).collect();
        if pool.is_empty() {
            return;
        }
        // pseudorandom_element(jokers) sorts by sort_id (creation order).
        creation_sorted("invisible", &mut pool, |s| self.jokers[s].sort_id);
        // `#G.jokers.cards <= G.jokers.config.card_limit` (card.lua:2380).
        if self.jokers.len() as i64 > self.joker_slots {
            return;
        }
        let k = self.rng.randint("invisible", 1, pool.len() as i64) as usize - 1;
        let src = pool[k];
        let mut copy = self.jokers[src].clone();
        let mut meta = self
            .joker_meta
            .get(src)
            .cloned()
            .unwrap_or(JokerMeta {
                key: self.jokers[src].kind.key().to_string(),
                base_cost: center_cost(self.jokers[src].kind.key()),
                edition: None,
                extra_value: 0.0,
                placeholder: false,
            });
        // strip_edition on a negative source (card.lua:2383).
        if copy.edition == Some(crate::card::Edition::Negative) {
            copy.edition = None;
            meta.edition = None;
        }
        copy.invis_rounds = 0;
        // copy_card constructs a new Card: fresh sort_id.
        copy.sort_id = self.item_ctx.next_seq();
        let key = meta.key.clone();
        self.copy_card_set_ability_draws(&key);
        self.jokers.push(copy);
        self.joker_meta.push(meta);
        let bean = self.jokers.last().map_or(0.0, |j| j.extra);
        // `copy_card` copies `pinned` (common_events.lua:2179): the copy of a pinned joker
        // is pinned too and the area sorts it to the front.
        self.repin();
        self.joker_added_to_deck_effects(&key, bean);
        self.blind_reset_refresh();
    }

    /// The `{selling_card = true, card}` loop (button_callbacks.lua:2321)
    /// skipping the sold slot (`G.jokers.cards[i] ~= card`).
    fn dispatch_selling_card(&mut self, sold: Option<usize>) {
        for j in 0..self.jokers.len() {
            if Some(j) == sold {
                continue;
            }
            let g = self.joker_globals(&[]);
            jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::SellingCard,
                &g,
                &mut self.rng,
            );
        }
    }

    /// Shared flow-effect application (tags / consumable creation).
    fn apply_flow_effect(&mut self, e: &JokerEffect) {
        if e.add_double_tag {
            // Diet Cola (card.lua:2361-2370).
            self.add_tag(Tag {
                key: "tag_double".to_string(),
                triggered: false,
                orbital_hand: None,
            });
        }
        if let Some(cc) = e.create_consumable {
            self.create_joker_consumable(cc);
        }
        if e.disable_boss {
            // Luchador on sale (card.lua:2355-2359) — no-op unless a live,
            // still-enabled boss blind is set.
            self.disable_boss();
        }
    }

    /// Sell the consumable at inventory slot `i` (`Card:sell_card` — same
    /// flow as jokers; `{selling_card}` fires on every joker, Campfire
    /// counts consumable sales too).
    pub fn sell_consumable(&mut self, i: usize) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.sell_consumable_core(i);
        self.luxury_sync();
        r
    }

    fn sell_consumable_core(&mut self, i: usize) -> bool {
        assert_ne!(self.state, State::GameOver);
        if i >= self.consumables.len() {
            return false;
        }
        self.dollars += self.consumable_sell_value(i);
        self.dispatch_selling_card(None);
        let item = self.consumables.remove(i);
        if item.negative {
            self.consumable_slots -= 1;
        }
        self.rebuild_owned_names();
        card_removed(&mut self.item_ctx, &item.key);
        self.blind_reset_refresh(); // Card:remove_from_deck (card.lua:698)
        true
    }

    /// `sell_cost = max(1, floor(cost/2)) + extra_value` for an owned
    /// consumable (card.lua:369-385).
    pub fn consumable_sell_value(&self, i: usize) -> f64 {
        let Some(c) = self.consumables.get(i) else { return 0.0 };
        let edition = c.negative.then_some(crate::item_gen::Edition::Negative);
        let mut cost = card_cost(&self.item_ctx, center_cost(&c.key), edition);
        // `set_cost`: with an Astronomer every Planet costs 0 (card.lua:380), so it sells for 1.
        if !cfg!(feature = "legacy_astronomer_shop")
            && self.astronomer_owned()
            && center_set(&c.key) == Some("Planet")
        {
            if cost != 0 {
                crate::fix_trace("FIX:astronomer_shop");
            }
            cost = 0;
        }
        (cost as f64 / 2.0).floor().max(1.0) + c.extra_value
    }

    /// Buy/redeem the shop voucher: `G.FUNCS.use_card` → `Card:redeem`
    /// (button_callbacks.lua:2248-2252, card.lua:1813-1878) →
    /// `Card:apply_to_run` (card.lua:1880-1971).
    ///
    /// Joker hook NOT dispatched (wiring pass): `{buying_card = true, card}`
    /// on every joker after apply_to_run (card.lua:1855-1857) — the branch
    /// is empty in vanilla card.lua:2352.
    pub fn buy_voucher(&mut self) -> bool {
        self.buy_voucher_at(0)
    }

    /// Redeem the `i`-th card of `G.shop_vouchers` (0 = the front card the
    /// env's single voucher row shows; later ones are Voucher-Tag cards).
    pub fn buy_voucher_at(&mut self, i: usize) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.buy_voucher_at_core(i);
        self.luxury_sync();
        r
    }

    fn buy_voucher_at_core(&mut self, i: usize) -> bool {
        self.sync_deck_enhancements();
        assert_eq!(self.state, State::Shop);
        let shop = self.shop.as_mut().unwrap();
        let mut all: Vec<GenCard> = shop.voucher.take().into_iter().collect();
        all.append(&mut shop.extra_vouchers);
        let Some(v) = all.get(i).cloned() else {
            shop.voucher = all.first().cloned();
            shop.extra_vouchers = all.into_iter().skip(1).collect();
            return false;
        };
        // G.FUNCS.can_redeem (button_callbacks.lua:96-104): no free-card
        // exemption for vouchers.
        let afford = v.cost as f64 <= self.dollars - self.bankrupt_at;
        if afford {
            all.remove(i);
        }
        let shop = self.shop.as_mut().unwrap();
        let mut it = all.into_iter();
        shop.voucher = it.next();
        shop.extra_vouchers = it.collect();
        if !afford {
            return false;
        }
        // Card:redeem source order: used_vouchers (card.lua:1822),
        // ease_dollars(-cost) (:1845), current_round.voucher = nil (:1850),
        // apply_to_run (:1852).
        self.item_ctx.used_vouchers.insert(v.center_key.clone());
        self.dollars -= v.cost as f64;
        self.voucher = String::new();
        self.item_ctx.shop_voucher_cards.retain(|k| k != &v.center_key);
        self.apply_voucher(&v.center_key);
        // `Card:redeem` ends with the inflation step (card.lua:1858-1865), after `apply_to_run`.
        self.inflate();
        // The redeemed card dissolves → Card:remove bookkeeping.
        card_removed(&mut self.item_ctx, &v.center_key);
        true
    }

    /// TEST SUPPORT: redeem voucher `key` the way a challenge kit does (game.lua:2089-2100):
    /// `used_vouchers` and `Card.apply_to_run(nil, center)`; no price, no shop card, no
    /// inflation step (the oracle's `voucher:KEY` token).
    pub fn debug_redeem_voucher(&mut self, key: &str) {
        self.item_ctx.used_vouchers.insert(key.to_string());
        self.apply_voucher(key);
    }

    /// `Card:apply_to_run` — card.lua:1880-1971 (config extras from
    /// game.lua:592-624).
    ///
    /// Implemented: Overstock (Plus), Tarot/Planet Merchant + Tycoon,
    /// Hone / Glow Up, Magic Trick / Illusion, Clearance Sale / Liquidation,
    /// Reroll Surplus / Glut, Seed Money / Money Tree, Grabber / Nacho Tong,
    /// Paint Brush / Palette, Wasteful / Recyclomancy, Blank, Antimatter,
    /// Hieroglyph / Petroglyph.
    /// Effects that live at their use sites rather than here (`used_vouchers`
    /// is what they read): Telescope / Observatory / Omen Globe (pack contents,
    /// Observatory also scoring), Crystal Ball (consumable slot), Director's Cut /
    /// Retcon (`can_reroll_boss` / `reroll_boss`).
    fn apply_voucher(&mut self, key: &str) {
        match key {
            "v_overstock_norm" | "v_overstock_plus" => {
                // change_shop_size(1) — common_events.lua:1097-1118: raises
                // joker_max and fills EVERY open slot immediately while the
                // shop is up (including slots emptied by purchases).
                self.item_ctx.shop_joker_max += 1;
                if let Some(mut shop) = self.shop.take() {
                    // create_card_for_shop (tag hooks live) for each open slot.
                    let missing = self.item_ctx.shop_joker_max.saturating_sub(shop.jokers.len());
                    let new = self.create_shop_cards(missing);
                    shop.jokers.extend(new);
                    self.tags.retain(|t| !t.triggered);
                    self.shop = Some(shop);
                }
            }
            // tarot_rate = 4 * extra (extra = 9.6/4 and 32/4).
            "v_tarot_merchant" => self.item_ctx.tarot_rate = 9.6,
            "v_tarot_tycoon" => self.item_ctx.tarot_rate = 32.0,
            "v_planet_merchant" => self.item_ctx.planet_rate = 9.6,
            "v_planet_tycoon" => self.item_ctx.planet_rate = 32.0,
            "v_hone" => self.item_ctx.edition_rate = 2.0,
            "v_glow_up" => self.item_ctx.edition_rate = 4.0,
            "v_magic_trick" | "v_illusion" => self.item_ctx.playing_card_rate = 4.0,
            "v_clearance_sale" => {
                self.item_ctx.discount_percent = 25.0;
                self.recalc_shop_costs(); // set_cost sweep, card.lua:1920-1922
            }
            "v_liquidation" => {
                self.item_ctx.discount_percent = 50.0;
                self.recalc_shop_costs();
            }
            "v_reroll_surplus" | "v_reroll_glut" => {
                // card.lua:1925-1930, extra = 2.
                self.round_resets_reroll_cost -= 2.0;
                self.reroll_cost = (self.reroll_cost - 2.0).max(0.0);
            }
            "v_seed_money" => self.interest_cap = 50.0,
            "v_money_tree" => self.interest_cap = 100.0,
            "v_grabber" | "v_nacho_tong" => {
                // card.lua:1936-1939, extra = 1 (ease_hands_played is
                // immediate: the current counter moves too).
                self.round_resets_hands += 1;
                self.hands_left += 1;
            }
            "v_paint_brush" | "v_palette" => self.add_hand_size(1), // change_size(1)
            "v_wasteful" | "v_recyclomancy" => {
                // card.lua:1943-1946, extra = 1.
                self.round_resets_discards += 1;
                self.discards_left += 1;
            }
            "v_antimatter" => self.joker_slots += 1, // card.lua:1950-1956
            // card.lua:1932-1935, extra = 1 consumable slot.
            "v_crystal_ball" => self.consumable_slots += 1,
            "v_hieroglyph" | "v_petroglyph" => {
                // card.lua:1957-1970, extra = 1. ease_ante(-1);
                // round_resets.blind_ante tracks ante 1:1 (initialized equal
                // and always decremented together), so the single ante field
                // covers both.
                self.ante -= 1;
                self.item_ctx.ante = self.ante as i64;
                if key == "v_hieroglyph" {
                    self.round_resets_hands = self.round_resets_hands.saturating_sub(1);
                    self.hands_left = self.hands_left.saturating_sub(1);
                } else {
                    self.round_resets_discards = self.round_resets_discards.saturating_sub(1);
                    // ease_discard(-1) clamps at zero.
                    self.discards_left = self.discards_left.saturating_sub(1);
                }
            }
            // "v_blank" has no run effect (unlock stat only, card.lua:1947).
            _ => {}
        }
    }

    /// `G.FUNCS.reroll_shop` — button_callbacks.lua:2855-2910.
    ///
    /// Joker hook NOT dispatched (wiring pass): `{reroll_shop = true}` on
    /// every joker after the refill (button_callbacks.lua:2900-2902) —
    /// Flash Card +2 mult (card.lua:2403-2411).
    pub fn reroll(&mut self) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.reroll_core();
        self.luxury_sync();
        r
    }

    fn reroll_core(&mut self) -> bool {
        self.sync_deck_enhancements();
        assert_eq!(self.state, State::Shop);
        // G.FUNCS.can_reroll (button_callbacks.lua:2077).
        if (self.dollars - self.bankrupt_at) - self.reroll_cost < 0.0 && self.reroll_cost != 0.0
        {
            return false;
        }
        if self.reroll_cost > 0.0 {
            self.dollars -= self.reroll_cost; // ease_dollars, :2862
        }
        let final_free = self.free_rerolls > 0;
        self.free_rerolls = (self.free_rerolls - 1).max(0);
        self.calculate_reroll_cost(final_free);
        let mut shop = self.shop.take().unwrap();
        self.reroll_shop_cards(&mut shop);
        self.shop = Some(shop);
        // set_cost ran inside card creation; only the Astronomer zero needs
        // a post-pass.
        if self.astronomer_owned() {
            self.recalc_shop_costs();
        }
        // {reroll_shop = true} on every joker (button_callbacks.lua
        // :2900-2902) — Flash Card +2 mult (card.lua:2403-2411).
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::RerollShop,
                &g,
                &mut self.rng,
            );
        }
        true
    }

    /// Buy and OPEN booster pack `i` — `G.FUNCS.use_card` → `Card:open`
    /// (card.lua:1681-1812): pay the cost, fire `{open_booster}` on every
    /// joker (Hallucination), generate the contents (per-kind create_card
    /// streams: 'ar1'/'ar2', 'pl1', 'spe', 'stdset'/'sta'/
    /// 'standard_edition'/'stdseal'/'stdsealtype', 'buf'), deal the hand
    /// for Arcana/Spectral packs, and enter `State::PackOpen`.
    pub fn buy_pack(&mut self, i: usize) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.buy_pack_core(i);
        self.luxury_sync();
        r
    }

    fn buy_pack_core(&mut self, i: usize) -> bool {
        self.sync_deck_enhancements();
        assert_eq!(self.state, State::Shop);
        let Some(p) = self.shop.as_ref().unwrap().boosters.get(i) else {
            return false;
        };
        // G.FUNCS.can_open (button_callbacks.lua:111-119).
        if p.cost > 0 && p.cost as f64 > self.dollars - self.bankrupt_at {
            return false;
        }
        let p = self.shop.as_mut().unwrap().boosters.remove(i);
        if p.cost > 0 {
            self.dollars -= p.cost as f64;
        }
        self.open_pack(&p.center_key);
        true
    }

    /// The `{open_booster = true, card}` joker pass (card.lua:1796-1798):
    /// Hallucination's `halu`..ante roll and its Tarot (`hal` stream).
    fn open_booster_pass(&mut self) {
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            let eff = jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::OpenBooster,
                &g,
                &mut self.rng,
            );
            if let Some(e) = eff {
                self.apply_flow_effect(&e);
            }
        }
    }

    /// `Card:open` minus the purchase (shared by shop packs; tag packs are
    /// deferred). The pack's cards are created first; the `{open_booster}`
    /// joker pass (Hallucination's Tarot) follows: the oracle creates the
    /// pack's `ar1` / `pl1` / ... cards and THEN `hal`, at every frame length
    /// and game speed tried (1/60, 1/10; GAMESPEED 1, 4, 1000), so the Tarot
    /// is rolled from a pool that already excludes the pack's cards (found by
    /// the joker-branch sweep; the earlier comment here claimed the opposite).
    fn open_pack(&mut self, key: &str) {
        let (kind, size, choose) = pack_config(key);
        // Legacy (pre-sweep) order: the joker pass before the contents.
        if cfg!(feature = "legacy_sweep_fixes") {
            self.open_booster_pass();
        }
        // Contents (card.lua:1727-1783), in creation order.
        let mut cards: Vec<PackItem> = Vec::new();
        for i in 0..size {
            let item = match kind {
                "Arcana" => {
                    // v_omen_globe: 20% spectral ('omen_globe' stream).
                    let ctype = if self.item_ctx.used_vouchers.contains("v_omen_globe")
                        && self.rng.random("omen_globe") > 0.8
                    {
                        ("Spectral", "ar2")
                    } else {
                        ("Tarot", "ar1")
                    };
                    let args = CreateCardArgs {
                        soulable: true,
                        key_append: ctype.1,
                        ..Default::default()
                    };
                    let gc = create_card(
                        &mut self.rng,
                        &mut self.item_ctx,
                        ctype.0,
                        Area::PackCards,
                        &args,
                    );
                    PackItem { card: gc, seal: None }
                }
                "Celestial" => {
                    // v_telescope: the first card is the most-played
                    // visible hand's planet (card.lua:1737-1751; handlist
                    // order == HAND_TYPES order, strict `>` keeps the
                    // first max; no hand played → random).
                    let mut forced: Option<&'static str> = None;
                    if self.item_ctx.used_vouchers.contains("v_telescope") && i == 0 {
                        let mut best: Option<HandType> = None;
                        let mut tally = 0u32;
                        for &h in crate::hand_eval::HAND_TYPES.iter() {
                            let hl = self.levels.get(h);
                            if hl.visible && hl.played > tally {
                                best = Some(h);
                                tally = hl.played;
                            }
                        }
                        if let Some(h) = best {
                            forced = crate::content::PLANETS
                                .iter()
                                .find(|c| {
                                    c.config_json.contains(&format!(
                                        "\"hand_type\":\"{}\"",
                                        h.name()
                                    ))
                                })
                                .map(|c| c.key);
                        }
                    }
                    let args = CreateCardArgs {
                        soulable: true,
                        forced_key: forced,
                        key_append: "pl1",
                        ..Default::default()
                    };
                    let gc = create_card(
                        &mut self.rng,
                        &mut self.item_ctx,
                        "Planet",
                        Area::PackCards,
                        &args,
                    );
                    PackItem { card: gc, seal: None }
                }
                "Spectral" => {
                    let args = CreateCardArgs {
                        soulable: true,
                        key_append: "spe",
                        ..Default::default()
                    };
                    let gc = create_card(
                        &mut self.rng,
                        &mut self.item_ctx,
                        "Spectral",
                        Area::PackCards,
                        &args,
                    );
                    PackItem { card: gc, seal: None }
                }
                "Standard" => {
                    // card.lua:1759-1772: 'stdset' picks Enhanced (40%),
                    // then 'standard_edition' (mod 2, no negative), then
                    // 'stdseal' (20%) + 'stdsealtype'.
                    let ctype = if self.rng.random(&format!("stdset{}", self.ante)) > 0.6 {
                        "Enhanced"
                    } else {
                        "Base"
                    };
                    let args = CreateCardArgs {
                        soulable: true,
                        key_append: "sta",
                        ..Default::default()
                    };
                    let mut gc = create_card(
                        &mut self.rng,
                        &mut self.item_ctx,
                        ctype,
                        Area::PackCards,
                        &args,
                    );
                    gc.edition = poll_edition(
                        &mut self.rng,
                        &self.item_ctx,
                        &format!("standard_edition{}", self.ante),
                        2.0,
                        true,
                        false,
                    );
                    let mut seal = None;
                    if self.rng.random(&format!("stdseal{}", self.ante)) > 1.0 - 0.02 * 10.0 {
                        let t = self.rng.random(&format!("stdsealtype{}", self.ante));
                        seal = Some(if t > 0.75 {
                            Seal::Red
                        } else if t > 0.5 {
                            Seal::Blue
                        } else if t > 0.25 {
                            Seal::Gold
                        } else {
                            Seal::Purple
                        });
                    }
                    let mut gc = gc;
                    stamp_playing_card(&mut self.next_card_index, &mut gc);
                    PackItem { card: gc, seal }
                }
                _ => {
                    // Buffoon: Jokers with the pack sticker ('packetper')
                    // and edition ('edibuf') streams.
                    let args = CreateCardArgs {
                        soulable: true,
                        key_append: "buf",
                        ..Default::default()
                    };
                    let gc = create_card(
                        &mut self.rng,
                        &mut self.item_ctx,
                        "Joker",
                        Area::PackCards,
                        &args,
                    );
                    PackItem { card: gc, seal: None }
                }
            };
            cards.push(item);
        }
        if !cfg!(feature = "legacy_sweep_fixes") {
            // Attribution only: the reorder matters when a joker answers
            // `open_booster` (Hallucination), i.e. when the pass can create a card.
            if self.jokers.iter().any(|j| j.kind.key() == "j_hallucination") {
                crate::fix_trace("FIX:hallucination_order");
            }
            self.open_booster_pass();
        }
        // Challenge Inflation: the step closes the pack-creation event of `Card:open`
        // (card.lua:1800-1807), after the contents and the `open_booster` jokers. It covers
        // packs the player bought and packs a tag opened (Charm / Meteor / Ethereal / Standard /
        // Buffoon Tag: `use_card` -> `open`); the pack's own price was paid before.
        self.inflate();
        // Arcana/Spectral packs deal the hand (game.lua:3375/3428 →
        // draw_from_deck_to_hand) so hand-targeting consumables work.
        let hand_dealt = matches!(kind, "Arcana" | "Spectral") && self.blind.is_none();
        if hand_dealt {
            // Luxury Tax: the pack's price is paid by now (see `luxury_sync`).
            self.luxury_sync();
            // draw_from_deck_to_hand in a Tarot / Spectral pack state: no GAME_OVER test
            // (state_events.lua:356), `min(#deck, card_limit - #hand)`, nothing for a
            // limit of zero (a negative space draws nothing).
            let space = self.hand_limit().saturating_sub(self.hand.len()).min(self.deck.cards.len());
            for _ in 0..space {
                let mut c = self.deck.draw().expect("deck non-empty");
                c.face_down = false;
                self.flipped_cards_roll(&mut c);
                self.hand.push(c);
                sort_hand_desc(&mut self.hand);
            }
        }
        self.pack = Some(PackState {
            key: key.to_string(),
            kind,
            choices_left: choose,
            cards,
            hand_dealt,
            interrupt: self.state,
        });
        // The opened pack dissolves → Card:remove bookkeeping.
        card_removed(&mut self.item_ctx, key);
        self.state = State::PackOpen;
    }

    /// Pick pack card `i` (`G.FUNCS.use_card` on a pack card): consumables
    /// are used immediately (`targets` = hand positions for the targeted
    /// tarots), Buffoon jokers join `G.jokers`, Standard playing cards join
    /// the deck. Returns false (no state change) when the pick is illegal.
    pub fn pack_pick(&mut self, i: usize, targets: Vec<usize>) -> bool {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.pack_pick_core(i, targets);
        self.luxury_sync();
        r
    }

    fn pack_pick_core(&mut self, i: usize, targets: Vec<usize>) -> bool {
        assert_eq!(self.state, State::PackOpen);
        let Some(pack) = self.pack.as_ref() else { return false };
        let Some(item) = pack.cards.get(i) else { return false };
        let key = item.card.center_key.clone();
        match center_set(&key).unwrap_or("Default") {
            "Tarot" | "Planet" | "Spectral" => {
                if !self.can_use_consumable_now(&key, &targets, false) {
                    return false;
                }
                self.pack.as_mut().unwrap().cards.remove(i);
                self.apply_consumable_use(&key, &targets);
                self.rebuild_owned_names();
                card_removed(&mut self.item_ctx, &key);
            }
            "Joker" => {
                let negative = item.card.edition == Some(crate::item_gen::Edition::Negative);
                if self.jokers.len() as i64 >= self.joker_slots + i64::from(negative) {
                    return false;
                }
                let item = self.pack.as_mut().unwrap().cards.remove(i);
                self.add_joker_from_gencard(&item.card);
            }
            _ => {
                // Standard playing card → the deck (use_card
                // Enhanced/Default arm, button_callbacks.lua:2220-2229).
                let item = self.pack.as_mut().unwrap().cards.remove(i);
                let c = self.materialize_playing_card(&item.card, item.seal);
                self.deck.emplace_front(c);
                self.dispatch_playing_card_added(1);
            }
        }
        let pack = self.pack.as_mut().unwrap();
        pack.choices_left -= 1;
        if pack.choices_left == 0 || pack.cards.is_empty() {
            self.finish_pack();
        }
        true
    }

    /// `G.FUNCS.can_skip_booster` (button_callbacks.lua:2131-2136): a Celestial / Standard /
    /// Buffoon pack can always be skipped; a Tarot / Spectral pack only while the dealt hand
    /// is non-empty OR the hand size is zero or less (nothing is dealt then, so the player
    /// would otherwise be stuck with an empty hand). A nonzero limit with an empty hand
    /// (an empty deck) really cannot be skipped in the game.
    pub fn can_skip_pack(&self) -> bool {
        match &self.pack {
            Some(p) if !p.cards.is_empty() => {
                !matches!(p.kind, "Arcana" | "Spectral")
                    || !self.hand.is_empty()
                    || self.hand_limit() == 0
            }
            _ => false,
        }
    }

    /// `G.FUNCS.skip_booster` (button_callbacks.lua:2558-2562): the
    /// `{skipping_booster}` joker pass (Red Card) then pack teardown.
    pub fn pack_skip(&mut self) {
        // Challenge Luxury Tax: the hand size follows the money (see `luxury_sync`).
        self.luxury_sync();
        let r = self.pack_skip_core();
        self.luxury_sync();
        r
    }

    fn pack_skip_core(&mut self) {
        assert_eq!(self.state, State::PackOpen);
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::SkippingBooster,
                &g,
                &mut self.rng,
            );
        }
        self.finish_pack();
    }

    /// `G.FUNCS.end_consumeable` (button_callbacks.lua:2564-2620): unpicked
    /// cards dissolve (Card:remove bookkeeping), the dealt hand returns to
    /// the deck (draw_from_hand_to_deck), back to the shop.
    fn finish_pack(&mut self) {
        let pack = self.pack.take().expect("finish_pack with a pack open");
        for item in pack.cards.iter().rev() {
            card_removed(&mut self.item_ctx, &item.card.center_key);
        }
        if pack.hand_dealt {
            // draw_from_hand_to_deck (state_events.lua:1121-1126) issues one
            // draw_card(G.hand, G.deck) per card; CardArea:remove_card pops
            // the FRONT for non-deck areas (cardarea.lua:76-79 — only
            // deck/discard pop the end), and each card is emplaced at the
            // deck FRONT. Net: the dealt hand lands at the deck front in
            // REVERSED hand order. (Certified live v2: SKP00067 arcana
            // packs; the previous pop-from-hand-end drain preserved hand
            // order and diverged.)
            for c in std::mem::take(&mut self.hand) {
                self.deck.emplace_front(c);
            }
        }
        // G.STATE = G.GAME.PACK_INTERRUPT (button_callbacks.lua:2596-2598),
        // then the 'new_blind_choice' tag pass runs again (:2617-2619): the
        // next free-pack / Boss tag of a multi-tag skip fires now.
        self.state = pack.interrupt;
        if pack.interrupt == State::BlindSelect {
            self.apply_new_blind_choice_tags();
        }
    }

    // ---------------------------------------------------------------------
    // Consumable use (G.FUNCS.use_card → Card:use_consumeable).
    // ---------------------------------------------------------------------

    /// Use the consumable at inventory slot `idx` on the hand positions in
    /// `targets` (click order). Legal in any non-GameOver state, with the
    /// hand-targeting cards gated to SELECTING_HAND / open Arcana-Spectral-
    /// Celestial packs like `Card:can_use_consumeable` (card.lua:1523-1583).
    pub fn use_consumable(&mut self, idx: usize, targets: Vec<usize>) -> bool {
        self.luxury_sync();
        self.in_consumable_use = true;
        let r = self.use_consumable_inner(idx, targets);
        // Luxury Tax: Hermit / Temperance pay while the game sits in PLAY_TAROT, where a growth draws nothing.
        self.luxury_sync();
        self.in_consumable_use = false;
        r
    }

    fn use_consumable_inner(&mut self, idx: usize, targets: Vec<usize>) -> bool {
        self.sync_deck_enhancements();
        assert_ne!(self.state, State::GameOver);
        let Some(item) = self.consumables.get(idx) else { return false };
        let key = item.key.clone();
        if !self.can_use_consumable_now(&key, &targets, true) {
            return false;
        }
        // use_card removes the card from its area BEFORE the effect.
        let item = self.consumables.remove(idx);
        if item.negative {
            self.consumable_slots -= 1;
        }
        self.apply_consumable_use(&key, &targets);
        self.rebuild_owned_names();
        card_removed(&mut self.item_ctx, &key);
        self.blind_reset_refresh(); // Card:remove_from_deck of the used card (card.lua:698)
        self.redraw_empty_hand();
        self.end_round_if_hand_exhausted();
        true
    }

    /// `Game:update` (game.lua:2544-2547): a SELECTING_HAND with an empty hand and cards in the
    /// deck goes back to DRAW_TO_HAND (a consumable that empties the hand, e.g. The Hanged Man
    /// on a hand of two, or Immolate on five): the draw refills the hand, or ends the run at a
    /// hand size of zero or less (state_events.lua:356); a first hand of the round fires
    /// `first_hand_drawn` again (game.lua:3226-3231) and `Blind:drawn_to_hand` follows.
    fn redraw_empty_hand(&mut self) {
        if crate::FIX_HAND_SIZE
            && self.state == State::SelectingHand
            && self.hand.is_empty()
            && !self.deck.cards.is_empty()
        {
            if self.refill_hand() {
                return;
            }
            if self.hands_played_this_round == 0 && self.discards_used == 0 {
                self.dispatch_first_hand_drawn();
            }
            self.drawn_to_hand();
        }
    }

    /// `Card:can_use_consumeable` + `Card:check_use` for a consumable in
    /// the inventory (`in_area`) or an external card (shop buy-and-use /
    /// pack pick).
    fn can_use_consumable_now(&self, key: &str, targets: &[usize], in_area: bool) -> bool {
        if targets.iter().any(|&t| t >= self.hand.len()) {
            return false;
        }
        let in_hand_select = self.state == State::SelectingHand
            || (self.state == State::PackOpen
                && matches!(
                    self.pack.as_ref().map(|p| p.kind),
                    Some("Arcana") | Some("Spectral") | Some("Celestial")
                ));
        let cus = CanUseState {
            highlighted: targets.len(),
            first_highlighted_has_edition: targets
                .first()
                .map(|&t| self.hand[t].edition.is_some())
                .unwrap_or(false),
            hand_cards: self.hand.len(),
            joker_count: self.jokers.len(),
            editionless_jokers: self.jokers.iter().filter(|j| j.edition.is_none()).count(),
            joker_slots: self.joker_slots,
            consumable_slots_free: in_area || self.consumables.len() < self.consumable_slots,
            last_tarot_planet: self.last_tarot_planet.clone(),
            in_hand_select_state: in_hand_select,
        };
        consumables::can_use(key, &cus)
            && !consumables::check_use_blocked(key, self.jokers.len(), self.joker_slots)
    }

    /// The effect core shared by inventory use, buy-and-use and pack picks:
    /// build the env over live state, apply the outcome, fire
    /// `{using_consumeable}`, and record usage (set_consumeable_usage).
    fn apply_consumable_use(&mut self, key: &str, targets: &[usize]) {
        // Glass Cards among the highlighted targets (Glass Joker's Hanged
        // Man branch counts them at dispatch time, card.lua:2709-2721).
        let hanged_glass = if key == "c_hanged_man" {
            targets
                .iter()
                .filter(|&&t| self.hand[t].enhancement == Enhancement::Glass)
                .count()
        } else {
            0
        };
        // Test-built jokers carry sort_id 0: give them fresh ids in slot order
        // (the old slot-order behavior) so snapshot ids are unique keys.
        for i in 0..self.jokers.len() {
            if self.jokers[i].sort_id == 0 {
                self.jokers[i].sort_id = self.item_ctx.next_seq();
            }
        }
        let n = self.jokers.len();
        let joker_snaps: Vec<JokerSnap> = (0..n)
            .map(|i| JokerSnap {
                key: self
                    .joker_meta
                    .get(i)
                    .map(|m| m.key.clone())
                    .unwrap_or_else(|| self.jokers[i].kind.key().to_string()),
                // Creation order (Card.sort_id): pseudorandom_element sorts
                // Ankh / Wheel / Ectoplasm / Hex candidates by it.
                sort_id: pick_key(self.jokers[i].sort_id, i),
                edition: self.joker_meta.get(i).and_then(|m| m.edition),
                eternal: self.jokers[i].eternal,
            })
            .collect();
        let joker_sell_total: f64 = (0..self.joker_meta.len().min(n))
            .map(|i| self.joker_sell_value(i))
            .sum();
        // Slots measured AFTER the used card left its area.
        let slots_free = self.consumable_slots.saturating_sub(self.consumables.len());
        // The cards a remove_card consumable may destroy, as they were at
        // dispatch time (`remove_playing_cards` reads `is_face()` of the
        // still-existing cards, card.lua:1368-1371 / :2673).
        let hand_before: Vec<Card> = if matches!(
            key,
            "c_hanged_man" | "c_familiar" | "c_grim" | "c_incantation" | "c_immolate"
        ) {
            self.hand.clone()
        } else {
            Vec::new()
        };
        let mut hand = std::mem::take(&mut self.hand);
        let mut env = ConsumableEnv {
            rng: &mut self.rng,
            ctx: &mut self.item_ctx,
            hand: &mut hand,
            levels: &mut self.levels,
            jokers: &joker_snaps,
            dollars: self.dollars,
            joker_sell_total,
            consumable_slots_free: slots_free,
            last_tarot_planet: self.last_tarot_planet.clone(),
            ecto_minus: self.ecto_minus,
            prob_normal: self.prob_normal,
            next_card_index: self.next_card_index,
        };
        let out = consumables::use_consumable(key, targets, &mut env);
        self.next_card_index = env.next_card_index;
        self.hand = hand;
        // set_base / change_suit / set_ability re-run Blind:debuff_card on the
        // card they rewrote (card.lua:143 / :365 / :561).
        match consumables::rewrites_cards(key) {
            Some(true) => self.blind_debuff_hand_cards(None),
            Some(false) => self.blind_debuff_hand_cards(Some(targets)),
            None => {}
        }
        // The outcome names jokers by sort_id: map back to slots.
        let slot_of = |id: u64| -> usize {
            joker_snaps
                .iter()
                .position(|s| s.sort_id == id)
                .expect("outcome names a joker that was snapshotted")
        };
        self.apply_use_outcome(key, out, hanged_glass, &hand_before, &slot_of);
    }

    /// Apply a [`UseOutcome`] to the run, then the `{using_consumeable}`
    /// pass and the usage counters.
    fn apply_use_outcome(
        &mut self,
        key: &str,
        out: UseOutcome,
        hanged_glass: usize,
        hand_before: &[Card],
        slot_of: &dyn Fn(u64) -> usize,
    ) {
        self.dollars += out.money;
        self.add_hand_size(out.hand_size_delta as i64);
        if let Some(e) = out.ecto_minus_after {
            self.ecto_minus = e;
        }
        // (deck_limit_delta is dropped: the engine tracks no deck
        // card_limit — Cryptid's +1 has no observable headless effect.)
        // Created playing cards already sit in the hand (appended by the
        // env, matching G.hand:emplace order); Hologram sees them.
        if !out.created_in_hand.is_empty() {
            // The active boss debuffs newly-arriving cards exactly like
            // drawn ones (the real card-add flow runs blind:debuff_card;
            // e.g. The Head debuffs a Grim-created Heart, which then pays
            // no gold h_dollars at round end — found via oracle trace).
            let (smeared, pareidolia) = self.boss_debuff_flags();
            if let Some(b) = self.blind.as_ref().and_then(|bl| bl.boss.as_ref()) {
                for c in &mut self.hand {
                    if out.created_in_hand.contains(&c.sort_id) {
                        b.debuff_card(c, smeared, pareidolia);
                    }
                }
            }
            self.dispatch_playing_card_added(out.created_in_hand.len());
        }
        for gc in &out.created_consumables {
            self.add_consumable_card(gc);
        }
        for gc in &out.created_jokers {
            self.add_joker_from_gencard(gc);
        }
        // Ankh: copy first (copy_card + add_to_deck), destroys after.
        if let Some(src_id) = out.copied_joker {
            let i = slot_of(src_id);
            let mut copy = self.jokers[i].clone();
            copy.edition = out.copied_joker_edition.map(|e| match e {
                crate::item_gen::Edition::Foil => crate::card::Edition::Foil,
                crate::item_gen::Edition::Holo => crate::card::Edition::Holo,
                crate::item_gen::Edition::Polychrome => crate::card::Edition::Polychrome,
                crate::item_gen::Edition::Negative => crate::card::Edition::Negative,
            });
            copy.debuff = false;
            let key = self
                .joker_meta
                .get(i)
                .map(|m| m.key.clone())
                .unwrap_or_else(|| copy.kind.key().to_string());
            if self.joker_meta.len() == self.jokers.len() {
                let mut meta = self.joker_meta[i].clone();
                meta.edition = out.copied_joker_edition;
                self.joker_meta.push(meta);
            }
            // copy_card constructs a new Card: fresh sort_id.
            copy.sort_id = self.item_ctx.next_seq();
            self.copy_card_set_ability_draws(&key);
            self.jokers.push(copy);
            if let Some(name) = center_display_name(&key) {
                self.item_ctx.owned_names.insert(name.to_string());
            }
            let bean = self.jokers.last().map_or(0.0, |j| j.extra);
            self.joker_added_to_deck_effects(&key, bean);
            self.blind_reset_refresh();
        }
        // Wheel of Fortune / Ectoplasm / Hex edition (negative raises the
        // joker limit — card.lua:630-639 via set_edition → add_to_deck).
        if let Some((sid, ed)) = out.joker_edition {
            let i = slot_of(sid);
            self.jokers[i].edition = ed.map(|e| match e {
                crate::item_gen::Edition::Foil => crate::card::Edition::Foil,
                crate::item_gen::Edition::Holo => crate::card::Edition::Holo,
                crate::item_gen::Edition::Polychrome => crate::card::Edition::Polychrome,
                crate::item_gen::Edition::Negative => crate::card::Edition::Negative,
            });
            if let Some(m) = self.joker_meta.get_mut(i) {
                m.edition = ed;
            }
            if ed == Some(crate::item_gen::Edition::Negative) {
                self.joker_slots += 1;
            }
        }
        // Ankh/Hex destruction, highest slot first.
        let mut dj: Vec<usize> = out.destroyed_jokers.iter().map(|&x| slot_of(x)).collect();
        dj.sort_unstable();
        for &i in dj.iter().rev() {
            self.destroy_joker(i);
        }
        // An Ankh copy of a pinned joker is pinned (common_events.lua:2179): the area sorts it
        // left once the slots the outcome named are no longer needed.
        self.repin();
        // set_consumeable_usage counters (misc_functions.lua:1184-1209) —
        // land before the joker pass (Fortune Teller's display reads the
        // updated total).
        let set_name = match consumables::consumable_set(key) {
            Some(consumables::ConsumableSet::Tarot) => {
                self.tarot_used_total += 1;
                "Tarot"
            }
            Some(consumables::ConsumableSet::Planet) => {
                self.planets_used.insert(key.to_string());
                "Planet"
            }
            _ => "Spectral",
        };
        // Hanged Man / Familiar / Grim / Incantation / Immolate:
        // `calculate_joker({remove_playing_cards = true, removed = ...})` on
        // every joker, inside use_consumeable (card.lua:1368-1371), i.e.
        // BEFORE the using_consumeable pass. Caino gains x1 per destroyed
        // face card (card.lua:2672-2682); Glass Joker reads `shattered`,
        // which is only set later by the delayed shatter event, so it gains
        // nothing here (its Hanged Man branch is `using_consumeable`).
        if !cfg!(feature = "legacy_sweep_fixes") && !out.destroyed.is_empty() && !hand_before.is_empty() {
            let removed: Vec<Card> = out
                .destroyed
                .iter()
                .filter_map(|id| hand_before.iter().find(|c| c.sort_id == *id).cloned())
                .map(|mut c| {
                    // `shattered` is only set by the delayed shatter event,
                    // after this dispatch: Glass Joker's `val.shattered`
                    // test must see a non-shattered card here.
                    if c.enhancement == Enhancement::Glass {
                        c.enhancement = Enhancement::None;
                    }
                    c
                })
                .collect();
            if self.jokers.iter().any(|j| j.kind.key() == "j_caino")
                && removed.iter().any(|c| matches!(c.id, 11..=13))
            {
                crate::fix_trace("FIX:caino_consumable_destruction");
            }
            for j in 0..self.jokers.len() {
                let g = self.joker_globals(&[]);
                jokers::calculate_joker_at(
                    &mut self.jokers,
                    j,
                    &JokerContext::RemovePlayingCards { removed: &removed },
                    &g,
                    &mut self.rng,
                );
            }
        }
        // {using_consumeable = true, consumeable = card} on every joker
        // (button_callbacks.lua:2223-2225).
        for j in 0..self.jokers.len() {
            let g = self.joker_globals(&[]);
            let eff = jokers::calculate_joker_at(
                &mut self.jokers,
                j,
                &JokerContext::UsingConsumable {
                    key,
                    set: set_name,
                    hanged_glass,
                },
                &g,
                &mut self.rng,
            );
            if let Some(e) = eff {
                self.apply_flow_effect(&e);
            }
        }
        // The double-deferred last_tarot_planet write lands last
        // (misc_functions.lua:1211-1226 — The Fool already read the old
        // value inside the effect).
        if let Some(tp) = out.sets_last_tarot_planet {
            self.last_tarot_planet = Some(tp);
        }
    }
}

/// Booster pack config (game.lua:665-696 prototypes): kind, size
/// (config.extra) and picks (config.choose).
fn pack_config(key: &str) -> (&'static str, usize, u32) {
    let proto = BOOSTERS
        .iter()
        .find(|b| b.key == key)
        .unwrap_or_else(|| panic!("unknown booster {key}"));
    let (size, choose) = match (proto.kind, key.contains("jumbo"), key.contains("mega")) {
        ("Spectral", false, false) => (2, 1),
        ("Spectral", true, _) => (4, 1),
        ("Spectral", _, true) => (4, 2),
        ("Buffoon", false, false) => (2, 1),
        ("Buffoon", true, _) => (4, 1),
        ("Buffoon", _, true) => (4, 2),
        (_, false, false) => (3, 1),
        (_, true, _) => (5, 1),
        (_, _, true) => (5, 2),
    };
    (proto.kind, size, choose)
}
