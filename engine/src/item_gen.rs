//! Item generation: shop contents, boss blinds, vouchers, tags, booster packs.
//!
//! Faithful port of the generation paths in `vendor/balatro_src`:
//! - `get_current_pool`      — functions/common_events.lua:1963
//! - `create_card`           — functions/common_events.lua:2078
//! - `poll_edition`          — functions/common_events.lua:2058
//! - `create_card_for_shop`  — functions/UI_definitions.lua:742 (real logic
//!   living in the UI file; also loaded verbatim by the headless oracle)
//! - `get_next_voucher_key`  — functions/common_events.lua:1901
//! - `get_next_tag_key`      — functions/common_events.lua:1914
//! - `get_new_boss`          — functions/common_events.lua:2338
//! - `get_pack`              — functions/common_events.lua:1944
//! - shop fill / reroll      — game.lua:3111-3164 (Game:update_shop),
//!   functions/button_callbacks.lua:2855 (G.FUNCS.reroll_shop)
//! - `Card:set_cost`         — card.lua:369
//!
//! RNG stream keys are reproduced exactly (string concatenation with the
//! current ante etc.). Because Balatro's pseudoseed streams are independent
//! per key, only the per-key call sequence must match the game — but this
//! module still consumes side-effect-only streams (`etperpoll`, `to_do`) in
//! source order so those streams stay bit-exact too.
//!
//! Fidelity notes / known deviations:
//! - `used_jokers` bookkeeping: the game marks every created card's center
//!   key(s) by *name* in `Card:set_ability` (card.lua:349-355) and clears
//!   them in `Card:remove` (card.lua:4741-4750) when no card of that name is
//!   left in `G.jokers`/`G.consumeables` (`find_joker`). `ShopState`
//!   reproduces this for shop cards; owned cards are represented by
//!   `GameCtx::owned_names`.
//! - The very first shop's first pack is `p_buffoon_normal_<math.random(1,2)>`
//!   (common_events.lua:1945-1948): the variant is drawn from the *unseeded*
//!   global PRNG whose state depends on how many `Card` constructors ran
//!   since the last reseed (each consumes 3 draws for `discard_pos`). The two
//!   variants are functionally identical; we return `p_buffoon_normal_1` and
//!   parity tests compare the normalized name.
//! - To Do List's `set_ability` picks its poker hand via the `to_do` stream
//!   from `pairs(G.GAME.hands)` — LuaJIT hash order. This module draws the
//!   stream (one `randint` over the VISIBLE-hand count, 9 at run start —
//!   `GameCtx::visible_hands`, which `Game` re-syncs after every play) and returns the
//!   1-based draw index (`GenCard::todo_pick`); `Game` maps it onto the
//!   SHIPPED binary's `pairs` order (`HandLevels::visible_hands_pairs_order`,
//!   captured live), so the hand is modeled (parity: tools/joker_parity/
//!   gen_wave9.lua remaps the standalone-LuaJIT order the same way).
//! - `Tarot_Planet` pools (Vagabond/Cartomancer-style `create_card
//!   ('Tarot_Planet', ..)`): the only call site is The Fool (card.lua:1377),
//!   which ALWAYS passes `forced_key = last_tarot_planet`, so the pool (built
//!   by sorting Tarots+Planets on colliding `order` values with Lua's unstable
//!   `table.sort`) is only reachable when that key is in `G.GAME.banned_keys`
//!   — a challenge-only modifier no engine config can set. Unreachable, not
//!   implemented.
//! - Voucher discounts (`v_clearance_sale`/`v_liquidation` set
//!   `discount_percent`) are carried in `GameCtx::discount_percent` and
//!   applied in `card_cost`; vouchers are redeemed by `Game::buy_voucher`.
//! - Skip-tag shop hooks (Uncommon/Rare/edition/Coupon/D6/Voucher tags) live
//!   in `game/tags.rs`; this module's `create_card_for_shop` / `shop_open` are
//!   the tag-free primitives they wrap.

use std::collections::{BTreeMap, HashSet};

use crate::content::{self, CenterProto};
use crate::rng::BalatroRng;

// ---------------------------------------------------------------------------
// Static metadata not carried by content.rs (hand-checked against game.lua).
// ---------------------------------------------------------------------------

/// `enhancement_gate` fields on joker prototypes (game.lua:401,461,464,480,494).
const ENHANCEMENT_GATES: &[(&str, &str)] = &[
    ("j_steel_joker", "m_steel"),
    ("j_stone", "m_stone"),
    ("j_lucky_cat", "m_lucky"),
    ("j_ticket", "m_gold"),
    ("j_glass", "m_glass"),
];

/// `no_pool_flag` / `yes_pool_flag` (game.lua:407,432).
const NO_POOL_FLAGS: &[(&str, &str)] = &[("j_gros_michel", "gros_michel_extinct")];
const YES_POOL_FLAGS: &[(&str, &str)] = &[("j_cavendish", "gros_michel_extinct")];

/// Voucher `requires` lists (game.lua:609-624). Every entry must be in
/// `used_vouchers` for the voucher to enter the pool.
pub const VOUCHER_REQUIRES: &[(&str, &str)] = &[
    ("v_overstock_plus", "v_overstock_norm"),
    ("v_liquidation", "v_clearance_sale"),
    ("v_glow_up", "v_hone"),
    ("v_reroll_glut", "v_reroll_surplus"),
    ("v_omen_globe", "v_crystal_ball"),
    ("v_observatory", "v_telescope"),
    ("v_nacho_tong", "v_grabber"),
    ("v_recyclomancy", "v_wasteful"),
    ("v_tarot_tycoon", "v_tarot_merchant"),
    ("v_planet_tycoon", "v_planet_merchant"),
    ("v_money_tree", "v_seed_money"),
    ("v_antimatter", "v_blank"),
    ("v_illusion", "v_magic_trick"),
    ("v_petroglyph", "v_hieroglyph"),
    ("v_retcon", "v_directors_cut"),
    ("v_palette", "v_paint_brush"),
];

/// Tag `requires` fields (game.lua:226-230): the named center must be
/// *discovered* for the tag to be eligible.
pub const TAG_REQUIRES: &[(&str, &str)] = &[
    ("tag_rare", "j_blueprint"),
    ("tag_negative", "e_negative"),
    ("tag_foil", "e_foil"),
    ("tag_holo", "e_holo"),
    ("tag_polychrome", "e_polychrome"),
];

/// Planets with `config.softlock = true` and their gating hand type
/// (game.lua planet prototypes; pool check at common_events.lua:2009-2011).
const SOFTLOCK_PLANETS: &[(&str, &str)] = &[
    ("c_planet_x", "Five of a Kind"),
    ("c_ceres", "Flush House"),
    ("c_eris", "Flush Five"),
];

/// One `P_CENTERS` booster prototype (game.lua:665-696).
#[derive(Clone, Copy, Debug)]
pub struct BoosterProto {
    pub key: &'static str,
    pub name: &'static str,
    pub kind: &'static str,
    pub weight: f64,
    pub cost: i64,
}

/// `P_CENTER_POOLS['Booster']` in `order` (game.lua:665-696, sorted at :832).
pub static BOOSTERS: &[BoosterProto] = &[
    BoosterProto { key: "p_arcana_normal_1", name: "Arcana Pack", kind: "Arcana", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_arcana_normal_2", name: "Arcana Pack", kind: "Arcana", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_arcana_normal_3", name: "Arcana Pack", kind: "Arcana", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_arcana_normal_4", name: "Arcana Pack", kind: "Arcana", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_arcana_jumbo_1", name: "Jumbo Arcana Pack", kind: "Arcana", weight: 1.0, cost: 6 },
    BoosterProto { key: "p_arcana_jumbo_2", name: "Jumbo Arcana Pack", kind: "Arcana", weight: 1.0, cost: 6 },
    BoosterProto { key: "p_arcana_mega_1", name: "Mega Arcana Pack", kind: "Arcana", weight: 0.25, cost: 8 },
    BoosterProto { key: "p_arcana_mega_2", name: "Mega Arcana Pack", kind: "Arcana", weight: 0.25, cost: 8 },
    BoosterProto { key: "p_celestial_normal_1", name: "Celestial Pack", kind: "Celestial", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_celestial_normal_2", name: "Celestial Pack", kind: "Celestial", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_celestial_normal_3", name: "Celestial Pack", kind: "Celestial", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_celestial_normal_4", name: "Celestial Pack", kind: "Celestial", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_celestial_jumbo_1", name: "Jumbo Celestial Pack", kind: "Celestial", weight: 1.0, cost: 6 },
    BoosterProto { key: "p_celestial_jumbo_2", name: "Jumbo Celestial Pack", kind: "Celestial", weight: 1.0, cost: 6 },
    BoosterProto { key: "p_celestial_mega_1", name: "Mega Celestial Pack", kind: "Celestial", weight: 0.25, cost: 8 },
    BoosterProto { key: "p_celestial_mega_2", name: "Mega Celestial Pack", kind: "Celestial", weight: 0.25, cost: 8 },
    BoosterProto { key: "p_standard_normal_1", name: "Standard Pack", kind: "Standard", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_standard_normal_2", name: "Standard Pack", kind: "Standard", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_standard_normal_3", name: "Standard Pack", kind: "Standard", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_standard_normal_4", name: "Standard Pack", kind: "Standard", weight: 1.0, cost: 4 },
    BoosterProto { key: "p_standard_jumbo_1", name: "Jumbo Standard Pack", kind: "Standard", weight: 1.0, cost: 6 },
    BoosterProto { key: "p_standard_jumbo_2", name: "Jumbo Standard Pack", kind: "Standard", weight: 1.0, cost: 6 },
    BoosterProto { key: "p_standard_mega_1", name: "Mega Standard Pack", kind: "Standard", weight: 0.25, cost: 8 },
    BoosterProto { key: "p_standard_mega_2", name: "Mega Standard Pack", kind: "Standard", weight: 0.25, cost: 8 },
    BoosterProto { key: "p_buffoon_normal_1", name: "Buffoon Pack", kind: "Buffoon", weight: 0.6, cost: 4 },
    BoosterProto { key: "p_buffoon_normal_2", name: "Buffoon Pack", kind: "Buffoon", weight: 0.6, cost: 4 },
    BoosterProto { key: "p_buffoon_jumbo_1", name: "Jumbo Buffoon Pack", kind: "Buffoon", weight: 0.6, cost: 6 },
    BoosterProto { key: "p_buffoon_mega_1", name: "Mega Buffoon Pack", kind: "Buffoon", weight: 0.15, cost: 8 },
    BoosterProto { key: "p_spectral_normal_1", name: "Spectral Pack", kind: "Spectral", weight: 0.3, cost: 4 },
    BoosterProto { key: "p_spectral_normal_2", name: "Spectral Pack", kind: "Spectral", weight: 0.3, cost: 4 },
    BoosterProto { key: "p_spectral_jumbo_1", name: "Jumbo Spectral Pack", kind: "Spectral", weight: 0.3, cost: 6 },
    BoosterProto { key: "p_spectral_mega_1", name: "Mega Spectral Pack", kind: "Spectral", weight: 0.07, cost: 8 },
];

/// The 52 `G.P_CARDS` keys in the order `pseudorandom_element` sees them
/// (misc_functions.lua:253: map keys sorted with Lua's byte-wise `<`).
/// Byte order of the rank characters: 2..9 < A < J < K < Q < T.
pub fn front_keys() -> Vec<String> {
    let suits = ['C', 'D', 'H', 'S'];
    let ranks = ['2', '3', '4', '5', '6', '7', '8', '9', 'A', 'J', 'K', 'Q', 'T'];
    let mut keys = Vec::with_capacity(52);
    for s in suits {
        for r in ranks {
            keys.push(format!("{s}_{r}"));
        }
    }
    keys
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// Editions as produced by `poll_edition`; string values match
/// `card.edition.type` in the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edition {
    Foil,
    Holo,
    Polychrome,
    Negative,
}

impl Edition {
    pub fn as_str(&self) -> &'static str {
        match self {
            Edition::Foil => "foil",
            Edition::Holo => "holo",
            Edition::Polychrome => "polychrome",
            Edition::Negative => "negative",
        }
    }
}

/// The slice of `G.GAME` state item generation reads/writes.
/// Defaults mirror `Game:init_game_object` (game.lua:1880-1990).
#[derive(Clone, Debug)]
pub struct GameCtx {
    /// `G.GAME.round_resets.ante`.
    pub ante: i64,
    /// `G.GAME.win_ante` (game.lua:1884).
    pub win_ante: i64,
    /// Shop rates (game.lua:1900-1905).
    pub joker_rate: f64,
    pub tarot_rate: f64,
    pub planet_rate: f64,
    pub playing_card_rate: f64,
    pub spectral_rate: f64,
    pub edition_rate: f64,
    /// `G.GAME.inflation` / `G.GAME.discount_percent` (game.lua:1898,1908).
    pub inflation: f64,
    pub discount_percent: f64,
    /// `G.GAME.shop.joker_max` (game.lua:1984).
    pub shop_joker_max: usize,
    /// `G.GAME.used_jokers`: center keys of every currently-materialized
    /// card (jokers *and* consumables/vouchers/packs — see module doc).
    pub used_jokers: HashSet<String>,
    /// Names of cards owned in `G.jokers`/`G.consumeables` (`find_joker`
    /// domain) — prevents `used_jokers` clearing on shop-card removal.
    pub owned_names: HashSet<String>,
    /// `G.GAME.used_vouchers` (redeemed voucher keys).
    pub used_vouchers: HashSet<String>,
    /// `G.GAME.banned_keys`.
    pub banned_keys: HashSet<String>,
    /// `G.GAME.pool_flags` (e.g. "gros_michel_extinct").
    pub pool_flags: HashSet<String>,
    /// Center keys marked discovered *beyond* prototype defaults (the
    /// oracle's `discover_card` is a no-op, so this stays empty there).
    pub discovered: HashSet<String>,
    /// Enhancement center keys present on cards in the deck
    /// (`enhancement_gate` check, common_events.lua:2013-2019).
    pub deck_enhancements: HashSet<String>,
    /// Poker-hand types with `played > 0` (softlock planets).
    pub played_hands: HashSet<String>,
    /// `G.GAME.bosses_used` — per-boss pick counts.
    pub bosses_used: BTreeMap<&'static str, i64>,
    /// Voucher keys of cards currently sitting in `G.shop_vouchers`.
    pub shop_voucher_cards: Vec<String>,
    /// Showman owned (duplicates allowed in pools).
    pub showman: bool,
    /// `G.GAME.first_shop_buffoon`.
    pub first_shop_buffoon: bool,
    /// Number of `visible` poker hands (9 at run start: the three secret
    /// hands are hidden until first played, game.lua:2002-2004) — length of
    /// To Do List's `to_do` element pool (card.lua:310-321). `Game` keeps it
    /// in sync with `HandLevels` after every play (state_events.lua:578).
    pub visible_hands: i64,
    /// Stake/deck modifiers (game.lua `G.GAME.modifiers`).
    pub enable_eternals_in_shop: bool,
    pub enable_perishables_in_shop: bool,
    pub enable_rentals_in_shop: bool,
    /// `G.GAME.modifiers.all_eternal` (challenge Non-Perishable): `create_card` calls
    /// `set_eternal(true)` on EVERY Joker it creates, in every area, before the shop / pack
    /// sticker polls (common_events.lua:2133-2136).
    pub all_eternal: bool,
    /// Profile unlocks beyond the fresh-profile prototype defaults: the
    /// real game loads meta.jkr's `unlocked` section at boot and flips
    /// `P_CENTERS[k].unlocked = true` (main.lua → set_profile_progress /
    /// G.load_progress). Keys here pass the `unlocked ~= false` pool gate
    /// in `cull_center` even though content.rs stores them locked.
    /// Empty = fresh profile (the default; all existing fixtures assume it).
    pub unlocked_extra: HashSet<String>,
    /// Creation counter for Jokers / consumables (Lua `G.sort_id`, card.lua:24
    /// — one tick per `Card` constructed). `pseudorandom_element` and
    /// `pseudoshuffle` sort Card candidates by `sort_id` (misc_functions.lua
    /// :206-217, :253-268), so what matters is the RELATIVE creation order of
    /// the cards of one kind; this counter ticks once per `create_card` /
    /// `copy_card` / crafted card (see [`GameCtx::next_seq`]). Playing cards
    /// keep their own counter (`Game::next_card_index`); no pick mixes the
    /// two kinds.
    pub card_seq: u64,
}

impl GameCtx {
    /// Next creation sequence number (1-based; 0 means "unassigned").
    pub fn next_seq(&mut self) -> u64 {
        self.card_seq += 1;
        self.card_seq
    }

    pub fn new() -> Self {
        let mut bosses_used = BTreeMap::new();
        for b in content::BLINDS {
            if b.boss {
                bosses_used.insert(b.key, 0);
            }
        }
        GameCtx {
            ante: 1,
            win_ante: 8,
            joker_rate: 20.0,
            tarot_rate: 4.0,
            planet_rate: 4.0,
            playing_card_rate: 0.0,
            spectral_rate: 0.0,
            edition_rate: 1.0,
            inflation: 0.0,
            discount_percent: 0.0,
            shop_joker_max: 2,
            used_jokers: HashSet::new(),
            owned_names: HashSet::new(),
            used_vouchers: HashSet::new(),
            banned_keys: HashSet::new(),
            pool_flags: HashSet::new(),
            discovered: HashSet::new(),
            deck_enhancements: HashSet::new(),
            played_hands: HashSet::new(),
            bosses_used,
            shop_voucher_cards: Vec::new(),
            showman: false,
            first_shop_buffoon: false,
            visible_hands: 9,
            enable_eternals_in_shop: false,
            enable_perishables_in_shop: false,
            enable_rentals_in_shop: false,
            all_eternal: false,
            unlocked_extra: HashSet::new(),
            card_seq: 0,
        }
    }
}

impl Default for GameCtx {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// used_jokers bookkeeping (Card:set_ability / Card:remove)
// ---------------------------------------------------------------------------

fn all_center_sets() -> [&'static [CenterProto]; 8] {
    [
        content::JOKERS,
        content::TAROTS,
        content::PLANETS,
        content::SPECTRALS,
        content::VOUCHERS,
        content::ENHANCEMENTS,
        content::EDITIONS,
        content::BACKS,
    ]
}

fn center_name(key: &str) -> Option<&'static str> {
    for set in all_center_sets() {
        if let Some(c) = set.iter().find(|c| c.key == key) {
            return Some(c.name);
        }
    }
    BOOSTERS.iter().find(|b| b.key == key).map(|b| b.name)
}

/// The center's `name` (find_joker / owned_names domain). Public for the
/// game's buy/sell bookkeeping.
pub fn center_display_name(key: &str) -> Option<&'static str> {
    center_name(key)
}

/// The center's `set` ("Joker", "Tarot", ..., "Booster"); `None` for keys
/// content.rs does not carry (`c_base` → treat as "Default" at call sites).
pub fn center_set(key: &str) -> Option<&'static str> {
    for set in all_center_sets() {
        if let Some(c) = set.iter().find(|c| c.key == key) {
            return Some(c.set);
        }
    }
    if BOOSTERS.iter().any(|b| b.key == key) {
        return Some("Booster");
    }
    None
}

/// `Card:set_ability` marks every center sharing the created card's *name*
/// (card.lua:349-355).
fn mark_created(ctx: &mut GameCtx, center_key: &str) {
    let Some(name) = center_name(center_key) else {
        // c_base ("Default Base") and other centers content.rs doesn't carry:
        // mark the key itself.
        ctx.used_jokers.insert(center_key.to_string());
        return;
    };
    for set in all_center_sets() {
        for c in set.iter().filter(|c| c.name == name) {
            ctx.used_jokers.insert(c.key.to_string());
        }
    }
    for b in BOOSTERS.iter().filter(|b| b.name == name) {
        ctx.used_jokers.insert(b.key.to_string());
    }
}

/// `Card:remove` for a card leaving play (bought pack consumed, sold joker,
/// redeemed voucher): clears the `used_jokers` marks unless a same-name card
/// survives in `G.jokers`/`G.consumeables` (`GameCtx::owned_names`).
pub fn card_removed(ctx: &mut GameCtx, center_key: &str) {
    unmark_removed(ctx, center_key);
}

/// `Card:set_ability`'s used_jokers marking (card.lua:349-355) for a card
/// materialized OUTSIDE create_card (the oracle's `add_joker` debug helper,
/// Game::debug_add_joker/debug_add_consumable).
pub fn mark_card_created(ctx: &mut GameCtx, center_key: &str) {
    mark_created(ctx, center_key);
}

/// `Card:remove` clears the marks unless a card of the same name survives in
/// `G.jokers`/`G.consumeables` (card.lua:4741-4750).
fn unmark_removed(ctx: &mut GameCtx, center_key: &str) {
    let Some(name) = center_name(center_key) else {
        ctx.used_jokers.remove(center_key);
        return;
    };
    if ctx.owned_names.contains(name) {
        return;
    }
    for set in all_center_sets() {
        for c in set.iter().filter(|c| c.name == name) {
            ctx.used_jokers.remove(c.key);
        }
    }
    for b in BOOSTERS.iter().filter(|b| b.name == name) {
        ctx.used_jokers.remove(b.key);
    }
}

// ---------------------------------------------------------------------------
// get_current_pool
// ---------------------------------------------------------------------------

/// Pool categories `get_current_pool` handles (minus Demo/Edition, which the
/// run never rolls from).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolType {
    Joker,
    Tarot,
    Planet,
    Spectral,
    Voucher,
    Tag,
    Enhanced,
}

impl PoolType {
    fn as_str(&self) -> &'static str {
        match self {
            PoolType::Joker => "Joker",
            PoolType::Tarot => "Tarot",
            PoolType::Planet => "Planet",
            PoolType::Spectral => "Spectral",
            PoolType::Voucher => "Voucher",
            PoolType::Tag => "Tag",
            PoolType::Enhanced => "Enhanced",
        }
    }
}

fn enhancement_gate(key: &str) -> Option<&'static str> {
    ENHANCEMENT_GATES.iter().find(|(k, _)| *k == key).map(|(_, g)| *g)
}

/// The shared cull for `P_CENTERS`-backed pools
/// (common_events.lua:1987-2022, minus the Enhanced/Demo/Tag branches).
fn cull_center(ctx: &GameCtx, v: &CenterProto) -> bool {
    // `not (used_jokers[key] and not Showman) and (unlocked ~= false or rarity == 4)`
    if ctx.used_jokers.contains(v.key) && !ctx.showman {
        return false;
    }
    // Only Joker/Voucher/Back prototypes carry an explicit `unlocked = false`
    // in game.lua; consumables have no `unlocked` field, and `nil ~= false`
    // passes the gate. content.rs stores the missing field as `false`, so
    // restrict the gate to the sets that really lock.
    let lockable = matches!(v.set, "Joker" | "Voucher" | "Back");
    if lockable && !v.unlocked && v.rarity != 4 && !ctx.unlocked_extra.contains(v.key) {
        return false;
    }
    let mut add = if v.set == "Voucher" {
        let used = ctx.used_vouchers.contains(v.key);
        let requires_ok = VOUCHER_REQUIRES
            .iter()
            .filter(|(k, _)| *k == v.key)
            .all(|(_, req)| ctx.used_vouchers.contains(*req));
        let in_shop = ctx.shop_voucher_cards.iter().any(|k| k == v.key);
        !used && requires_ok && !in_shop
    } else if v.set == "Planet" {
        match SOFTLOCK_PLANETS.iter().find(|(k, _)| *k == v.key) {
            Some((_, hand)) => ctx.played_hands.contains(*hand),
            None => true,
        }
    } else if let Some(gate) = enhancement_gate(v.key) {
        ctx.deck_enhancements.contains(gate)
    } else {
        true
    };
    if v.name == "Black Hole" || v.name == "The Soul" {
        add = false;
    }
    if let Some((_, flag)) = NO_POOL_FLAGS.iter().find(|(k, _)| *k == v.key)
        && ctx.pool_flags.contains(*flag)
    {
        add = false;
    }
    if let Some((_, flag)) = YES_POOL_FLAGS.iter().find(|(k, _)| *k == v.key)
        && !ctx.pool_flags.contains(*flag)
    {
        add = false;
    }
    add && !ctx.banned_keys.contains(v.key)
}

/// A center prototype is "discovered" if content.rs says so or the run
/// discovered it (`GameCtx::discovered`).
fn is_discovered(ctx: &GameCtx, key: &str) -> bool {
    if ctx.discovered.contains(key) {
        return true;
    }
    for set in all_center_sets() {
        if let Some(c) = set.iter().find(|c| c.key == key) {
            return c.discovered;
        }
    }
    false
}

/// `get_current_pool` — common_events.lua:1963. Returns the pool (with
/// `None` for 'UNAVAILABLE' slots, preserving positions) and the pool key
/// (already ante-suffixed, ready for `pseudorandom_element`).
///
/// `rarity` overrides the `'rarity'..ante..append` roll when `Some`
/// (the `_rarity` argument in Lua).
pub fn get_current_pool(
    rng: &mut BalatroRng,
    ctx: &GameCtx,
    ptype: PoolType,
    rarity: Option<f64>,
    legendary: bool,
    append: &str,
) -> (Vec<Option<&'static str>>, String) {
    let (mut pool, pool_key): (Vec<Option<&'static str>>, String) = match ptype {
        PoolType::Joker => {
            let roll = match rarity {
                Some(r) => r,
                None => rng.random(&format!("rarity{}{}", ctx.ante, append)),
            };
            let r = if legendary {
                4
            } else if roll > 0.95 {
                3
            } else if roll > 0.7 {
                2
            } else {
                1
            };
            let pool = content::JOKERS
                .iter()
                .filter(|j| j.rarity == r)
                .map(|j| if cull_center(ctx, j) { Some(j.key) } else { None })
                .collect();
            let key = format!("Joker{}{}", r, if legendary { "" } else { append });
            (pool, key)
        }
        PoolType::Tag => {
            let pool = content::TAGS
                .iter()
                .map(|t| {
                    let requires_ok = TAG_REQUIRES
                        .iter()
                        .filter(|(k, _)| *k == t.key)
                        .all(|(_, req)| is_discovered(ctx, req));
                    let ante_ok = t.min_ante == 0 || (t.min_ante as i64) <= ctx.ante;
                    let add = requires_ok && ante_ok && !ctx.banned_keys.contains(t.key);
                    if add { Some(t.key) } else { None }
                })
                .collect();
            (pool, format!("Tag{append}"))
        }
        PoolType::Enhanced => {
            // `if _type == 'Enhanced' then add = true` — only bans apply.
            let pool = content::ENHANCEMENTS
                .iter()
                .map(|c| {
                    if ctx.banned_keys.contains(c.key) { None } else { Some(c.key) }
                })
                .collect();
            (pool, format!("Enhanced{append}"))
        }
        PoolType::Tarot | PoolType::Planet | PoolType::Spectral | PoolType::Voucher => {
            let protos: &[CenterProto] = match ptype {
                PoolType::Tarot => content::TAROTS,
                PoolType::Planet => content::PLANETS,
                PoolType::Spectral => content::SPECTRALS,
                _ => content::VOUCHERS,
            };
            let pool = protos
                .iter()
                .map(|c| if cull_center(ctx, c) { Some(c.key) } else { None })
                .collect();
            (pool, format!("{}{}", ptype.as_str(), append))
        }
    };

    // Empty-pool fallback (common_events.lua:2039-2052).
    if pool.iter().all(|e| e.is_none()) {
        let fallback = match ptype {
            PoolType::Tarot => "c_strength",
            PoolType::Planet => "c_pluto",
            PoolType::Spectral => "c_incantation",
            PoolType::Voucher => "v_blank",
            PoolType::Tag => "tag_handy",
            _ => "j_joker",
        };
        pool = vec![Some(fallback)];
    }

    // `_pool_key..(not _legendary and G.GAME.round_resets.ante or '')`
    let suffix = if legendary { String::new() } else { ctx.ante.to_string() };
    (pool, format!("{pool_key}{suffix}"))
}

/// `pseudorandom_element(_pool, pseudoseed(_pool_key))` plus the
/// 'UNAVAILABLE' resample loop (common_events.lua:2114-2120).
fn element_from_pool(
    rng: &mut BalatroRng,
    pool: &[Option<&'static str>],
    pool_key: &str,
) -> &'static str {
    let n = pool.len() as i64;
    let mut pick = pool[(rng.randint(pool_key, 1, n) - 1) as usize];
    let mut it = 1;
    while pick.is_none() {
        it += 1;
        pick = pool[(rng.randint(&format!("{pool_key}_resample{it}"), 1, n) - 1) as usize];
    }
    pick.unwrap()
}

// ---------------------------------------------------------------------------
// Boss / voucher / tag keys
// ---------------------------------------------------------------------------

/// `get_new_boss` — common_events.lua:2338 (perscribed/FORCE paths omitted).
/// Increments `bosses_used` for the returned boss.
pub fn get_new_boss(rng: &mut BalatroRng, ctx: &mut GameCtx) -> &'static str {
    let ante = ctx.ante.max(1);
    let mut eligible: Vec<&'static str> = Vec::new();
    for b in content::BLINDS.iter().filter(|b| b.boss) {
        let ok = if !b.boss_showdown {
            (b.boss_min as i64) <= ante && (ante % ctx.win_ante != 0 || ctx.ante < 2)
        } else {
            ctx.ante % ctx.win_ante == 0 && ctx.ante >= 2
        };
        if ok && !ctx.banned_keys.contains(b.key) {
            eligible.push(b.key);
        }
    }
    // Keep only the least-used bosses (common_events.lua:2360-2375).
    let min_use = eligible
        .iter()
        .map(|k| ctx.bosses_used[k])
        .min()
        .expect("no eligible bosses");
    eligible.retain(|k| ctx.bosses_used[k] <= min_use);
    // `pseudorandom_element` over a string-keyed map sorts keys ascending.
    eligible.sort_unstable();
    let boss = eligible[(rng.randint("boss", 1, eligible.len() as i64) - 1) as usize];
    *ctx.bosses_used.get_mut(boss).unwrap() += 1;
    boss
}

/// `get_next_voucher_key` — common_events.lua:1901.
pub fn get_next_voucher_key(rng: &mut BalatroRng, ctx: &GameCtx, from_tag: bool) -> &'static str {
    let (pool, mut pool_key) = get_current_pool(rng, ctx, PoolType::Voucher, None, false, "");
    if from_tag {
        pool_key = "Voucher_fromtag".to_string();
    }
    element_from_pool(rng, &pool, &pool_key)
}

/// `get_next_tag_key` — common_events.lua:1914 (G.FORCE_TAG omitted).
pub fn get_next_tag_key(rng: &mut BalatroRng, ctx: &GameCtx, append: &str) -> &'static str {
    let (pool, pool_key) = get_current_pool(rng, ctx, PoolType::Tag, None, false, append);
    element_from_pool(rng, &pool, &pool_key)
}

// ---------------------------------------------------------------------------
// poll_edition / cost
// ---------------------------------------------------------------------------

/// `poll_edition` — common_events.lua:2058. `mod_` is `_mod` (default 1).
/// The thresholds are written exactly as in the source (`1 - 0.04*25` folds
/// to 0, which trips clippy's eq_op); expression shape is part of the spec.
#[allow(clippy::eq_op)]
pub fn poll_edition(
    rng: &mut BalatroRng,
    ctx: &GameCtx,
    key: &str,
    mod_: f64,
    no_neg: bool,
    guaranteed: bool,
) -> Option<Edition> {
    let p = rng.random(key);
    if guaranteed {
        if p > 1.0 - 0.003 * 25.0 && !no_neg {
            Some(Edition::Negative)
        } else if p > 1.0 - 0.006 * 25.0 {
            Some(Edition::Polychrome)
        } else if p > 1.0 - 0.02 * 25.0 {
            Some(Edition::Holo)
        } else if p > 1.0 - 0.04 * 25.0 {
            Some(Edition::Foil)
        } else {
            None
        }
    } else if p > 1.0 - 0.003 * mod_ && !no_neg {
        Some(Edition::Negative)
    } else if p > 1.0 - 0.006 * ctx.edition_rate * mod_ {
        Some(Edition::Polychrome)
    } else if p > 1.0 - 0.02 * ctx.edition_rate * mod_ {
        Some(Edition::Holo)
    } else if p > 1.0 - 0.04 * ctx.edition_rate * mod_ {
        Some(Edition::Foil)
    } else {
        None
    }
}

/// `Card:set_cost` — card.lua:369 (rental/coupon/Astronomer paths omitted;
/// they need live joker state). `base_cost` is `center.cost or 1`
/// (card.lua:335): content.rs stores absent costs as 0, which maps to 1.
pub fn card_cost(ctx: &GameCtx, center_cost: i64, edition: Option<Edition>) -> i64 {
    let base = if center_cost == 0 { 1.0 } else { center_cost as f64 };
    let extra = ctx.inflation
        + match edition {
            Some(Edition::Holo) => 3.0,
            Some(Edition::Foil) => 2.0,
            Some(Edition::Polychrome) => 5.0,
            Some(Edition::Negative) => 5.0,
            None => 0.0,
        };
    let cost = ((base + extra + 0.5) * (100.0 - ctx.discount_percent) / 100.0).floor();
    cost.max(1.0) as i64
}

/// `center.cost` for any center key (0 for keys without a cost field —
/// `card_cost` maps 0 to the `center.cost or 1` default, card.lua:335).
pub fn center_cost(key: &str) -> i64 {
    for set in all_center_sets() {
        if let Some(c) = set.iter().find(|c| c.key == key) {
            return c.cost as i64;
        }
    }
    if let Some(b) = BOOSTERS.iter().find(|b| b.key == key) {
        return b.cost;
    }
    0 // c_base etc.: no cost field -> `center.cost or 1` handled in card_cost
}

// ---------------------------------------------------------------------------
// create_card
// ---------------------------------------------------------------------------

/// Where the created card lands — decides sticker/edition side streams
/// (create_card only distinguishes shop, pack and "elsewhere").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Area {
    ShopJokers,
    PackCards,
    Other,
}

/// A generated card (the observable subset of `Card`).
#[derive(Clone, Debug, PartialEq)]
pub struct GenCard {
    /// Center key ("j_joker", "c_fool", "c_base", "m_lucky", "v_blank", ...).
    pub center_key: String,
    /// Front key for playing cards ("H_2"), `None` otherwise.
    pub front_key: Option<String>,
    pub edition: Option<Edition>,
    pub cost: i64,
    /// To Do List only: the 1-based `to_do` draw index into the visible-hand
    /// pool at set_ability (card.lua:311-321). `add_joker_from_gencard` maps
    /// it to the concrete hand via `HandLevels` visibility. `None` for every
    /// other card.
    pub todo_pick: Option<usize>,
    /// Stake stickers assigned at generation (common_events.lua:2134-2147),
    /// only for shop/pack Jokers at the enabling stake. `false` otherwise.
    pub eternal: bool,
    pub perishable: bool,
    pub rental: bool,
    /// Creation sequence (`Card.sort_id`, see `GameCtx::card_seq`): assigned
    /// when the Card is constructed (`create_card`) and KEPT through
    /// shop -> inventory moves (buying does not construct a new Card). 0 for
    /// vouchers/boosters and hand-built cards (the caller assigns one).
    /// Playing cards (`front_key` set) are the exception: `create_card`
    /// leaves seq 0 and `Game` stamps the deck-counter index
    /// (`Game::next_card_index`) at creation time, which the purchase / pick
    /// then keeps as the card's `sort_id`.
    pub seq: u64,
    /// `ability.couponed` (tag.lua Coupon / edition / Rare / Uncommon tags):
    /// while the card sits in `G.shop_jokers` / `G.shop_booster`
    /// `Card:set_cost` forces its cost to 0 (card.lua:383). `cost` already
    /// holds the resulting 0; the flag makes cost recomputation sweeps
    /// (voucher discounts, Astronomer) keep it free.
    pub couponed: bool,
}

/// A joker center's `(eternal_compat, perishable_compat)` from its prototype
/// (content.rs). Non-jokers / unknown keys → `(false, false)`.
fn joker_sticker_compat(key: &str) -> (bool, bool) {
    content::JOKERS
        .iter()
        .find(|c| c.key == key)
        .map(|c| (c.eternal_compat, c.perishable_compat))
        .unwrap_or((false, false))
}

/// Arguments of `create_card(_type, area, legendary, _rarity,
/// skip_materialize, soulable, forced_key, key_append)`; skip_materialize is
/// visual-only and omitted.
#[derive(Clone, Debug, Default)]
pub struct CreateCardArgs<'a> {
    pub legendary: bool,
    pub rarity: Option<f64>,
    pub soulable: bool,
    pub forced_key: Option<&'a str>,
    pub key_append: &'a str,
}

/// `create_card` — common_events.lua:2078. Marks the created center in
/// `ctx.used_jokers` (the `Card:set_ability` side effect).
pub fn create_card(
    rng: &mut BalatroRng,
    ctx: &mut GameCtx,
    ctype: &str,
    area: Area,
    args: &CreateCardArgs,
) -> GenCard {
    let ante = ctx.ante;
    let append = args.key_append;
    let mut forced_key = args.forced_key.map(str::to_string);

    // Soul / Black Hole interjection (common_events.lua:2085-2101).
    if forced_key.is_none() && args.soulable && !ctx.banned_keys.contains("c_soul") {
        // `not (used_jokers[k] and not next(find_joker("Showman")))`
        if matches!(ctype, "Tarot" | "Spectral" | "Tarot_Planet")
            && (!ctx.used_jokers.contains("c_soul") || ctx.showman)
            && rng.random(&format!("soul_{ctype}{ante}")) > 0.997
        {
            forced_key = Some("c_soul".to_string());
        }
        if matches!(ctype, "Planet" | "Spectral")
            && (!ctx.used_jokers.contains("c_black_hole") || ctx.showman)
            && rng.random(&format!("soul_{ctype}{ante}")) > 0.997
        {
            forced_key = Some("c_black_hole".to_string());
        }
    }
    if ctype == "Base" {
        forced_key = Some("c_base".to_string());
    }

    // Center resolution.
    let mut eff_type = ctype.to_string();
    let center_key: String = match forced_key {
        Some(k) if !ctx.banned_keys.contains(&k) => {
            // `_type = (center.set ~= 'Default' and center.set or _type)`
            let set = if k == "c_base" {
                "Default"
            } else {
                all_center_sets()
                    .iter()
                    .flat_map(|s| s.iter())
                    .find(|c| c.key == k)
                    .map(|c| c.set)
                    .unwrap_or("Default")
            };
            if set != "Default" {
                eff_type = set.to_string();
            }
            k
        }
        _ => {
            let ptype = match ctype {
                "Joker" => PoolType::Joker,
                "Tarot" => PoolType::Tarot,
                "Planet" => PoolType::Planet,
                "Spectral" => PoolType::Spectral,
                "Enhanced" => PoolType::Enhanced,
                other => panic!("create_card: unsupported pool type {other}"),
            };
            let (pool, pool_key) =
                get_current_pool(rng, ctx, ptype, args.rarity, args.legendary, append);
            element_from_pool(rng, &pool, &pool_key).to_string()
        }
    };

    // Front for playing cards (common_events.lua:2125).
    let front_key = if eff_type == "Base" || eff_type == "Enhanced" {
        let fronts = front_keys();
        let idx = rng.randint(&format!("front{append}{ante}"), 1, fronts.len() as i64);
        Some(fronts[(idx - 1) as usize].clone())
    } else {
        None
    };

    // Card construction: Card:set_ability marks used_jokers and, for
    // To Do List, draws its poker hand from the 'to_do' stream.
    mark_created(ctx, &center_key);
    let mut todo_pick = None;
    if center_key == "j_todo_list" {
        // pseudorandom_element over the visible-hand list (card.lua:310-322).
        // The 1-based index is carried on the GenCard; the game maps it to a
        // concrete hand via HandLevels visibility (shipped pairs order).
        todo_pick = Some(rng.randint("to_do", 1, ctx.visible_hands) as usize);
    }

    // Joker-only sticker + edition rolls (common_events.lua:2134-2153).
    let mut edition = None;
    let mut eternal = false;
    let mut perishable = false;
    let mut rental = false;
    if eff_type == "Joker" {
        let (eternal_compat, perishable_compat) = joker_sticker_compat(&center_key);
        // Challenge all_eternal (common_events.lua:2133-2136): `set_eternal(true)` on every Joker
        // in every area (shop, pack, Judgement / Wraith / Soul, Riff-raff, tags), BEFORE the
        // sticker polls below; a no-op on a center that is not `eternal_compat` (card.lua:506-511).
        if ctx.all_eternal {
            eternal = eternal_compat;
        }
        if matches!(area, Area::ShopJokers | Area::PackCards) {
            // The etperpoll/packetper stream is ALWAYS drawn for a shop/pack
            // joker (even at White) — the White path already consumed it.
            let stream = if area == Area::PackCards { "packetper" } else { "etperpoll" };
            let poll = rng.random(&format!("{stream}{ante}"));
            // if/elseif exactly mirroring common_events.lua:2138-2142; the
            // setters silently no-op on incompatible centers (card.lua:506-519);
            // `set_perishable` also refuses a card that is already eternal.
            if ctx.enable_eternals_in_shop && poll > 0.7 {
                eternal = eternal_compat;
            } else if ctx.enable_perishables_in_shop && poll > 0.4 && poll <= 0.7 {
                perishable = perishable_compat && !eternal;
            }
            // The ssjr/packssjr stream is drawn ONLY when rentals are enabled.
            if ctx.enable_rentals_in_shop {
                let stream = if area == Area::PackCards { "packssjr" } else { "ssjr" };
                if rng.random(&format!("{stream}{ante}")) > 0.7 {
                    rental = true;
                }
            }
        }
        edition = poll_edition(rng, ctx, &format!("edi{append}{ante}"), 1.0, false, false);
    }

    // set_rental → set_cost forces cost = 1 (card.lua:381), overriding
    // base cost / edition / inflation / discount.
    let cost = if rental {
        1
    } else {
        card_cost(ctx, center_cost(&center_key), edition)
    };
    // `Card(...)` construction: G.sort_id ticks (card.lua:24). Playing cards
    // (those with a front) live in the deck's own counter
    // (`Game::next_card_index`): the Game stamps their id right after the
    // shop / pack fill (seq stays 0 here).
    let seq = if front_key.is_some() { 0 } else { ctx.next_seq() };
    GenCard { center_key, front_key, edition, cost, todo_pick, eternal, perishable, rental, seq, couponed: false }
}

/// `create_card_for_shop` — UI_definitions.lua:742 (tag interception omitted:
/// no tags are held in the supported flows yet).
pub fn create_card_for_shop(rng: &mut BalatroRng, ctx: &mut GameCtx) -> GenCard {
    let total_rate = ctx.joker_rate
        + ctx.tarot_rate
        + ctx.planet_rate
        + ctx.playing_card_rate
        + ctx.spectral_rate;
    let polled_rate = rng.random(&format!("cdt{}", ctx.ante)) * total_rate;
    // The playing-card entry's type is decided while building the rate
    // table — the 'illusion' stream is consumed only if the voucher is owned.
    let playing_type = if ctx.used_vouchers.contains("v_illusion") && rng.random("illusion") > 0.6
    {
        "Enhanced"
    } else {
        "Base"
    };
    let entries: [(&str, f64); 5] = [
        ("Joker", ctx.joker_rate),
        ("Tarot", ctx.tarot_rate),
        ("Planet", ctx.planet_rate),
        (playing_type, ctx.playing_card_rate),
        ("Spectral", ctx.spectral_rate),
    ];
    let mut check_rate = 0.0;
    for (ctype, val) in entries {
        if polled_rate > check_rate && polled_rate <= check_rate + val {
            let args = CreateCardArgs { key_append: "sho", ..Default::default() };
            let mut card = create_card(rng, ctx, ctype, Area::ShopJokers, &args);
            // Illusion post-roll on playing cards (UI_definitions.lua:788-797).
            if (ctype == "Base" || ctype == "Enhanced")
                && ctx.used_vouchers.contains("v_illusion")
                && rng.random("illusion") > 0.8
            {
                let poll = rng.random("illusion");
                let edition = if poll > 1.0 - 0.15 {
                    Edition::Polychrome
                } else if poll > 0.5 {
                    Edition::Holo
                } else {
                    Edition::Foil
                };
                card.edition = Some(edition);
                card.cost = card_cost(ctx, center_cost(&card.center_key), card.edition);
            }
            return card;
        }
        check_rate += val;
    }
    unreachable!("polled_rate {polled_rate} not covered by rates totalling {total_rate}");
}

// ---------------------------------------------------------------------------
// get_pack
// ---------------------------------------------------------------------------

/// `get_pack` — common_events.lua:1944. The first shop's first pack is a
/// Buffoon Pack whose art variant comes from the unseeded global PRNG; we
/// normalize to `p_buffoon_normal_1` (see module doc).
pub fn get_pack(rng: &mut BalatroRng, ctx: &mut GameCtx, key: &str, kind: Option<&str>) -> &'static BoosterProto {
    if !ctx.first_shop_buffoon && !ctx.banned_keys.contains("p_buffoon_normal_1") {
        ctx.first_shop_buffoon = true;
        return BOOSTERS.iter().find(|b| b.key == "p_buffoon_normal_1").unwrap();
    }
    let mut cume = 0.0;
    for v in BOOSTERS {
        if (kind.is_none() || kind == Some(v.kind)) && !ctx.banned_keys.contains(v.key) {
            cume += v.weight;
        }
    }
    let poll = rng.random(&format!("{}{}", key, ctx.ante)) * cume;
    let mut it = 0.0;
    for v in BOOSTERS {
        if !ctx.banned_keys.contains(v.key) {
            if kind.is_none() || kind == Some(v.kind) {
                it += v.weight;
            }
            // Faithful to the source: the window check runs even when the
            // kind filter skipped the weight add.
            if it >= poll && it - v.weight <= poll {
                return v;
            }
        }
    }
    unreachable!("get_pack: poll {poll} outside cumulative weight {cume}");
}

// ---------------------------------------------------------------------------
// Shop lifecycle
// ---------------------------------------------------------------------------

/// The three shop card areas after a fill (`Game:update_shop`).
#[derive(Clone, Debug, Default)]
pub struct ShopState {
    /// `G.shop_jokers.cards` in slot order.
    pub jokers: Vec<GenCard>,
    /// `G.shop_vouchers.cards[1]` (the ante voucher, or the first Voucher-tag
    /// voucher once the ante voucher is gone).
    pub voucher: Option<GenCard>,
    /// Further `G.shop_vouchers.cards` added by Voucher Tags (tag.lua:
    /// 'voucher_add' raises the area's card_limit). `Game::buy_voucher`
    /// promotes the first of them into `voucher` when it redeems the front
    /// one, so the one-voucher-row env sees them in turn.
    pub extra_vouchers: Vec<GenCard>,
    /// `G.shop_booster.cards` (two packs).
    pub boosters: Vec<GenCard>,
}

/// A shop voucher card (game.lua:3125-3133 / tag.lua:285-293): plain Card
/// from a pre-rolled key, registered as sitting in `G.shop_vouchers` (the
/// Voucher pool excludes it, common_events.lua:1993-1997).
pub fn shop_voucher_card(ctx: &mut GameCtx, voucher_key: &str) -> GenCard {
    mark_created(ctx, voucher_key);
    ctx.shop_voucher_cards.push(voucher_key.to_string());
    GenCard {
        center_key: voucher_key.to_string(),
        front_key: None,
        edition: None,
        cost: card_cost(ctx, center_cost(voucher_key), None),
        todo_pick: None,
        eternal: false,
        perishable: false,
        rental: false,
        seq: 0,
        couponed: false,
    }
}

/// The shop's two booster packs (game.lua:3144-3160; `used_packs` was reset
/// by new_round).
pub fn shop_pack_cards(rng: &mut BalatroRng, ctx: &mut GameCtx) -> Vec<GenCard> {
    let mut out = Vec::new();
    for _ in 0..2 {
        let pack = get_pack(rng, ctx, "shop_pack", None);
        mark_created(ctx, pack.key);
        out.push(GenCard {
            center_key: pack.key.to_string(),
            front_key: None,
            edition: None,
            cost: card_cost(ctx, pack.cost, None),
            todo_pick: None,
            eternal: false,
            perishable: false,
            rental: false,
            seq: 0,
            couponed: false,
        });
    }
    out
}

/// Fresh shop fill on entering the shop state (game.lua:3111-3164):
/// `joker_max` shop cards, the current ante voucher, then two packs.
/// `voucher_key` is `G.GAME.current_round.voucher`; pass `""` when the
/// ante's voucher was already redeemed (`current_round.voucher = nil`,
/// card.lua:1850) — no voucher card is created (game.lua:3125).
///
/// Tag-free fill (the tag hooks live in `Game`, which owns the tags).
pub fn shop_open(rng: &mut BalatroRng, ctx: &mut GameCtx, voucher_key: &str) -> ShopState {
    let mut shop = ShopState::default();
    for _ in 0..ctx.shop_joker_max {
        let card = create_card_for_shop(rng, ctx);
        shop.jokers.push(card);
    }
    if !voucher_key.is_empty() {
        shop.voucher = Some(shop_voucher_card(ctx, voucher_key));
    }
    shop.boosters = shop_pack_cards(rng, ctx);
    shop
}

/// `G.FUNCS.reroll_shop` — button_callbacks.lua:2855: empties
/// `G.shop_jokers` (highest slot first) and refills it. Voucher and packs
/// stay.
pub fn shop_reroll(rng: &mut BalatroRng, ctx: &mut GameCtx, shop: &mut ShopState) {
    for card in shop.jokers.drain(..).rev() {
        unmark_removed(ctx, &card.center_key);
    }
    for _ in 0..ctx.shop_joker_max {
        let card = create_card_for_shop(rng, ctx);
        shop.jokers.push(card);
    }
}

/// Shop teardown on leaving the shop: the shop UIBox removal cascades into
/// `CardArea:remove` → `Card:remove` for every unsold card
/// (engine/ui.lua:270 → cardarea.lua:657 → card.lua:4728), clearing their
/// `used_jokers` marks and emptying `G.shop_vouchers`.
pub fn shop_close(ctx: &mut GameCtx, shop: &mut ShopState) {
    for card in shop.jokers.drain(..).rev() {
        unmark_removed(ctx, &card.center_key);
    }
    for v in shop.voucher.take().into_iter().chain(shop.extra_vouchers.drain(..)) {
        unmark_removed(ctx, &v.center_key);
        ctx.shop_voucher_cards.retain(|k| k != &v.center_key);
    }
    for card in shop.boosters.drain(..).rev() {
        unmark_removed(ctx, &card.center_key);
    }
}

// ---------------------------------------------------------------------------
// Pool dumps for parity tests
// ---------------------------------------------------------------------------

/// Raw (pre-cull) pool orders, for fixture cross-checks against the game's
/// `P_JOKER_RARITY_POOLS` / `P_CENTER_POOLS`.
pub fn raw_pool_keys(name: &str) -> Vec<&'static str> {
    match name {
        "Joker1" | "Joker2" | "Joker3" | "Joker4" => {
            let r: i32 = name[5..].parse().unwrap();
            content::JOKERS.iter().filter(|j| j.rarity == r).map(|j| j.key).collect()
        }
        "Tarot" => content::TAROTS.iter().map(|c| c.key).collect(),
        "Planet" => content::PLANETS.iter().map(|c| c.key).collect(),
        "Spectral" => content::SPECTRALS.iter().map(|c| c.key).collect(),
        "Voucher" => content::VOUCHERS.iter().map(|c| c.key).collect(),
        "Tag" => content::TAGS.iter().map(|t| t.key).collect(),
        "Booster" => BOOSTERS.iter().map(|b| b.key).collect(),
        _ => panic!("unknown pool {name}"),
    }
}
