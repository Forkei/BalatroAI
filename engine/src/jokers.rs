//! Joker state + effect dispatch. Port of `Card:calculate_joker`
//! (card.lua:2291-4060) — the giant if-chain keyed on `self.ability.name` —
//! restricted to the wave-1 jokers, plus the framework (contexts, effect
//! table, ability state) needed to scale to the full roster.
//!
//! Contexts mirror the tables built at the `calculate_joker` call sites in
//! state_events.lua (see scoring.rs for the five evaluate_play hook points)
//! and the discard flow (state_events.lua:394-409). The Lua dispatches on
//! *presence* of context flags in a fixed order (discard → individual →
//! repetition → other_joker → else{before/after/joker_main}); the
//! `JokerContext` enum encodes the same mutual exclusion.
//!
//! Config values are hardcoded from the game.lua prototypes (see the
//! generated `content.rs` `config_json` for each key); each use cites the
//! card.lua branch it comes from.

use crate::card::{Card, Edition, Enhancement, Suit};
use crate::hand_eval::{HandKinds, HandType};
use crate::rng::BalatroRng;

/// One variant per implemented joker. A single enum scales to the full 150
/// (dispatch is a `match`, state lives in the shared `Joker` fields).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JokerKind {
    Joker,
    JollyJoker,
    ZanyJoker,
    MadJoker,
    CrazyJoker,
    DrollJoker,
    SlyJoker,
    WilyJoker,
    CleverJoker,
    DeviousJoker,
    CraftyJoker,
    GreedyJoker,
    LustyJoker,
    WrathfulJoker,
    GluttonousJoker,
    OddTodd,
    EvenSteven,
    Scholar,
    HalfJoker,
    Misprint,
    GreenJoker,
    Supernova,
    RideTheBus,
    ScaryFace,
    SmileyFace,
    AbstractJoker,
    Banner,
    MysticSummit,
    // Wave 4 — retriggers + copying (core-touching, lives here because the
    // repetition/copy machinery is framework code; docs/JOKER_WAVES.md).
    Dusk,
    Hack,
    Seltzer,
    SockAndBuskin,
    Mime,
    BaseballCard,
    Blueprint,
    Brainstorm,
    // Parallel-wave extension points (docs/JOKER_WAVES.md): each wave owns
    // its Kind enum + init + calculate in its own file; the framework only
    // delegates. Wave agents must never edit this file.
    W2(crate::jokers_wave2::Kind),
    W3(crate::jokers_wave3::Kind),
    W5(crate::jokers_wave5::Kind),
    W6A(crate::jokers_wave6a::Kind),
    W6B(crate::jokers_wave6b::Kind),
    W7(crate::jokers_wave7::Kind),
}

impl JokerKind {
    pub fn from_key(key: &str) -> Option<JokerKind> {
        Some(match key {
            "j_joker" => JokerKind::Joker,
            "j_jolly" => JokerKind::JollyJoker,
            "j_zany" => JokerKind::ZanyJoker,
            "j_mad" => JokerKind::MadJoker,
            "j_crazy" => JokerKind::CrazyJoker,
            "j_droll" => JokerKind::DrollJoker,
            "j_sly" => JokerKind::SlyJoker,
            "j_wily" => JokerKind::WilyJoker,
            "j_clever" => JokerKind::CleverJoker,
            "j_devious" => JokerKind::DeviousJoker,
            "j_crafty" => JokerKind::CraftyJoker,
            "j_greedy_joker" => JokerKind::GreedyJoker,
            "j_lusty_joker" => JokerKind::LustyJoker,
            "j_wrathful_joker" => JokerKind::WrathfulJoker,
            // sic — the game key is misspelled (game.lua prototype).
            "j_gluttenous_joker" => JokerKind::GluttonousJoker,
            "j_odd_todd" => JokerKind::OddTodd,
            "j_even_steven" => JokerKind::EvenSteven,
            "j_scholar" => JokerKind::Scholar,
            "j_half" => JokerKind::HalfJoker,
            "j_misprint" => JokerKind::Misprint,
            "j_green_joker" => JokerKind::GreenJoker,
            "j_supernova" => JokerKind::Supernova,
            "j_ride_the_bus" => JokerKind::RideTheBus,
            "j_scary_face" => JokerKind::ScaryFace,
            "j_smiley" => JokerKind::SmileyFace,
            "j_abstract" => JokerKind::AbstractJoker,
            "j_banner" => JokerKind::Banner,
            "j_mystic_summit" => JokerKind::MysticSummit,
            "j_dusk" => JokerKind::Dusk,
            "j_hack" => JokerKind::Hack,
            // sic — the game key is misspelled (game.lua:475).
            "j_selzer" => JokerKind::Seltzer,
            "j_sock_and_buskin" => JokerKind::SockAndBuskin,
            "j_mime" => JokerKind::Mime,
            "j_baseball" => JokerKind::BaseballCard,
            "j_blueprint" => JokerKind::Blueprint,
            "j_brainstorm" => JokerKind::Brainstorm,
            _ => {
                return crate::jokers_wave2::from_key(key)
                    .map(JokerKind::W2)
                    .or_else(|| crate::jokers_wave3::from_key(key).map(JokerKind::W3))
                    .or_else(|| crate::jokers_wave5::from_key(key).map(JokerKind::W5))
                    .or_else(|| crate::jokers_wave6a::from_key(key).map(JokerKind::W6A))
                    .or_else(|| crate::jokers_wave6b::from_key(key).map(JokerKind::W6B))
                    .or_else(|| crate::jokers_wave7::from_key(key).map(JokerKind::W7))
            }
        })
    }

    pub fn key(self) -> &'static str {
        match self {
            JokerKind::Joker => "j_joker",
            JokerKind::JollyJoker => "j_jolly",
            JokerKind::ZanyJoker => "j_zany",
            JokerKind::MadJoker => "j_mad",
            JokerKind::CrazyJoker => "j_crazy",
            JokerKind::DrollJoker => "j_droll",
            JokerKind::SlyJoker => "j_sly",
            JokerKind::WilyJoker => "j_wily",
            JokerKind::CleverJoker => "j_clever",
            JokerKind::DeviousJoker => "j_devious",
            JokerKind::CraftyJoker => "j_crafty",
            JokerKind::GreedyJoker => "j_greedy_joker",
            JokerKind::LustyJoker => "j_lusty_joker",
            JokerKind::WrathfulJoker => "j_wrathful_joker",
            JokerKind::GluttonousJoker => "j_gluttenous_joker",
            JokerKind::OddTodd => "j_odd_todd",
            JokerKind::EvenSteven => "j_even_steven",
            JokerKind::Scholar => "j_scholar",
            JokerKind::HalfJoker => "j_half",
            JokerKind::Misprint => "j_misprint",
            JokerKind::GreenJoker => "j_green_joker",
            JokerKind::Supernova => "j_supernova",
            JokerKind::RideTheBus => "j_ride_the_bus",
            JokerKind::ScaryFace => "j_scary_face",
            JokerKind::SmileyFace => "j_smiley",
            JokerKind::AbstractJoker => "j_abstract",
            JokerKind::Banner => "j_banner",
            JokerKind::MysticSummit => "j_mystic_summit",
            JokerKind::Dusk => "j_dusk",
            JokerKind::Hack => "j_hack",
            JokerKind::Seltzer => "j_selzer",
            JokerKind::SockAndBuskin => "j_sock_and_buskin",
            JokerKind::Mime => "j_mime",
            JokerKind::BaseballCard => "j_baseball",
            JokerKind::Blueprint => "j_blueprint",
            JokerKind::Brainstorm => "j_brainstorm",
            JokerKind::W2(k) => crate::jokers_wave2::key(k),
            JokerKind::W3(k) => crate::jokers_wave3::key(k),
            JokerKind::W5(k) => crate::jokers_wave5::key(k),
            JokerKind::W6A(k) => crate::jokers_wave6a::key(k),
            JokerKind::W6B(k) => crate::jokers_wave6b::key(k),
            JokerKind::W7(k) => crate::jokers_wave7::key(k),
        }
    }
}

/// A joker instance: identity + the mutable slice of `self.ability`
/// (card.lua:277-297) that scoring reads and mutates. Static config
/// (`extra` tables) is hardcoded at the use sites, as the values never
/// change at runtime for these jokers.
#[derive(Clone, Copy, Debug)]
pub struct Joker {
    pub kind: JokerKind,
    pub edition: Option<Edition>,
    pub eternal: bool,
    pub perishable: bool,
    pub rental: bool,
    /// `ability.perish_tally` (card.lua:517): rounds left before a perishable
    /// joker debuffs. Set to `PERISHABLE_ROUNDS` (5) when the perishable
    /// sticker is applied; decremented each round end (0 = debuffed).
    pub perish_tally: u32,
    pub debuff: bool,
    /// `ability.mult` — scaling +mult state (Green Joker, Ride the Bus)
    /// or flat config mult (Joker).
    pub mult: f64,
    /// `ability.t_mult` / `ability.t_chips` / `ability.type` — the generic
    /// "+mult/+chips if hand contains <type>" fields (card.lua:3660-3671).
    pub t_mult: f64,
    pub t_chips: f64,
    /// `ability.x_mult` — generic xmult state (card.lua:3653; starts 1).
    pub x_mult: f64,
    /// Generic chips scaling slot (`ability.extra.chips` style jokers,
    /// e.g. Wee Joker/Ice Cream later waves). Unused in wave 1.
    pub chips: f64,
    /// Mutable SCALAR `ability.extra` state (Seltzer's hand countdown,
    /// game.lua:475 `config = {extra = 10}`). Static scalar extras stay
    /// hardcoded at their use sites like every other wave.
    pub extra: f64,
    /// `ability.type` (`''` → None).
    pub hand_type: Option<HandType>,
    /// `ability.hands_played_at_create` (card.lua:335) — the run-total
    /// G.GAME.hands_played when this joker was created. Loyalty Card's
    /// `loyalty_remaining` counts hands since this snapshot (card.lua:3633).
    pub hands_played_at_create: u32,
    /// `ability.to_do_poker_hand` (card.lua:311-321) — the hand type To Do
    /// List pays $4 for. Chosen from the visible-hand pool at creation and
    /// re-rolled each round end.
    pub to_do_hand: Option<HandType>,
    /// `ability.invis_rounds` (card.lua:308) — rounds Invisible Joker has
    /// been held; at `>= extra` (2) selling it duplicates a random joker
    /// (card.lua:2371-2393).
    pub invis_rounds: u32,
    /// `Card.sort_id` — creation order (card.lua:24; the game's global
    /// counter ticks once per Card constructed). Every random pick over
    /// jokers (`pseudorandom_element`) and every `pseudoshuffle` of
    /// `G.jokers` sorts by it first, so it — not the slot — decides who is
    /// picked. 0 = unassigned (jokers built by tests/crafting helpers):
    /// ties then fall back to slot order. Only the relative order matters.
    pub sort_id: u64,
    /// `Card.pinned` (challenge `On a Knife's Edge`, game.lua:2073): the joker
    /// area's `align_cards` sorts pinned cards to the left on every `emplace`
    /// and every frame (cardarea.lua:528: key `T.x - 100 * sort_id` for a
    /// pinned card), so a pinned joker always sits in the leftmost slots, the
    /// newest pinned one first. `Game::repin` is that sort. `copy_card` copies
    /// the flag (common_events.lua:2179).
    pub pinned: bool,
}

impl Joker {
    /// Build a fresh joker with ability state initialized like
    /// `Card:set_ability` (card.lua:277-297): mult/t_mult/t_chips from the
    /// center config (default 0), x_mult from config.Xmult (default 1).
    /// Config values below are the game.lua prototypes (see content.rs).
    pub fn new(kind: JokerKind) -> Joker {
        let mut j = Joker {
            kind,
            edition: None,
            eternal: false,
            perishable: false,
            rental: false,
            perish_tally: 0,
            debuff: false,
            mult: 0.0,
            t_mult: 0.0,
            t_chips: 0.0,
            x_mult: 1.0,
            chips: 0.0,
            extra: 0.0,
            hand_type: None,
            hands_played_at_create: 0,
            to_do_hand: None,
            invis_rounds: 0,
            sort_id: 0,
            pinned: false,
        };
        match kind {
            // j_joker: {mult = 4}
            JokerKind::Joker => j.mult = 4.0,
            // Type Mult jokers: {t_mult, type}
            JokerKind::JollyJoker => (j.t_mult, j.hand_type) = (8.0, Some(HandType::Pair)),
            JokerKind::ZanyJoker => (j.t_mult, j.hand_type) = (12.0, Some(HandType::ThreeOfAKind)),
            JokerKind::MadJoker => (j.t_mult, j.hand_type) = (10.0, Some(HandType::TwoPair)),
            JokerKind::CrazyJoker => (j.t_mult, j.hand_type) = (12.0, Some(HandType::Straight)),
            JokerKind::DrollJoker => (j.t_mult, j.hand_type) = (10.0, Some(HandType::Flush)),
            // Type Chips jokers: {t_chips, type}
            JokerKind::SlyJoker => (j.t_chips, j.hand_type) = (50.0, Some(HandType::Pair)),
            JokerKind::WilyJoker => (j.t_chips, j.hand_type) = (100.0, Some(HandType::ThreeOfAKind)),
            JokerKind::CleverJoker => (j.t_chips, j.hand_type) = (80.0, Some(HandType::TwoPair)),
            JokerKind::DeviousJoker => (j.t_chips, j.hand_type) = (100.0, Some(HandType::Straight)),
            JokerKind::CraftyJoker => (j.t_chips, j.hand_type) = (80.0, Some(HandType::Flush)),
            // j_selzer: {extra = 10} — hands remaining before self-destruct.
            JokerKind::Seltzer => j.extra = 10.0,
            // Wave modules own their ability init.
            JokerKind::W2(k) => crate::jokers_wave2::init(&mut j, k),
            JokerKind::W3(k) => crate::jokers_wave3::init(&mut j, k),
            JokerKind::W5(k) => crate::jokers_wave5::init(&mut j, k),
            JokerKind::W6A(k) => crate::jokers_wave6a::init(&mut j, k),
            JokerKind::W6B(k) => crate::jokers_wave6b::init(&mut j, k),
            JokerKind::W7(k) => crate::jokers_wave7::init(&mut j, k),
            // Everything else keeps the set_ability defaults; their config
            // lives in `extra` and is hardcoded in calculate_joker.
            _ => {}
        }
        j
    }

    pub fn by_key(key: &str) -> Option<Joker> {
        JokerKind::from_key(key).map(Joker::new)
    }
}

/// Which CardArea the per-card contexts run in (`context.cardarea`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CardArea {
    Play,
    Hand,
}

/// The scoring-hand information shared by the play-time contexts
/// (context.full_hand / scoring_hand / scoring_name / poker_hands).
pub struct HandInfo<'a> {
    /// `context.full_hand` — all played cards, play order.
    pub full_hand: &'a [Card],
    /// `context.scoring_hand` — indices into `full_hand`, scoring order.
    pub scoring: &'a [usize],
    /// `context.scoring_name`.
    pub text: HandType,
    /// `context.poker_hands` (`next(poker_hands[t])` → `results.contains(t)`).
    pub results: &'a HandKinds,
    /// `G.hand.cards` — cards still HELD during scoring, hand order
    /// (Raised Fist scans these, card.lua:3320-3325; Blackboard,
    /// card.lua:3873-3891). Wave-6 framework extension.
    pub held: &'a [Card],
}

/// Mirror of the `context` tables passed to `Card:calculate_joker`.
pub enum JokerContext<'a> {
    /// state_events.lua:630 — `{cardarea = G.jokers, before = true, ...}`.
    Before { hand: &'a HandInfo<'a> },
    /// state_events.lua:678 (play) / :823 (hand) — `{..., repetition = true}`.
    Repetition {
        hand: &'a HandInfo<'a>,
        area: CardArea,
        other_card: &'a Card,
        /// hand-area only (state_events.lua:823): whether the held card
        /// already produced any effects (`context.card_effects`, for Mime).
        card_has_effects: bool,
        /// play-area only: `context.other_card == context.scoring_hand[1]`
        /// — the first scoring card (Hanging Chad retriggers it,
        /// card.lua:3352-3358).
        is_first_scoring: bool,
    },
    /// state_events.lua:695 (play) / :802 (hand) — `{..., individual = true}`.
    Individual {
        hand: &'a HandInfo<'a>,
        area: CardArea,
        other_card: &'a Card,
    },
    /// state_events.lua:905 — `{cardarea = G.jokers, joker_main = true, ...}`.
    JokerMain { hand: &'a HandInfo<'a> },
    /// state_events.lua:920 — `{other_joker = _card, ...}`. `other_idx` is
    /// `_card`'s slot in G.jokers.cards: `calculate_joker_at` resolves the
    /// `self ~= context.other_joker` identity check (Baseball,
    /// card.lua:3397) against the copy-chain target.
    OtherJoker { other: &'a Joker, other_idx: usize },
    /// state_events.lua:1068-1075 — `{cardarea = G.jokers, after = true,
    /// ...}`, the last hook of evaluate_play (runs for debuffed hands too).
    /// Seltzer counts down / self-destructs here (card.lua:3601-3630).
    After { hand: &'a HandInfo<'a> },
    /// state_events.lua:957 — `{destroying_card = ..., full_hand = ...}`.
    DestroyingCard {
        card: &'a Card,
        full_hand: &'a [Card],
    },
    /// state_events.lua:975 (play) / :426 (discard) — `{cardarea = G.jokers,
    /// remove_playing_cards = true, removed = ...}`. `removed` is the
    /// destroyed cards in destruction order; a removed card counts as
    /// `shattered` iff it was a Glass Card (state_events.lua:966-971 —
    /// Glass Joker reads `v.shattered`, Caino `v:is_face()`).
    RemovePlayingCards { removed: &'a [Card] },
    /// state_events.lua:395 — `{pre_discard = true, full_hand = highlighted,
    /// hook = ...}` (`hook` is true for The Hook's forced discards — Burnt
    /// Joker skips those, card.lua:2749).
    PreDiscard { full_hand: &'a [Card], hook: bool },
    /// state_events.lua:404 — `{discard = true, other_card = highlighted[i],
    /// full_hand = highlighted}`.
    Discard {
        other_card: &'a Card,
        full_hand: &'a [Card],
        /// `context.other_card == context.full_hand[#context.full_hand]`.
        is_last: bool,
    },
    /// state_events.lua:101 — `{end_of_round = true, game_over = ...}` per
    /// joker at end_round, BEFORE evaluate_round money (wave-6 extension:
    /// Rocket upgrade, Egg value, Popcorn decay, Gros Michel/Cavendish
    /// extinction rolls, Mr. Bones save).
    EndOfRound {
        game_over: bool,
        boss_defeated: bool,
    },
    // ---- integration-pass contexts (shop / consumable / blind flows) ----
    /// button_callbacks.lua:2451-2453 + card.lua:1855-1857 —
    /// `{buying_card = true, card}`. Empty branch in vanilla (card.lua:2352);
    /// dispatched for fidelity/mod-forward-compat.
    BuyingCard,
    /// card.lua:1599 — `{selling_self = true}` on the card being sold,
    /// BEFORE the money lands (Diet Cola double tag, card.lua:2361-2370;
    /// Luchador / Invisible Joker deferred).
    SellingSelf,
    /// button_callbacks.lua:2321-2325 — `{selling_card = true, card}` on
    /// every OTHER joker after a sale (Campfire, card.lua:2395-2401).
    SellingCard,
    /// button_callbacks.lua:2900-2902 — `{reroll_shop = true}` (Flash Card,
    /// card.lua:2403-2411).
    RerollShop,
    /// button_callbacks.lua:2484-2487 — `{ending_shop = true}` (Perkeo —
    /// deferred; dispatched for fidelity).
    EndingShop,
    /// button_callbacks.lua:2223-2225 — `{using_consumeable = true,
    /// consumeable = card}` on every joker after `use_consumeable`.
    /// `set` is the consumable's set name ("Tarot"/"Planet"/"Spectral");
    /// `hanged_glass` is the number of Glass Cards among
    /// `G.hand.highlighted` when The Hanged Man was used (Glass Joker,
    /// card.lua:2709-2721), 0 otherwise.
    UsingConsumable {
        key: &'a str,
        set: &'a str,
        hanged_glass: usize,
    },
    /// card.lua:1796-1798 — `{open_booster = true, card}` (Hallucination,
    /// card.lua:2335-2351: 'halu'..ante roll, gated on a free consumable
    /// slot BEFORE the roll).
    OpenBooster,
    /// button_callbacks.lua:2558-2562 — `{skipping_booster = true}`
    /// (Red Card, card.lua:2441-2455).
    SkippingBooster,
    /// misc_functions.lua:1580-1584 — `{playing_card_added = true, cards}`.
    /// Hologram only reads `#context.cards` (card.lua:2456-2461); DNA /
    /// Certificate / Marble pass `{true}` dummies, so only the count is
    /// carried.
    PlayingCardAdded { count: usize },
    /// state_events.lua:335-337 — `{setting_blind = true, blind}` per joker
    /// after `Blind:set_blind` (Madness/Burglar/Riff-raff/Cartomancer/
    /// Marble/Ceremonial/Chicot, card.lua:2491-2601).
    SettingBlind { boss: bool },
    /// game.lua:3226-3231 — `{first_hand_drawn = true}` after the round's
    /// first deal (Certificate, card.lua:2462-2481).
    FirstHandDrawn,
    /// state_events.lua:1020 — `{cardarea = G.jokers, debuffed_hand = true,
    /// ...}` on every joker when `Blind:debuff_hand` rejected the play
    /// (Matador, card.lua:2735-2746).
    DebuffedHand,
}

/// A consumable-creation request returned by a joker branch (8 Ball /
/// Seance / Superposition / Vagabond / Sixth Sense / Hallucination /
/// Cartomancer): the caller runs `create_card(ctype, ..., key_append)`
/// exactly like the queued events in card.lua. The slot gate
/// (`#G.consumeables.cards + consumeable_buffer < card_limit`) is checked
/// by the BRANCH via `JokerGlobals::{consumable_count, consumable_pending,
/// consumable_slots}` before any RNG is consumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateConsumable {
    /// create_card `_type` ("Tarot" / "Spectral").
    pub ctype: &'static str,
    /// create_card `key_append` ("8ba", "sea", "sup", "vag", "sixth",
    /// "hal", "car").
    pub append: &'static str,
}

/// Round-level game state the joker branches read (G.GAME.current_round and
/// friends). Filled by the caller of `evaluate_play`.
#[derive(Clone, Copy, Debug)]
pub struct JokerGlobals {
    /// `#G.jokers.cards` (Abstract Joker counts itself).
    pub joker_count: usize,
    /// `G.GAME.current_round.discards_left` (Banner, Mystic Summit).
    pub discards_left: u32,
    /// `G.GAME.current_round.hands_left` (Acrobat/Dusk, later waves).
    pub hands_left: u32,
    /// `G.GAME.hands[scoring_name].played` — TOTAL times the scoring hand
    /// type was ever played, incremented for the current play *before* the
    /// hooks run (state_events.lua:574). Supernova reads this.
    pub scoring_hand_played: u32,
    /// Smeared Joker present (affects `Card:is_suit`, card.lua:4084).
    pub smeared: bool,

    // ---- wave-6 framework extension (fields the deferred jokers read) ----
    /// `G.GAME.dollars + (dollar_buffer or 0)` (Bull, Bootstraps —
    /// card.lua:4037/4046). Snapshot at hook time; mid-play buffer flows
    /// are folded in by the scoring loop's dollar accumulator.
    pub dollars: f64,
    /// `#G.deck.cards` (Blue Joker, card.lua:4030).
    pub deck_count: usize,
    /// `G.GAME.starting_deck_size` (Erosion, card.lua:4174).
    pub starting_deck_size: usize,
    /// `#G.playing_cards` — every playing card in the run, all zones.
    pub playing_cards_count: usize,
    /// Stone/Steel tallies over `G.playing_cards` (card.lua:4185-4207).
    pub stone_tally: usize,
    pub steel_tally: usize,
    /// `G.jokers.config.card_limit` (Joker Stencil, card.lua:2921); signed.
    pub joker_slots: i64,
    /// `#G.consumeables.cards` (later waves).
    pub consumable_count: usize,
    /// `G.GAME.consumeable_usage_total.tarot` (Fortune Teller, card.lua:4214).
    pub tarot_used_total: u32,
    /// `G.GAME.skips` (Throwback, card.lua:3963).
    pub skips: u32,
    /// `G.GAME.current_round.hands_played` (Card Sharp, card.lua:3899).
    pub hands_played_this_round: u32,
    /// Sum of sell values of owned jokers+consumables (Swashbuckler,
    /// card.lua:3739-3745; excludes Swashbuckler itself at the call site).
    pub sell_value_total: f64,
    /// Per-hand-type total played counts, HAND_TYPES order (Obelisk).
    pub hand_played_counts: [u32; 12],
    /// reset_ancient_card / reset_castle_card / reset_idol_card /
    /// reset_mail_rank values (common_events.lua:2271-2325).
    pub ancient_suit: Option<Suit>,
    pub castle_suit: Option<Suit>,
    /// (rank id, suit) of the Idol card.
    pub idol: Option<(i32, Suit)>,
    pub mail_rank: Option<i32>,

    // ---- integration-pass fields ----
    /// `G.GAME.probabilities.normal` — 1.0 base, doubled per Oops! All 6s
    /// in play (card.lua:608-612 / :665-669). Every `pseudorandom(k) <
    /// normal/odds` check reads it.
    pub prob_normal: f64,
    /// Pareidolia in play (`Card:is_face`, card.lua:964-970): every
    /// non-debuffed card is a face card.
    pub pareidolia: bool,
    /// Splash in play (non-debuffed): every played card scores
    /// (state_events.lua:582-585).
    pub splash: bool,
    /// `G.consumeables.config.card_limit` (consumable-creator gates).
    pub consumable_slots: usize,
    /// `G.GAME.consumeable_buffer` — creations already requested during the
    /// current dispatch pass but not yet materialized. The scoring loop
    /// maintains it (card.lua:2336/3745/3764/3789).
    pub consumable_pending: u32,
    /// `G.GAME.hands[scoring_name].played_this_round` — incremented for the
    /// current play before the hooks run (state_events.lua:575), reset per
    /// round (:304). Card Sharp fires on `> 1` (card.lua:4040).
    pub scoring_played_this_round: u32,
    /// `G.GAME.current_round.discards_used` (Burnt Joker, card.lua:2749).
    pub discards_used: u32,
    /// `G.GAME.round_resets.ante` — Hallucination's 'halu'..ante stream key.
    pub ante: i64,
    /// Per-hand-type `visible` flags, HAND_TYPES order (Obelisk's reset
    /// scan, card.lua:3543-3562). Scoring fills it from `HandLevels`.
    pub hand_visible: [bool; 12],
    /// `G.GAME.hands_played` — run-total hands played (Loyalty Card's
    /// `loyalty_remaining`, card.lua:3633). Incremented AFTER evaluate_play
    /// (state_events.lua:523), so scoring hooks read the PRE-increment value.
    pub hands_played_total: u32,
    /// Count of `G.playing_cards` whose center is not `c_base` — i.e. every
    /// enhanced card across all zones (Driver's License `driver_tally`,
    /// card.lua:4179-4184; the xmult fires at `>= 16`).
    pub enhanced_cards_count: usize,
    /// Observatory (card.lua:2294-2300): per hand type (`HandType::index`),
    /// how many Planet cards of that type sit in `G.consumeables` while the
    /// voucher is owned. Each one multiplies the mult by 1.5 after every
    /// joker has scored. All zero without the voucher.
    pub observatory: [u32; 12],
    /// `G.GAME.blind.triggered` (blind.lua: `debuff_hand` / `modify_hand` /
    /// a debuffed scoring card): Matador pays $8 when it is set at
    /// joker_main time or in a rejected play (card.lua:2735 / :3719).
    pub blind_triggered: bool,
    /// Number of Joker Stencils owned (`Card:update` adds one per
    /// `ability.name == 'Joker Stencil'` joker, card.lua:4205-4207). Filled by
    /// [`calculate_joker_at`] for a Stencil dispatch; 1 elsewhere.
    pub stencil_count: usize,
    /// `G.GAME.modifiers.chips_dollar_cap` (challenge Rich get Richer): `mod_chips` caps every chip write
    /// at `max(dollars, 0)` (misc_functions.lua:684). The cap itself is taken from the dollars the scoring
    /// starts with (after The Tooth and The Ox), not from the per-joker running value.
    pub dollar_cap: bool,
}

impl Default for JokerGlobals {
    /// All-zero except `prob_normal` (G.GAME.probabilities.normal starts at
    /// 1.0, game.lua:1929).
    fn default() -> Self {
        JokerGlobals {
            joker_count: 0,
            discards_left: 0,
            hands_left: 0,
            scoring_hand_played: 0,
            smeared: false,
            dollars: 0.0,
            deck_count: 0,
            starting_deck_size: 0,
            playing_cards_count: 0,
            stone_tally: 0,
            steel_tally: 0,
            joker_slots: 0,
            consumable_count: 0,
            tarot_used_total: 0,
            skips: 0,
            hands_played_this_round: 0,
            sell_value_total: 0.0,
            hand_played_counts: [0; 12],
            ancient_suit: None,
            castle_suit: None,
            idol: None,
            mail_rank: None,
            prob_normal: 1.0,
            pareidolia: false,
            splash: false,
            consumable_slots: 0,
            consumable_pending: 0,
            scoring_played_this_round: 0,
            discards_used: 0,
            ante: 1,
            hand_visible: [false; 12],
            hands_played_total: 0,
            enhanced_cards_count: 0,
            observatory: [0; 12],
            blind_triggered: false,
            stencil_count: 1,
            dollar_cap: false,
        }
    }
}

/// Mirror of the effect tables `calculate_joker` returns. Fields are 0 when
/// absent (the Lua uses nil-presence; all real values are non-zero except
/// Misprint's mult_mod, where `mult + 0` is a numeric no-op anyway).
/// `Some(JokerEffect::default())` models a message-only table (still counts
/// as "an effect" for the held-card red-seal gate, state_events.lua:814).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JokerEffect {
    // individual-context fields, applied per scoring/held card
    // (state_events.lua:702-777 / :832-869).
    pub chips: f64,
    pub mult: f64,
    pub x_mult: f64,
    pub h_mult: f64,
    pub dollars: f64,
    /// The `dollars` of a DISCARD effect land through an event queued from inside another event (Faceless
    /// Joker, card.lua:2865-2870), one event pass after the discard's own `DRAW_TO_HAND` state: the refill is
    /// dealt first. Mail-In Rebate and Trading Card call `ease_dollars` directly (their money lands before it).
    /// Only the challenge Luxury Tax can tell the two apart (the hand size follows the money).
    pub nested_dollars: bool,
    pub p_dollars: f64,
    // joker_main / other_joker / edition fields (state_events.lua:908-930).
    pub chip_mod: f64,
    pub mult_mod: f64,
    pub x_mult_mod: f64,
    // repetition-context field (state_events.lua:680/:825).
    pub repetitions: u32,
    // before-context field (state_events.lua:634 — Space Joker).
    pub level_up: bool,
    // wave-6 extensions:
    /// The joker destroys ITSELF (Gros Michel/Cavendish extinction,
    /// Popcorn at 0 mult, Mr. Bones after saving). Caller removes it.
    pub self_destruct: bool,
    /// `eval.saved` (Mr. Bones, card.lua:3047 / state_events.lua:103).
    pub saved: bool,
    /// Permanent +chips added to the triggering card (Hiker,
    /// card.lua:3067-3075) — applied by the scoring loop to the played card.
    pub perma_bonus_add: f64,
    // integration-pass extensions:
    /// Consumable-creation request (see `CreateConsumable`). The caller
    /// creates the card and bumps `consumable_pending`.
    pub create_consumable: Option<CreateConsumable>,
    /// `eval.remove` (Trading Card, card.lua:2802-2813): the discarded
    /// trigger card is destroyed instead of going to the discard pile.
    pub remove_card: bool,
    /// DNA (card.lua:3452-3464): copy `full_hand[1]` into the hand. The
    /// scoring loop creates the copy and dispatches
    /// `PlayingCardAdded{count: 1}` (`playing_cards_created = {true}`).
    pub copy_first_played: bool,
    /// Madness (card.lua:2503-2521): destroy a random OTHER non-eternal
    /// joker via the 'madness' stream — resolved by the game.rs
    /// setting_blind dispatcher (jokers can't reach each other here).
    pub destroy_random_joker: bool,
    /// Burglar (card.lua:2522-2529): `ease_hands_played(+3)` and discards
    /// to 0 at blind setup.
    pub burglar: bool,
    /// Riff-raff (card.lua:2530-2545): create `min(2, free joker slots)`
    /// common jokers ('rif' append, rarity arg 0).
    pub riff_raff: bool,
    /// Marble Joker (card.lua:2571-2588): create a Stone playing card
    /// ('marb_fr' front draw) into the deck at blind setup.
    pub create_stone_card: bool,
    /// Certificate (card.lua:2463-2476): create a playing card in hand with
    /// a random seal ('cert_fr' + 'certsl' streams) at first hand drawn.
    pub create_cert_card: bool,
    /// `G.hand:change_size` delta the joker applied to itself this trigger
    /// (Turtle Bean's end-of-round decay, card.lua:2903-2942) — the caller
    /// mirrors it onto the game's hand size.
    pub hand_size_delta: i32,
    /// Diet Cola (card.lua:2361-2370): `add_tag(Tag('tag_double'))` on sale.
    pub add_double_tag: bool,
    /// Ceremonial Dagger (card.lua:2546-2570): destroy the joker to the
    /// RIGHT and gain 2x its sell value as mult — resolved by game.rs
    /// (needs the neighbor's sell cost).
    pub slice_right: bool,
    /// Luchador on sale (card.lua:2355-2359) / Chicot at blind select
    /// (card.lua:2492-2500): disable the active boss blind — resolved by
    /// game.rs (`disable_boss`; needs the live blind).
    pub disable_boss: bool,
    /// Invisible Joker on sale (card.lua:2371-2393): duplicate a random OTHER
    /// owned joker (negative-preserving copy) — resolved by game.rs (reaches
    /// across G.jokers and needs a free slot).
    pub invisible_duplicate: bool,
    /// Perkeo at shop close (card.lua:2413-2427): copy a random consumable in
    /// inventory as a Negative edition — resolved by game.rs (`perkeo`
    /// stream over G.consumeables).
    pub perkeo_copy: bool,
    /// To Do List at round end (card.lua:2975-2982): re-roll `to_do_hand`
    /// from the visible-hand pool excluding the current pick — resolved by
    /// game.rs (`to_do` stream + HandLevels visibility).
    pub todo_reroll: bool,
}

/// `Card:get_id` (card.lua:957-962). Stone Cards return a random negative id
/// drawn from the unseeded global stream; it only ever needs to be
/// non-matching, so a sentinel suffices (same rationale as
/// `hand_eval::eval_id`).
fn get_id(c: &Card) -> i32 {
    if c.is_stone() && !c.vampired {
        -1
    } else {
        c.id
    }
}

/// `Card:is_face()` (card.lua:964-970). `pareidolia` = Pareidolia owned
/// (non-debuffed): every non-debuffed card is a face card.
fn is_face(c: &Card, pareidolia: bool) -> bool {
    if c.debuff {
        return false;
    }
    matches!(get_id(c), 11..=13) || pareidolia
}

/// `Card:is_suit(suit)` — the non-flush-calc path (card.lua:4076-4088).
fn is_suit(c: &Card, suit: Suit, smeared: bool) -> bool {
    if c.debuff {
        return false;
    }
    if c.is_stone() {
        return false;
    }
    if c.enhancement == Enhancement::Wild {
        return true;
    }
    if smeared && c.suit.is_red() == suit.is_red() {
        return true;
    }
    c.suit == suit
}

/// `card.config.center.rarity` for a joker (Baseball Card reads the OTHER
/// joker's prototype rarity, card.lua:3397). 1 common / 2 uncommon / 3 rare
/// / 4 legendary, straight from the game.lua prototypes in content.rs.
fn joker_rarity(kind: JokerKind) -> i32 {
    let key = kind.key();
    crate::content::JOKERS
        .iter()
        .find(|p| p.key == key)
        .map_or(0, |p| p.rarity)
}

/// The branches of `Card:calculate_joker` gated on `not context.blueprint`
/// — the state-mutating scaling triggers a Blueprint/Brainstorm copy must
/// neither run nor return. Keyed on the game key so other waves' enums stay
/// untouched. Complete audit of card.lua for the contexts the engine
/// models (unimplemented keys are listed too — they're inert until ported):
/// - before: Spare Trousers :3412, Square :3427, Runner :3435, Midas Mask
///   :3443, Vampire :3465, Ride the Bus :3525, Obelisk :3543, Green Joker
///   :3563.
/// - discard: Ramen :2757, Yorick :2788, Trading Card :2802, Castle :2816,
///   Hit the Road :2835, Green Joker :2846. (Mail-In Rebate :2825 is NOT
///   guarded — its dollars ARE copied.)
/// - individual/play: Lucky Cat :3076, Wee Joker :3084. (Hiker :3067 is
///   NOT guarded.)
/// - after: Ice Cream :3571, Seltzer :3601.
/// - destroying_card: the whole context is gated (:2603); end_of_round
///   likewise for everything the engine models (:2888), and both
///   remove_playing_cards branches are guarded (Caino :2673, Glass :2687).
fn blueprint_guarded(kind: JokerKind, ctx: &JokerContext) -> bool {
    match ctx {
        JokerContext::DestroyingCard { .. }
        | JokerContext::EndOfRound { .. }
        | JokerContext::RemovePlayingCards { .. } => true,
        JokerContext::Before { .. } => matches!(
            kind.key(),
            "j_trousers"
                | "j_square"
                | "j_runner"
                | "j_midas_mask"
                | "j_vampire"
                | "j_ride_the_bus"
                | "j_obelisk"
                | "j_green_joker"
        ),
        JokerContext::Discard { .. } => matches!(
            kind.key(),
            "j_ramen" | "j_yorick" | "j_trading" | "j_castle" | "j_hit_the_road" | "j_green_joker"
        ),
        JokerContext::Individual {
            area: CardArea::Play,
            ..
        } => matches!(kind.key(), "j_lucky_cat" | "j_wee"),
        JokerContext::After { .. } => matches!(kind.key(), "j_ice_cream" | "j_selzer"),
        // Integration-pass contexts (audited against card.lua):
        // - selling_card: Campfire :2396; reroll_shop: Flash :2404;
        //   skipping_booster: Red Card :2442; playing_card_added:
        //   Hologram :2457.
        // - setting_blind: Madness :2503 / Ceremonial :2547 / Chicot :2492
        //   are guarded; Burglar/Riff-raff/Cartomancer/Marble are NOT.
        // - using_consumeable: Glass :2709 / Fortune Teller :2722 /
        //   Constellation :2727 all guarded.
        // - selling_self: Invisible Joker :2371 guarded; Diet Cola /
        //   Luchador are NOT.
        // - open_booster (Hallucination) / first_hand_drawn (Certificate) /
        //   pre_discard (Burnt) are NOT guarded.
        JokerContext::SellingCard => kind.key() == "j_campfire",
        JokerContext::RerollShop => kind.key() == "j_flash",
        JokerContext::SkippingBooster => kind.key() == "j_red_card",
        JokerContext::PlayingCardAdded { .. } => kind.key() == "j_hologram",
        JokerContext::SettingBlind { .. } => {
            matches!(kind.key(), "j_madness" | "j_ceremonial" | "j_chicot")
        }
        JokerContext::UsingConsumable { .. } => {
            matches!(kind.key(), "j_glass" | "j_fortune_teller" | "j_constellation")
        }
        JokerContext::SellingSelf => kind.key() == "j_invisible",
        _ => false,
    }
}

/// `Card:calculate_joker` dispatch for `jokers[idx]` with the Blueprint /
/// Brainstorm copy chain resolved (card.lua:2304-2335). This is the entry
/// point every scoring/discard hook uses; `Joker::calculate_joker` alone
/// never copies (Blueprint/Brainstorm have no branches of their own).
///
/// Copy semantics (ground truth card.lua):
/// - Blueprint targets the joker to its RIGHT (`G.jokers.cards[i+1]`),
///   Brainstorm the LEFTMOST (`G.jokers.cards[1]`); no target (last slot /
///   already leftmost) falls through to nothing.
/// - The SAME context flows down the chain, with `context.blueprint`
///   counting the hops; `> #G.jokers.cards + 1` breaks Blueprint <->
///   Brainstorm loops (:2312/:2326).
/// - The resolved target executes its branch on ITS OWN ability state —
///   including RNG draws (Misprint, Bloodstone) — EXCEPT branches gated on
///   `not context.blueprint` (see `blueprint_guarded`).
/// - Every hop re-checks debuff on entry (:2292).
pub fn calculate_joker_at(
    jokers: &mut [Joker],
    idx: usize,
    ctx: &JokerContext,
    g: &JokerGlobals,
    rng: &mut BalatroRng,
) -> Option<JokerEffect> {
    let mut cur = idx;
    let mut depth = 0usize; // context.blueprint (0 = nil)
    loop {
        // card.lua:2292 — every entry (original or copy target) bails on a
        // debuffed joker.
        if jokers[cur].debuff {
            return None;
        }
        let target = match jokers[cur].kind {
            JokerKind::Blueprint => cur + 1, // card.lua:2304-2319
            JokerKind::Brainstorm => 0,      // card.lua:2321-2335
            _ => break,
        };
        // `if other_joker and other_joker ~= self` — no valid target means
        // the copier falls through its remaining (empty) branches.
        if target >= jokers.len() || target == cur {
            return None;
        }
        depth += 1;
        // `if context.blueprint > #G.jokers.cards + 1 then return end`.
        if depth > jokers.len() + 1 {
            return None;
        }
        cur = target;
    }
    // `self ~= context.other_joker` (Baseball, card.lua:3397): identity of
    // the RESOLVED target against the observed joker. No current
    // other_joker branch triggers on itself, so this lives here once.
    if let JokerContext::OtherJoker { other_idx, .. } = ctx
        && *other_idx == cur
    {
        return None;
    }
    if depth > 0 && blueprint_guarded(jokers[cur].kind, ctx) {
        return None;
    }
    // Joker Stencil: x_mult = (card_limit - #jokers) + <Stencils owned>
    // (card.lua:4203-4207): the tally needs the whole row.
    if matches!(jokers[cur].kind, JokerKind::W6A(crate::jokers_wave6a::Kind::JokerStencil)) {
        let n = jokers
            .iter()
            .filter(|j| matches!(j.kind, JokerKind::W6A(crate::jokers_wave6a::Kind::JokerStencil)))
            .count();
        if n != g.stencil_count {
            let mut g2 = *g;
            g2.stencil_count = n;
            return jokers[cur].calculate_joker(ctx, &g2, rng);
        }
    }
    jokers[cur].calculate_joker(ctx, g, rng)
}

impl Joker {
    /// `Card:calculate_joker(context)` (card.lua:2291+), wave-1 branches.
    /// Returns `None` where the Lua returns nil / falls through.
    pub fn calculate_joker(
        &mut self,
        ctx: &JokerContext,
        g: &JokerGlobals,
        rng: &mut BalatroRng,
        // NOTE (waves): W2/W3/W5 kinds are delegated at the top of the body;
        // the big match below is wave-1 only.
    ) -> Option<JokerEffect> {
        // card.lua:2292 — debuffed jokers never trigger.
        if self.debuff {
            return None;
        }
        // Wave delegation (docs/JOKER_WAVES.md): each wave module owns its
        // branches; kinds are Copy so re-borrowing self is fine.
        match self.kind {
            JokerKind::W2(k) => return crate::jokers_wave2::calculate(self, k, ctx, g, rng),
            JokerKind::W3(k) => return crate::jokers_wave3::calculate(self, k, ctx, g, rng),
            JokerKind::W5(k) => return crate::jokers_wave5::calculate(self, k, ctx, g, rng),
            JokerKind::W6A(k) => return crate::jokers_wave6a::calculate(self, k, ctx, g, rng),
            JokerKind::W6B(k) => return crate::jokers_wave6b::calculate(self, k, ctx, g, rng),
            JokerKind::W7(k) => return crate::jokers_wave7::calculate(self, k, ctx, g, rng),
            _ => {}
        }
        match ctx {
            // No wave-1 joker has an end_of_round branch.
            JokerContext::EndOfRound { .. } => None,
            JokerContext::PreDiscard { .. } => None, // card.lua:2748 — none in wave 1
            JokerContext::Discard { is_last, .. } => {
                // card.lua:2846-2856 — Green Joker loses extra.discard_sub
                // (=1) once per discard action, when other_card is the last
                // discarded card; message only when mult actually changed.
                if self.kind == JokerKind::GreenJoker && *is_last {
                    let prev = self.mult;
                    self.mult = (self.mult - 1.0).max(0.0);
                    if self.mult != prev {
                        return Some(JokerEffect::default());
                    }
                }
                None
            }
            JokerContext::Individual {
                area: CardArea::Play,
                other_card,
                ..
            } => self.individual_play(other_card, g),
            // card.lua:3271-3340 — hand-area individual (Shoot the Moon,
            // Raised Fist): none in wave 1.
            JokerContext::Individual {
                area: CardArea::Hand,
                ..
            } => None,
            // card.lua:3342-3386 — play-area repetitions. Every branch
            // returns `repetitions = ability.extra` (= 1 for all four,
            // game.lua prototypes); Hanging Chad is not ported yet.
            JokerContext::Repetition {
                area: CardArea::Play,
                other_card,
                ..
            } => {
                let reps = match self.kind {
                    // card.lua:3344-3352 — Sock and Buskin: scored face.
                    JokerKind::SockAndBuskin => is_face(other_card, g.pareidolia),
                    // card.lua:3360-3366 — Dusk: final hand of the round
                    // (hands_left already decremented by play_cards_from_
                    // highlighted when evaluate_play runs).
                    JokerKind::Dusk => g.hands_left == 0,
                    // card.lua:3367-3373 — Seltzer: every scored card.
                    JokerKind::Seltzer => true,
                    // card.lua:3374-3386 — Hack: scored 2/3/4/5.
                    JokerKind::Hack => matches!(get_id(other_card), 2..=5),
                    _ => false,
                };
                reps.then(|| JokerEffect {
                    repetitions: 1,
                    ..Default::default()
                })
            }
            // card.lua:3387-3395 — hand-area repetition: Mime retriggers a
            // held card's effects, gated on the card having produced any
            // (`next(context.card_effects[1]) or #context.card_effects > 1`,
            // state_events.lua:823 `card_effects = effects`).
            JokerContext::Repetition {
                area: CardArea::Hand,
                card_has_effects,
                ..
            } => match self.kind {
                JokerKind::Mime if *card_has_effects => Some(JokerEffect {
                    repetitions: 1, // j_mime extra = 1
                    ..Default::default()
                }),
                _ => None,
            },
            // card.lua:3397-3408 — Baseball Card: every OTHER uncommon
            // (rarity 2) joker gives x_mult = extra (= 1.5). The
            // `self ~= context.other_joker` identity check lives in
            // `calculate_joker_at` (the only dispatcher of this context);
            // the Lua does NOT check other_joker.debuff.
            JokerContext::OtherJoker { other, .. } => match self.kind {
                JokerKind::BaseballCard if joker_rarity(other.kind) == 2 => Some(JokerEffect {
                    x_mult_mod: 1.5, // j_baseball extra = 1.5
                    ..Default::default()
                }),
                _ => None,
            },
            // card.lua:3601-3630 — Seltzer: one hand drunk per play; at 0
            // remaining it destroys itself (evaluate_play returns the slot
            // in `PlayResult::jokers_destroyed` for the caller to remove).
            JokerContext::After { .. } => match self.kind {
                JokerKind::Seltzer => {
                    if self.extra - 1.0 <= 0.0 {
                        Some(JokerEffect {
                            self_destruct: true,
                            ..Default::default()
                        })
                    } else {
                        self.extra -= 1.0;
                        Some(JokerEffect::default())
                    }
                }
                _ => None,
            },
            // card.lua:2603-2621 — Sixth Sense only. Any Some(_) means
            // "destroy" at the call site (truthy return in the Lua).
            JokerContext::DestroyingCard { .. } => None,
            // card.lua:2672-2707 — none in wave 1.
            JokerContext::RemovePlayingCards { .. } => None,
            // Integration-pass contexts (shop/consumable/blind flows) —
            // no wave-1 joker reacts to any of them.
            JokerContext::BuyingCard
            | JokerContext::SellingSelf
            | JokerContext::SellingCard
            | JokerContext::RerollShop
            | JokerContext::EndingShop
            | JokerContext::UsingConsumable { .. }
            | JokerContext::OpenBooster
            | JokerContext::SkippingBooster
            | JokerContext::PlayingCardAdded { .. }
            | JokerContext::SettingBlind { .. }
            | JokerContext::DebuffedHand
            | JokerContext::FirstHandDrawn => None,
            JokerContext::Before { hand } => self.before(hand, g),
            JokerContext::JokerMain { hand } => self.joker_main(hand, g, rng),
        }
    }

    /// `context.individual` + `cardarea == G.play` (card.lua:3065-3269).
    fn individual_play(&mut self, other: &Card, g: &JokerGlobals) -> Option<JokerEffect> {
        match self.kind {
            // card.lua:3136-3142 — Scary Face: face card scores +30 chips
            // (j_scary_face config extra = 30).
            JokerKind::ScaryFace if is_face(other, g.pareidolia) => Some(JokerEffect {
                chips: 30.0,
                ..Default::default()
            }),
            // card.lua:3143-3149 — Smiley Face: face card scores +5 mult
            // (j_smiley extra = 5).
            JokerKind::SmileyFace if is_face(other, g.pareidolia) => Some(JokerEffect {
                mult: 5.0,
                ..Default::default()
            }),
            // card.lua:3159-3166 — Scholar: Ace scores +20 chips +4 mult
            // (j_scholar extra = {chips = 20, mult = 4}).
            JokerKind::Scholar if get_id(other) == 14 => Some(JokerEffect {
                chips: 20.0,
                mult: 4.0,
                ..Default::default()
            }),
            // card.lua:3196-3205 — Even Steven: even rank 10 or below
            // scores +4 mult (j_even_steven extra = 4).
            JokerKind::EvenSteven
                if get_id(other) <= 10 && get_id(other) >= 0 && get_id(other) % 2 == 0 =>
            {
                Some(JokerEffect {
                    mult: 4.0,
                    ..Default::default()
                })
            }
            // card.lua:3206-3216 — Odd Todd: odd rank 10 or below, or Ace,
            // scores +31 chips (j_odd_todd extra = 31).
            JokerKind::OddTodd
                if (get_id(other) <= 10 && get_id(other) >= 0 && get_id(other) % 2 == 1)
                    || get_id(other) == 14 =>
            {
                Some(JokerEffect {
                    chips: 31.0,
                    ..Default::default()
                })
            }
            // card.lua:3217-3223 — effect == 'Suit Mult': +3 mult per
            // scoring card of the suit (extra = {s_mult = 3, suit}).
            JokerKind::GreedyJoker if is_suit(other, Suit::Diamonds, g.smeared) => {
                Some(JokerEffect {
                    mult: 3.0,
                    ..Default::default()
                })
            }
            JokerKind::LustyJoker if is_suit(other, Suit::Hearts, g.smeared) => {
                Some(JokerEffect {
                    mult: 3.0,
                    ..Default::default()
                })
            }
            JokerKind::WrathfulJoker if is_suit(other, Suit::Spades, g.smeared) => {
                Some(JokerEffect {
                    mult: 3.0,
                    ..Default::default()
                })
            }
            JokerKind::GluttonousJoker if is_suit(other, Suit::Clubs, g.smeared) => {
                Some(JokerEffect {
                    mult: 3.0,
                    ..Default::default()
                })
            }
            _ => None,
        }
    }

    /// `cardarea == G.jokers` + `context.before` (card.lua:3411-3569).
    fn before(&mut self, hand: &HandInfo, g: &JokerGlobals) -> Option<JokerEffect> {
        match self.kind {
            // card.lua:3525-3542 — Ride the Bus: reset mult to 0 if the
            // SCORING hand contains a face card (message only when it was
            // > 0), else gain extra (=1) with no return.
            JokerKind::RideTheBus => {
                let faces = hand.scoring.iter().any(|&i| is_face(&hand.full_hand[i], g.pareidolia));
                if faces {
                    let last_mult = self.mult;
                    self.mult = 0.0;
                    if last_mult > 0.0 {
                        return Some(JokerEffect::default());
                    }
                    None
                } else {
                    self.mult += 1.0; // j_ride_the_bus extra = 1
                    None
                }
            }
            // card.lua:3563-3569 — Green Joker: +extra.hand_add (=1) mult
            // on every hand played (unconditional).
            JokerKind::GreenJoker => {
                self.mult += 1.0; // extra.hand_add = 1
                Some(JokerEffect::default())
            }
            _ => None,
        }
    }

    /// `cardarea == G.jokers`, not before/after — the branch joker_main
    /// lands in (card.lua:3631-4058). Generic ability-field checks come
    /// first, in source order, then the name-keyed branches.
    fn joker_main(
        &mut self,
        hand: &HandInfo,
        g: &JokerGlobals,
        rng: &mut BalatroRng,
    ) -> Option<JokerEffect> {
        // card.lua:3653-3659 — generic x_mult (type-gated; '' passes).
        if self.x_mult > 1.0
            && self.hand_type.is_none_or(|t| hand.results.contains(t))
        {
            return Some(JokerEffect {
                x_mult_mod: self.x_mult,
                ..Default::default()
            });
        }
        // card.lua:3660-3665 — generic t_mult (Jolly/Zany/Mad/Crazy/Droll).
        if self.t_mult > 0.0 && self.hand_type.is_some_and(|t| hand.results.contains(t)) {
            return Some(JokerEffect {
                mult_mod: self.t_mult,
                ..Default::default()
            });
        }
        // card.lua:3666-3671 — generic t_chips (Sly/Wily/Clever/Devious/
        // Crafty).
        if self.t_chips > 0.0 && self.hand_type.is_some_and(|t| hand.results.contains(t)) {
            return Some(JokerEffect {
                chip_mod: self.t_chips,
                ..Default::default()
            });
        }
        match self.kind {
            // card.lua:3672-3677 — Half Joker: +20 mult if the PLAYED hand
            // has extra.size (=3) or fewer cards.
            JokerKind::HalfJoker if hand.full_hand.len() <= 3 => Some(JokerEffect {
                mult_mod: 20.0, // extra = {mult = 20, size = 3}
                ..Default::default()
            }),
            // card.lua:3678-3687 — Abstract Joker: +3 mult per joker
            // (counts every card in G.jokers with set == 'Joker', which is
            // all of ours, itself included).
            JokerKind::AbstractJoker => Some(JokerEffect {
                mult_mod: g.joker_count as f64 * 3.0, // extra = 3
                ..Default::default()
            }),
            // card.lua:3694-3699 — Mystic Summit: +15 mult when discards
            // remaining == extra.d_remaining (= 0).
            JokerKind::MysticSummit if g.discards_left == 0 => Some(JokerEffect {
                mult_mod: 15.0, // extra = {mult = 15, d_remaining = 0}
                ..Default::default()
            }),
            // card.lua:3700-3706 — Misprint: pseudorandom('misprint',
            // extra.min (=0), extra.max (=23)) mult, drawn HERE (one draw
            // per joker_main dispatch).
            JokerKind::Misprint => Some(JokerEffect {
                mult_mod: rng.randint_f64("misprint", 0, 23),
                ..Default::default()
            }),
            // card.lua:3707-3712 — Banner: +30 chips per discard remaining
            // (only when > 0).
            JokerKind::Banner if g.discards_left > 0 => Some(JokerEffect {
                chip_mod: g.discards_left as f64 * 30.0, // extra = 30
                ..Default::default()
            }),
            // card.lua:3731-3736 — Supernova: mult += total times the
            // scoring hand type has been played (G.GAME.hands[text].played,
            // which already includes this play — state_events.lua:574).
            JokerKind::Supernova => Some(JokerEffect {
                mult_mod: g.scoring_hand_played as f64,
                ..Default::default()
            }),
            // card.lua:3980-3985 — Joker: flat +ability.mult (= 4).
            JokerKind::Joker => Some(JokerEffect {
                mult_mod: self.mult,
                ..Default::default()
            }),
            // card.lua:3992-3997 — Ride the Bus: +accumulated mult if > 0.
            JokerKind::RideTheBus if self.mult > 0.0 => Some(JokerEffect {
                mult_mod: self.mult,
                ..Default::default()
            }),
            // card.lua:4010-4015 — Green Joker: +accumulated mult if > 0.
            JokerKind::GreenJoker if self.mult > 0.0 => Some(JokerEffect {
                mult_mod: self.mult,
                ..Default::default()
            }),
            _ => None,
        }
    }
}

/// The joker side of the discard flow
/// (`G.FUNCS.discard_cards_from_highlighted`, state_events.lua:394-409):
/// pre_discard per joker, then for each discarded card (in hand order) the
/// per-joker discard context. `discarded` is `G.hand.highlighted` sorted by
/// position. Card-destroying returns (`eval.remove`, Trading Card) are not
/// modeled yet — no wave-1 joker uses them.
pub fn on_discard(jokers: &mut [Joker], discarded: &[Card], g: &JokerGlobals, rng: &mut BalatroRng) {
    for j in 0..jokers.len() {
        calculate_joker_at(
            jokers,
            j,
            &JokerContext::PreDiscard { full_hand: discarded, hook: false },
            g,
            rng,
        );
    }
    for (i, card) in discarded.iter().enumerate() {
        // (Purple-seal consumable creation from calculate_seal({discard})
        // is not modeled — consumables don't exist in the sim yet.)
        for j in 0..jokers.len() {
            calculate_joker_at(
                jokers,
                j,
                &JokerContext::Discard {
                    other_card: card,
                    full_hand: discarded,
                    is_last: i == discarded.len() - 1,
                },
                g,
                rng,
            );
        }
    }
}
