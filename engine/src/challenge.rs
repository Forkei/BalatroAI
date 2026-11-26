//! The 20 challenges (`vendor/balatro_src/challenges.lua`): definitions, the
//! Challenge Deck, the restrictions and the rules a run carries.
//!
//! The definitions themselves are GENERATED (`challenge_data.rs`, by
//! `tools/extract_content/extract_challenges.py`); this module holds their
//! types and the logic that turns one definition into the pieces
//! `Game::new_run_challenge` assembles, in the order `Game:start_run`'s
//! `args.challenge` branch does (game.lua:2063-2148, deck build 2328-2375):
//!
//! 1. Back `b_challenge` (game.lua:644, `config = {}`: no discards bonus, so the
//!    run starts with 3), stake 1 (`G.FUNCS.start_challenge_run`,
//!    button_callbacks.lua:1849).
//! 2. The kit (`jokers` with `edition` / `eternal` / `pinned`, `consumeables`,
//!    `vouchers`): [`challenge_kit`] feeds `Game::apply_start_kit`.
//! 3. `rules.modifiers` REPLACE `starting_params[id]` (game.lua:2104; they run
//!    after the stake ladder and the Back, so they also erase Blue stake's
//!    discard and the deck deltas). The engine honours `dollars`, `hands`,
//!    `discards`, `joker_slots`, `hand_size`, `consumable_slots`, `reroll_cost`.
//! 4. `rules.custom` into `G.GAME.modifiers` / `no_blind_reward` / `joker_rate`
//!    (game.lua:2107-2125): parsed into [`ChallengeRules`] exactly as the Lua
//!    dispatch does, and STORED. This module only parses; the engine acts on the
//!    rules where the Lua reads them (see [`ChallengeRules`]): the money and shop
//!    rules (`no_reward*`, `no_extra_hand_money`, `no_interest`, `no_shop_jokers`,
//!    `inflation`, `discard_cost`, `all_eternal`, `set_eternal_ante`,
//!    `set_joker_slots_ante`) are built (the development log 29.26, package 2), and so are the
//!    hand and scoring rules of package 3: `chips_dollar_cap` (`scoring::mod_chips`, the preview),
//!    `flipped_cards` (`Game::flipped_cards_roll`), `debuff_played_cards` (`Card::perma_debuff`) and
//!    `minus_hand_size_per_X_dollar` (`Game::luxury_sync`). All 20 challenges act.
//! 5. `restrictions` into `G.GAME.banned_keys` (game.lua:2127-2148): every
//!    `banned_cards` id and `ids` member, every `banned_tags` id, every
//!    `banned_other` id ([`banned_keys`]). The pools already apply the set as the
//!    Lua does (`item_gen.rs`: UNAVAILABLE entries keep their place, packs and
//!    bosses are removed).
//! 6. The deck ([`build_challenge_deck`], game.lua:2328-2375): the challenge's own
//!    `cards` list, or the 52 P_CARDS filtered by `yes_ranks` / `no_ranks` /
//!    `yes_suits` / `no_suits` with the deck-wide enhancement / edition / seal;
//!    sorted by the byte string `s..r..e..d..g`; created in that order (each
//!    `emplace` puts the card at the FRONT of the deck, so the deck is the
//!    reverse of the sorted order before the shuffle).

use crate::card::{Card, Edition as CardEdition, Enhancement, Seal};
use crate::deck::{rank_from_letter, suit_from_letter, Deck};
use crate::start_kit::{KitJoker, StartKit};
use std::collections::BTreeMap;

/// One `jokers` entry of a challenge.
#[derive(Clone, Copy, Debug)]
pub struct ChJoker {
    pub id: &'static str,
    pub edition: Option<&'static str>,
    pub eternal: bool,
    pub pinned: bool,
}

/// The `value` of a custom rule: absent, a number or a string.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RuleValue {
    None,
    Num(f64),
    Str(&'static str),
}

/// One `rules.custom` entry.
#[derive(Clone, Copy, Debug)]
pub struct CustomRule {
    pub id: &'static str,
    pub value: RuleValue,
}

/// One `rules.modifiers` entry (`starting_params[id] = value`).
#[derive(Clone, Copy, Debug)]
pub struct Modifier {
    pub id: &'static str,
    pub value: f64,
}

/// One card prototype of a challenge deck (`{s='D', r='T', e='m_stone', d=..., g=...}`).
#[derive(Clone, Copy, Debug)]
pub struct Proto {
    pub s: &'static str,
    pub r: &'static str,
    pub e: Option<&'static str>,
    pub d: Option<&'static str>,
    pub g: Option<&'static str>,
}

/// A challenge's `deck` table.
#[derive(Clone, Copy, Debug)]
pub struct DeckDef {
    /// `type`: always "Challenge Deck".
    pub kind: &'static str,
    pub cards: Option<&'static [Proto]>,
    pub enhancement: Option<&'static str>,
    pub edition: Option<&'static str>,
    pub gold_seal: Option<&'static str>,
    pub yes_ranks: Option<&'static [&'static str]>,
    pub no_ranks: Option<&'static [&'static str]>,
    pub yes_suits: Option<&'static [&'static str]>,
    pub no_suits: Option<&'static [&'static str]>,
}

/// One banned entry: `id`, plus the extra `ids` it stands for (a pack family).
#[derive(Clone, Copy, Debug)]
pub struct Ban {
    pub id: &'static str,
    pub ids: &'static [&'static str],
}

/// One challenge of `G.CHALLENGES`.
#[derive(Clone, Copy, Debug)]
pub struct ChallengeDef {
    pub id: &'static str,
    pub name: &'static str,
    pub jokers: &'static [ChJoker],
    /// `consumeables` (the Lua key's spelling).
    pub consumables: &'static [&'static str],
    pub vouchers: &'static [&'static str],
    pub custom: &'static [CustomRule],
    pub modifiers: &'static [Modifier],
    pub deck: DeckDef,
    pub banned_cards: &'static [Ban],
    pub banned_tags: &'static [Ban],
    pub banned_other: &'static [Ban],
}

pub use crate::challenge_data::CHALLENGES;

/// The challenge with this id (`c_rich_1`, ...).
pub fn challenge_by_id(id: &str) -> Option<&'static ChallengeDef> {
    CHALLENGES.iter().find(|c| c.id == id)
}

/// `get_challenge_int_from_id` (misc_functions.lua:1861-1866): 0-based position in
/// `G.CHALLENGES`.
pub fn challenge_index(id: &str) -> Option<usize> {
    CHALLENGES.iter().position(|c| c.id == id)
}

/// Index of `b_challenge` in `content::BACKS` (the Challenge Deck; `Game::deck_id` of a
/// challenge run). The 15 selectable Backs are 0..=14.
pub const CHALLENGE_DECK_IDX: u8 = 15;

/// The three blind types `no_blind_reward` is keyed by (`Blind:get_type`).
pub const BLIND_TYPES: [&str; 3] = ["Small", "Big", "Boss"];

/// What a challenge run carries besides its start kit: the rules, parsed as
/// `Game:start_run` does (game.lua:2107-2125) and held in ONE place. A rule acts
/// by reading it from here (`Game::challenge`, `Game::challenge_rule`,
/// `Game::no_blind_reward`); this module only parses and stores.
///
/// The Lua dispatch, per `rules.custom` entry, in this order:
/// 1. `no_reward`: `no_blind_reward.{Small, Big, Boss} = true`;
/// 2. `no_reward_specific`: `no_blind_reward[value] = true` (entries accumulate);
/// 3. any other id with a `value`: `G.GAME.modifiers[id] = value`;
/// 4. `no_shop_jokers` (no value): `G.GAME.joker_rate = 0` (NOT a modifier);
/// 5. anything else: `G.GAME.modifiers[id] = true`.
///
/// The rules, with the Lua site that reads each (the development log 29.26 has the
/// full table): `no_reward*` (blind.lua:84), `no_extra_hand_money`
/// (state_events.lua:1165), `no_interest` (:1191), `chips_dollar_cap`
/// (misc_functions.lua:684), `flipped_cards` (cardarea.lua:600),
/// `minus_hand_size_per_X_dollar` (cardarea.lua:243), `all_eternal`
/// (common_events.lua:2133), `debuff_played_cards` (state_events.lua:1077),
/// `set_eternal_ante` / `set_joker_slots_ante` (state_events.lua:238-247),
/// `inflation` (button_callbacks.lua:2455 and others), `no_shop_jokers`
/// (UI_definitions.lua:765), `discard_cost` (state_events.lua:432).
#[derive(Clone, Debug)]
pub struct ChallengeRules {
    /// The challenge this run plays.
    pub def: &'static ChallengeDef,
    /// `G.GAME.modifiers.no_blind_reward` for Small, Big, Boss (the stake ladder's own
    /// Small entry is NOT in here: it stays the engine's stake rule).
    pub no_blind_reward: [bool; 3],
    /// `G.GAME.modifiers[id]` for every custom rule that sets one: `true` is
    /// `RuleValue::None`, a valued rule is its number / string.
    pub modifiers: BTreeMap<&'static str, RuleValue>,
    /// `no_shop_jokers` was listed: `G.GAME.joker_rate = 0`.
    pub joker_rate_zero: bool,
}

impl ChallengeRules {
    /// Parse `def.custom` as game.lua:2107-2125 does.
    pub fn parse(def: &'static ChallengeDef) -> ChallengeRules {
        let mut r = ChallengeRules {
            def,
            no_blind_reward: [false; 3],
            modifiers: BTreeMap::new(),
            joker_rate_zero: false,
        };
        for rule in def.custom {
            if rule.id == "no_reward" {
                r.no_blind_reward = [true; 3];
            } else if rule.id == "no_reward_specific" {
                if let RuleValue::Str(kind) = rule.value {
                    let i = BLIND_TYPES
                        .iter()
                        .position(|t| *t == kind)
                        .unwrap_or_else(|| panic!("no_reward_specific: unknown blind type {kind:?}"));
                    r.no_blind_reward[i] = true;
                } else {
                    // `no_blind_reward[nil] = true` would be a Lua error.
                    panic!("no_reward_specific needs a blind type");
                }
            } else if rule.value != RuleValue::None {
                r.modifiers.insert(rule.id, rule.value);
            } else if rule.id == "no_shop_jokers" {
                r.joker_rate_zero = true;
            } else {
                r.modifiers.insert(rule.id, RuleValue::None);
            }
        }
        r
    }

    /// `G.GAME.modifiers[id]` is set (true or a value).
    pub fn has(&self, id: &str) -> bool {
        self.modifiers.contains_key(id)
    }

    /// `G.GAME.modifiers[id]` as a number (rules with a numeric `value`).
    pub fn num(&self, id: &str) -> Option<f64> {
        match self.modifiers.get(id) {
            Some(RuleValue::Num(x)) => Some(*x),
            _ => None,
        }
    }

    /// `rules.modifiers[id]` of the definition (the replaced `starting_params`).
    pub fn starting_param(&self, id: &str) -> Option<f64> {
        starting_param(self.def, id)
    }
}

impl crate::game::Game {
    /// `G.GAME.modifiers[id]` of a challenge run (a custom rule, set to `true` or to its value).
    /// False in a plain run.
    #[inline]
    pub fn challenge_rule(&self, id: &str) -> bool {
        self.challenge.as_ref().is_some_and(|c| c.has(id))
    }

    /// `G.GAME.modifiers.no_blind_reward[type]` (blind.lua:84): the table the Red stake (the
    /// Small blind pays nothing from stake 2, game.lua:2050-2052) and the challenge rules
    /// `no_reward` / `no_reward_specific` (game.lua:2109-2116) share. `Blind:set_blind` zeroes
    /// `Blind.dollars` for a type whose entry is set; the hands, interest and tag rows of the
    /// round evaluation are separate rules.
    pub fn no_blind_reward(&self, kind: crate::game::BlindKind) -> bool {
        (kind == crate::game::BlindKind::Small && self.stake >= 2)
            || self.challenge.as_ref().is_some_and(|c| c.no_blind_reward[kind as usize])
    }
}

/// `rules.modifiers[id]` of a definition: the LAST entry wins (`for k, v in ipairs`
/// assigns in order).
pub fn starting_param(def: &ChallengeDef, id: &str) -> Option<f64> {
    def.modifiers.iter().rev().find(|m| m.id == id).map(|m| m.value)
}

/// The modifier ids the engine knows how to apply to the start (`starting_params`
/// fields the start reads). Anything else would silently do nothing in the engine
/// while the Lua stores it, so [`Game::new_run_challenge`] refuses it.
pub const SUPPORTED_MODIFIERS: [&str; 7] =
    ["dollars", "hands", "discards", "joker_slots", "hand_size", "consumable_slots", "reroll_cost"];

/// The start kit of a challenge: its jokers (with `pinned`), consumables and vouchers. The
/// money is NOT part of it: `rules.modifiers.dollars` replaces the start money as a
/// whole (`Game::new_run_challenge` applies it).
pub fn challenge_kit(def: &ChallengeDef) -> StartKit {
    StartKit {
        jokers: def
            .jokers
            .iter()
            .map(|j| KitJoker {
                key: j.id.to_string(),
                edition: j.edition.map(|e| {
                    crate::start_kit::parse_edition(e)
                        .unwrap_or_else(|| panic!("challenge joker edition {e:?}"))
                }),
                eternal: j.eternal,
                pinned: j.pinned,
            })
            .collect(),
        consumables: def.consumables.iter().map(|s| s.to_string()).collect(),
        vouchers: def.vouchers.iter().map(|s| s.to_string()).collect(),
        dollars: 0.0,
    }
}

/// `G.GAME.banned_keys` of a challenge (game.lua:2127-2148): `banned_cards` ids and every
/// `ids` member, `banned_tags` ids, `banned_other` ids (`type` is ignored), in file order.
pub fn banned_keys(def: &ChallengeDef) -> Vec<&'static str> {
    let mut out = Vec::new();
    for b in def.banned_cards {
        out.push(b.id);
        out.extend_from_slice(b.ids);
    }
    for b in def.banned_tags {
        out.push(b.id);
    }
    for b in def.banned_other {
        out.push(b.id);
    }
    out
}

fn enhancement_from_key(key: &str) -> Enhancement {
    match key {
        "m_bonus" => Enhancement::Bonus,
        "m_mult" => Enhancement::Mult,
        "m_wild" => Enhancement::Wild,
        "m_glass" => Enhancement::Glass,
        "m_steel" => Enhancement::Steel,
        "m_stone" => Enhancement::Stone,
        "m_gold" => Enhancement::Gold,
        "m_lucky" => Enhancement::Lucky,
        "c_base" => Enhancement::None,
        k => panic!("challenge deck: unknown enhancement {k:?}"),
    }
}

fn edition_from_key(key: &str) -> CardEdition {
    match key {
        "foil" => CardEdition::Foil,
        "holo" => CardEdition::Holo,
        "polychrome" => CardEdition::Polychrome,
        "negative" => CardEdition::Negative,
        k => panic!("challenge deck: unknown edition {k:?}"),
    }
}

fn seal_from_key(key: &str) -> Seal {
    match key {
        "Gold" => Seal::Gold,
        "Red" => Seal::Red,
        "Blue" => Seal::Blue,
        "Purple" => Seal::Purple,
        k => panic!("challenge deck: unknown seal {k:?}"),
    }
}

/// The card prototypes of a challenge deck, BEFORE the sort (game.lua:2328-2365):
/// `deck.cards` as listed, or the 52 P_CARDS (any order: the sort fixes it) through the
/// filters, with the deck-wide `enhancement` / `edition` / `gold_seal`.
pub fn challenge_protos(def: &ChallengeDef) -> Vec<Proto> {
    let de = &def.deck;
    if let Some(cards) = de.cards {
        return cards.to_vec();
    }
    let mut out = Vec::new();
    for s in ["C", "D", "H", "S"] {
        for r in ["2", "3", "4", "5", "6", "7", "8", "9", "A", "J", "K", "Q", "T"] {
            let has = |set: Option<&'static [&'static str]>, x: &str| set.is_some_and(|l| l.contains(&x));
            if de.yes_ranks.is_some() && !has(de.yes_ranks, r) {
                continue;
            }
            if has(de.no_ranks, r) {
                continue;
            }
            if de.yes_suits.is_some() && !has(de.yes_suits, s) {
                continue;
            }
            if has(de.no_suits, s) {
                continue;
            }
            out.push(Proto { s, r, e: de.enhancement, d: de.edition, g: de.gold_seal });
        }
    }
    out
}

/// `table.sort` key of game.lua:2367-2369: `s..r..e..d..g`, a missing part `''`.
fn proto_key(p: &Proto) -> String {
    format!("{}{}{}{}{}", p.s, p.r, p.e.unwrap_or(""), p.d.unwrap_or(""), p.g.unwrap_or(""))
}

/// The Challenge Deck as `Game:start_run` builds it (game.lua:2328-2375,
/// `card_from_control` misc_functions.lua:1625-1632): protos sorted by their byte string,
/// then one card per proto in that order, each `emplace`d at the front of the deck
/// (cardarea.lua:33-34) with its `sort_id` / `unique_val` from the creation counter.
/// `next_card_index` is the run's creation counter (0 at run start); the advanced counter is
/// returned. The sort is not stable in the Lua, but only identical protos compare equal and
/// they build identical cards.
pub fn build_challenge_deck(def: &ChallengeDef, mut next_card_index: u64) -> (Deck, u64) {
    let mut protos = challenge_protos(def);
    protos.sort_by_key(proto_key);
    let mut deck = Deck::default();
    for p in &protos {
        next_card_index += 1;
        let b = p.r.as_bytes();
        assert!(b.len() == 1 && p.s.len() == 1, "bad challenge card {}{}", p.s, p.r);
        let mut c = Card::new(
            rank_from_letter(b[0] as char),
            suit_from_letter(p.s.as_bytes()[0] as char),
        );
        c.sort_id = next_card_index;
        c.unique_val = 1.0 - (next_card_index as f64) / 1603301.0;
        c.enhancement = p.e.map_or(Enhancement::None, enhancement_from_key);
        c.edition = p.d.map(edition_from_key);
        c.seal = p.g.map(seal_from_key);
        deck.emplace_front(c);
    }
    (deck, next_card_index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twenty_challenges_in_file_order() {
        assert_eq!(CHALLENGES.len(), 20);
        assert_eq!(CHALLENGES[0].id, "c_omelette_1");
        assert_eq!(CHALLENGES[19].id, "c_jokerless_1");
        assert_eq!(challenge_index("c_rich_1"), Some(2));
        assert!(CHALLENGES.iter().all(|c| c.deck.kind == "Challenge Deck"));
    }

    #[test]
    fn deck_sizes_and_sort() {
        let size = |id: &str| build_challenge_deck(challenge_by_id(id).unwrap(), 0).0.cards.len();
        assert_eq!(size("c_omelette_1"), 52);
        assert_eq!(size("c_city_1"), 52);
        assert_eq!(size("c_mad_world_1"), 32);
        // Medusa: stone cards sort after their plain-suit neighbours by the full proto string
        // (`DA` < `DJm_stone` < `DKm_stone` < `DQm_stone` < `DT` in each suit).
        let mut keys: Vec<String> = challenge_protos(challenge_by_id("c_medusa_1").unwrap())
            .iter()
            .map(proto_key)
            .collect();
        keys.sort();
        assert_eq!(&keys[8..13], &["CA", "CJm_stone", "CKm_stone", "CQm_stone", "CT"]);
    }

    #[test]
    fn custom_rules_dispatch_like_start_run() {
        let r = ChallengeRules::parse(challenge_by_id("c_omelette_1").unwrap());
        assert_eq!(r.no_blind_reward, [true, true, true]);
        assert!(r.has("no_extra_hand_money") && r.has("no_interest"));
        let r = ChallengeRules::parse(challenge_by_id("c_cruelty_1").unwrap());
        assert_eq!(r.no_blind_reward, [true, true, false]);
        let r = ChallengeRules::parse(challenge_by_id("c_jokerless_1").unwrap());
        assert!(r.joker_rate_zero && !r.has("no_shop_jokers"));
        let r = ChallengeRules::parse(challenge_by_id("c_xray_1").unwrap());
        assert_eq!(r.num("flipped_cards"), Some(4.0));
        let r = ChallengeRules::parse(challenge_by_id("c_golden_needle_1").unwrap());
        assert_eq!(r.num("discard_cost"), Some(1.0));
        assert_eq!(r.starting_param("dollars"), Some(10.0));
    }

    #[test]
    fn supported_modifiers_cover_every_challenge() {
        for c in CHALLENGES {
            for m in c.modifiers {
                assert!(SUPPORTED_MODIFIERS.contains(&m.id), "{} uses {}", c.id, m.id);
            }
        }
    }

    #[test]
    fn bans_include_the_ids_members() {
        let k = banned_keys(challenge_by_id("c_fragile_1").unwrap());
        assert!(k.contains(&"p_standard_mega_2") && k.contains(&"tag_standard"));
        let k = banned_keys(challenge_by_id("c_jokerless_1").unwrap());
        assert!(k.contains(&"p_buffoon_mega_1") && k.contains(&"bl_final_leaf") && k.contains(&"c_soul"));
    }
}
