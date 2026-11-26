//! `PublicView`: the ONLY door through which decision code sees the game.
//!
//! # Fairness contract
//!
//! The ESP may use what a player can see on the screen or look up in the game's
//! own UI: hand (face-down cards show a back), jokers, consumables, shop,
//! vouchers, money, the blind and its requirement, the boss once the blind-select
//! screen shows it, the tags on offer, hands/discards left, hand levels, the
//! multiset of cards still in the deck (the in-game deck view), the discard pile,
//! and anything the engine's exact score preview returns.
//!
//! It must NOT see: the draw order, any RNG state or stream, the identity of a
//! face-down card, or the contents of a future shop / pack / tag / boss.
//!
//! Enforcement is structural. [`PublicView`] holds the `&Game` in a PRIVATE field.
//! Rust privacy makes that field visible only inside this module and its child
//! module [`calc`]; every other module of the crate (all decision code) can only
//! call the accessors below, and none of them returns hidden information:
//!
//! * [`PublicView::hand`] masks face-down cards;
//! * [`PublicView::deck_pool`] / [`PublicView::full_deck`] return multisets in a
//!   canonical order (sorted by card identity), so neither the draw order nor
//!   which face-down slot holds which card can be read off them;
//! * the boss, skip tags and shop voucher of the NEXT ante are hidden in the
//!   post-boss window, exactly as the observation hides them
//!   (`Game::blind_requirements().boss_known` is the single predicate);
//! * `calc` (the only code that clones the `Game`) re-seeds every clone's RNG
//!   from a seed derived from public counters and, for anything that looks at
//!   unseen cards, re-samples them from the public pool (`tactics::sample_world`).
//!
//! `tests/fairness.rs` proves the contract end to end: the decision of a fresh
//! expert is bit-identical after `Game::determinize(seed)` re-samples the hidden
//! state, on thousands of states from real play, several seeds each.

pub mod calc;

use balatro_engine::card::{Card, Edition, Enhancement, Seal, Suit};
use balatro_engine::game::{
    BlindKind, BlindState, Game, JokerMeta, OwnedConsumable, PackState, State, Tag,
};
use balatro_engine::item_gen::ShopState;
use balatro_engine::jokers::Joker;
use balatro_engine::preview::BlindRequirements;
use balatro_engine::scoring::{BossState, HandLevels};

/// One card of the hand as the player sees it. A face-down card shows only its
/// back: `rank == 0` and every identity field is neutral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandCard {
    /// 2..=14 (J=11, Q=12, K=13, A=14); 0 when face down.
    pub rank: i32,
    pub suit: Suit,
    pub enh: Enhancement,
    pub edition: Option<Edition>,
    pub seal: Option<Seal>,
    pub debuff: bool,
    pub face_down: bool,
    /// Cerulean Bell: this card must be part of every play / discard.
    pub forced: bool,
    pub perma: f64,
}

impl HandCard {
    pub fn is_face(&self, pareidolia: bool) -> bool {
        self.rank >= 11 || (pareidolia && self.rank > 0)
    }
    pub fn chips(&self) -> f64 {
        match self.rank {
            0 => 0.0,
            11..=13 => 10.0,
            14 => 11.0,
            r => r as f64,
        }
    }
}

#[derive(Clone, Copy)]
pub struct PublicView<'a> {
    g: &'a Game,
}

impl<'a> PublicView<'a> {
    pub fn new(g: &'a Game) -> PublicView<'a> {
        PublicView { g }
    }

    // ---- scalars ---------------------------------------------------------
    pub fn state(&self) -> State {
        self.g.state
    }
    pub fn ante(&self) -> i32 {
        self.g.ante
    }
    pub fn round(&self) -> i32 {
        self.g.round
    }
    pub fn win_ante(&self) -> i32 {
        self.g.win_ante
    }
    pub fn stake(&self) -> u8 {
        self.g.stake
    }
    pub fn dollars(&self) -> f64 {
        self.g.dollars
    }
    pub fn bankrupt_at(&self) -> f64 {
        self.g.bankrupt_at
    }
    /// Dollars that can be spent right now (money above the bankruptcy floor).
    pub fn spendable(&self) -> f64 {
        self.g.dollars - self.g.bankrupt_at
    }
    pub fn hands_left(&self) -> u32 {
        self.g.hands_left
    }
    pub fn discards_left(&self) -> u32 {
        self.g.discards_left
    }
    /// Hands / discards a fresh round starts with (the round-reset counts).
    pub fn hands_per_round(&self) -> u32 {
        self.g.round_resets_hands
    }
    pub fn discards_per_round(&self) -> u32 {
        self.g.round_resets_discards
    }
    pub fn hands_played_this_round(&self) -> u32 {
        self.g.hands_played_this_round
    }
    pub fn hand_size(&self) -> usize {
        self.g.hand_limit()
    }
    pub fn joker_slots(&self) -> usize {
        self.g.joker_slots.max(0) as usize
    }
    pub fn consumable_slots(&self) -> usize {
        self.g.consumable_slots
    }
    pub fn interest_cap(&self) -> f64 {
        self.g.interest_cap
    }
    pub fn interest_amount(&self) -> f64 {
        self.g.interest_amount
    }
    pub fn no_interest(&self) -> bool {
        self.g.no_interest
    }
    pub fn money_per_hand(&self) -> f64 {
        self.g.money_per_hand
    }
    pub fn skips(&self) -> u32 {
        self.g.skips
    }
    pub fn round_chips(&self) -> f64 {
        self.g.chips
    }
    pub fn reroll_cost(&self) -> f64 {
        self.g.reroll_cost
    }
    pub fn free_rerolls(&self) -> i64 {
        self.g.free_rerolls
    }
    pub fn round_eval_dollars(&self) -> f64 {
        self.g.round_eval_dollars
    }
    pub fn hands_played_total(&self) -> u32 {
        self.g.hands_played_total
    }
    pub fn deck_id(&self) -> u8 {
        self.g.deck_id
    }
    pub fn most_played(&self) -> balatro_engine::hand_eval::HandType {
        self.g.most_played
    }
    pub fn planets_used(&self) -> usize {
        self.g.planets_used.len()
    }
    pub fn tarots_used_total(&self) -> u32 {
        self.g.tarot_used_total
    }
    pub fn prob_normal(&self) -> f64 {
        self.g.prob_normal
    }
    /// Stake stickers enabled in the shop (Black: eternal, Orange: perishable,
    /// Gold: rental).
    pub fn eternals_enabled(&self) -> bool {
        self.g.item_ctx.enable_eternals_in_shop
    }
    pub fn perishables_enabled(&self) -> bool {
        self.g.item_ctx.enable_perishables_in_shop
    }
    pub fn rentals_enabled(&self) -> bool {
        self.g.item_ctx.enable_rentals_in_shop
    }
    /// The stake's small-blind payout is 0 (stake >= 2).
    pub fn small_blind_pays(&self) -> bool {
        self.g.stake < 2
    }

    // ---- cards -----------------------------------------------------------
    /// The hand as shown on screen (face-down identities masked).
    pub fn hand(&self) -> Vec<HandCard> {
        self.g
            .hand
            .iter()
            .map(|c| {
                if c.face_down {
                    HandCard {
                        rank: 0,
                        suit: Suit::Spades,
                        enh: Enhancement::None,
                        edition: None,
                        seal: None,
                        debuff: false,
                        face_down: true,
                        forced: c.forced_selection,
                        perma: 0.0,
                    }
                } else {
                    HandCard {
                        rank: c.id,
                        suit: c.suit,
                        enh: c.enhancement,
                        edition: c.edition,
                        seal: c.seal,
                        debuff: c.debuff,
                        face_down: false,
                        forced: c.forced_selection,
                        perma: c.perma_bonus,
                    }
                }
            })
            .collect()
    }
    pub fn hand_len(&self) -> usize {
        self.g.hand.len()
    }
    pub fn n_face_down(&self) -> usize {
        self.g.hand.iter().filter(|c| c.face_down).count()
    }
    /// The discard pile (public: you saw those cards go).
    pub fn discard_pile(&self) -> Vec<Card> {
        canonical(self.g.discard_pile.iter().copied().collect())
    }
    /// Cards whose position the player cannot know: the draw pile plus every
    /// face-down hand card, as a canonically ordered multiset. This is the
    /// in-game deck view ("remaining") with face-down cards pooled back in.
    pub fn deck_pool(&self) -> Vec<Card> {
        let mut v: Vec<Card> = self.g.deck.cards.iter().copied().collect();
        v.extend(self.g.hand.iter().filter(|c| c.face_down).copied());
        for c in v.iter_mut() {
            c.face_down = false;
            c.forced_selection = false;
        }
        canonical(v)
    }
    /// Number of cards in the draw pile (public) as the deck view counts them.
    pub fn draw_pile_len(&self) -> usize {
        self.g.deck.cards.len()
    }
    /// Every playing card the run owns (draw pile + hand + discards), canonical
    /// multiset ("Full Deck" in the deck view).
    pub fn full_deck(&self) -> Vec<Card> {
        let mut v: Vec<Card> = Vec::with_capacity(60);
        v.extend(self.g.deck.cards.iter().copied());
        v.extend(self.g.hand.iter().copied());
        v.extend(self.g.discard_pile.iter().copied());
        for c in v.iter_mut() {
            c.face_down = false;
            c.forced_selection = false;
            c.debuff = false;
        }
        canonical(v)
    }

    // ---- jokers / consumables -------------------------------------------
    pub fn jokers(&self) -> &[Joker] {
        &self.g.jokers
    }
    pub fn joker_keys(&self) -> Vec<&'static str> {
        self.g.jokers.iter().map(|j| j.kind.key()).collect()
    }
    pub fn has_joker(&self, key: &str) -> bool {
        self.g.jokers.iter().any(|j| j.kind.key() == key)
    }
    pub fn joker_meta(&self) -> &[JokerMeta] {
        &self.g.joker_meta
    }
    pub fn joker_sell_value(&self, i: usize) -> f64 {
        self.g.joker_sell_value(i)
    }
    pub fn consumables(&self) -> &[OwnedConsumable] {
        &self.g.consumables
    }
    pub fn consumable_sell_value(&self, i: usize) -> f64 {
        self.g.consumable_sell_value(i)
    }
    pub fn levels(&self) -> &HandLevels {
        &self.g.levels
    }
    pub fn owned_vouchers(&self) -> &std::collections::HashSet<String> {
        &self.g.item_ctx.used_vouchers
    }
    pub fn has_voucher(&self, key: &str) -> bool {
        self.g.item_ctx.used_vouchers.contains(key)
    }
    /// The Idol / Mail-In Rebate / Ancient Joker / Castle targets (printed on
    /// those cards).
    pub fn idol_card(&self) -> Option<(i32, Suit)> {
        self.g.idol_card
    }
    pub fn ancient_suit(&self) -> Option<Suit> {
        self.g.ancient_suit
    }
    pub fn castle_suit(&self) -> Option<Suit> {
        self.g.castle_suit
    }
    pub fn mail_rank(&self) -> Option<i32> {
        self.g.mail_rank_id
    }

    // ---- shop / packs ----------------------------------------------------
    pub fn shop(&self) -> Option<&ShopState> {
        self.g.shop.as_ref()
    }
    pub fn pack(&self) -> Option<&PackState> {
        self.g.pack.as_ref()
    }

    // ---- blinds ----------------------------------------------------------
    pub fn blind_kind(&self) -> Option<BlindKind> {
        self.g.blind.as_ref().map(|b| b.kind)
    }
    pub fn blind_chips(&self) -> f64 {
        self.g.blind.as_ref().map(|b| b.chips).unwrap_or(0.0)
    }
    pub fn blind_dollars(&self) -> f64 {
        self.g.blind.as_ref().map(|b| b.dollars).unwrap_or(0.0)
    }
    /// Boss state of the blind being played (only for a boss blind in play).
    pub fn boss_state(&self) -> Option<&BossState> {
        self.g.blind.as_ref().and_then(|b| b.boss.as_ref())
    }
    pub fn blind_states(&self) -> [BlindState; 3] {
        self.g.blind_states
    }
    /// Chip requirements of this ante's Small / Big / Boss blind and whether
    /// the boss entry is the real one (see `Game::blind_requirements`).
    pub fn requirements(&self) -> BlindRequirements {
        self.g.blind_requirements()
    }
    /// This ante's boss key, only once the game has shown it (blind-select
    /// screen onwards; hidden in the post-boss shop window).
    pub fn boss_key(&self) -> Option<&str> {
        if self.g.blind_requirements().boss_known {
            Some(self.g.boss.as_str())
        } else {
            None
        }
    }
    /// Is the next ante's information (boss, skip tags) still unrevealed?
    pub fn next_ante_hidden(&self) -> bool {
        matches!(self.g.state, State::Shop | State::PackOpen)
            && !self.g.blind_requirements().boss_known
    }
    pub fn tag_small(&self) -> Option<&str> {
        (!self.next_ante_hidden()).then_some(self.g.tag_small.as_str())
    }
    pub fn tag_big(&self) -> Option<&str> {
        (!self.next_ante_hidden()).then_some(self.g.tag_big.as_str())
    }
    pub fn tags(&self) -> &[Tag] {
        &self.g.tags
    }
    /// Which blind the blind-select screen will offer next.
    pub fn blind_on_deck(&self) -> BlindKind {
        let live = |s: BlindState| {
            s != BlindState::Defeated && s != BlindState::Skipped && s != BlindState::Hide
        };
        if live(self.g.blind_states[0]) {
            BlindKind::Small
        } else if live(self.g.blind_states[1]) {
            BlindKind::Big
        } else {
            BlindKind::Boss
        }
    }
}

impl<'a> PublicView<'a> {
    /// `G.GAME.unused_discards` (the Garbage Tag reads it): discards left
    /// unused at round ends so far, a running counter the player can keep.
    pub fn unused_discards(&self) -> u32 {
        self.g.unused_discards
    }
    /// The hand an Orbital tag on the Small / Big blind would upgrade (it is
    /// printed on the tag). Only meaningful on the blind-select screen.
    pub fn orbital_hand(&self, kind: BlindKind) -> Option<balatro_engine::hand_eval::HandType> {
        (self.g.state == State::BlindSelect).then(|| self.g.orbital_choices[kind as usize])
    }
    /// Is the boss of the blind in play disabled?
    pub fn boss_disabled(&self) -> bool {
        self.boss_state().map(|b| b.disabled).unwrap_or(false)
    }
    /// Bosses defeated so far.
    pub fn bosses_beaten(&self) -> i32 {
        self.g.ante - 1 + (self.g.blind_states[2] == BlindState::Defeated) as i32
    }
    /// Joker order the engine's hand-independent macro would seat (public
    /// information only): `order[k]` = current slot of the joker for slot `k`.
    pub fn macro_order(&self) -> Option<Vec<usize>> {
        calc::macro_order(self)
    }
}

/// Canonical order of a card multiset: by identity, never by position.
fn canonical(mut v: Vec<Card>) -> Vec<Card> {
    v.sort_by_key(|c| {
        (
            c.id,
            c.suit as u8,
            c.enhancement as u8,
            c.edition.map(|e| e as u8 + 1).unwrap_or(0),
            c.seal.map(|s| s as u8 + 1).unwrap_or(0),
            c.perma_bonus.to_bits(),
            c.sort_id,
        )
    });
    v
}
