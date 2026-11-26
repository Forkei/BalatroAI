//! Starting-deck construction, shuffling, and draw/hand semantics.
//!
//! References:
//! - game.lua:2338-2375 — card_protos loop + deterministic sort (line 2367)
//! - misc_functions.lua:206-217 — `pseudoshuffle` (sort_id pre-sort + Fisher-Yates
//!   over the *global* math.random state)
//! - misc_functions.lua:1625-1632 — `card_from_control` (deck emplace at front)
//! - cardarea.lua:32-91 — deck emplaces at index 1, removes from the end;
//!   hand appends and auto-sorts `'desc'` after each draw
//!   (state_events.lua:370-376 → common_events draw_card with sort=true;
//!   cardarea.lua:23 default sort, :578-582 comparators)

use crate::card::{Card, Suit};
use crate::rng::BalatroRng;

/// Suit letters in P_CARDS keys ("S_A" etc.).
pub fn suit_letter(s: Suit) -> char {
    match s {
        Suit::Spades => 'S',
        Suit::Hearts => 'H',
        Suit::Clubs => 'C',
        Suit::Diamonds => 'D',
    }
}

pub fn suit_from_letter(c: char) -> Suit {
    match c {
        'S' => Suit::Spades,
        'H' => Suit::Hearts,
        'C' => Suit::Clubs,
        'D' => Suit::Diamonds,
        _ => panic!("bad suit letter {c}"),
    }
}

/// Rank letters in P_CARDS keys.
pub fn rank_letter(id: i32) -> char {
    match id {
        2..=9 => (b'0' + id as u8) as char,
        10 => 'T',
        11 => 'J',
        12 => 'Q',
        13 => 'K',
        14 => 'A',
        _ => panic!("bad rank id {id}"),
    }
}

pub fn rank_from_letter(c: char) -> i32 {
    match c {
        '2'..='9' => (c as u8 - b'0') as i32,
        'T' => 10,
        'J' => 11,
        'Q' => 12,
        'K' => 13,
        'A' => 14,
        _ => panic!("bad rank letter {c}"),
    }
}

/// The 52 standard card protos in the order the game creates them:
/// collected from P_CARDS (any order), then sorted by the concatenated
/// string `s..r` (game.lua:2367-2369). ASCII order puts 'A' between '9'
/// and 'J', and 'T' (ten) last within a suit.
pub fn standard_protos() -> Vec<(Suit, i32)> {
    let mut protos = Vec::with_capacity(52);
    for s in ['C', 'D', 'H', 'S'] {
        for r in ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A'] {
            protos.push((s, r));
        }
    }
    protos.sort_by_key(|&(s, r)| [s as u8, r as u8]);
    protos
        .into_iter()
        .map(|(s, r)| (suit_from_letter(s), rank_from_letter(r)))
        .collect()
}

/// A card area with deck semantics: `emplace` inserts at the front
/// (cardarea.lua:33-34), `remove_card` takes from the end (cardarea.lua:76-77).
#[derive(Debug, Default, Clone)]
pub struct Deck {
    pub cards: Vec<Card>,
}

impl Deck {
    /// Build the standard 52-card starting deck. `next_card_index` is the
    /// run's card-creation counter (used for sort_id / unique_val); pass 0
    /// at run start and reuse the returned counter for later card creation.
    pub fn standard(mut next_card_index: u64) -> (Deck, u64) {
        let mut deck = Deck::default();
        for (suit, id) in standard_protos() {
            next_card_index += 1;
            let mut c = Card::new(id, suit);
            c.sort_id = next_card_index;
            c.unique_val = 1.0 - (next_card_index as f64) / 1603301.0;
            deck.emplace_front(c);
        }
        (deck, next_card_index)
    }

    /// Build the starting deck for a specific Back (deck). Red and every
    /// non-deck-construction Back use the plain 52 (`standard`); the
    /// deck-construction Backs differ only in composition:
    ///   Abandoned (b_abandoned): `no_faces` — drop J/Q/K, leaving 40 cards
    ///     (game.lua:2355; back.lua remove_faces sets starting_params.no_faces).
    ///   Checkered (b_checkered): build the plain 52 in the normal creation
    ///     order, then `change_suit` Clubs→Spades and Diamonds→Hearts
    ///     (back.lua:239-253). The swap runs AFTER card creation, so each card
    ///     keeps the sort_id / unique_val / suit_nominal_original of its
    ///     ORIGINAL suit — the deal permutation is identical to Red's (same
    ///     52 sort_ids + same 'shuffle' seed) with the suits relabelled, and
    ///     the get_nominal tie-break between an original-Spade and a
    ///     converted-Club of the same rank stays stable.
    /// Returns the built deck and the advanced card-creation counter.
    pub fn for_deck(deck_key: &str, mut next_card_index: u64) -> (Deck, u64) {
        let no_faces = deck_key == "b_abandoned";
        let checkered = deck_key == "b_checkered";
        if !no_faces && !checkered {
            return Deck::standard(next_card_index);
        }
        let mut deck = Deck::default();
        for (suit, id) in standard_protos() {
            if no_faces && (id == 11 || id == 12 || id == 13) {
                continue;
            }
            next_card_index += 1;
            // Create with the ORIGINAL suit so suit_nominal_original is fixed
            // to it, matching the creation-then-change_suit order in Lua.
            let mut c = Card::new(id, suit);
            c.sort_id = next_card_index;
            c.unique_val = 1.0 - (next_card_index as f64) / 1603301.0;
            if checkered {
                c.suit = match c.suit {
                    Suit::Clubs => Suit::Spades,
                    Suit::Diamonds => Suit::Hearts,
                    s => s,
                };
            }
            deck.emplace_front(c);
        }
        (deck, next_card_index)
    }

    /// Build the Erratic deck (b_erratic, `randomize_rank_suit`): rank+suit of
    /// all 52 cards are randomized at deck build (back.lua:254-255 sets
    /// `erratic_suits_and_ranks`; game.lua:2338-2358 consumes it). The build
    /// loop iterates `pairs(P_CARDS)` — exactly 52 times — and on EACH
    /// iteration overwrites the drawn key with
    /// `pseudorandom_element(G.P_CARDS, pseudoseed('erratic'))`
    /// (misc_functions.lua:253-268): reseed the global RNG from the advancing
    /// 'erratic' stream, then `math.random(#keys)` picks one of the 52 P_CARDS
    /// keys in byte-sorted order. So the deck is 52 cards drawn WITH
    /// REPLACEMENT from the sorted key list. `card_protos` is then sorted by
    /// the concatenated `s..r` string and each card is created in that order
    /// (sort_id = creation index).
    ///
    /// The game's `table.sort` is not stable, but the only ambiguity is the
    /// relative order of cards with an IDENTICAL (suit,rank) — which are
    /// indistinguishable by token, sort back into the same positions, and
    /// carry no other differing field — so the built-deck token sequence AND
    /// every downstream shuffle/deal are bit-exact regardless of the
    /// tie-break. A stable `sort_by_key` here reproduces the oracle's token
    /// order exactly.
    pub fn erratic(rng: &mut BalatroRng, mut next_card_index: u64) -> (Deck, u64) {
        // The 52 P_CARDS keys in the byte-sorted order pseudorandom_element
        // sees them: suits C,D,H,S; ranks 2..9 < A < J < K < Q < T.
        let suits = ['C', 'D', 'H', 'S'];
        let ranks = ['2', '3', '4', '5', '6', '7', '8', '9', 'A', 'J', 'K', 'Q', 'T'];
        let mut keys: Vec<(char, char)> = Vec::with_capacity(52);
        for s in suits {
            for r in ranks {
                keys.push((s, r));
            }
        }
        // 52 draws from the 'erratic' stream (one per P_CARDS entry).
        let mut protos: Vec<(char, char)> = Vec::with_capacity(52);
        for _ in 0..keys.len() {
            let idx = rng.randint("erratic", 1, keys.len() as i64) as usize - 1;
            protos.push(keys[idx]);
        }
        // table.sort by (s..r): suit letter byte, then rank letter byte.
        protos.sort_by_key(|&(s, r)| [s as u8, r as u8]);
        let mut deck = Deck::default();
        for (s, r) in protos {
            next_card_index += 1;
            let mut c = Card::new(rank_from_letter(r), suit_from_letter(s));
            c.sort_id = next_card_index;
            c.unique_val = 1.0 - (next_card_index as f64) / 1603301.0;
            deck.emplace_front(c);
        }
        (deck, next_card_index)
    }

    /// Deck-type emplace: insert at index 1 (cardarea.lua:33-34).
    pub fn emplace_front(&mut self, card: Card) {
        self.cards.insert(0, card);
    }

    /// `CardArea:shuffle(key)` → `pseudoshuffle(self.cards, pseudoseed(key))`.
    /// Sorts by sort_id first, then Fisher-Yates using the freshly seeded
    /// global math.random state (misc_functions.lua:206-217).
    pub fn shuffle(&mut self, rng: &mut BalatroRng, key: &str) {
        if !self.cards.is_empty() {
            self.cards.sort_by_key(|c| c.sort_id);
        }
        rng.reseed_global(key);
        for i in (2..=self.cards.len()).rev() {
            let j = rng.global_randint(1, i as i64) as usize;
            self.cards.swap(i - 1, j - 1);
        }
    }

    /// Deck-type remove: take the last card (cardarea.lua:76-77).
    pub fn draw(&mut self) -> Option<Card> {
        self.cards.pop()
    }
}

/// Hand auto-sort after draws: `'desc'` comparator
/// `a:get_nominal() > b:get_nominal()` (cardarea.lua:580). Nominals are
/// distinct (unique_val tiebreaker), so this is a strict total order.
pub fn sort_hand_desc(hand: &mut [Card]) {
    hand.sort_by(|a, b| b.get_nominal().partial_cmp(&a.get_nominal()).unwrap());
}
