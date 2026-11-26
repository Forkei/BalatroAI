//! Playing-card model. Reference: `vendor/balatro_src/card.lua`
//! (`Card:set_base` lines ~110-141, `get_nominal` 950, `get_id` 957,
//! `is_suit` 4064).

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Suit {
    Spades,
    Hearts,
    Clubs,
    Diamonds,
}

impl Suit {
    /// Hearts/Diamonds group for Smeared Joker (card.lua:4072).
    pub fn is_red(self) -> bool {
        matches!(self, Suit::Hearts | Suit::Diamonds)
    }

    /// card.lua:138-141.
    pub fn suit_nominal(self) -> f64 {
        match self {
            Suit::Diamonds => 0.01,
            Suit::Clubs => 0.02,
            Suit::Hearts => 0.03,
            Suit::Spades => 0.04,
        }
    }

    /// card.lua:138-141 (default `suit_nominal_original`).
    pub fn suit_nominal_original(self) -> f64 {
        match self {
            Suit::Diamonds => 0.001,
            Suit::Clubs => 0.002,
            Suit::Hearts => 0.003,
            Suit::Spades => 0.004,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Enhancement {
    #[default]
    None,
    Bonus,
    Mult,
    Wild,
    Glass,
    Steel,
    Stone,
    Gold,
    Lucky,
}

/// Card editions (game.lua:658-662: foil +50 chips, holo +10 mult,
/// polychrome x1.5 mult; negative = +1 joker slot, no scoring effect).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Edition {
    Foil,
    Holo,
    Polychrome,
    Negative,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Seal {
    Gold,
    Red,
    Blue,
    Purple,
}

#[derive(Clone, Copy, Debug)]
pub struct Card {
    /// `base.id`: 2-10 face value, J=11, Q=12, K=13, A=14.
    pub id: i32,
    pub suit: Suit,
    pub enhancement: Enhancement,
    pub edition: Option<Edition>,
    pub seal: Option<Seal>,
    /// `ability.perma_bonus` (permanent +chips from Hiker etc.).
    pub perma_bonus: f64,
    pub debuff: bool,
    /// `ability.perma_debuff` (challenge Double or Nothing, state_events.lua:1077-1084): set on every
    /// scoring card of a played hand, forces `debuff` every frame (`Card:update`, card.lua:4158).
    /// Lives in the `ability` table, so `set_ability` (the enhancement Tarots) drops it and
    /// `copy_card` (Death, Cryptid, DNA) copies it; `set_base` / `change_suit` (rank and suit
    /// changes, Sigil, Ouija) keep it. `Blind:debuff_card` can clear `debuff`, never this.
    pub perma_debuff: bool,
    /// Vampire joker removed the enhancement's identity (card.lua:958).
    pub vampired: bool,
    /// `facing == 'back'` while in hand (boss stay_flipped — blind.lua:605;
    /// cardarea.lua:38-42). No scoring effect; cleared on redraw/play.
    pub face_down: bool,
    /// `ability.played_this_ante` (state_events.lua:481, cleared at boss
    /// defeat :265-267). The Pillar debuffs on it (blind.lua:634).
    pub played_this_ante: bool,
    /// `ability.forced_selection` (Cerulean Bell — blind.lua:574-586;
    /// cleared on every play/discard, state_events.lua:385/:460).
    pub forced_selection: bool,
    /// Tiebreaker in `get_nominal` (card.lua:40: `1 - self.ID/1603301`).
    /// The game derives it from a global UI-node counter, so absolute values
    /// aren't reproducible headlessly — but it is only ever *compared*, and
    /// creation order is preserved (newer card → smaller value). We assign
    /// `1 - creation_index/1603301` per run, which yields the same ordering.
    pub unique_val: f64,
    /// Creation-order id; `pseudoshuffle` sorts by this before shuffling
    /// (card.lua:24-25, misc_functions.lua:209-211).
    pub sort_id: u64,
    /// `base.suit_nominal_original` (card.lua:110 + 138-141): fixed at the
    /// card's FIRST suit and preserved by every later `set_base` (suit
    /// conversions keep it) — a `get_nominal` tie-break stronger than
    /// `unique_val`, observable when converted cards share rank+suit.
    pub suit_nominal_original: f64,
    /// `self.lucky_trigger` (card.lua:989/:1077): set when a Lucky Card's
    /// mult or money roll pays during scoring, read by Lucky Cat
    /// (card.lua:3076), cleared per scoring repetition
    /// (state_events.lua:700). Transient — never persists across plays.
    pub lucky_trigger: bool,
}

impl Card {
    pub fn new(id: i32, suit: Suit) -> Self {
        Card {
            id,
            suit,
            enhancement: Enhancement::None,
            edition: None,
            seal: None,
            perma_bonus: 0.0,
            debuff: false,
            perma_debuff: false,
            vampired: false,
            face_down: false,
            played_this_ante: false,
            forced_selection: false,
            unique_val: 0.0,
            sort_id: 0,
            suit_nominal_original: suit.suit_nominal_original(),
            lucky_trigger: false,
        }
    }

    pub fn is_stone(&self) -> bool {
        self.enhancement == Enhancement::Stone
    }

    /// `base.nominal` (card.lua:122-134): 2-10 → value, J/Q/K → 10, A → 11.
    pub fn nominal(&self) -> f64 {
        match self.id {
            11..=13 => 10.0,
            14 => 11.0,
            n => n as f64,
        }
    }

    /// `base.face_nominal` (card.lua:131-134).
    pub fn face_nominal(&self) -> f64 {
        match self.id {
            11 => 0.1,
            12 => 0.2,
            13 => 0.3,
            14 => 0.4,
            _ => 0.0,
        }
    }

    /// `Card:get_nominal(mod)` with `mod = nil` (card.lua:950-955).
    /// Expression order preserved for float-exact comparisons.
    pub fn get_nominal(&self) -> f64 {
        let mult: f64 = if self.is_stone() { -1000.0 } else { 1.0 };
        self.nominal()
            + self.suit.suit_nominal() * mult
            + self.suit_nominal_original * 0.0001 * mult
            + self.face_nominal()
            + 0.000001 * self.unique_val
    }

    /// `Card:is_suit(suit, nil, true)` — the flush-calculation path
    /// (card.lua:4065-4075). Debuffed Wild Cards fall through to base suit.
    pub fn is_suit_flush_calc(&self, suit: Suit, smeared: bool) -> bool {
        if self.is_stone() {
            return false;
        }
        if self.enhancement == Enhancement::Wild && !self.debuff {
            return true;
        }
        if smeared && self.suit.is_red() == suit.is_red() {
            return true;
        }
        self.suit == suit
    }
}
