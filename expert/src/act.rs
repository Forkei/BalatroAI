//! Actions, the legality mask the host hands in, and decision kinds.
//!
//! The expert crate does not depend on the env layer. The host (the env bindings)
//! converts its own mask struct into [`Legal`] (a field-for-field mirror of
//! `Masks`) and converts the returned [`Act`] back into its action encoding.
//! Whatever the expert proposes, the host re-validates it against the real
//! masks, so an expert bug can cost a game but never crash a run.

use balatro_engine::game::State;

pub const MAX_HAND: usize = 16;
pub const MAX_JOKERS: usize = 10;
pub const MAX_CONS: usize = 4;
pub const N_SHOP: usize = 9;
pub const SHOP_VOUCHER_ROW: usize = 6;
/// First card row that shows a Voucher-Tag voucher (rows 4 and 5; a real shop fills at most 4 card rows).
pub const SHOP_EXTRA_VOUCHER_ROW0: usize = 4;
pub const N_EXTRA_VOUCHER_ROWS: usize = 2;
pub const N_PACKS: usize = 2;
pub const MAX_PACK: usize = 5;

/// Action-type numbering of the env (`spec.rs`, `ENV_SPEC.md`).
pub mod ty {
    pub const SELECT_BLIND: usize = 0;
    pub const SKIP_BLIND: usize = 1;
    pub const PLAY: usize = 2;
    pub const DISCARD: usize = 3;
    pub const SELL_JOKER: usize = 4;
    pub const SELL_CONSUMABLE: usize = 5;
    pub const USE_CONSUMABLE: usize = 6;
    pub const MOVE_JOKER: usize = 7;
    pub const BUY: usize = 8;
    pub const BUY_AND_USE: usize = 9;
    pub const REROLL: usize = 10;
    pub const OPEN_PACK: usize = 11;
    pub const PICK_PACK_CARD: usize = 12;
    pub const SKIP_PACK: usize = 13;
    pub const CASH_OUT: usize = 14;
    pub const END_SHOP: usize = 15;
    pub const N: usize = 17;
}

/// A concrete game action (hand positions are 0-based slots).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Act {
    SelectBlind,
    SkipBlind,
    Play(Vec<usize>),
    Discard(Vec<usize>),
    SellJoker(usize),
    SellConsumable(usize),
    /// (consumable slot, hand targets).
    UseConsumable(usize, Vec<usize>),
    MoveJoker(usize, usize),
    /// Shop row 0..6 = card slots, 6 = voucher.
    Buy(usize),
    BuyAndUse(usize),
    Reroll,
    OpenPack(usize),
    /// (pack card index, hand targets).
    PickPack(usize, Vec<usize>),
    SkipPack,
    CashOut,
    EndShop,
}

impl Act {
    pub fn type_index(&self) -> usize {
        match self {
            Act::SelectBlind => ty::SELECT_BLIND,
            Act::SkipBlind => ty::SKIP_BLIND,
            Act::Play(_) => ty::PLAY,
            Act::Discard(_) => ty::DISCARD,
            Act::SellJoker(_) => ty::SELL_JOKER,
            Act::SellConsumable(_) => ty::SELL_CONSUMABLE,
            Act::UseConsumable(..) => ty::USE_CONSUMABLE,
            Act::MoveJoker(..) => ty::MOVE_JOKER,
            Act::Buy(_) => ty::BUY,
            Act::BuyAndUse(_) => ty::BUY_AND_USE,
            Act::Reroll => ty::REROLL,
            Act::OpenPack(_) => ty::OPEN_PACK,
            Act::PickPack(..) => ty::PICK_PACK_CARD,
            Act::SkipPack => ty::SKIP_PACK,
            Act::CashOut => ty::CASH_OUT,
            Act::EndShop => ty::END_SHOP,
        }
    }
}

/// What the screen greys out: a mirror of the env's `Masks`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Legal {
    pub action_type: [bool; ty::N],
    pub card: [bool; MAX_HAND],
    pub card_forced: [bool; MAX_HAND],
    pub joker_sell: [bool; MAX_JOKERS],
    pub joker_move: [bool; MAX_JOKERS],
    pub consumable_sell: [bool; MAX_CONS],
    pub consumable_use: [bool; MAX_CONS],
    pub shop_buy: [bool; N_SHOP],
    pub shop_buy_and_use: [bool; N_SHOP],
    pub pack_open: [bool; N_PACKS],
    pub pack_pick: [bool; MAX_PACK],
    /// [[play_min, play_max], [discard_min, discard_max]].
    pub select_bounds: [[i32; 2]; 2],
    /// Per consumable slot: (min, max) hand targets; (-1, -1) = unusable.
    pub use_target_bounds: [[i32; 2]; MAX_CONS],
}

impl Default for Legal {
    fn default() -> Self {
        Legal {
            action_type: [false; ty::N],
            card: [false; MAX_HAND],
            card_forced: [false; MAX_HAND],
            joker_sell: [false; MAX_JOKERS],
            joker_move: [false; MAX_JOKERS],
            consumable_sell: [false; MAX_CONS],
            consumable_use: [false; MAX_CONS],
            shop_buy: [false; N_SHOP],
            shop_buy_and_use: [false; N_SHOP],
            pack_open: [false; N_PACKS],
            pack_pick: [false; MAX_PACK],
            select_bounds: [[0, 0]; 2],
            use_target_bounds: [[-1, -1]; MAX_CONS],
        }
    }
}

impl Legal {
    pub fn allows(&self, t: usize) -> bool {
        self.action_type[t]
    }
}

/// The decision types a host may hand to the expert (bit mask), so hybrid
/// evaluations can let the expert answer only some of them.
pub mod kind {
    /// Blind select: select / skip.
    pub const BLIND: u32 = 1;
    /// Play or discard cards of the hand.
    pub const HAND: u32 = 2;
    /// Everything in the shop: buy, sell, reroll, leave, open a pack, use
    /// consumables that are usable in the shop.
    pub const SHOP: u32 = 4;
    /// Picking from / skipping an open booster pack.
    pub const PACK: u32 = 8;
    /// Cash out after a round.
    pub const CASHOUT: u32 = 16;
    /// Using consumables during a round (tarots / spectrals on the hand).
    pub const CONSUMABLE: u32 = 32;
    /// Moving jokers (ordering).
    pub const ORDER: u32 = 64;
    pub const ALL: u32 = 127;
    pub const NAMES: [(&str, u32); 7] = [
        ("blind", BLIND),
        ("hand", HAND),
        ("shop", SHOP),
        ("pack", PACK),
        ("cashout", CASHOUT),
        ("consumable", CONSUMABLE),
        ("order", ORDER),
    ];
    pub fn parse(s: &str) -> Option<u32> {
        if s == "all" {
            return Some(ALL);
        }
        NAMES.iter().find(|(n, _)| *n == s).map(|(_, b)| *b)
    }
}

/// Which decision kind the current state asks for.
pub fn kind_of_state(s: State) -> u32 {
    match s {
        State::BlindSelect => kind::BLIND,
        State::SelectingHand => kind::HAND,
        State::Shop => kind::SHOP,
        State::PackOpen => kind::PACK,
        State::RoundEval => kind::CASHOUT,
        State::GameOver => 0,
    }
}
