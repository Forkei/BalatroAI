//! Hand scoring. Port of `G.FUNCS.evaluate_play`
//! (state_events.lua:571-1052), `eval_card` (common_events.lua:580-656),
//! and the Card chip getters (card.lua:976-1089). Effect application order
//! is preserved exactly, including the five joker hook points:
//! (1) 'before' loop over jokers (state_events.lua:628-638);
//! (2) per scoring card (in play order): Red-seal + joker repetitions
//!     (:666-684), then per repetition the card's own effects
//!     (chips → mult → p_dollars → x_mult → edition) followed by joker
//!     'individual' effects (:693-777);
//! (3) held-card loop with joker individual + repetitions (:784-872,
//!     dollars → h_mult → x_mult per effect);
//! (4) per joker: edition chips/mult pre-main, joker_main
//!     (mult_mod → chip_mod → Xmult_mod), joker-on-joker, edition x_mult
//!     post-main (:876-944);
//! (5) destroying_card checks + glass rolls + remove_playing_cards
//!     (:950-976); final score = floor(chips * mult);
//! (6) per joker: the 'after' context (:1068-1075 — Seltzer countdown /
//!     self-destruct), which runs for debuffed (rejected) hands too.
//! Every hook dispatches through `jokers::calculate_joker_at`, which
//! resolves Blueprint/Brainstorm copy chains (card.lua:2304-2335).

use crate::card::{Card, Edition, Enhancement, Seal, Suit};
use crate::hand_eval::{evaluate_poker_hand, EvalContext, HandType, HAND_TYPES};
use crate::jokers::{
    calculate_joker_at, CardArea, HandInfo, Joker, JokerContext, JokerEffect, JokerGlobals,
};
use crate::rng::BalatroRng;

/// Per-hand-type level state (game.lua:2001-2014 base table).
#[derive(Clone, Copy, Debug)]
pub struct HandLevel {
    pub level: u32,
    pub chips: f64,
    pub mult: f64,
    pub s_chips: f64,
    pub s_mult: f64,
    pub l_chips: f64,
    pub l_mult: f64,
    pub played: u32,
    /// `played_this_round` (game.lua:2002-2013): incremented per play
    /// (state_events.lua:575), reset when a new round starts (:304).
    /// Card Sharp reads it (card.lua:4040).
    pub played_this_round: u32,
    /// `visible` (game.lua:2002-2013): secret hands (Flush Five/Flush
    /// House/Five of a Kind) start hidden, become visible when played
    /// (state_events.lua:578). Feeds the Orbital-tag hand pool.
    pub visible: bool,
}

/// `pairs(G.GAME.hands)` iteration order in the SHIPPED game (LOVE's
/// LuaJIT). The most-played-hand scan (state_events.lua:130-137) and the
/// Orbital tag's visible-hand pool (UI_definitions.lua:1510-1515) both
/// depend on it. Captured live from Steam Balatro v1.0.1o via a
/// logging-only lovely patch at the orbital draw site (harness certdiag,
/// 2026-07-17): Flush House | Full House | Flush | Pair | High Card |
/// Straight Flush | Straight | Two Pair | Flush Five | Five of a Kind |
/// Three of a Kind | Four of a Kind. (An earlier headless-oracle capture
/// iterated differently — hash-table layout is interpreter-build
/// dependent; the shipped binary is the certification ground truth.)
pub const HANDS_PAIRS_ORDER: [HandType; 12] = [
    HandType::FlushHouse,
    HandType::FullHouse,
    HandType::Flush,
    HandType::Pair,
    HandType::HighCard,
    HandType::StraightFlush,
    HandType::Straight,
    HandType::TwoPair,
    HandType::FlushFive,
    HandType::FiveOfAKind,
    HandType::ThreeOfAKind,
    HandType::FourOfAKind,
];

#[derive(Clone, Debug)]
pub struct HandLevels {
    levels: [HandLevel; 12],
}

impl Default for HandLevels {
    fn default() -> Self {
        // (chips, mult, l_chips, l_mult) from game.lua:2002-2013.
        const BASE: [(f64, f64, f64, f64); 12] = [
            (160.0, 16.0, 50.0, 3.0), // Flush Five
            (140.0, 14.0, 40.0, 4.0), // Flush House
            (120.0, 12.0, 35.0, 3.0), // Five of a Kind
            (100.0, 8.0, 40.0, 4.0),  // Straight Flush
            (60.0, 7.0, 30.0, 3.0),   // Four of a Kind
            (40.0, 4.0, 25.0, 2.0),   // Full House
            (35.0, 4.0, 15.0, 2.0),   // Flush
            (30.0, 4.0, 30.0, 3.0),   // Straight
            (30.0, 3.0, 20.0, 2.0),   // Three of a Kind
            (20.0, 2.0, 20.0, 1.0),   // Two Pair
            (10.0, 2.0, 15.0, 1.0),   // Pair
            (5.0, 1.0, 10.0, 1.0),    // High Card
        ];
        let mut levels = [HandLevel {
            level: 1,
            chips: 0.0,
            mult: 0.0,
            s_chips: 0.0,
            s_mult: 0.0,
            l_chips: 0.0,
            l_mult: 0.0,
            played: 0,
            played_this_round: 0,
            visible: true,
        }; 12];
        for (i, &(c, m, lc, lm)) in BASE.iter().enumerate() {
            levels[i].chips = c;
            levels[i].mult = m;
            levels[i].s_chips = c;
            levels[i].s_mult = m;
            levels[i].l_chips = lc;
            levels[i].l_mult = lm;
            // Secret hands start hidden (game.lua:2002-2004); they are the
            // first three entries of HAND_TYPES.
            levels[i].visible = i >= 3;
        }
        HandLevels { levels }
    }
}

impl HandLevels {
    pub fn get(&self, h: HandType) -> &HandLevel {
        &self.levels[h.index()]
    }

    pub(crate) fn get_mut(&mut self, h: HandType) -> &mut HandLevel {
        &mut self.levels[h.index()]
    }

    /// Copy of one hand type's level entry (preview scratch restore).
    #[inline]
    pub(crate) fn entry(&self, h: HandType) -> HandLevel {
        self.levels[h.index()]
    }

    /// Overwrite one hand type's level entry (preview scratch restore).
    #[inline]
    pub(crate) fn set_entry(&mut self, h: HandType, e: HandLevel) {
        self.levels[h.index()] = e;
    }

    /// Visible-hand pool in `pairs(G.GAME.hands)` order
    /// (UI_definitions.lua:1510-1515) — feeds the Orbital tag draw.
    pub fn visible_hands_pairs_order(&self) -> Vec<HandType> {
        HANDS_PAIRS_ORDER
            .iter()
            .copied()
            .filter(|&h| self.get(h).visible)
            .collect()
    }

    /// Test/generator helper: directly set a hand type's cumulative `played`
    /// counter (Supernova reads it). Mirrors setting `G.GAME.hands[h].played`
    /// in the oracle; no chips/mult recompute (level is independent).
    pub fn set_played(&mut self, h: HandType, played: u32) {
        self.get_mut(h).played = played;
    }

    /// New-round reset (state_events.lua:296-306): every hand type's
    /// `played_this_round` returns to 0.
    pub fn reset_played_this_round(&mut self) {
        for hl in &mut self.levels {
            hl.played_this_round = 0;
        }
    }

    /// TEST SUPPORT: overwrite a hand's current chips / mult directly, the
    /// way the oracle's fixtures write `G.GAME.hands[h].chips = ...` (no
    /// reachable level produces e.g. 1e150 chips; `level` stays as is).
    pub fn debug_set_chips_mult(&mut self, h: HandType, chips: f64, mult: f64) {
        let hl = self.get_mut(h);
        hl.chips = chips;
        hl.mult = mult;
    }

    /// TEST SUPPORT: [`Self::debug_set_chips_mult`] plus `level = 1` — the endless
    /// generators write `h.level = 1; h.chips = ..; h.mult = ..` so that The Arm
    /// (which only acts above level 1) leaves the boosted values alone.
    pub fn debug_boost(&mut self, h: HandType, chips: f64, mult: f64) {
        let hl = self.get_mut(h);
        hl.level = 1;
        hl.chips = chips;
        hl.mult = mult;
    }

    /// `level_up_hand` (common_events.lua:464-468): level clamps at 0 and
    /// mult/chips are recomputed CLOSED-FORM from the base values — an
    /// incremental `mult += l_mult*amount` diverges after clamping (e.g.
    /// The Arm leveling a hand below 1 and back up).
    pub fn level_up(&mut self, h: HandType, amount: i32) {
        let hl = self.get_mut(h);
        hl.level = (hl.level as i64 + amount as i64).max(0) as u32;
        hl.mult = (hl.s_mult + hl.l_mult * (hl.level as f64 - 1.0)).max(1.0);
        hl.chips = (hl.s_chips + hl.l_chips * (hl.level as f64 - 1.0)).max(0.0);
    }
}

/// Card chip getters (card.lua:976-1089), no-joker subset.
impl Card {
    /// `get_chip_bonus` (card.lua:976).
    pub fn get_chip_bonus(&self) -> f64 {
        if self.debuff {
            return 0.0;
        }
        let bonus = match self.enhancement {
            Enhancement::Bonus => 30.0, // m_bonus config
            Enhancement::Stone => 50.0, // m_stone config
            _ => 0.0,
        };
        if self.enhancement == Enhancement::Stone {
            return bonus + self.perma_bonus;
        }
        self.nominal() + bonus + self.perma_bonus
    }

    /// `get_chip_mult` (card.lua:984). Lucky rolls the 'lucky_mult' stream
    /// and marks `lucky_trigger` on success (card.lua:989 — Lucky Cat).
    pub fn get_chip_mult(&mut self, rng: &mut BalatroRng, prob_normal: f64) -> f64 {
        if self.debuff {
            return 0.0;
        }
        match self.enhancement {
            Enhancement::Mult => 4.0, // m_mult config
            Enhancement::Lucky => {
                if rng.random("lucky_mult") < prob_normal / 5.0 {
                    self.lucky_trigger = true;
                    20.0 // m_lucky config.mult
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }

    /// `get_chip_x_mult` (card.lua:999). Glass = x2.
    pub fn get_chip_x_mult(&self) -> f64 {
        if self.debuff {
            return 0.0;
        }
        if self.enhancement == Enhancement::Glass {
            2.0 // m_glass config.Xmult
        } else {
            0.0
        }
    }

    /// `get_chip_h_x_mult` (card.lua:1011). Steel = x1.5 while held.
    pub fn get_chip_h_x_mult(&self) -> f64 {
        if self.debuff {
            return 0.0;
        }
        if self.enhancement == Enhancement::Steel {
            1.5 // m_steel config.h_x_mult
        } else {
            0.0
        }
    }

    /// `get_p_dollars` (card.lua:1068). Lucky rolls 'lucky_money' and marks
    /// `lucky_trigger` on success (card.lua:1077).
    pub fn get_p_dollars(&mut self, rng: &mut BalatroRng, prob_normal: f64) -> f64 {
        if self.debuff {
            return 0.0;
        }
        let mut ret = 0.0;
        if self.seal == Some(Seal::Gold) {
            ret += 3.0;
        }
        if self.enhancement == Enhancement::Lucky {
            // m_lucky config.p_dollars = 20, odds 1/15
            if rng.random("lucky_money") < prob_normal / 15.0 {
                self.lucky_trigger = true;
                ret += 20.0;
            }
        }
        ret
    }
}

pub struct PlayResult {
    pub hand: HandType,
    /// floor(chips * mult) added to the round score.
    pub score: f64,
    pub dollars: f64,
    /// Indices (into `play`) of cards destroyed after scoring (glass).
    pub destroyed: Vec<usize>,
    pub chips: f64,
    pub mult: f64,
    /// `Blind:debuff_hand` returned true (state_events.lua:614/:997-999):
    /// the play scored 0 and no card/joker scoring effects ran.
    pub debuffed_hand: bool,
    /// The Ox fired (blind.lua:560-569): the caller must set dollars to 0
    /// *before* adding this result's dollars (ease order in the source).
    pub ox_triggered: bool,
    /// Bit i = play index i is in the scoring hand (state_events.lua:580-600; also Stone cards and, with Splash,
    /// every card), set on a rejected play too. Challenge Double or Nothing marks exactly these cards
    /// `perma_debuff` once the hand is done (state_events.lua:1077-1084).
    pub scoring_mask: u8,
    /// Slots (indices into the `jokers` slice AS PASSED IN) of jokers that
    /// destroyed themselves during the 'after' hook (Seltzer drinking its
    /// last hand, card.lua:3601-3630 → state_events.lua:1068-1075). The
    /// caller owns G.jokers and must remove them (iterate in REVERSE so the
    /// indices stay valid); scoring cannot shrink the borrowed slice.
    /// Ascending order, at most one per joker.
    pub jokers_destroyed: Vec<usize>,
    /// Consumable-creation requests from joker branches (8 Ball / Seance /
    /// Superposition / Vagabond / Sixth Sense — card.lua's queued
    /// create_card events), in dispatch order. The caller materializes
    /// them through item_gen AFTER the play resolves (the game's events
    /// fire after evaluate_play returns; the streams they touch are
    /// disjoint from scoring's).
    pub consumables_created: Vec<crate::jokers::CreateConsumable>,
    /// Playing cards created during scoring (DNA copies appended to
    /// `held`): the caller advances its card-index counter by this count.
    pub cards_created: u32,
}

/// Boss-blind runtime state — the mutable `Blind` fields the engine needs
/// (blind.lua:78-216 set_blind, :464-652 the per-boss hooks).
#[derive(Clone, Debug)]
pub struct BossState {
    /// P_BLINDS key ("bl_hook", ...).
    pub key: String,
    /// `self.name` — every boss hook dispatches on it.
    pub name: &'static str,
    /// `self.disabled` (Chicot / Director's Cut reroll — not yet reachable).
    pub disabled: bool,
    /// `self.triggered` — reset each play (state_events.lua:454), set when
    /// the boss effect fires or a debuffed card is scored (:617).
    pub triggered: bool,
    /// `debuff.suit` (The Club/Goad/Window/Head).
    pub debuff_suit: Option<Suit>,
    /// `debuff.is_face == 'face'` (The Plant).
    pub debuff_face: bool,
    /// `debuff.h_size_ge` (The Psychic: plays under 5 cards are rejected).
    pub h_size_ge: Option<usize>,
    /// The Eye: hand types played so far this blind (blind.lua:157-172),
    /// indexed by `HAND_TYPES` position.
    pub eye_hands: [bool; 12],
    /// The Mouth: the only allowed hand type once one is played.
    pub mouth_only: Option<HandType>,
    /// The Needle / The Water restore amounts (blind.lua:179-185).
    pub hands_sub: u32,
    pub discards_sub: u32,
    /// The Fish / Crimson Heart press_play latch (blind.lua:94/176/488-495,
    /// consumed by drawn_to_hand/stay_flipped).
    pub prepped: bool,
}

impl BossState {
    /// Mirrors `Blind:set_blind` state init for the boss (blind.lua:78-176).
    /// Debuff config comes from the P_BLINDS prototypes (game.lua:263-296).
    pub fn new(key: &str) -> BossState {
        let proto = crate::content::BLINDS
            .iter()
            .find(|b| b.key == key)
            .unwrap_or_else(|| panic!("unknown boss {key}"));
        let (mut suit, mut face, mut h_size_ge) = (None, false, None);
        match key {
            "bl_club" => suit = Some(Suit::Clubs),
            "bl_goad" => suit = Some(Suit::Spades),
            "bl_window" => suit = Some(Suit::Diamonds),
            "bl_head" => suit = Some(Suit::Hearts),
            "bl_plant" => face = true,
            "bl_psychic" => h_size_ge = Some(5),
            _ => {}
        }
        BossState {
            key: key.to_string(),
            name: proto.name,
            disabled: false,
            triggered: false,
            debuff_suit: suit,
            debuff_face: face,
            h_size_ge,
            eye_hands: [false; 12],
            mouth_only: None,
            hands_sub: 0,
            discards_sub: 0,
            // blind.lua:94 `self.prepped = true`; The Fish clears it (:176).
            prepped: key != "bl_fish",
        }
    }

    /// `Card:is_face(true)` (card.lua:964-970) — bypass_debuff path; Stone
    /// cards have a random negative id (never a face by rank), but with a
    /// Pareidolia in play (`next(find_joker("Pareidolia"))`) EVERY card is a
    /// face, Stone cards included.
    fn is_face_from_boss(card: &Card, pareidolia: bool) -> bool {
        pareidolia || (!card.is_stone() && matches!(card.id, 11..=13))
    }

    /// `Card:is_suit(suit, true)` (card.lua:4076-4088) — bypass_debuff,
    /// non-flush-calc path. With a Smeared Joker present, hearts/diamonds
    /// (and spades/clubs) collapse into one colour group (card.lua:4084), so
    /// a suit-debuff boss (Club/Goad/Window/Head) debuffs the whole colour.
    fn is_suit_from_boss(card: &Card, suit: Suit, smeared: bool) -> bool {
        if card.is_stone() {
            return false;
        }
        if card.enhancement == Enhancement::Wild {
            return true;
        }
        if smeared && card.suit.is_red() == suit.is_red() {
            return true;
        }
        card.suit == suit
    }

    /// `Blind:debuff_card` for a playing card (blind.lua:624-652): sets or
    /// clears `card.debuff`. Runs over every playing card at set_blind and
    /// on disable. `smeared` = a Smeared Joker is in play (extends the
    /// suit-debuff colour group — blind.lua:626 → card.lua:4084);
    /// `pareidolia` = a Pareidolia is in play (every card is a face for The
    /// Plant — blind.lua:630 → card.lua:967). Both flags are `find_joker`
    /// results, i.e. a debuffed Smeared / Pareidolia does not count.
    pub fn debuff_card(&self, card: &mut Card, smeared: bool, pareidolia: bool) {
        if !self.disabled {
            if let Some(s) = self.debuff_suit
                && Self::is_suit_from_boss(card, s, smeared)
            {
                card.debuff = true;
                return;
            }
            if self.debuff_face && Self::is_face_from_boss(card, pareidolia) {
                if pareidolia && (card.is_stone() || !matches!(card.id, 11..=13)) {
                    crate::fix_trace("FIX:plant_pareidolia");
                }
                card.debuff = true;
                return;
            }
            if self.name == "The Pillar" && card.played_this_ante {
                card.debuff = true;
                return;
            }
            // debuff.value / debuff.nominal: no base-game boss uses them.
            if self.name == "Verdant Leaf" {
                card.debuff = true;
                return;
            }
        }
        // `card:set_debuff(false)`: `Card:update` forces a `perma_debuff` card back at once.
        card.debuff = card.perma_debuff;
    }

    /// `Blind:debuff_hand(cards, hand, handname, check=true)` — the
    /// rejection preview used by `parse_highlighted`
    /// (cardarea.lua:162-185). True = the play would score 0
    /// ("Not Allowed!"). Check mode skips the Eye/Mouth/Arm/Ox state
    /// writes but NOT the `triggered` writes — the flag tracks the current
    /// selection, so this runs on every highlight change (see
    /// `debuff_hand_check`).
    pub fn would_debuff_hand(&self, cards: usize, handname: HandType) -> bool {
        if self.disabled {
            return false;
        }
        if let Some(n) = self.h_size_ge
            && cards < n
        {
            return true;
        }
        if self.name == "The Eye" && self.eye_hands[hand_index(handname)] {
            return true;
        }
        if self.name == "The Mouth"
            && let Some(only) = self.mouth_only
            && only != handname
        {
            return true;
        }
        false
    }

    /// The full check-mode `Blind:debuff_hand` (blind.lua:519-570 with
    /// `check` set): updates `self.triggered` for the highlighted selection
    /// exactly like the game does on every `parse_highlighted`
    /// (cardarea.lua:168). `level` is the selection hand type's current
    /// level (The Arm); `most_played` is
    /// `G.GAME.current_round.most_played_poker_hand` (The Ox).
    pub fn debuff_hand_check(
        &mut self,
        cards: usize,
        handname: HandType,
        level: u32,
        most_played: HandType,
    ) {
        if self.disabled {
            return;
        }
        self.triggered = false;
        if self.would_debuff_hand(cards, handname) {
            self.triggered = true;
            return;
        }
        if self.name == "The Arm" {
            self.triggered = level > 1;
        }
        if self.name == "The Ox" {
            self.triggered = handname == most_played;
        }
    }
}

pub(crate) fn hand_index(h: HandType) -> usize {
    h.index()
}

/// `mod_chips` (misc_functions.lua:684-689): `min(c, max(G.GAME.dollars, 0))` under the challenge
/// rule `chips_dollar_cap` (Rich get Richer), the identity otherwise. `cap` is that
/// `max(dollars, 0)` ([`dollar_chip_cap`]), `f64::INFINITY` without the rule (then `c > cap` is never
/// true: bit-identical to the old identity, NaN included). Called at EVERY chip write of
/// `evaluate_play` (state_events.lua:616, 641, 646, 706, 738, 742, 760, 884, 911, 924, 948, 999),
/// not by `mod_mult`.
#[inline]
pub(crate) fn mod_chips(c: f64, cap: f64) -> f64 {
    if c > cap { cap } else { c }
}

/// The cap [`mod_chips`] applies during one `evaluate_play`: `G.GAME.dollars` as the scoring
/// starts, which is after The Tooth's -$1 per played card (its ease events drain before the
/// evaluate event, blind.lua:497-507) and after The Ox (instant, blind.lua:565, so it is 0 and
/// the hand scores 0). Every other dollar change of a play is a queued event
/// (common_events.lua:98-107), so it stays constant through the hand. NOT the per-joker running
/// value Bull / Bootstraps read (`dollars + dollar_buffer`). Negative money caps at 0.
#[inline]
pub(crate) fn dollar_chip_cap(enabled: bool, dollars_at_start: f64, ox_triggered: bool) -> f64 {
    if !enabled {
        f64::INFINITY
    } else if ox_triggered {
        0.0
    } else {
        dollars_at_start.max(0.0)
    }
}
#[inline]
pub(crate) fn mod_mult(m: f64) -> f64 {
    m
}

/// Round state feeding the joker branches (see `JokerGlobals`).
#[derive(Clone, Copy, Debug, Default)]
pub struct RoundState {
    pub discards_left: u32,
    pub hands_left: u32,
    /// Base game-state snapshot (wave-6 conduit: dollars, deck counts,
    /// tallies — see `Game::joker_globals`). Per-play fields
    /// (scoring_hand_played, joker_count, discards/hands) are overlaid by
    /// the scoring loop.
    pub globals: JokerGlobals,
    /// Run card-creation counter (deck.rs convention): DNA copies get
    /// `sort_id = next_card_index + 1, ...`.
    pub next_card_index: u64,
}

/// Apply one effect table's per-card fields in evaluate_play order
/// (state_events.lua:702-777): chips → mult → p_dollars → dollars →
/// (extra: not modeled, no wave-1 joker sets it) → x_mult → (edition on the
/// playing card handled by the caller). The Lua gates on field *presence*;
/// all real values are non-zero so a zero check is equivalent.
pub(crate) fn apply_individual_effect(e: &JokerEffect, chips: &mut f64, mult: &mut f64, dollars: &mut f64, cap: f64) {
    if e.chips != 0.0 {
        *chips = mod_chips(*chips + e.chips, cap);
    }
    if e.mult != 0.0 {
        *mult = mod_mult(*mult + e.mult);
    }
    if e.p_dollars != 0.0 {
        *dollars += e.p_dollars;
    }
    if e.dollars != 0.0 {
        *dollars += e.dollars;
    }
    if e.x_mult != 0.0 {
        *mult = mod_mult(*mult * e.x_mult);
    }
}

/// The core of `G.FUNCS.evaluate_play` (state_events.lua:571-1052) —
/// legacy immutable-slice entry point. Clones the zones internally, so
/// card mutations (Hiker perma_bonus, Vampire, DNA copies) are NOT
/// observable by the caller; use [`evaluate_play_boss`] from game code.
///
/// `play` — the played cards in play-area order (left to right);
/// `held` — cards remaining in hand, in hand order;
/// `jokers` — G.jokers.cards in slot order (mutated: scaling jokers).
/// With `jokers` empty the RNG draws and score are byte-identical to the
/// original no-joker port.
pub fn evaluate_play(
    play: &[Card],
    held: &[Card],
    jokers: &mut [Joker],
    levels: &mut HandLevels,
    rng: &mut BalatroRng,
    ctx: EvalContext,
    round: RoundState,
) -> PlayResult {
    let mut play_v = play.to_vec();
    let mut held_v = held.to_vec();
    evaluate_play_boss(
        &mut play_v,
        &mut held_v,
        jokers,
        levels,
        rng,
        ctx,
        round,
        None,
        HandType::HighCard,
    )
}

/// `evaluate_play` with the boss-blind hooks wired in:
/// `Blind:debuff_hand` (state_events.lua:614, blind.lua:519-570) and
/// `Blind:modify_hand` (state_events.lua:645, blind.lua:510-517), plus the
/// per-scoring-card debuff skip setting `blind.triggered` (:616-627).
/// With `boss` None the behavior is byte-identical to `evaluate_play`.
/// `most_played` is `G.GAME.current_round.most_played_poker_hand` (The Ox).
///
/// `play` and `held` are MUTABLE (integration pass): Hiker writes
/// `perma_bonus`, Vampire/Midas Mask rewrite enhancements, Lucky cards get
/// their transient `lucky_trigger`, and DNA appends its copy to `held`.
/// The caller persists the mutated cards (game.rs routes played copies to
/// the discard pile).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_play_boss(
    play: &mut [Card],
    held: &mut Vec<Card>,
    jokers: &mut [Joker],
    levels: &mut HandLevels,
    rng: &mut BalatroRng,
    ctx: EvalContext,
    round: RoundState,
    mut boss: Option<&mut BossState>,
    most_played: HandType,
) -> PlayResult {
    // G.GAME.probabilities.normal (Oops! All 6s doubles it — game.rs owns
    // the value; 1.0 base).
    let prob_normal = round.globals.prob_normal;

    let results = evaluate_poker_hand(play, ctx);
    let text = results.top.expect("non-empty play always classifies");
    let kinds = crate::hand_eval::HandKinds::from(&results);

    // state_events.lua:574-575 — played counts incremented BEFORE any hook
    // (Supernova/Card Sharp see the current play included); :578 marks it
    // visible.
    levels.get_mut(text).played += 1;
    levels.get_mut(text).played_this_round += 1;
    levels.get_mut(text).visible = true;

    // Scoring hand (state_events.lua:580-600), computed BEFORE the
    // debuff_hand gate, like the Lua (the 'after' hook runs on rejected
    // plays too):
    // - Splash owned (non-debuffed): EVERY played card scores (:583-584).
    // - else: top group + unscoring Stone cards, in play order.
    let mut scoring: Vec<usize> = if round.globals.splash {
        (0..play.len()).collect()
    } else {
        let mut sc: Vec<usize> = results.groups(text)[0].clone();
        for (i, card) in play.iter().enumerate() {
            if card.enhancement == Enhancement::Stone && !sc.contains(&i) {
                sc.push(i);
            }
        }
        sc
    };
    scoring.sort_unstable();

    // Post-increment per-type counts + visibility (Obelisk).
    let mut hand_played_counts = [0u32; 12];
    let mut hand_visible = [false; 12];
    for (i, &h) in HAND_TYPES.iter().enumerate() {
        let hl = levels.get(h);
        hand_played_counts[i] = hl.played;
        hand_visible[i] = hl.visible;
    }

    let mut globals = JokerGlobals {
        joker_count: jokers.len(),
        discards_left: round.discards_left,
        hands_left: round.hands_left,
        scoring_hand_played: levels.get(text).played,
        scoring_played_this_round: levels.get(text).played_this_round,
        smeared: ctx.smeared,
        hand_played_counts,
        hand_visible,
        ..round.globals
    };

    let mut consumables_created: Vec<crate::jokers::CreateConsumable> = Vec::new();
    let mut cards_created = 0u32;
    let mut next_card_index = round.next_card_index;

    // The per-dispatch HandInfo view: rebuilt at every hook call so the
    // played cards stay mutable between dispatches (Hiker/Vampire/Midas).
    macro_rules! hinfo {
        () => {
            HandInfo {
                full_hand: &*play,
                scoring: &scoring,
                text,
                results: &kinds,
                held: &*held,
            }
        };
    }

    // Blind:debuff_hand (blind.lua:519-570). A true return rejects the whole
    // play: mult/chips forced to 0, no card/joker scoring effects, no RNG
    // (state_events.lua:997-1030; the debuffed_hand joker context has no
    // implemented consumer yet — Matador is deferred).
    let mut ox_triggered = false;
    if let Some(b) = boss.as_deref_mut()
        && !b.disabled
    {
        // Every blind has a debuff table, so triggered always resets here.
        b.triggered = false;
        let mut reject = false;
        if let Some(n) = b.h_size_ge
            && play.len() < n
        {
            b.triggered = true;
            reject = true;
        }
        if !reject && b.name == "The Eye" {
            if b.eye_hands[hand_index(text)] {
                b.triggered = true;
                reject = true;
            } else {
                b.eye_hands[hand_index(text)] = true;
            }
        }
        if !reject && b.name == "The Mouth" {
            match b.mouth_only {
                Some(only) if only != text => {
                    b.triggered = true;
                    reject = true;
                }
                Some(_) => {}
                None => b.mouth_only = Some(text),
            }
        }
        if !reject {
            if b.name == "The Arm" {
                b.triggered = false;
                if levels.get(text).level > 1 {
                    b.triggered = true;
                    // level_up_hand(..., -1) — blind.lua:555.
                    levels.level_up(text, -1);
                }
            }
            if b.name == "The Ox" {
                b.triggered = false;
                if text == most_played {
                    b.triggered = true;
                    // ease_dollars(-G.GAME.dollars, true) — blind.lua:565;
                    // applied by the caller before this play's dollars.
                    ox_triggered = true;
                    // `instant`: G.GAME.dollars is 0 for every joker that
                    // reads it while scoring (Bull, Bootstraps).
                    if !cfg!(feature = "legacy_sweep_fixes") {
                        if globals.dollars != 0.0 {
                            crate::fix_trace("FIX:ox_zeroes_dollars");
                        }
                        globals.dollars = 0.0;
                    }
                }
            }
        }
        if reject {
            // The shared evaluate_play tail still runs the 'after' hook
            // (state_events.lua:1068 is OUTSIDE the debuff_hand if-else):
            // Seltzer counts down on a rejected play too.
            // state_events.lua:1017-1027: `debuffed_hand` is dispatched to
            // every joker first (Matador pays $8 while `blind.triggered`).
            globals.blind_triggered = b.triggered;
            let mut reject_dollars = 0.0;
            for j in 0..jokers.len() {
                let eval = calculate_joker_at(jokers, j, &JokerContext::DebuffedHand, &globals, rng);
                if let Some(e) = eval {
                    reject_dollars += e.dollars;
                }
            }
            let jokers_destroyed = after_hook(jokers, &hinfo!(), &globals, rng);
            return PlayResult {
                hand: text,
                score: 0.0,
                dollars: reject_dollars,
                destroyed: Vec::new(),
                chips: 0.0,
                mult: 0.0,
                debuffed_hand: true,
                ox_triggered: false,
                scoring_mask: scoring.iter().fold(0u8, |m, &i| m | (1 << i)),
                jokers_destroyed,
                consumables_created,
                cards_created,
            };
        }
    }

    // Hook 1: 'before' loop over jokers (state_events.lua:628-638).
    // Scaling jokers mutate here (Ride the Bus, Green Joker); a level_up
    // return (Space Joker) levels the played hand by 1.
    for j in 0..jokers.len() {
        // Vampire / Midas Mask mutate the played cards, which the shared
        // context cannot express — dispatched directly (both branches are
        // blueprint-guarded, so the copy machinery never reaches them;
        // debuff mirrors card.lua:2292).
        if !jokers[j].debuff {
            match jokers[j].kind.key() {
                "j_vampire" => {
                    crate::jokers_wave6b::vampire_before(&mut jokers[j], play, &scoring);
                    continue;
                }
                "j_midas_mask" => {
                    crate::jokers_wave6b::midas_before(play, &scoring, globals.pareidolia);
                    continue;
                }
                _ => {}
            }
        }
        let eff = calculate_joker_at(
            jokers,
            j,
            &JokerContext::Before { hand: &hinfo!() },
            &globals,
            rng,
        );
        if let Some(e) = eff {
            if e.level_up {
                levels.level_up(text, 1);
            }
            if e.copy_first_played {
                // DNA (card.lua:3452-3464): copy the single played card
                // into the hand (fresh sort_id/unique_val — copy_card
                // keeps everything else), then playing_card_added fires
                // immediately (`playing_cards_created = {true}` →
                // common_events.lua:923).
                next_card_index += 1;
                cards_created += 1;
                let mut c = play[0].clone();
                c.sort_id = next_card_index;
                c.unique_val = 1.0 - next_card_index as f64 / 1603301.0;
                c.face_down = false;
                c.lucky_trigger = false;
                held.push(c);
                for v in 0..jokers.len() {
                    calculate_joker_at(
                        jokers,
                        v,
                        &JokerContext::PlayingCardAdded { count: 1 },
                        &globals,
                        rng,
                    );
                }
            }
            if let Some(cc) = e.create_consumable {
                consumables_created.push(cc);
                globals.consumable_pending += 1;
            }
        }
    }

    // state_events.lua:640-641 — mult/chips are (re)read from the hand
    // table AFTER the before hook, so before-hook level-ups count.
    // Challenge `chips_dollar_cap`: every chip write below goes through `mod_chips(_, chip_cap)`.
    let chip_cap = dollar_chip_cap(globals.dollar_cap, round.globals.dollars, ox_triggered);
    let hl = *levels.get(text);
    let mut mult = mod_mult(hl.mult);
    let mut chips = mod_chips(hl.chips, chip_cap);
    let mut dollars = 0.0;
    // `G.GAME.blind.triggered` set by a debuffed scoring card (state_events.lua:655-656): ANY blind, boss or not, disabled or not
    // (Double or Nothing's permanently debuffed cards under Matador).
    let mut debuffed_scoring = false;

    // Blind:modify_hand (state_events.lua:645, blind.lua:510-517): The
    // Flint halves both, rounding half-up, with floors of 1 mult / 0 chips.
    if let Some(b) = boss.as_deref_mut()
        && !b.disabled
        && b.name == "The Flint"
    {
        b.triggered = true;
        mult = mod_mult((mult * 0.5 + 0.5).floor().max(1.0));
        chips = mod_chips((chips * 0.5 + 0.5).floor().max(0.0), chip_cap);
    }

    // Hook 2: per scoring card (state_events.lua:648-780).
    for &i in &scoring {
        if play[i].debuff {
            debuffed_scoring = true;
            // state_events.lua:656-668: a debuffed scoring card skips all
            // effects and marks the blind triggered.
            if let Some(b) = boss.as_deref_mut() {
                b.triggered = true;
            }
            continue;
        }
        // reps: Red seal first (calculate_seal, card.lua:2242-2252), then
        // joker repetitions (state_events.lua:676-684).
        let mut reps = if play[i].seal == Some(Seal::Red) { 2usize } else { 1 };
        for j in 0..jokers.len() {
            let eval = calculate_joker_at(
                jokers,
                j,
                &JokerContext::Repetition {
                    hand: &hinfo!(),
                    area: CardArea::Play,
                    other_card: &play[i],
                    card_has_effects: false,
                    // `context.other_card == context.scoring_hand[1]`
                    // (Hanging Chad, card.lua:3352).
                    is_first_scoring: i == scoring[0],
                },
                &globals,
                rng,
            );
            if let Some(e) = eval {
                reps += e.repetitions as usize;
            }
        }
        for _ in 0..reps {
            // effects[1]: the card's own eval_card play-area effects
            // (common_events.lua:592-621), applied in evaluate_play field
            // order: chips → mult → p_dollars → x_mult → edition. The
            // lucky rolls mark `lucky_trigger` for this rep (Lucky Cat).
            let c = play[i].get_chip_bonus();
            if c > 0.0 {
                chips = mod_chips(chips + c, chip_cap);
            }
            let m = play[i].get_chip_mult(rng, prob_normal);
            if m > 0.0 {
                mult = mod_mult(mult + m);
            }
            let d = play[i].get_p_dollars(rng, prob_normal);
            if d > 0.0 {
                dollars += d;
            }
            let x = play[i].get_chip_x_mult();
            if x > 0.0 {
                mult = mod_mult(mult * x);
            }
            if let Some(ed) = play[i].edition {
                match ed {
                    Edition::Foil => chips = mod_chips(chips + 50.0, chip_cap),
                    Edition::Holo => mult += 10.0,
                    Edition::Polychrome => mult = mod_mult(mult * 1.5),
                    Edition::Negative => {}
                }
            }
            // effects[2..]: joker 'individual' effects, one per joker in
            // slot order (state_events.lua:693-699), each fully applied
            // before the next (:702-777). Hiker's perma_bonus lands on the
            // played card itself (visible to this card's NEXT repetition).
            for j in 0..jokers.len() {
                let eval = calculate_joker_at(
                    jokers,
                    j,
                    &JokerContext::Individual {
                        hand: &hinfo!(),
                        area: CardArea::Play,
                        other_card: &play[i],
                    },
                    &globals,
                    rng,
                );
                if let Some(e) = eval {
                    apply_individual_effect(&e, &mut chips, &mut mult, &mut dollars, chip_cap);
                    if e.perma_bonus_add != 0.0 {
                        play[i].perma_bonus += e.perma_bonus_add;
                    }
                    if let Some(cc) = e.create_consumable {
                        consumables_created.push(cc);
                        globals.consumable_pending += 1;
                    }
                }
            }
            // state_events.lua:700 — the lucky flag lives one repetition.
            play[i].lucky_trigger = false;
        }
    }

    // Hook 3: held cards (state_events.lua:784-872). Debuffed cards still
    // iterate (their getters return 0); the Red-seal repetition only counts
    // when the card produced any effect — its own steel x_mult or a joker
    // individual effect (:813-818). Effects (and joker dispatches) are
    // recomputed on every repetition, like the Lua while-loop.
    for hi in 0..held.len() {
        let mut reps = 1usize;
        let mut j = 0usize;
        while j < reps {
            // effects[1]: eval_card hand-area (common_events.lua:624-639):
            // h_mult (no base-game source on plain cards) + steel x_mult.
            let hx = held[hi].get_chip_h_x_mult();
            let mut effs: Vec<JokerEffect> = Vec::new();
            for k in 0..jokers.len() {
                let eval = calculate_joker_at(
                    jokers,
                    k,
                    &JokerContext::Individual {
                        hand: &hinfo!(),
                        area: CardArea::Hand,
                        other_card: &held[hi],
                    },
                    &globals,
                    rng,
                );
                if let Some(e) = eval {
                    effs.push(e);
                }
            }
            if j == 0 {
                // Red seal (calculate_seal checks debuff, card.lua:2243).
                if held[hi].seal == Some(Seal::Red)
                    && !held[hi].debuff
                    && (hx > 0.0 || !effs.is_empty())
                {
                    reps += 1;
                }
                // Joker repetitions (Mime — state_events.lua:821-829).
                for k in 0..jokers.len() {
                    let eval = calculate_joker_at(
                        jokers,
                        k,
                        &JokerContext::Repetition {
                            hand: &hinfo!(),
                            area: CardArea::Hand,
                            other_card: &held[hi],
                            card_has_effects: hx > 0.0 || !effs.is_empty(),
                            is_first_scoring: false,
                        },
                        &globals,
                        rng,
                    );
                    if let Some(e) = eval {
                        reps += e.repetitions as usize;
                    }
                }
            }
            // Apply (state_events.lua:832-869): per effect, dollars →
            // h_mult → x_mult.
            if hx > 0.0 {
                mult = mod_mult(mult * hx);
            }
            for e in &effs {
                if e.dollars != 0.0 {
                    dollars += e.dollars;
                }
                if e.h_mult != 0.0 {
                    mult = mod_mult(mult + e.h_mult);
                }
                if e.x_mult != 0.0 {
                    mult = mod_mult(mult * e.x_mult);
                }
            }
            j += 1;
        }
    }

    // `G.GAME.blind.triggered` as joker_main reads it (Matador): set by
    // debuff_hand (Arm / Ox / rejected plays), modify_hand (Flint) and
    // debuffed scoring cards above. Small / Big blinds are never triggered.
    globals.blind_triggered =
        boss.as_deref().map(|b| b.triggered && !b.disabled).unwrap_or(false) || (debuffed_scoring && !cfg!(feature = "legacy_matador_debuff"));

    // Hook 4: joker editions + joker_main + joker-on-joker
    // (state_events.lua:876-944). Consumables (Planet x Observatory) are
    // not modeled. Edition chips/mult apply BEFORE joker_main, polychrome
    // x_mult AFTER joker-on-joker (:880-943; values game.lua:658-660,
    // Card:get_edition card.lua:1016-1031, nil when debuffed).
    let base_dollars = globals.dollars;
    for i in 0..jokers.len() {
        // Bull / Bootstraps read `G.GAME.dollars + dollar_buffer`: every
        // in-play payout so far (Lucky / Gold seal p_dollars, Reserved
        // Parking, Golden Ticket, Business Card, Rough Gem, To Do List,
        // Matador) sits in the buffer while `G.GAME.dollars` itself only
        // moves in the queued ease events after the play.
        if !cfg!(feature = "legacy_sweep_fixes") {
            globals.dollars = base_dollars + dollars;
            if dollars != 0.0 && matches!(jokers[i].kind.key(), "j_bull" | "j_bootstraps") && !jokers[i].debuff {
                crate::fix_trace("FIX:dollar_buffer");
            }
        }
        let ed = if jokers[i].debuff { None } else { jokers[i].edition };
        match ed {
            Some(Edition::Foil) => chips = mod_chips(chips + 50.0, chip_cap),
            Some(Edition::Holo) => mult = mod_mult(mult + 10.0),
            _ => {}
        }
        // joker_main (:905-916): mult_mod → chip_mod → Xmult_mod.
        let eval = calculate_joker_at(
            jokers,
            i,
            &JokerContext::JokerMain { hand: &hinfo!() },
            &globals,
            rng,
        );
        if let Some(e) = eval {
            if e.mult_mod != 0.0 {
                mult = mod_mult(mult + e.mult_mod);
            }
            if e.chip_mod != 0.0 {
                chips = mod_chips(chips + e.chip_mod, chip_cap);
            }
            if e.x_mult_mod != 0.0 {
                mult = mod_mult(mult * e.x_mult_mod);
            }
            // To Do List (card.lua:3491-3499) calls ease_dollars($4) from its
            // joker_main branch; the returned `dollars` carries that payout
            // into the play's dollar total (state_events applies mult/chips
            // from joker_main, money via the ease call — one $4 either way).
            if e.dollars != 0.0 {
                dollars += e.dollars;
            }
            if let Some(cc) = e.create_consumable {
                consumables_created.push(cc);
                globals.consumable_pending += 1;
            }
        }
        // Joker on joker (:919-930) — every joker reacts to _card =
        // jokers[i] (Baseball Card). Snapshot the observed joker to satisfy
        // the borrow checker; no implemented branch mutates `other`, and
        // the `self ~= other` identity check runs on indices inside
        // calculate_joker_at.
        let other = jokers[i].clone();
        for v in 0..jokers.len() {
            let eval = calculate_joker_at(
                jokers,
                v,
                &JokerContext::OtherJoker {
                    other: &other,
                    other_idx: i,
                },
                &globals,
                rng,
            );
            if let Some(e) = eval {
                if e.mult_mod != 0.0 {
                    mult = mod_mult(mult + e.mult_mod);
                }
                if e.chip_mod != 0.0 {
                    chips = mod_chips(chips + e.chip_mod, chip_cap);
                }
                if e.x_mult_mod != 0.0 {
                    mult = mod_mult(mult * e.x_mult_mod);
                }
            }
        }
        if ed == Some(Edition::Polychrome) {
            mult = mod_mult(mult * 1.5); // game.lua:660 e_polychrome
        }
    }
    // The consumable half of the same loop (state_events.lua:877
    // `#G.jokers.cards + #G.consumeables.cards`): with Observatory each
    // Planet card of the scoring hand's type returns Xmult_mod = 1.5
    // (card.lua:2294-2300), after every joker.
    for _ in 0..globals.observatory[hand_index(text)] {
        #[cfg(feature = "pick_trace")]
        crate::pick_trace::note("OBSERVATORY", true, &[]);
        mult = mod_mult(mult * 1.5);
    }

    // Hook 5: destroying-card checks (state_events.lua:950-976): per
    // scoring card, jokers first (any truthy return destroys — Sixth
    // Sense), then the glass roll; finally the remove_playing_cards eval
    // with the destroyed cards as payload.
    let mut destroyed = Vec::new();
    for &i in &scoring {
        let mut dest = false;
        for j in 0..jokers.len() {
            let eval = calculate_joker_at(
                jokers,
                j,
                &JokerContext::DestroyingCard {
                    card: &play[i],
                    full_hand: &*play,
                },
                &globals,
                rng,
            );
            if let Some(e) = eval {
                if let Some(cc) = e.create_consumable {
                    consumables_created.push(cc);
                    globals.consumable_pending += 1;
                }
                dest = true;
                break;
            }
        }
        if play[i].enhancement == Enhancement::Glass
            && !play[i].debuff
            && rng.random("glass") < prob_normal / 4.0
        {
            dest = true;
        }
        if dest {
            destroyed.push(i);
        }
    }
    // state_events.lua:974-976: removed = cards_destroyed (a destroyed
    // Glass Card counts as `shattered` — the wave branches derive that
    // from the enhancement).
    let removed: Vec<Card> = destroyed.iter().map(|&i| play[i].clone()).collect();
    for j in 0..jokers.len() {
        calculate_joker_at(
            jokers,
            j,
            &JokerContext::RemovePlayingCards { removed: &removed },
            &globals,
            rng,
        );
    }

    // Hook 6: 'after' loop (state_events.lua:1068-1075) — Seltzer counts
    // down / self-destructs, Ice Cream melts.
    let jokers_destroyed = after_hook(jokers, &hinfo!(), &globals, rng);

    // Vampire's transient `vampired` marks clear once the play resolves
    // (the deferred `v.vampired = nil` events, card.lua:3474-3480).
    for c in play.iter_mut() {
        c.vampired = false;
    }

    PlayResult {
        hand: text,
        score: (chips * mult).floor(),
        dollars,
        destroyed,
        chips,
        mult,
        debuffed_hand: false,
        ox_triggered,
        scoring_mask: scoring.iter().fold(0u8, |m, &i| m | (1 << i)),
        jokers_destroyed,
        consumables_created,
        cards_created,
    }
}

/// Hook 6: the 'after' loop over jokers (state_events.lua:1068-1075), the
/// last hook of evaluate_play — it sits OUTSIDE the debuff_hand if-else, so
/// it runs for rejected plays too. Returns the slots whose joker destroyed
/// itself (`self_destruct`: Seltzer card.lua:3601-3630, Ice Cream
/// :3571-3600 — the Lua removes the card via a deferred event, so the loop
/// always covers every slot).
fn after_hook(
    jokers: &mut [Joker],
    hand_info: &HandInfo,
    globals: &JokerGlobals,
    rng: &mut BalatroRng,
) -> Vec<usize> {
    let mut destroyed = Vec::new();
    for j in 0..jokers.len() {
        let eval = calculate_joker_at(
            jokers,
            j,
            &JokerContext::After { hand: hand_info },
            globals,
            rng,
        );
        if let Some(e) = eval
            && e.self_destruct
        {
            destroyed.push(j);
        }
    }
    destroyed
}
