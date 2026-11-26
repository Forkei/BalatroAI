//! Guard for the preview's joker-dispatch skipping.
//!
//! `preview::reaction_mask(kind)` lists the high-volume scoring contexts a
//! joker kind can react to; the preview skips the dispatch for every other
//! (kind, context) pair. This test hammers EVERY implemented joker kind with
//! randomized contexts and ability state and asserts that for each context
//! the kind is NOT flagged for, the dispatch returns `None`, leaves the
//! joker byte-for-byte unchanged and draws nothing from the RNG — i.e. that
//! skipping it is unobservable. Blueprint / Brainstorm are exercised both
//! alone (they resolve to nothing) and via the full-game parity test.

use balatro_engine::card::{Card, Edition, Enhancement, Seal, Suit};
use balatro_engine::content;
use balatro_engine::hand_eval::{HandKinds, HAND_TYPES};
use balatro_engine::jokers::{
    calculate_joker_at, CardArea, HandInfo, Joker, JokerContext, JokerGlobals, JokerKind,
};
use balatro_engine::preview::{
    reaction_mask, REACTS_BEFORE, REACTS_IND_HAND, REACTS_IND_PLAY, REACTS_OTHER_JOKER,
    REACTS_REP_HAND, REACTS_REP_PLAY,
};
use balatro_engine::rng::BalatroRng;

struct R(u64);
impl R {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
}

fn rand_suit(r: &mut R) -> Suit {
    [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][r.below(4) as usize]
}

fn rand_card(r: &mut R, n: usize) -> Card {
    let mut c = Card::new(2 + r.below(13) as i32, rand_suit(r));
    c.enhancement = [
        Enhancement::None,
        Enhancement::None,
        Enhancement::Bonus,
        Enhancement::Mult,
        Enhancement::Wild,
        Enhancement::Glass,
        Enhancement::Steel,
        Enhancement::Stone,
        Enhancement::Gold,
        Enhancement::Lucky,
    ][r.below(10) as usize];
    c.edition = [None, Some(Edition::Foil), Some(Edition::Holo), Some(Edition::Polychrome)]
        [r.below(4) as usize];
    c.seal = [None, Some(Seal::Red), Some(Seal::Gold), Some(Seal::Blue)][r.below(4) as usize];
    c.debuff = r.below(6) == 0;
    c.lucky_trigger = r.below(5) == 0;
    c.vampired = r.below(20) == 0;
    c.unique_val = 1.0 - (n as f64 + 1.0) / 1_603_301.0;
    c
}

fn rand_globals(r: &mut R) -> JokerGlobals {
    let mut g = JokerGlobals::default();
    g.joker_count = 1 + r.below(8) as usize;
    g.discards_left = r.below(5) as u32;
    g.hands_left = r.below(5) as u32;
    g.scoring_hand_played = r.below(12) as u32;
    g.scoring_played_this_round = r.below(4) as u32;
    g.smeared = r.coin();
    g.pareidolia = r.below(5) == 0;
    g.splash = r.below(5) == 0;
    g.dollars = r.below(120) as f64 - 10.0;
    g.deck_count = r.below(52) as usize;
    g.starting_deck_size = 52;
    g.playing_cards_count = 40 + r.below(20) as usize;
    g.stone_tally = r.below(6) as usize;
    g.steel_tally = r.below(6) as usize;
    g.joker_slots = 5;
    g.consumable_count = r.below(3) as usize;
    g.consumable_slots = 2 + r.below(2) as usize;
    g.consumable_pending = r.below(2) as u32;
    g.hands_played_this_round = r.below(4) as u32;
    g.hands_played_total = r.below(30) as u32;
    g.discards_used = r.below(5) as u32;
    g.skips = r.below(4) as u32;
    g.tarot_used_total = r.below(10) as u32;
    g.sell_value_total = r.below(30) as f64;
    for i in 0..12 {
        g.hand_played_counts[i] = r.below(10) as u32;
        g.hand_visible[i] = r.coin();
    }
    g.ancient_suit = Some(rand_suit(r));
    g.castle_suit = Some(rand_suit(r));
    g.idol = Some((2 + r.below(13) as i32, rand_suit(r)));
    g.mail_rank = Some(2 + r.below(13) as i32);
    g.prob_normal = [1.0, 2.0, 4.0][r.below(3) as usize];
    g.ante = 1 + r.below(10) as i64;
    g.enhanced_cards_count = r.below(30) as usize;
    g
}

fn rand_joker(r: &mut R, kind: JokerKind) -> Joker {
    let mut j = Joker::new(kind);
    if r.coin() {
        j.mult += r.below(15) as f64;
    }
    if r.coin() {
        j.x_mult += r.below(8) as f64 * 0.25;
    }
    if r.coin() {
        j.chips += r.below(100) as f64;
    }
    if r.coin() {
        j.extra = r.below(12) as f64;
    }
    if r.below(3) == 0 {
        j.t_mult += r.below(10) as f64;
    }
    if r.below(3) == 0 {
        j.hands_played_at_create = r.below(20) as u32;
    }
    if r.below(3) == 0 {
        j.hand_type = Some(HAND_TYPES[r.below(12) as usize]);
    }
    if r.below(3) == 0 {
        j.to_do_hand = Some(HAND_TYPES[r.below(12) as usize]);
    }
    j.edition = [None, Some(Edition::Foil), Some(Edition::Holo), Some(Edition::Polychrome)]
        [r.below(4) as usize];
    j
}

#[test]
fn unflagged_contexts_are_inert_for_every_joker_kind() {
    let mut r = R(0xC0FF_EE12_3456_789B);
    let mut kinds_checked = 0usize;
    let mut contexts_checked = 0u64;
    let mut flagged_reactions_seen = [0u64; 6];
    for proto in content::JOKERS {
        let Some(kind) = JokerKind::from_key(proto.key) else { continue };
        kinds_checked += 1;
        let mask = reaction_mask(kind);
        for trial in 0..1500 {
            let mut rng = BalatroRng::new("FUZZSEED");
            let play_n = 1 + r.below(5) as usize;
            let play: Vec<Card> = (0..play_n).map(|i| rand_card(&mut r, i)).collect();
            let held_n = r.below(8) as usize;
            let held: Vec<Card> = (0..held_n).map(|i| rand_card(&mut r, 10 + i)).collect();
            let mut scoring: Vec<usize> = (0..play_n).filter(|_| r.coin()).collect();
            if scoring.is_empty() {
                scoring.push(0);
            }
            let kinds = HandKinds(r.below(1 << 12) as u16);
            let text = HAND_TYPES[r.below(12) as usize];
            let g = rand_globals(&mut r);
            let hand = HandInfo {
                full_hand: &play,
                scoring: &scoring,
                text,
                results: &kinds,
                held: &held,
            };
            let mut base = rand_joker(&mut r, kind);
            // Throwback / Joker Stencil mirror `Card:update`: every dispatch
            // (any context) refreshes `x_mult` from the globals
            // (jokers_wave6a.rs). That refresh is idempotent and always
            // re-run right before joker_main reads `x_mult`, so skipping
            // other dispatches is unobservable; start the probe from the
            // refreshed state so only real reactions show up.
            match kind.key() {
                "j_throwback" => base.x_mult = 1.0 + g.skips as f64 * 0.25,
                "j_stencil" => {
                    base.x_mult = (g.joker_slots as f64 - g.joker_count as f64) + 1.0
                }
                _ => {}
            }
            let other_joker = {
                let k2 = content::JOKERS[r.below(content::JOKERS.len() as u64) as usize].key;
                rand_joker(&mut r, JokerKind::from_key(k2).unwrap_or(JokerKind::Joker))
            };

            // Each probe: (flag bit, context). For unflagged bits the
            // dispatch must be unobservable.
            let mut probe = |bit: u8, idx: usize, ctx: &JokerContext| {
                let mut jokers = [base];
                let before = format!("{:?}", jokers[0]);
                let digest = rng.digest();
                let eff = calculate_joker_at(&mut jokers, 0, ctx, &g, &mut rng);
                let reacted = eff.is_some()
                    || format!("{:?}", jokers[0]) != before
                    || rng.digest() != digest;
                contexts_checked += 1;
                if mask & bit == 0 {
                    assert!(
                        !reacted,
                        "{} reacted to an unflagged context (bit {bit}): effect {:?}, trial {trial}",
                        proto.key, eff
                    );
                } else if reacted {
                    flagged_reactions_seen[idx] += 1;
                }
                // Reset RNG/joker for the next probe independent of effects.
                rng = BalatroRng::new("FUZZSEED");
            };

            for c in &held {
                probe(
                    REACTS_IND_HAND,
                    1,
                    &JokerContext::Individual { hand: &hand, area: CardArea::Hand, other_card: c },
                );
                probe(
                    REACTS_REP_HAND,
                    0,
                    &JokerContext::Repetition {
                        hand: &hand,
                        area: CardArea::Hand,
                        other_card: c,
                        card_has_effects: r.coin(),
                        is_first_scoring: false,
                    },
                );
            }
            for (i, c) in play.iter().enumerate() {
                probe(
                    REACTS_REP_PLAY,
                    3,
                    &JokerContext::Repetition {
                        hand: &hand,
                        area: CardArea::Play,
                        other_card: c,
                        card_has_effects: false,
                        is_first_scoring: i == scoring[0],
                    },
                );
                probe(
                    REACTS_IND_PLAY,
                    5,
                    &JokerContext::Individual { hand: &hand, area: CardArea::Play, other_card: c },
                );
            }
            probe(
                REACTS_OTHER_JOKER,
                2,
                &JokerContext::OtherJoker { other: &other_joker, other_idx: 1 },
            );
            probe(REACTS_BEFORE, 4, &JokerContext::Before { hand: &hand });
        }
    }
    eprintln!(
        "react fuzz: {kinds_checked} joker kinds, {contexts_checked} (kind, context) probes; \
         flagged-context reactions observed [rep_hand, ind_hand, other, rep_play, before, ind_play] = {flagged_reactions_seen:?}"
    );
    assert!(kinds_checked >= 100);
    // The flagged contexts must actually be reachable (the table is not
    // vacuously conservative about something that never fires).
    for (i, n) in flagged_reactions_seen.iter().enumerate() {
        assert!(*n > 0, "no flagged reaction observed for context slot {i}");
    }
}

#[test]
fn reaction_mask_lists_are_consistent_with_blueprint_and_copy_kinds() {
    // Copy jokers have no branches of their own: never flagged.
    assert_eq!(reaction_mask(JokerKind::Blueprint), 0);
    assert_eq!(reaction_mask(JokerKind::Brainstorm), 0);
    assert_eq!(reaction_mask(JokerKind::Mime), REACTS_REP_HAND);
    assert_eq!(reaction_mask(JokerKind::BaseballCard), REACTS_OTHER_JOKER);
}
