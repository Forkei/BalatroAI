//! Completeness guard for `joker_order::SIDE_EFFECT_COPY_KEYS`.
//!
//! The order search lets Blueprint / Brainstorm change their copy target only
//! among jokers whose copy has NO effect beyond chips / mult / xmult /
//! retrigger counts. This test probes EVERY implemented joker kind through a
//! Blueprint copy (`[Blueprint, K]`, dispatch at slot 0) in EVERY context the
//! engine dispatches, with randomized hands / globals / ability state, and
//! asserts that every kind that shows a side effect is in the table:
//!   * an effect field other than {chips, mult, x_mult, h_mult, chip_mod,
//!     mult_mod, x_mult_mod, repetitions} set (dollars, creation, level-up,
//!     card mutation, boss disable, tags, hand/discard changes, ...);
//!   * or the copied joker's own state changed (scaling that escaped the
//!     `not context.blueprint` guard);
//!   * or, in a non-scoring context, an RNG draw.
//! It also checks the table is not vacuous (every listed key is an
//! implemented joker) and prints the conservative extras.

use balatro_engine::card::{Card, Edition, Enhancement, Seal, Suit};
use balatro_engine::content;
use balatro_engine::hand_eval::{HandKinds, HAND_TYPES};
use balatro_engine::joker_order::{copy_side_effect, SIDE_EFFECT_COPY_KEYS};
use balatro_engine::jokers::{
    calculate_joker_at, CardArea, HandInfo, Joker, JokerContext, JokerEffect, JokerGlobals,
    JokerKind,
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

fn side_effect_fields(e: &JokerEffect) -> bool {
    e.dollars != 0.0
        || e.p_dollars != 0.0
        || e.level_up
        || e.self_destruct
        || e.saved
        || e.perma_bonus_add != 0.0
        || e.create_consumable.is_some()
        || e.remove_card
        || e.copy_first_played
        || e.destroy_random_joker
        || e.burglar
        || e.riff_raff
        || e.create_stone_card
        || e.create_cert_card
        || e.hand_size_delta != 0
        || e.add_double_tag
        || e.slice_right
        || e.disable_boss
        || e.invisible_duplicate
        || e.perkeo_copy
        || e.todo_reroll
}

#[test]
fn every_copy_side_effect_joker_is_in_the_table() {
    let mut r = R(0xB10E_7777_1234_ABCD);
    let mut flagged: Vec<(&'static str, &'static str)> = Vec::new();
    let mut kinds_checked = 0usize;
    for proto in content::JOKERS {
        let Some(kind) = JokerKind::from_key(proto.key) else { continue };
        if matches!(kind, JokerKind::Blueprint | JokerKind::Brainstorm) {
            continue;
        }
        kinds_checked += 1;
        let mut seen: Option<&'static str> = None;
        for _trial in 0..1200 {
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
            base.debuff = false;
            // Throwback / Joker Stencil mirror `Card:update`: every dispatch
            // refreshes `x_mult` from the globals (idempotent, not a side
            // effect of the copy); start the probe from the refreshed state.
            match kind.key() {
                "j_throwback" => base.x_mult = 1.0 + g.skips as f64 * 0.25,
                "j_stencil" => {
                    base.x_mult = (g.joker_slots as f64 - g.joker_count as f64) + 1.0
                }
                _ => {}
            }
            let other = {
                let k2 = content::JOKERS[r.below(content::JOKERS.len() as u64) as usize].key;
                rand_joker(&mut r, JokerKind::from_key(k2).unwrap_or(JokerKind::Joker))
            };
            let mut bp = Joker::new(JokerKind::Blueprint);
            bp.debuff = false;
            let c0 = rand_card(&mut r, 3);
            let sets = ["Tarot", "Planet", "Spectral"];
            let keys = ["c_fool", "c_hanged_man", "c_pluto", "c_death", "c_wraith", "c_strength"];
            let set = sets[r.below(3) as usize];
            let key = keys[r.below(keys.len() as u64) as usize];
            let removed = [c0, rand_card(&mut r, 4)];
            let held0 = *held.first().unwrap_or(&c0);
            let ctxs: Vec<(&'static str, bool, JokerContext)> = vec![
                ("before", true, JokerContext::Before { hand: &hand }),
                ("after", false, JokerContext::After { hand: &hand }),
                ("joker_main", true, JokerContext::JokerMain { hand: &hand }),
                ("other_joker", true, JokerContext::OtherJoker { other: &other, other_idx: 1 }),
                (
                    "ind_play",
                    true,
                    JokerContext::Individual {
                        hand: &hand,
                        area: CardArea::Play,
                        other_card: &play[0],
                    },
                ),
                (
                    "ind_hand",
                    true,
                    JokerContext::Individual {
                        hand: &hand,
                        area: CardArea::Hand,
                        other_card: &held0,
                    },
                ),
                (
                    "rep_play",
                    true,
                    JokerContext::Repetition {
                        hand: &hand,
                        area: CardArea::Play,
                        other_card: &play[0],
                        card_has_effects: false,
                        is_first_scoring: true,
                    },
                ),
                (
                    "rep_hand",
                    true,
                    JokerContext::Repetition {
                        hand: &hand,
                        area: CardArea::Hand,
                        other_card: &held0,
                        card_has_effects: r.coin(),
                        is_first_scoring: false,
                    },
                ),
                ("destroying", false, JokerContext::DestroyingCard { card: &c0, full_hand: &play }),
                ("remove_cards", false, JokerContext::RemovePlayingCards { removed: &removed }),
                (
                    "pre_discard",
                    false,
                    JokerContext::PreDiscard { full_hand: &play, hook: r.coin() },
                ),
                (
                    "discard",
                    false,
                    JokerContext::Discard { other_card: &c0, full_hand: &play, is_last: r.coin() },
                ),
                (
                    "end_of_round",
                    false,
                    JokerContext::EndOfRound { game_over: r.coin(), boss_defeated: r.coin() },
                ),
                ("buying", false, JokerContext::BuyingCard),
                ("selling_self", false, JokerContext::SellingSelf),
                ("selling_card", false, JokerContext::SellingCard),
                ("reroll", false, JokerContext::RerollShop),
                ("ending_shop", false, JokerContext::EndingShop),
                (
                    "using",
                    false,
                    JokerContext::UsingConsumable { key, set, hanged_glass: r.below(3) as usize },
                ),
                ("open_booster", false, JokerContext::OpenBooster),
                ("skip_booster", false, JokerContext::SkippingBooster),
                (
                    "card_added",
                    false,
                    JokerContext::PlayingCardAdded { count: 1 + r.below(3) as usize },
                ),
                ("setting_blind", false, JokerContext::SettingBlind { boss: r.coin() }),
                ("first_hand", false, JokerContext::FirstHandDrawn),
            ];
            for (name, scoring_ctx, ctx) in &ctxs {
                let mut jokers = [bp, base];
                let before = format!("{:?}", jokers[1]);
                let digest = rng.digest();
                let eff = calculate_joker_at(&mut jokers, 0, ctx, &g, &mut rng);
                let state_changed = format!("{:?}", jokers[1]) != before;
                let drew = rng.digest() != digest;
                let side = eff.as_ref().is_some_and(side_effect_fields)
                    || state_changed
                    || (drew && !*scoring_ctx);
                if side && seen.is_none() {
                    seen = Some(name);
                }
                rng = BalatroRng::new("FUZZSEED");
            }
        }
        if let Some(ctx) = seen {
            flagged.push((proto.key, ctx));
        }
    }
    eprintln!(
        "copy-probe: {kinds_checked} kinds, {} show a side effect through a Blueprint",
        flagged.len()
    );
    let mut missing = Vec::new();
    for (k, ctx) in &flagged {
        eprintln!("  flagged {k} (first via {ctx})");
        if copy_side_effect(JokerKind::from_key(k).unwrap()) == 0 {
            missing.push(*k);
        }
    }
    let flagged_keys: std::collections::HashSet<&str> = flagged.iter().map(|x| x.0).collect();
    let extras: Vec<&&str> =
        SIDE_EFFECT_COPY_KEYS.iter().filter(|k| !flagged_keys.contains(**k)).collect();
    eprintln!("conservative extras (listed, never observed): {extras:?}");
    eprintln!("missing: {missing:?}");
    // Probe-invisible entries must still be implemented kinds.
    assert!(SIDE_EFFECT_COPY_KEYS.contains(&"j_matador"));
    for k in SIDE_EFFECT_COPY_KEYS {
        assert!(JokerKind::from_key(k).is_some(), "table key {k} is not an implemented joker");
    }
    assert!(missing.is_empty(), "side-effect jokers missing from SIDE_EFFECT_COPY_KEYS: {missing:?}");
    assert!(kinds_checked >= 100);
}
