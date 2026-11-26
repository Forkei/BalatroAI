//! Joker-ORDER scoring parity against the real `evaluate_play` running in the
//! headless oracle. Fixture: tests/fixtures/joker_order_vectors.tsv, generated
//! by tools/joker_order/gen_vectors.lua (run from tools/headless_oracle).
//!
//! Every row is a crafted joker stack in ONE slot order (all n! orders for
//! n <= 5, a fixed 120-order sample for n = 6) against a crafted hand. The
//! test replays each row through the engine in that same order and asserts the
//! exact hand type and `floor(chips * mult)`. This certifies the order
//! semantics `joker_order` relies on: additive before multiplicative,
//! Blueprint's right neighbour, Brainstorm's leftmost, Baseball Card timing,
//! joker-edition slots, per-card / held-card interleaving, retriggers and
//! `before`-phase card mutation (Midas Mask / Vampire).
//!
//! The chain of proof for the macro: oracle(order) == `evaluate_play_boss`
//! (this test) == `Game::play` after `apply_joker_order` == the luck-free
//! preview under that order (tests/joker_order.rs + tests/preview_parity.rs).
//! Each row additionally replays through the ordered PREVIEW on a real `Game`
//! (hand overwritten with the crafted cards), so the preview path itself is
//! checked against the oracle, not only the scorer.

use balatro_engine::card::{Card, Edition, Enhancement, Seal};
use balatro_engine::content;
use balatro_engine::deck::{rank_from_letter, suit_from_letter};
use balatro_engine::game::{Game, State};
use balatro_engine::hand_eval::EvalContext;
use balatro_engine::jokers::Joker;
use balatro_engine::preview::PreviewMode;
use balatro_engine::rng::BalatroRng;
use balatro_engine::scoring::{evaluate_play_boss, HandLevels, RoundState};
use std::collections::HashSet;

fn parse_card(spec: &str, craft_index: usize) -> Card {
    let p: Vec<&str> = spec.split(':').collect();
    let (suit, rank) = (p[0].as_bytes()[0] as char, p[0].as_bytes()[2] as char);
    let mut c = Card::new(rank_from_letter(rank), suit_from_letter(suit));
    c.unique_val = 1.0 - (craft_index as f64 + 1.0) / 1603301.0;
    let field =
        |i: usize| -> Option<&str> { p.get(i).copied().filter(|s| !s.is_empty() && *s != "-") };
    if let Some(enh) = field(1) {
        c.enhancement = match enh {
            "c_base" => Enhancement::None,
            "m_bonus" => Enhancement::Bonus,
            "m_mult" => Enhancement::Mult,
            "m_wild" => Enhancement::Wild,
            "m_glass" => Enhancement::Glass,
            "m_steel" => Enhancement::Steel,
            "m_stone" => Enhancement::Stone,
            "m_gold" => Enhancement::Gold,
            "m_lucky" => Enhancement::Lucky,
            e => panic!("bad enh {e}"),
        };
    }
    if let Some(ed) = field(2) {
        c.edition = Some(match ed {
            "e_foil" => Edition::Foil,
            "e_holo" => Edition::Holo,
            "e_polychrome" => Edition::Polychrome,
            "e_negative" => Edition::Negative,
            e => panic!("bad card edition {e}"),
        });
    }
    if let Some(seal) = field(3) {
        c.seal = Some(match seal {
            "Red" => Seal::Red,
            "Gold" => Seal::Gold,
            "Blue" => Seal::Blue,
            "Purple" => Seal::Purple,
            s => panic!("bad seal {s}"),
        });
    }
    c
}

fn parse_joker(spec: &str) -> Joker {
    let (key, ed) = spec.split_once('@').unwrap_or((spec, ""));
    let mut j = Joker::by_key(key).unwrap_or_else(|| panic!("unknown joker {key}"));
    if !ed.is_empty() {
        j.edition = Some(match ed {
            "foil" => Edition::Foil,
            "holo" => Edition::Holo,
            "polychrome" => Edition::Polychrome,
            "negative" => Edition::Negative,
            e => panic!("bad joker edition {e}"),
        });
    }
    j
}

fn unlocked() -> HashSet<String> {
    content::JOKERS.iter().map(|j| j.key.to_string()).collect()
}

#[test]
fn joker_order_scoring_matches_oracle() {
    let fixture = include_str!("fixtures/joker_order_vectors.tsv");
    let mut checked = 0usize;
    let mut preview_checked = 0usize;
    let mut failures: Vec<String> = Vec::new();
    let mut scenarios: HashSet<String> = HashSet::new();

    for line in fixture.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f[0], "JO", "bad row tag");
        let (id, name, jokers_spec, cards_spec) = (f[1], f[2], f[3], f[4]);
        let play_n: usize = f[5].parse().unwrap();
        let want_hand = f[6];
        let want_score: f64 = f[7].parse().unwrap();
        scenarios.insert(name.to_string());

        let mut cards: Vec<Card> =
            cards_spec.split(',').enumerate().map(|(i, s)| parse_card(s, i)).collect();
        let mut jokers: Vec<Joker> = jokers_spec.split('+').map(parse_joker).collect();
        let joker_n = jokers.len();

        // 1. The scorer.
        let hand_cards = cards.clone();
        let mut levels = HandLevels::default();
        let (play, held) = cards.split_at_mut(play_n);
        let mut held_v = held.to_vec();
        let mut rng = BalatroRng::new("TESTSEED");
        let round = RoundState { discards_left: 4, hands_left: 4, ..Default::default() };
        let most_played = balatro_engine::hand_eval::HAND_TYPES[11];
        let r = evaluate_play_boss(
            play,
            &mut held_v,
            &mut jokers,
            &mut levels,
            &mut rng,
            EvalContext::default(),
            round,
            None,
            most_played,
        );
        if r.hand.name() != want_hand || r.score != want_score {
            failures.push(format!(
                "JO {id} [{name}] jokers=[{jokers_spec}] cards=[{cards_spec}] play={play_n}: \
                 got {} {}, want {want_hand} {want_score}",
                r.hand.name(),
                r.score
            ));
        }
        checked += 1;

        // 2. The ordered preview on a real Game: put the jokers in via the
        // purchase order of the FIXTURE's base stack, then re-seat them with
        // `apply_joker_order`, so the preview under the permutation is the
        // thing compared with the oracle.
        let mut g = Game::new_run_deck_staked("JOPARITY", None, unlocked(), 1, 0);
        g.joker_slots = 8;
        g.select_blind();
        if g.state != State::SelectingHand {
            continue;
        }
        let keys: Vec<&str> = jokers_spec.split('+').collect();
        // Buy order = sorted keys; the fixture order is a permutation of it.
        let mut buy: Vec<&str> = keys.clone();
        buy.sort();
        for k in &buy {
            let (key, ed) = k.split_once('@').unwrap_or((k, ""));
            let edition = match ed {
                "foil" => Some(balatro_engine::item_gen::Edition::Foil),
                "holo" => Some(balatro_engine::item_gen::Edition::Holo),
                "polychrome" => Some(balatro_engine::item_gen::Edition::Polychrome),
                _ => None,
            };
            g.debug_add_joker(key, edition);
        }
        // order[k] = purchase slot of the joker that should sit at slot k.
        let mut used = vec![false; buy.len()];
        let order: Vec<usize> = keys
            .iter()
            .map(|k| {
                let i = (0..buy.len()).find(|&i| !used[i] && buy[i] == *k).unwrap();
                used[i] = true;
                i
            })
            .collect();
        assert_eq!(order.len(), joker_n);
        // Overwrite the hand with the crafted cards (same order the oracle
        // highlights: the first `play_n`).
        g.hand = hand_cards.clone();
        for (i, c) in g.hand.iter_mut().enumerate() {
            c.sort_id = 900 + i as u64;
        }
        let pos: Vec<usize> = (0..play_n).collect();
        // Fixed state the fixture assumes: level-1 hands, 4 hands / 4 discards,
        // no scaling history.
        g.levels = HandLevels::default();
        g.hands_left = 4;
        g.discards_left = 4;
        g.hands_played_this_round = 0;
        g.hands_played_total = 0;
        let pv = g.preview_play_ordered(&pos, &order);
        let mut g2 = g.clone();
        assert!(g2.apply_joker_order(&order));
        let pv2 = g2.preview_play(&pos, PreviewMode::LuckFree);
        // Full-game state differs from the bare scorer (e.g. blind chips, deck
        // tallies, Swashbuckler...) only through deck-derived globals, which no
        // fixture joker reads except Baseball/Flower Pot/etc. (pure board
        // functions). Equality with the oracle is therefore required.
        if pv.valid && !pv.luck_dependent {
            if pv.score != want_score || pv2.score != want_score {
                failures.push(format!(
                    "JO {id} [{name}] PREVIEW jokers=[{jokers_spec}]: ordered {} / applied {}, want {want_score}",
                    pv.score, pv2.score
                ));
            }
            preview_checked += 1;
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} joker-order cases diverged (first 12):\n{}",
        failures.len(),
        checked,
        failures.iter().take(12).cloned().collect::<Vec<_>>().join("\n")
    );
    assert!(checked >= 1000, "expected >=1000 rows, got {checked}");
    assert!(scenarios.len() >= 10, "{scenarios:?}");
    eprintln!("joker order parity: {checked} rows scorer, {preview_checked} rows preview");
    assert!(preview_checked >= 900, "{preview_checked}");
}
