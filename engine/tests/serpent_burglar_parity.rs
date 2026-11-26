//! The Serpent + Burglar route to a big held hand against the REAL game
//! (tools/deep_parity/gen_serpent.lua, fixture tests/fixtures/serpent_burglar_vectors.tsv):
//! ante-1 Boss forced to The Serpent, a deck of steel red-seal Kings, Burglar copied by
//! Blueprint x3 and Brainstorm (5 triggers: +15 hands, discards 0) beside Baron + Mime, one card
//! played per hand. The Serpent draws exactly 3 cards after every play (state_events.lua:363-368),
//! so the held pile grows by 2 per hand: 8 -> 10 -> ... -> 36 (52-card deck, the deck runs dry) or
//! -> 44 (82-card deck). Compared after the boss select and every play: state, hands / discards
//! left, hand size, deck size, round chips and dollars (f64 bits).

use balatro_engine::card::{Card, Enhancement, Seal};
use balatro_engine::content;
use balatro_engine::deck::{rank_from_letter, suit_from_letter};
use balatro_engine::game::{Game, State};
use std::collections::HashSet;

const FIXTURE: &str = include_str!("fixtures/serpent_burglar_vectors.tsv");

fn bits(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

fn unlocked() -> HashSet<String> {
    let mut s = HashSet::new();
    for t in [content::JOKERS, content::TAROTS, content::PLANETS, content::VOUCHERS] {
        for c in t {
            s.insert(c.key.to_string());
        }
    }
    s
}

fn state_name(s: State) -> &'static str {
    match s {
        State::BlindSelect => "BLIND_SELECT",
        State::SelectingHand => "SELECTING_HAND",
        State::RoundEval => "ROUND_EVAL",
        State::Shop => "SHOP",
        State::PackOpen => "PACK_OPEN",
        State::GameOver => "GAME_OVER",
    }
}

fn kingify(c: &mut Card, i: usize) {
    c.id = rank_from_letter('K');
    c.suit = suit_from_letter(['H', 'S', 'D', 'C'][i % 4]);
    c.enhancement = Enhancement::Steel;
    c.seal = Some(Seal::Red);
}

fn start_variant(variant: &str) -> Game {
    let mut g = Game::new_run_deck_staked("SERPENT", None, unlocked(), 1, 0);
    for _ in 0..2 {
        g.select_blind();
        g.blind.as_mut().unwrap().chips = 1.0;
        g.play(vec![0]);
        g.cash_out();
        g.end_shop();
    }
    assert_eq!(g.state, State::BlindSelect);
    g.boss = "bl_serpent".to_string();
    let jokers: &[&str] = if variant == "plain" {
        &["j_baron", "j_mime"]
    } else {
        &["j_blueprint", "j_blueprint", "j_blueprint", "j_burglar", "j_baron", "j_mime", "j_brainstorm"]
    };
    for k in jokers {
        g.debug_add_joker(k, None);
    }
    for (i, c) in g.deck.cards.iter_mut().enumerate() {
        kingify(c, i + 1);
    }
    if variant == "big" {
        for i in 1..=30usize {
            let mut c = g.deck.cards[0].clone();
            kingify(&mut c, i);
            c.sort_id = 70_000 + i as u64;
            c.unique_val = 1.0 - c.sort_id as f64 / 1603301.0;
            g.deck.cards.push(c);
        }
    }
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 1e300;
    g
}

#[test]
fn serpent_burglar_route_matches_oracle() {
    let mut g: Option<Game> = None;
    let mut rows = 0;
    let mut max_hand = 0;
    for (ln, line) in FIXTURE.lines().enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 10, "line {}", ln + 1);
        let (variant, step) = (f[1], f[2]);
        let ctx = format!("line {} variant {variant} step {step}", ln + 1);
        if step == "boss" {
            g = Some(start_variant(variant));
        } else {
            let game = g.as_mut().unwrap();
            game.play(vec![0]);
        }
        let game = g.as_ref().unwrap();
        assert_eq!(state_name(game.state), f[3], "{ctx}: state");
        assert_eq!(game.hands_left.to_string(), f[4], "{ctx}: hands_left");
        assert_eq!(game.discards_left.to_string(), f[5], "{ctx}: discards_left");
        if game.state == State::SelectingHand {
            assert_eq!(game.hand.len().to_string(), f[6], "{ctx}: hand size");
            assert_eq!(game.deck.cards.len().to_string(), f[7], "{ctx}: deck size");
        }
        let (c, want) = (game.chips, bits(f[8]));
        assert!(c.to_bits() == want.to_bits() || (c.is_nan() && want.is_nan()), "{ctx}: chips {c} want {want}");
        assert_eq!(game.dollars.to_bits(), bits(f[9]).to_bits(), "{ctx}: dollars");
        max_hand = max_hand.max(game.hand.len());
        rows += 1;
    }
    assert_eq!(rows, 45);
    assert!(max_hand >= 44, "the big variant holds 44 cards");
}
