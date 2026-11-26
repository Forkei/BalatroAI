//! `start_kit::deck_start_slots` must agree with what every deck really
//! starts with (the sampler relies on it to build kits that fit), and an
//! empty kit must be a plain start.

use balatro_engine::content;
use balatro_engine::game::Game;
use balatro_engine::start_kit::{deck_start_slots, StartKit};

#[test]
fn deck_start_slots_match_every_deck() {
    for (i, b) in content::BACKS.iter().take(15).enumerate() {
        let g = Game::new_run_deck_staked("TESTSEED", None, Default::default(), 1, i as u8);
        let (joker_slots, cons_free) = deck_start_slots(b.key);
        assert_eq!(g.joker_slots, joker_slots as i64, "{}: joker slots", b.key);
        assert_eq!(
            g.consumable_slots - g.consumables.len(),
            cons_free,
            "{}: free consumable slots",
            b.key
        );
    }
}

#[test]
fn empty_kit_is_a_plain_start() {
    for (i, _) in content::BACKS.iter().take(15).enumerate() {
        for stake in [1u8, 8] {
            let a = Game::new_run_deck_staked("BALATRO1", None, Default::default(), stake, i as u8);
            let b = Game::new_run_kit(
                "BALATRO1",
                None,
                Default::default(),
                stake,
                i as u8,
                &StartKit::default(),
            );
            // (Debug of the whole Game is unstable: the rng's stream map is a
            // HashMap.) Compare the state the start produces plus fresh draws
            // from every stream the start touched and one it did not.
            let sig = |g: &Game| {
                let mut r = g.rng.clone();
                let draws: Vec<i64> = ["shuffle", "boss", "orbital", "to_do", "rarity1sho", "Joker1"]
                    .iter()
                    .map(|k| r.randint(k, 1, 1_000_000))
                    .collect();
                format!(
                    "{:?}",
                    (
                        (g.dollars, g.hands_left, g.discards_left, g.ante),
                        (&g.boss, &g.voucher, &g.tag_small, &g.tag_big),
                        (g.hand_size, g.joker_slots, g.consumable_slots),
                        (g.consumables.len(), g.jokers.len(), g.orbital_choices),
                        (g.idol_card, g.mail_rank_id, g.ancient_suit, g.castle_suit),
                        g.deck.cards.iter().map(|c| (c.id, c.suit, c.sort_id)).collect::<Vec<_>>(),
                        draws,
                    )
                )
            };
            assert_eq!(sig(&a), sig(&b), "deck {i} stake {stake}");
        }
    }
}

#[test]
fn kit_validation_rejects_unknown_keys() {
    let mut k = StartKit::default();
    k.jokers.push(balatro_engine::start_kit::KitJoker::plain("j_nope"));
    assert!(k.validate().is_err());
    let k = StartKit { vouchers: vec!["c_fool".into()], ..Default::default() };
    assert!(k.validate().is_err());
    let k = StartKit { consumables: vec!["j_joker".into()], ..Default::default() };
    assert!(k.validate().is_err());
}
