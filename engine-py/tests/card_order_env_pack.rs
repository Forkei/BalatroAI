//! `ordered_targets` for a Death picked from an Arcana pack (same rule as the inventory
//! Death, see `card_order_env.rs`).

use balatro_engine::card::{Card, Enhancement};
use balatro_engine::deck::{rank_from_letter, suit_from_letter};
use balatro_engine::game::{PackItem, PackState, State};
use balatro_engine::item_gen::GenCard;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};

fn card(rank: char, suit: char, enh: Enhancement, i: usize) -> Card {
    let mut c = Card::new(rank_from_letter(rank), suit_from_letter(suit));
    c.enhancement = enh;
    c.unique_val = 1.0 - (i as f64 + 1.0) / 1603301.0;
    c.sort_id = 6000 + i as u64;
    c
}

#[test]
fn ordered_targets_death_from_an_arcana_pack() {
    for ordered in [true, false] {
        let mut c = EnvConfig::default().with_obs_version(4);
        c.unlock_mode = UnlockMode::Full;
        c.ordered_targets = ordered;
        let mut e = EnvCore::new(c);
        e.reset(&seed_from_int(31337));
        e.step(&Action::SelectBlind).unwrap();
        assert_eq!(e.game.state, State::SelectingHand);
        e.game.hand = vec![
            card('A', 'S', Enhancement::Steel, 0),
            card('K', 'H', Enhancement::None, 1),
            card('5', 'D', Enhancement::Glass, 2),
            card('3', 'C', Enhancement::None, 3),
        ];
        let gc = GenCard {
            center_key: "c_death".to_string(),
            front_key: None,
            edition: None,
            cost: 3,
            todo_pick: None,
            eternal: false,
            perishable: false,
            rental: false,
            seq: 1,
            couponed: false,
        };
        e.game.pack = Some(PackState {
            key: "p_arcana_normal_1".to_string(),
            kind: "Arcana",
            choices_left: 2,
            // a second card keeps the pack (and its dealt hand) open after the pick
            cards: vec![
                PackItem { card: gc.clone(), seal: None },
                PackItem { card: GenCard { center_key: "c_pluto".to_string(), ..gc }, seal: None },
            ],
            hand_dealt: true,
            interrupt: State::BlindSelect,
        });
        e.game.state = State::PackOpen;
        let a = Action::PickPackCard(0, vec![2, 0]);
        assert!(e.validate(&a).is_ok());
        e.step(&a).unwrap();
        let ids: Vec<i32> = e.game.hand.iter().map(|c| c.id).collect();
        // key on: the Ace (slot 0, the LAST target) is copied onto slot 2; off: the 5 onto the Ace
        assert_eq!(ids[0], if ordered { 14 } else { 5 }, "ordered={ordered} {ids:?}");
        assert_eq!(ids[2], if ordered { 14 } else { 5 }, "ordered={ordered} {ids:?}");
    }
}
