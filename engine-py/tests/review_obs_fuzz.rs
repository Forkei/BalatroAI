//! Reviewer's fuzz: every f64 state field the game can hold set to inf / NaN / 1e308 across
//! owned jokers (all f64 slots, sell values), hand cards (perma_bonus), costs and the
//! consumables; the packed observation must stay finite.
use balatro_engine::game::State;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore};
use balatro_env::packed::*;

const SP: [f64; 6] = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1.7e308, -1.7e308, 1e300];

fn finite_or_report(e: &EnvCore, what: &str) -> Vec<usize> {
    let mut f = vec![0f32; OBS_F];
    let mut ids = vec![0i64; OBS_I];
    e.obs_into(&mut f, &mut ids);
    f.iter().enumerate().filter(|(_, x)| !x.is_finite()).map(|(i, _)| { eprintln!("{what}: obs_f[{i}] non-finite"); i }).collect()
}

#[test]
fn every_f64_state_field_stays_finite_in_the_observation() {
    let mut bad = 0;
    for deck in [0u8, 13] {
        for &x in &SP {
            let mut cfg = EnvConfig::default().with_obs_version(4);
            cfg.deck = deck;
            cfg.max_steps = 100_000;
            let mut e = EnvCore::new(cfg);
            e.reset(&seed_from_int(9));
            e.set_jokers(&[
                "j_hologram".into(), "j_gift".into(), "j_egg".into(), "j_ride_the_bus".into(),
                "j_ice_cream".into(), "j_bootstraps".into(),
            ]).unwrap();
            e.set_consumables(&["c_mercury".to_string(), "c_fool".to_string()]).unwrap();
            e.step(&Action::SelectBlind).unwrap();
            assert_eq!(e.game.state, State::SelectingHand);
            for j in e.game.jokers.iter_mut() {
                j.mult = x; j.x_mult = x; j.chips = x; j.t_mult = x; j.t_chips = x; j.extra = x;
            }
            for m in e.game.joker_meta.iter_mut() { m.extra_value = x; }
            for c in e.game.hand.iter_mut() { c.perma_bonus = x; }
            for c in e.game.deck.cards.iter_mut() { c.perma_bonus = x; }

            e.game.reroll_cost = x;
            e.game.bankrupt_at = x;
            let b = finite_or_report(&e, &format!("deck {deck} x={x} selecting"));
            bad += b.len();
            // after a play with these states (scoring runs with the poisoned state)
            let mut e2 = e.clone();
            let n = e2.game.hand.len().min(5);
            let _ = e2.step(&Action::Play((0..n).collect()));
            if !e2.done {
                bad += finite_or_report(&e2, &format!("deck {deck} x={x} after play")).len();
            }
        }
    }
    assert_eq!(bad, 0, "{bad} non-finite observation entries");
}
