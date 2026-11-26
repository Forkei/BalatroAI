//! A scripted endless run on the real env (`endless: true`): boosted hand levels clear every blind in
//! one play, the ante-8 win pays `win_bonus` once without terminating, the run goes on to ante 39 where
//! the blind requirement is NaN and dies there. Every reward and every packed observation row on the way
//! is finite (the development log section 10).

use balatro_engine::game::State;
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore};
use balatro_env::packed::*;

#[test]
fn endless_env_walks_to_ante_39_with_finite_observations_and_rewards() {
    for deck in [0u8, 13] {
        let mut cfg = EnvConfig::default().with_obs_version(4);
        cfg.endless = true;
        cfg.deck = deck;
        cfg.max_steps = 100_000;
        cfg.reward.score_coef = 0.0;
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(11));
        let mut steps = 0usize;
        let mut win_bonus_steps = 0usize;
        let mut max_ante = 0;
        let mut deepest_requirement = 0.0f64;
        let mut boosted = false;
        let mut f = vec![0f32; OBS_F];
        let mut ids = vec![0i64; OBS_I];
        while !e.done && steps < 20_000 {
            steps += 1;
            max_ante = max_ante.max(e.game.ante);
            let a = match e.game.state {
                State::BlindSelect => {
                    boosted = false;
                    Action::SelectBlind
                }
                State::SelectingHand => {
                    if !boosted {
                        boosted = true;
                        let req = e.game.blind.as_ref().unwrap().chips;
                        if req.is_finite() {
                            deepest_requirement = deepest_requirement.max(req);
                        }
                        let b = if req.is_finite() { (16.0 * req).sqrt().max(1.0) } else { 1e150 };
                        for h in HAND_TYPES {
                            e.game.levels.debug_set_chips_mult(h, b * 4.0, b / 4.0);
                        }
                    }
                    let mut pos: Vec<usize> = (0..e.game.hand.len())
                        .filter(|&i| e.game.hand[i].forced_selection)
                        .collect();
                    for i in 0..e.game.hand.len() {
                        if pos.len() >= 5.min(e.game.hand.len()) {
                            break;
                        }
                        if !pos.contains(&i) {
                            pos.push(i);
                        }
                    }
                    pos.sort_unstable();
                    Action::Play(pos)
                }
                State::RoundEval => Action::CashOut,
                State::Shop => Action::EndShop,
                s => panic!("unexpected state {s:?}"),
            };
            let pre_won = e.game.won;
            let out = e.step(&a).unwrap();
            assert!(out.reward.is_finite(), "deck {deck} step {steps}: reward {}", out.reward);
            if e.game.won && !pre_won {
                win_bonus_steps += 1;
                assert!(!out.terminated, "endless: the ante-8 win must not terminate");
                assert!(out.reward >= e.config.reward.win_bonus);
            }
            if steps % 5 == 0 && !e.done {
                e.obs_into(&mut f, &mut ids);
                assert!(f.iter().all(|x| x.is_finite()), "deck {deck} step {steps}: non-finite obs");
            }
        }
        assert!(e.done, "deck {deck}: the run ends");
        assert_eq!(e.game.state, State::GameOver);
        assert_eq!(win_bonus_steps, 1, "win bonus paid exactly once");
        assert_eq!(max_ante, 39, "deck {deck}: the first unclearable blind is ante 39's Small");
        assert!(e.game.blind.as_ref().unwrap().chips.is_nan());
        assert!(deepest_requirement > 1e288 && deepest_requirement < 1e291, "{deepest_requirement:e}");
    }
}
