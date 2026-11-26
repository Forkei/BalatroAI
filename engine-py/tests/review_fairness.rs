//! Adversarial-review strengthening of the fairness test (lockstep version).
//!
//! The engineer's test compares a FRESH expert at every third state. Here three
//! PERSISTENT experts (so any memory / cache keyed on something hidden would be
//! caught) play the same game in lockstep:
//!   A: reads the real game (and drives it),
//!   B: reads a fresh `Game::determinize(seed)` clone of the real game at EVERY step,
//!   C: reads a clone with the draw pile reversed + rotated, the next-ante boss /
//!      tags / voucher overwritten in the post-boss window, every face-down card
//!      replaced by a random card from the pool, and the whole RNG replaced by a
//!      different run seed.
//! Every single decision (action, rule, note) must be identical. Every state is
//! compared (not every third). Counts per state kind are printed.

use balatro_engine::game::{Game, State};
use balatro_engine::rng::BalatroRng;
use balatro_env::core::{EnvConfig, EnvCore, UnlockMode};
use balatro_env::expert_py::{legal_from_masks, to_env_action};
use balatro_expert::{kind, Expert, Params};

fn cfg(stake: u8) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(4);
    c.unlock_mode = UnlockMode::Random;
    c.stake = stake;
    c.auto_order = true;
    c
}

fn dec(ex: &mut Expert, g: &Game, masks: &balatro_env::core::Masks) -> Option<(balatro_expert::Act, balatro_expert::Rule, String)> {
    ex.decide(g, &legal_from_masks(masks), kind::ALL).map(|o| (o.act, o.rule, o.note))
}

fn scramble(g: &Game, k: u64) -> Game {
    let mut g3 = g.clone();
    // reverse + rotate the draw pile
    g3.deck.cards.reverse();
    let n = g3.deck.cards.len();
    if n > 0 {
        g3.deck.cards.rotate_left((k as usize) % n);
    }
    // swap face-down identities among themselves and with the pool (determinize does it,
    // then scramble the draw pile again)
    g3.determinize(k.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xABCDEF);
    g3.deck.cards.reverse();
    // whole RNG replaced by another run seed
    g3.rng = BalatroRng::new(&format!("ZZ{:06}", k % 1_000_000));
    let post_boss = matches!(g3.state, State::Shop | State::PackOpen | State::RoundEval) && !g3.blind_requirements().boss_known;
    if post_boss {
        g3.boss = if g3.boss == "bl_wall" { "bl_needle".into() } else { "bl_wall".into() };
        g3.tag_small = "tag_economy".into();
        g3.tag_big = "tag_investment".into();
        g3.voucher = "v_antimatter".into();
    }
    g3
}

#[test]
fn lockstep_persistent_experts_agree_on_every_state() {
    let mut per_state = [0usize; 6];
    let mut facedown_hand = 0usize;
    let mut postboss = 0usize;
    let mut total = 0usize;
    let plan: &[(u8, usize)] = &[(1, 14), (4, 8), (8, 8)];
    for &(stake, ngames) in plan {
        let mut core = EnvCore::new(cfg(stake));
        for i in 0..ngames {
            let seed = format!("REVF{stake}{i:03}");
            core.reset(&seed);
            let (mut a, mut b, mut c) =
                (Expert::new(Params::default()), Expert::new(Params::default()), Expert::new(Params::default()));
            let mut masks = core.masks();
            let mut step = 0u64;
            while !core.done && step < 6000 {
                let g = &core.game;
                let da = dec(&mut a, g, &masks);
                let mut gb = g.clone();
                gb.determinize(step * 7919 + 13);
                let db = dec(&mut b, &gb, &masks);
                let gc = scramble(g, step + 1);
                let dc = dec(&mut c, &gc, &masks);
                assert_eq!(da, db, "determinize changed decision: {seed} step {step} {:?}", g.state);
                assert_eq!(da, dc, "scramble changed decision: {seed} step {step} {:?}", g.state);
                total += 1;
                per_state[g.state as usize % 6] += 1;
                if g.state == State::SelectingHand && g.hand.iter().any(|x| x.face_down) {
                    facedown_hand += 1;
                }
                if matches!(g.state, State::Shop | State::PackOpen) && !g.blind_requirements().boss_known {
                    postboss += 1;
                }
                let act = match &da {
                    Some((act, _, _)) => to_env_action(act),
                    None => core.legal_actions_upto(1).into_iter().next().unwrap(),
                };
                let act = if core.validate_with(&act, &masks).is_ok() {
                    act
                } else {
                    core.legal_actions_upto(1).into_iter().next().unwrap()
                };
                let (_, post) = core.step_masked(&act, Some(&masks)).unwrap();
                masks = post;
                step += 1;
            }
        }
    }
    eprintln!(
        "lockstep: {total} states compared (3 perturbations each), per State index {per_state:?}, face-down hand states {facedown_hand}, post-boss shop/pack {postboss}"
    );
    assert!(facedown_hand > 0 && postboss > 0);
}
