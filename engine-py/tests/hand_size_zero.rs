//! Hand size at zero or below (the development log 29.24). The engine keeps the game's signed
//! `real_card_limit`; the observation column is the dealt limit `max(0, real) / MAX_HAND`, finite in every
//! state (the old usize wrapped to 1.15e18 = 2^64 / 16 at a hand size of -1); selecting a blind at a hand
//! size of zero or less ends the run like the real game's draw (`state_events.lua:356`), and the pack-skip
//! mask follows `can_skip_booster` (`button_callbacks.lua:2134`).

use balatro_engine::game::State;
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::spec::*;

fn env() -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default());
    e.reset("HANDSIZE0");
    e
}

#[test]
fn the_observation_column_is_finite_and_zero_at_and_below_a_zero_hand_size() {
    for real in [8_i64, 3, 1, 0, -1, -2, -30] {
        let mut e = env();
        e.game.hand_size = real;
        let want = real.max(0) as f32 / MAX_HAND as f32;
        let o = e.obs();
        assert!(o.global.iter().all(|x| x.is_finite()), "hand size {real}: non-finite global column");
        assert_eq!(o.global[G_HAND_SIZE], want, "hand size {real}");
        assert!(o.global[G_HAND_SIZE] >= 0.0 && o.global[G_HAND_SIZE] <= 2.0);
    }
}

#[test]
fn selecting_a_blind_at_zero_or_below_ends_the_run_and_the_obs_stays_finite() {
    for real in [0_i64, -1, -2] {
        let mut e = env();
        e.game.hand_size = real;
        let out = e.step(&Action::SelectBlind).unwrap();
        assert!(out.terminated, "hand size {real}: the run must end");
        assert_eq!(e.game.state, State::GameOver);
        assert!(out.reward.is_finite());
        let o = e.obs();
        assert!(o.global.iter().all(|x| x.is_finite()));
        assert_eq!(o.global[G_HAND_SIZE], 0.0);
    }
    // one card is a hand: the blind starts
    let mut e = env();
    e.game.hand_size = 1;
    let out = e.step(&Action::SelectBlind).unwrap();
    assert!(!out.terminated);
    assert_eq!(e.game.hand.len(), 1);
}

#[test]
fn a_negative_hand_size_is_paid_back_by_plain_arithmetic() {
    // -2, a Stuntman bought (-4), sold again (-2): the clamped old value would have said 0 and then 2.
    let mut e = env();
    e.game.hand_size = -2;
    e.game.debug_add_joker("j_stuntman", None); // -2 - 2
    assert_eq!(e.game.hand_size, -4);
    assert!(e.game.sell_joker(0)); // +2
    assert_eq!(e.game.hand_size, -2);
}

// ---------------------------------------------------------------------------
// Review (the development log 29.24, "Review"): through the Python-facing core.
// ---------------------------------------------------------------------------

/// A Mega Arcana pack at a hand size of 2 whose cards all need hand targets: after The Hanged Man destroys
/// both dealt cards (the hand is empty, the limit is 2, `can_skip_booster` is false in the real game) no pick
/// is legal either. The real game soft-locks there; the env must never offer an empty mask, so the skip
/// stays legal when nothing else is.
#[test]
fn an_open_pack_always_leaves_a_legal_action() {
    let mut e = env();
    e.game.hand_size = 2;
    e.game.tag_small = "tag_charm".to_string();
    e.step(&Action::SkipBlind).unwrap();
    assert_eq!(e.game.state, State::PackOpen);
    assert_eq!(e.game.hand.len(), 2, "the Mega Arcana pack deals the hand");
    {
        let p = e.game.pack.as_mut().unwrap();
        let tpl = p.cards[0].clone();
        p.cards.clear();
        for k in ["c_hanged_man", "c_death", "c_lovers", "c_strength", "c_hanged_man"] {
            let mut it = tpl.clone();
            it.card.center_key = k.to_string();
            p.cards.push(it);
        }
        assert_eq!(p.choices_left, 2);
    }
    let m = e.masks();
    assert!(m.action_type[A_SKIP_PACK], "a dealt hand: the pack can be skipped");
    assert!(m.pack_pick[0]);
    e.step(&Action::PickPackCard(0, vec![0, 1])).unwrap();
    assert_eq!(e.game.state, State::PackOpen);
    assert!(e.game.hand.is_empty());
    assert!(!e.game.can_skip_pack(), "the real game greys the skip button here");
    let m = e.masks();
    assert!(!m.pack_pick.iter().any(|&b| b), "every card left needs a hand target");
    assert!(e.has_legal_action(), "the env keeps an escape where the real game would soft-lock");
    assert!(m.action_type[A_SKIP_PACK]);
    e.step(&Action::SkipPack).unwrap();
    assert_eq!(e.game.state, State::BlindSelect);
}

/// Random legal play from states with a hand size around zero (negative-edition Stuntmen, Merry Andy,
/// Ouija / Ectoplasm in the slots): the observation stays finite and bounded, the signed value never
/// wraps, every non-terminal state has a legal action, and every legal action steps.
#[test]
fn fuzz_around_a_zero_hand_size_keeps_obs_finite_and_a_legal_action() {
    use balatro_engine::item_gen::Edition;
    let (mut at_or_below_zero, mut ended_by_draw, mut packs_at_zero, mut steps) = (0usize, 0usize, 0usize, 0usize);
    for case in 0..1500u64 {
        let mut e = EnvCore::new(EnvConfig::default());
        e.reset(&format!("HSFZ{case:03}"));
        let n_stuntman = (case % 6) as usize; // 8 - 2n: 8 .. -2
        for _ in 0..n_stuntman {
            e.game.debug_add_joker("j_stuntman", Some(Edition::Negative));
        }
        if case % 5 == 0 {
            e.game.debug_add_joker("j_merry_andy", Some(Edition::Negative));
        }
        if case % 3 == 0 {
            e.set_consumables(&["c_ouija".to_string(), "c_ectoplasm".to_string()]).unwrap();
        }
        if case % 4 == 1 {
            e.game.tag_small = "tag_charm".to_string();
            e.game.tag_big = "tag_ethereal".to_string();
        }
        let mut lcg: u64 = 0x9E3779B97F4A7C15 ^ case.wrapping_mul(0xD1B54A32D192ED03);
        for _ in 0..500 {
            if e.done {
                break;
            }
            let g = &e.game;
            assert!(g.hand_size > -64 && g.hand_size < 64, "case {case}: hand size {} wrapped", g.hand_size);
            assert!(g.hand.len() <= 80, "case {case}: {} cards in hand", g.hand.len());
            let o = e.obs();
            for (name, v) in [("global", &o.global), ("hand", &o.hand), ("jokers", &o.jokers), ("shop", &o.shop)] {
                assert!(v.iter().all(|x| x.is_finite()), "case {case}: non-finite obs.{name}");
            }
            let hs = o.global[G_HAND_SIZE];
            assert!((0.0..=3.0).contains(&hs), "case {case}: hand size column {hs}");
            assert_eq!(hs, g.hand_limit() as f32 / MAX_HAND as f32);
            if g.hand_size <= 0 {
                at_or_below_zero += 1;
            }
            if g.state == State::PackOpen && g.hand_size <= 0 {
                packs_at_zero += 1;
            }
            assert!(e.has_legal_action(), "case {case}: no legal action in {:?}", g.state);
            let actions = e.legal_actions();
            assert!(!actions.is_empty(), "case {case}: empty legal_actions in {:?}", e.game.state);
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // Bias: in about half of the steps prefer the actions that move the hand size or open /
            // work a pack (consumable use, selling, pack picks, tag skips), so the run stays around zero.
            let movers: Vec<&Action> = actions
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        Action::UseConsumable(..)
                            | Action::SellJoker(_)
                            | Action::SellConsumable(_)
                            | Action::PickPackCard(..)
                            | Action::SkipBlind
                            | Action::SkipPack
                    )
                })
                .collect();
            let pool: Vec<&Action> = if !movers.is_empty() && (lcg >> 20) % 2 == 0 {
                movers
            } else {
                actions.iter().collect()
            };
            let a = pool[((lcg >> 33) as usize) % pool.len()];
            e.validate(a).unwrap_or_else(|err| panic!("case {case}: legal action {a:?} invalid: {err}"));
            let was = (e.game.state, e.game.hand.len());
            let out = e.step(a).unwrap_or_else(|err| panic!("case {case}: legal action {a:?} rejected: {err}"));
            steps += 1;
            assert!(out.reward.is_finite());
            if e.game.state == State::GameOver && was.0 == State::SelectingHand && e.game.hand.is_empty() {
                ended_by_draw += 1;
            }
        }
        let o = e.obs();
        assert!(o.global.iter().all(|x| x.is_finite()));
    }
    eprintln!("hand-size fuzz: {steps} steps, {at_or_below_zero} at or below zero, {ended_by_draw} ended by the draw, {packs_at_zero} pack states");
    assert!(at_or_below_zero > 1000, "the fuzz barely reached a hand size of zero ({at_or_below_zero})");
    assert!(packs_at_zero > 0, "no pack state at a hand size of zero or less");
}
