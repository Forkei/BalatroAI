//! A naneinf-class hand through the env (docs/NANEINF_FRONTIER.md, "Real runs"): ~50
//! red-seal steel Kings HELD under Baron / Mime / Blueprint / Brainstorm, far past
//! `MAX_HAND` (16) and the 8 slots the 218 play subsets range over. Pins what the env
//! can and cannot see of such a hand:
//!   * the exact score of a play is correct whatever the hand size (the engine scores
//!     every held card; `preview_play` and `Action::Play` agree),
//!   * the observation and the legal actions only address the first `MAX_HAND` cards
//!     (held cards 16.. score but are invisible to the policy and cannot be played,
//!     discarded or used as targets),
//!   * `sub_play` rows (first 8 slots) carry the true score including all held cards,
//!   * every observation value stays finite.
use balatro_engine::card::{Card, Enhancement, Seal};
use balatro_engine::deck::{rank_from_letter, suit_from_letter};
use balatro_engine::game::State;
use balatro_engine::preview::{PreviewMode, SUBSETS};
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore};
use balatro_env::spec::*;

fn king(i: usize) -> Card {
    let suit = ["H", "S", "D", "C"][i % 4].chars().next().unwrap();
    let mut c = Card::new(rank_from_letter('K'), suit_from_letter(suit));
    c.enhancement = Enhancement::Steel;
    c.seal = Some(Seal::Red);
    c.unique_val = 1.0 - (i as f64 + 1.0) / 1603301.0;
    c.sort_id = 5000 + i as u64;
    c
}

fn env_with_held(n_held: usize, deck: u8) -> EnvCore {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.deck = deck;
    cfg.max_steps = 100_000;
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(11));
    e.set_jokers(&[
        "j_blueprint".into(), "j_baron".into(), "j_blueprint".into(),
        "j_blueprint".into(), "j_mime".into(), "j_brainstorm".into(),
    ]).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    let mut hand: Vec<Card> = e.game.hand.iter().take(5).cloned().collect();
    hand.extend((0..n_held).map(king));
    e.game.hand = hand;
    e.game.blind.as_mut().unwrap().chips = 1e300;
    e
}

#[test]
fn held_pile_scores_exactly_and_stays_finite() {
    for deck in [0u8, 13] {
        for n_held in [8usize, 44, 57, 90] {
            let mut e = env_with_held(n_held, deck);
            let n = e.game.hand.len();
            // observation: finite, hand count not clamped, only MAX_HAND card rows exist
            let o = e.obs();
            assert!(o.global.iter().chain(&o.hand).chain(&o.sub_play).chain(&o.g_pv).all(|x| x.is_finite()));
            assert_eq!(o.hand.len(), MAX_HAND * F_CARD);
            assert!((o.global[G_HAND_COUNT] - n as f32 / MAX_HAND as f32).abs() < 1e-6);
            // legal actions address cards 0..MAX_HAND only
            let m = e.masks();
            for a in e.legal_actions_upto(2000) {
                if let Action::Play(p) | Action::Discard(p) = &a {
                    assert!(p.iter().all(|&i| i < MAX_HAND), "{a:?} addresses a card past MAX_HAND");
                }
            }
            assert!(m.card.iter().filter(|&&b| b).count() <= MAX_HAND);
            // the exact preview of "play card 0" (the only non-King of the first five that scores)
            let pv = e.game.preview_play(&[0], PreviewMode::Exact);
            assert!(pv.valid);
            // sub_play row for {0}: finite, and equal to the exact score (log2(1+score)/16)
            let row = SUBSETS.iter().position(|s| s.len == 1 && s.idx[0] == 0).unwrap();
            let l = o.sub_play[row * F_SUB_PLAY + SP_L_SCORE];
            let want = ((1.0 + pv.score).log2() / 16.0) as f32;
            assert!(pv.score.is_infinite() || (l - want).abs() <= 1e-3 * want.max(1.0), "deck {deck} held {n_held}: row {l} want {want}");
            // the play itself scores what the preview said
            let before = e.game.chips;
            let out = e.step(&Action::Play(vec![0])).unwrap();
            let gained = if e.game.state == State::SelectingHand { e.game.chips - before } else { pv.score };
            assert!(gained == pv.score || (gained.is_nan() && pv.score.is_nan()), "deck {deck} held {n_held}: play {gained} preview {}", pv.score);
            assert!(out.reward.is_finite());
            let o2 = e.obs();
            assert!(o2.global.iter().chain(&o2.hand).chain(&o2.sub_play).chain(&o2.g_pv).all(|x| x.is_finite()));
        }
    }
}

#[test]
fn held_cards_past_max_hand_are_unaddressable() {
    let e = env_with_held(44, 0);
    assert!(e.game.hand.len() > MAX_HAND);
    let m = e.masks();
    // cards 16.. exist (they score) but the env cannot select them
    for i in MAX_HAND..e.game.hand.len().min(MAX_HAND + 3) {
        let mut ee = e.clone();
        assert!(ee.step(&Action::Play(vec![i])).is_err(), "card {i} must not be playable");
    }
    assert!(m.card.iter().filter(|&&b| b).count() <= MAX_HAND);
}
