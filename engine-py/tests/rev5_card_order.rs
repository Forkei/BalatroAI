//! Env revision 5 = all three handicap packages together (the development log section 24):
//! the card-arrangement keys of package A (`auto_card_order`, `ordered_targets`) are ON by
//! default at `obs_version` 5 and OFF below, and they work together with the reach action and
//! the wider hand of package C.
//!
//! * the per-version defaults, through `EnvConfig::with_obs_version`;
//! * hands of 11 to 16 cards, rich order-sensitive jokers, up to three reaches, then a play of a
//!   random window subset: the `sub_play` row of that window subset is the best-arrangement
//!   preview of the REAL cards behind it, and the play scores exactly that preview (so what the
//!   net is shown after a reach is what happens);
//! * The Death with `ordered_targets` at revision 5 and without it at revision 4, aimed at a card
//!   outside the 10-slot window (reached by a target index of the hand-target head).

use balatro_engine::card::{Card, Enhancement, Seal};
use balatro_engine::deck::{rank_from_letter, sort_hand_desc, suit_from_letter};
use balatro_engine::game::State;
use balatro_engine::preview::{PlayPreview, Subset};
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::spec::*;
use balatro_env::subsets;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const RICH: &[&str] = &[
    "j_hanging_chad", "j_photograph", "j_raised_fist", "j_baron", "j_shoot_the_moon", "j_mime",
    "j_triboulet", "j_smiley", "j_scholar", "j_fibonacci", "j_even_steven", "j_odd_todd",
    "j_greedy_joker", "j_bloodstone", "j_ancient", "j_walkie_talkie", "j_onyx_agate", "j_hack",
    "j_sock_and_buskin", "j_pareidolia", "j_splash",
];

fn cfg(v: u8, ep: u64) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(v);
    c.unlock_mode = UnlockMode::Full;
    c.deck = (ep % 15) as u8;
    c.max_steps = 100_000;
    c
}

fn lg(x: f64) -> f32 {
    ((1.0 + x.max(0.0)).log2() / 16.0) as f32
}

/// The `sub_play` row a preview must produce (columns 0..4 and 6..8: enough to tie the row to the
/// preview; the rest is the same writer as `card_order_env.rs` checks in full).
fn row_ok(row: &[f32], p: &PlayPreview) -> bool {
    row[0] == 1.0 && row[1] == p.hand.index() as f32 && row[2] == lg(p.score) && row[3] == lg(p.chips) && row[4] == lg(p.mult)
}

/// A revision-`v` env in SelectingHand holding `n` cards, three order-sensitive jokers, an
/// unclearable blind.
fn env_with_hand(v: u8, n: usize, ep: u64, rng: &mut Rng) -> EnvCore {
    let mut e = EnvCore::new(cfg(v, ep));
    e.reset(&seed_from_int(31_000 + ep));
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    for _ in 0..3 {
        e.game.debug_add_joker(RICH[rng.below(RICH.len())], None);
    }
    let mut hand: Vec<Card> = e.game.hand.clone();
    while hand.len() < n {
        hand.push(e.game.deck.cards.pop().expect("deck cards left"));
    }
    hand.truncate(n);
    // order-sensitive card variety: glass, mult, steel and red seals among the hand
    for c in hand.iter_mut() {
        match rng.below(8) {
            0 => c.enhancement = Enhancement::Glass,
            1 => c.enhancement = Enhancement::Mult,
            2 => c.enhancement = Enhancement::Steel,
            _ => {}
        }
    }
    sort_hand_desc(&mut hand);
    e.game.hand = hand;
    e.game.blind.as_mut().unwrap().chips = 1e300;
    e
}

#[test]
fn revision_5_defaults_switch_both_keys_on_and_older_revisions_stay_off() {
    for v in [3u8, 4] {
        let c = EnvConfig::default().with_obs_version(v);
        assert!(!c.auto_card_order && !c.ordered_targets, "revision {v}");
    }
    let c = EnvConfig::default().with_obs_version(5);
    assert!(c.auto_card_order && c.ordered_targets);
    // the bare default (what an old caller builds) is revision 3: off
    let d = EnvConfig::default();
    assert!(!d.auto_card_order && !d.ordered_targets);
}

#[test]
fn a_play_after_reaches_scores_the_best_order_preview_the_window_row_showed() {
    let mut rng = Rng(0x5EED_0005);
    let (mut checked, mut gained, mut outside, mut reached) = (0usize, 0usize, 0usize, 0usize);
    for ep in 0..120u64 {
        let n = 11 + (ep as usize) % 6; // 11..=16 cards
        let mut e = env_with_hand(5, n, ep, &mut rng);
        assert!(e.config.auto_card_order && e.config.ordered_targets);
        // up to three reaches, chosen among the legal ones
        for _ in 0..rng.below(4) {
            let reaches: Vec<Action> = e.legal_actions().into_iter().filter(|a| matches!(a, Action::Reach(..))).collect();
            if reaches.is_empty() {
                break;
            }
            let a = reaches[rng.below(reaches.len())].clone();
            e.step(&a).unwrap();
            reached += 1;
        }
        // a random window subset of 1..=5 cards
        for _ in 0..4 {
            let k = 1 + rng.below(5);
            let mut slots: Vec<usize> = Vec::new();
            while slots.len() < k {
                let s = rng.below(HAND_WINDOW);
                if !slots.contains(&s) {
                    slots.push(s);
                }
            }
            slots.sort_unstable();
            let perm = e.hand_perm();
            let real = perm.real_sorted(&slots);
            if real.iter().any(|&r| r >= HAND_WINDOW) {
                outside += 1;
            }
            let idx = subsets::index_of(&slots).expect("window subset");
            let sub = Subset::from_positions(&real).unwrap();
            let mut buf = Vec::new();
            e.game.preview_subset_list_best_order(&[sub], &mut buf);
            let best = buf[0].clone();
            let mut buf2 = Vec::new();
            e.game.preview_subset_list(&[sub], &mut buf2);
            let base = buf2[0].clone();
            let o = e.obs();
            let row = &o.sub_play[idx * F_SUB_PLAY..(idx + 1) * F_SUB_PLAY];
            // `step` takes REAL hand positions; the policy interface speaks window slots
            let a = e.action_from_window(Action::Play(slots.clone()));
            let e0 = e.clone();
            let out = e.step(&a).expect("legal play");
            let lp = out.last_play.expect("a play");
            if !best.valid || best.luck_dependent || best.pre_scoring_random || best.debuffed_hand
                || best.played_face_down || best.held_hidden_matters
            {
                // not comparable (luck, hidden cards): the row may legitimately be empty
            } else {
                assert!(row_ok(row, &best), "ep {ep} slots {slots:?}: window row differs from the best-order preview of {real:?}");
                assert!(best.score >= base.score, "ep {ep}: best {} < unarranged {}", best.score, base.score);
                assert_eq!(lp.score, best.score, "ep {ep} slots {slots:?} real {real:?}: scored {} but previewed {}", lp.score, best.score);
                checked += 1;
                gained += (best.score > base.score) as usize;
            }
            // restore the pre-play state for the next subset of this episode
            e = e0;
        }
    }
    eprintln!("rev5 card order + reach: {checked} plays scored their best-order preview, {gained} beat the fixed order, {outside} plays used cards outside the window, {reached} reaches");
    assert!(checked >= 300, "{checked}");
    assert!(outside >= 40, "only {outside} plays touched cards outside the window: no teeth");
    assert!(gained >= 10, "only {gained} plays gained from the arrangement: no teeth");
}

/// Twelve distinct ranks (A K Q J T 9 8 7 6 5 4 3), so the hand is 12 cards and slots 10 and 11
/// lie outside the 10-slot window; a Death in the consumable row.
fn death_env_12(ordered: bool) -> EnvCore {
    let mut c = EnvConfig::default().with_obs_version(5);
    c.unlock_mode = UnlockMode::Full;
    c.ordered_targets = ordered;
    let mut e = EnvCore::new(c);
    e.reset(&seed_from_int(31337));
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    let mut hand = Vec::new();
    for (i, r) in "AKQJT98765".chars().chain("43".chars()).enumerate() {
        let mut c = Card::new(rank_from_letter(r), suit_from_letter(['S', 'H', 'D', 'C'][i % 4]));
        c.unique_val = 1.0 - (i as f64 + 1.0) / 1603301.0;
        c.sort_id = 6000 + i as u64;
        hand.push(c);
    }
    e.game.hand = hand;
    e.game.blind.as_mut().unwrap().chips = 1e300;
    e.game.debug_add_consumable("c_death");
    e
}

#[test]
fn death_after_a_reach_copies_the_last_clicked_card_at_revision_5() {
    for ordered in [true, false] {
        for targets in [vec![4usize, 1], vec![1, 4], vec![0, 4], vec![4, 0], vec![4, 9], vec![9, 4]] {
            let mut e = death_env_12(ordered);
            assert_eq!(e.config.ordered_targets, ordered);
            // bring the real card 10 into window slot 4 and the real card 11 into slot 9
            e.step(&Action::Reach(10, 4)).unwrap();
            e.step(&Action::Reach(11, 9)).unwrap();
            let perm = e.hand_perm();
            let before: Vec<i32> = e.game.hand.iter().map(|c| c.id).collect();
            let real: Vec<usize> = targets.iter().map(|&t| perm.map(t)).collect();
            assert!(real.iter().any(|&r| r >= HAND_WINDOW), "{targets:?} -> {real:?}: needs a card outside the window");
            let a = e.action_from_window(Action::UseConsumable(0, targets.clone()));
            assert_eq!(a, Action::UseConsumable(0, real.clone()), "target order must survive the window translation");
            e.validate(&a).unwrap_or_else(|er| panic!("{targets:?}: {er}"));
            e.step(&a).unwrap();
            let after: Vec<i32> = e.game.hand.iter().map(|c| c.id).collect();
            let (lo, hi) = (real[0].min(real[1]), real[0].max(real[1]));
            // key on: the card clicked LAST is the copy source; off: the card at the higher hand slot
            let src = if ordered { before[real[1]] } else { before[hi] };
            assert_eq!(after[lo], src, "ordered={ordered} targets={targets:?} real={real:?}: {before:?} -> {after:?}");
            assert_eq!(after[hi], src, "ordered={ordered} targets={targets:?} real={real:?}: {before:?} -> {after:?}");
        }
    }
}

fn red_steel_king(i: usize) -> Card {
    let mut c = Card::new(rank_from_letter('K'), suit_from_letter(['H', 'S', 'D', 'C'][i % 4]));
    c.enhancement = Enhancement::Steel;
    c.seal = Some(Seal::Red);
    c.unique_val = 1.0 - (i as f64 + 1.0) / 1603301.0;
    c.sort_id = 5000 + i as u64;
    c
}

/// The naneinf-class board of `big_hand_env.rs` (44 to 90 held red-seal steel Kings under Baron,
/// Mime and copies) at revision 5, where the best-arrangement solver runs on every observation and
/// every play: it must stay finite, exact (the play scores the best-order preview, or is inf / NaN
/// together with it) and fast (the held-order search is a sort, not a permutation walk).
#[test]
fn huge_held_piles_stay_finite_exact_and_fast_with_the_card_order_on() {
    use balatro_engine::preview::PreviewMode;
    let t0 = std::time::Instant::now();
    for deck in [0u8, 13] {
        for n_held in [8usize, 44, 57, 90] {
            let mut c = EnvConfig::default().with_obs_version(5);
            c.deck = deck;
            c.max_steps = 100_000;
            let mut e = EnvCore::new(c);
            e.reset(&seed_from_int(11));
            e.set_jokers(&[
                "j_blueprint".into(), "j_baron".into(), "j_blueprint".into(),
                "j_blueprint".into(), "j_mime".into(), "j_brainstorm".into(),
            ])
            .unwrap();
            e.step(&Action::SelectBlind).unwrap();
            assert_eq!(e.game.state, State::SelectingHand);
            let mut hand: Vec<Card> = e.game.hand.iter().take(5).cloned().collect();
            hand.extend((0..n_held).map(red_steel_king));
            e.game.hand = hand;
            e.game.blind.as_mut().unwrap().chips = 1e300;
            let o = e.obs();
            assert!(o.global.iter().chain(&o.hand).chain(&o.sub_play).chain(&o.g_pv).chain(&o.x5).all(|x| x.is_finite()));
            let best = e.game.best_card_order(&[0]).expect("playable").preview;
            let base = e.game.preview_play(&[0], PreviewMode::LuckFree);
            assert!(best.score >= base.score || best.score.is_nan() || base.score.is_nan(), "deck {deck} held {n_held}");
            let out = e.step(&Action::Play(vec![0])).unwrap();
            let lp = out.last_play.expect("a play");
            assert!(
                lp.score == best.score || (lp.score.is_nan() && best.score.is_nan()),
                "deck {deck} held {n_held}: played {} previewed {}", lp.score, best.score
            );
            assert!(out.reward.is_finite());
            let o = e.obs();
            assert!(o.global.iter().chain(&o.hand).chain(&o.sub_play).chain(&o.g_pv).chain(&o.x5).all(|x| x.is_finite()));
        }
    }
    let el = t0.elapsed().as_secs_f64();
    eprintln!("huge held piles at revision 5: 8 boards in {el:.2} s");
    assert!(el < 60.0, "{el} s");
}
