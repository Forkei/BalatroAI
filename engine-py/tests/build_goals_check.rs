//! Independent check of the build goals (docs/BUILD_GOALS.md section 4, "checker"), written apart
//! from `build_goals.rs` and not sharing its oracle:
//!
//! (a) the mask against the ENV itself: in thousands of hand-selection states (natural games under
//!     every boss, forced bosses, random jokers from the whole catalog with random debuffs, rewritten
//!     hands with Wild / Stone / debuffed / face-down cards), every legal window play of the same state
//!     WITHOUT a goal is stepped on a clone of the env, and its `last_play` (the hand type the game
//!     scored and whether the boss rejected it) decides whether it is of the goal's type; the goal
//!     env's own `legal_actions` and type mask must be exactly the three cases of the rule (or no
//!     restriction under an active The Eye / The Mouth). The walks themselves run under the goal with
//!     random legal actions: some action is always legal and none is rejected (no deadlock);
//! (b) plain games (`BuildState::plain`, the trainer's means): decided at reset from the seed alone,
//!     equal to `plain_schedule`, never a goal up to the goal ante, start none without switching.

use std::collections::BTreeSet;

use balatro_engine::card::{Enhancement, Suit};
use balatro_engine::content::{BLINDS, JOKERS};
use balatro_engine::game::State;
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_env::build::{self, BuildCfg};
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::spec::*;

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
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn cfg(build: Option<BuildCfg>, boss: Option<&str>) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(5);
    c.stake_mix = Some([1.0; 8]);
    c.unlock_mode = UnlockMode::Random;
    c.endless = true;
    c.max_steps = 1_000_000;
    c.force_boss = boss.map(|s| s.to_string());
    c.build = build;
    c
}

/// A random legal action of the env as it is (goal included); in hand selection the score still
/// needed is lowered now and then so that games reach later antes and their bosses.
fn walk_step(e: &mut EnvCore, rng: &mut Rng) {
    if e.game.state == State::SelectingHand && rng.unit() < 0.35 {
        if let Some(b) = e.game.blind.as_ref() {
            e.game.chips = (b.chips - 1.0).max(0.0);
        }
    }
    let legal = e.legal_actions();
    assert!(!legal.is_empty(), "no legal action (goal {}, state {:?})", build::build_name(e.bs.cur), e.game.state);
    let pick = |rng: &mut Rng, f: &dyn Fn(&Action) -> bool| -> Option<Action> {
        let c: Vec<&Action> = legal.iter().filter(|a| f(a)).collect();
        (!c.is_empty()).then(|| c[rng.below(c.len())].clone())
    };
    let a = match e.game.state {
        State::BlindSelect => pick(rng, &|a| matches!(a, Action::SelectBlind)),
        State::RoundEval => pick(rng, &|a| matches!(a, Action::CashOut)),
        State::Shop if rng.unit() < 0.5 => pick(rng, &|a| matches!(a, Action::EndShop)),
        State::SelectingHand if rng.unit() < 0.7 => pick(rng, &|a| matches!(a, Action::Play(_) | Action::Discard(_))),
        _ => None,
    }
    .unwrap_or_else(|| legal[rng.below(legal.len())].clone());
    e.step(&a).unwrap_or_else(|err| panic!("legal action {a:?} rejected: {err}"));
}

/// Rewrite the hand and the jokers of a clone: repeated ranks / suits / runs, Wild (sometimes
/// debuffed: a debuffed Wild is no wild suit), Stone, debuffed and face-down cards; 0-4 random
/// catalog jokers plus some hand-detection jokers, some of them debuffed.
fn mutate(e: &EnvCore, rng: &mut Rng) -> EnvCore {
    let mut c = e.clone();
    let suits = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
    let base = 2 + rng.below(10) as i32;
    let style = rng.below(4);
    let n_suits = 1 + rng.below(4);
    for (k, card) in c.game.hand.iter_mut().enumerate() {
        card.id = match style {
            0 => base + rng.below(3) as i32,
            1 => base + (k as i32 % 6),
            2 => if rng.unit() < 0.5 { 14 } else { 2 + rng.below(4) as i32 },
            _ => 2 + rng.below(13) as i32,
        }
        .clamp(2, 14);
        card.suit = suits[rng.below(n_suits)];
        match rng.below(10) {
            0 => card.enhancement = Enhancement::Wild,
            1 => card.enhancement = Enhancement::Stone,
            _ => {}
        }
        card.debuff = rng.unit() < 0.15;
        card.face_down = rng.unit() < 0.05;
    }
    let mut keys: Vec<String> = Vec::new();
    for _ in 0..rng.below(5) {
        keys.push(JOKERS[rng.below(JOKERS.len())].key.to_string());
    }
    for d in ["j_four_fingers", "j_shortcut", "j_smeared"] {
        if rng.unit() < 0.4 {
            keys.push(d.to_string());
        }
    }
    keys.retain(|k| balatro_engine::jokers::Joker::by_key(k).is_some());
    if c.set_jokers(&keys).is_ok() {
        for j in c.game.jokers.iter_mut() {
            j.debuff = rng.unit() < 0.2;
        }
    }
    c
}

fn plays_in_window(e: &EnvCore, acts: &[Action]) -> BTreeSet<Vec<usize>> {
    let perm = e.hand_perm();
    acts.iter()
        .filter_map(|a| match a {
            Action::Play(p) if p.iter().all(|&i| perm.unmap(i) < HAND_WINDOW) => {
                let mut v = p.clone();
                v.sort_unstable();
                Some(v)
            }
            _ => None,
        })
        .collect()
}

/// Check the goal env `e` against plays stepped on clones of the same state without a goal.
/// Returns (case, number of plays stepped): 0 free, 1 only, 2 no play, 3 suspended.
fn check(e: &EnvCore) -> (usize, usize) {
    let z = build::build_hand(e.bs.cur).unwrap();
    let mut nb = e.clone();
    nb.config.build = None;
    let base_legal = nb.legal_actions();
    let base = plays_in_window(&nb, &base_legal);
    let goal_legal = e.legal_actions();
    assert!(!goal_legal.is_empty(), "no legal action under the goal");
    let got = plays_in_window(e, &goal_legal);
    let m = e.masks();
    let mb = nb.masks();
    let boss = e.game.blind.as_ref().and_then(|b| b.boss.as_ref());
    if boss.is_some_and(|b| !b.disabled && (b.name == "The Eye" || b.name == "The Mouth")) {
        assert_eq!(got, base, "suspended boss: the plays must be those without a goal");
        assert_eq!(m.action_type, mb.action_type);
        return (3, 0);
    }
    let mut fits = BTreeSet::new();
    for p in &base {
        let hidden = p.iter().any(|&i| e.game.hand[i].face_down);
        let mut c = nb.clone();
        let out = c.step(&Action::Play(p.clone())).unwrap_or_else(|err| panic!("legal play {p:?} rejected: {err}"));
        let lp = out.last_play.expect("a play reports its hand");
        assert!(HAND_TYPES.iter().any(|h| h.name() == lp.hand_name));
        if lp.hand_name == z.name() && !lp.debuffed && !hidden {
            fits.insert(p.clone());
        }
    }
    let n = base.len();
    if !fits.is_empty() {
        assert!(m.action_type[A_PLAY]);
        assert_eq!(got, fits, "goal {}: the allowed plays are not exactly the plays scored as it", z.name());
        // the validator agrees on every base play
        for p in &base {
            assert_eq!(e.validate(&Action::Play(p.clone())).is_ok(), fits.contains(p), "validator on {p:?}");
        }
        (1, n)
    } else if mb.action_type[A_DISCARD] {
        assert!(!m.action_type[A_PLAY] && m.action_type[A_DISCARD], "no play of the goal type: discard only");
        assert!(got.is_empty());
        assert!(goal_legal.iter().any(|a| matches!(a, Action::Discard(_))));
        (2, n)
    } else {
        assert_eq!(got, base, "no play of the goal type and no discard: every play");
        assert_eq!(m.action_type, mb.action_type);
        (0, n)
    }
}

#[test]
fn mask_equals_the_type_the_env_scores_for_every_play_and_never_deadlocks() {
    let mut rng = Rng(0xC4EC_4E12);
    let bosses: Vec<Option<&str>> =
        std::iter::once(None).chain(BLINDS.iter().filter(|b| b.boss).map(|b| Some(b.key))).collect();
    let mut cases = [[0u32; 4]; 13];
    let mut stepped = 0usize;
    let mut steps = 0usize;
    let mut by_boss = std::collections::BTreeMap::<String, u32>::new();
    for (bi, boss) in bosses.iter().enumerate() {
        for k in 0..4u64 {
            let goal = 1 + ((bi as u64 * 4 + k) % 12) as u8;
            let mut e = EnvCore::new(cfg(Some(BuildCfg { fixed: goal, mix: None, switch: 0.0 }), *boss));
            e.reset(&seed_from_int(0xC0DE + 97 * bi as u64 + k));
            let mut checked = 0;
            for _ in 0..600 {
                if e.done {
                    e.reset(&seed_from_int(rng.next() % 10_000_000));
                }
                if e.game.state == State::SelectingHand && checked < 12 && rng.unit() < 0.5 {
                    let (case, n) = check(&e);
                    cases[goal as usize][case] += 1;
                    stepped += n;
                    let mc = mutate(&e, &mut rng);
                    let (case, n) = check(&mc);
                    cases[goal as usize][case] += 1;
                    stepped += n;
                    checked += 1;
                    if let Some(b) = e.game.blind.as_ref().and_then(|b| b.boss.as_ref()) {
                        *by_boss.entry(b.name.to_string()).or_default() += 1;
                    }
                }
                walk_step(&mut e, &mut rng);
                steps += 1;
            }
        }
    }
    eprintln!("walk steps {steps}, plays stepped on clones {stepped}, bosses seen in checks {}", by_boss.len());
    for (g, c) in cases.iter().enumerate().skip(1) {
        eprintln!("  {:16} free {:4} only {:4} no-play {:4} suspended {:4}", build::build_name(g as u8), c[0], c[1], c[2], c[3]);
    }
    eprintln!("  {by_boss:?}");
    let tot: u32 = cases.iter().flatten().sum();
    assert!(tot > 2_000, "{tot}");
    assert!(by_boss.len() >= 25, "{by_boss:?}");
    // (high_card: a single card is always a High Card play, so its no-play case is rare)
    for g in 1..=11 {
        assert!(cases[g][2] > 0, "goal {g}: never the no-play case");
    }
}

#[test]
fn plain_games_are_decided_at_reset_from_the_seed() {
    let mut rng = Rng(77);
    let mix = vec![(0u8, 2.0), (7, 1.0), (10, 1.0)];
    let bc = BuildCfg { fixed: 0, mix: Some(mix.clone()), switch: 0.3 };
    let mut c = cfg(Some(bc.clone()), None);
    c.goal_mix = Some(vec![(6, 1.0), (8, 2.0)]);
    let mut e = EnvCore::new(c);
    let (mut eps, mut plain, mut deep_plain, mut post_goal_switch) = (0u32, 0u32, 0u32, 0u32);
    for s in 0..300u64 {
        let seed = seed_from_int(5_000_000 + s);
        e.reset(&seed);
        eps += 1;
        let g = e.goal_ante();
        assert_eq!(e.bs.plain, build::plain_schedule(&bc, &seed, g), "seed {seed}");
        let want = build::draw_start(&bc, &seed) == 0
            && (2..=g).all(|a| build::switch_draw(&bc, &seed, a).is_none_or(|z| z == 0));
        assert_eq!(e.bs.plain, want);
        let p0 = e.bs.plain;
        plain += p0 as u32;
        let mut steps = 0;
        while !e.done && steps < 3_000 {
            walk_step(&mut e, &mut rng);
            steps += 1;
            assert_eq!(e.bs.plain, p0, "plain changed during the episode");
            if p0 && e.game.ante <= g {
                assert_eq!(e.bs.cur, 0, "a plain game had a goal before its goal ante");
            }
            if p0 && e.bs.cur != 0 {
                post_goal_switch += 1;
            }
        }
        if p0 && e.game.ante >= 4 {
            deep_plain += 1;
        }
    }
    eprintln!("{eps} episodes, plain {plain}, plain reaching ante 4 {deep_plain}, plain steps under a post-goal-ante goal {post_goal_switch}");
    assert!(plain > 20 && deep_plain > 3);
    // without switching: plain = start none
    let bc0 = BuildCfg { fixed: 0, mix: Some(mix), switch: 0.0 };
    let mut e = EnvCore::new(cfg(Some(bc0.clone()), None));
    for s in 0..200u64 {
        let seed = seed_from_int(s);
        e.reset(&seed);
        assert_eq!(e.bs.plain, e.bs.start == 0);
    }
    // a fixed goal none: every game plain; a fixed goal: none; no key: none
    for (b, want) in [(Some(BuildCfg { fixed: 0, mix: None, switch: 0.0 }), true),
                      (Some(BuildCfg { fixed: 7, mix: None, switch: 0.0 }), false), (None, false)] {
        let mut e = EnvCore::new(cfg(b, None));
        e.reset(&seed_from_int(1));
        assert_eq!(e.bs.plain, want);
    }
}
