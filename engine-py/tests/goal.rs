//! Goal horizons (the development log "Goal horizons"): the per-episode objective `goal_ante` /
//! `goal_ante_mix` of the env layer. The engine's own win ante stays 8; only the env's termination,
//! win bonus, progress-reward scale and the two horizon observation columns follow G.
//!
//! Deep runs are driven by the same scripted, level-boosted player as `endless_env.rs`: every blind
//! falls to its first play, so a run is `SelectBlind, Play, CashOut, EndShop` per blind and the ante
//! walk is deterministic.

use balatro_engine::game::State;
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_env::core::{
    mix_choice, mix_goal, seed_from_int, Action, EnvConfig, EnvCore, StepOut, UnlockMode, MIX_SALT_STAKE,
};
use balatro_env::packed::*;
use balatro_env::spec::{G_ANTE, G_WIN_ANTE};
use balatro_env::vecenv::{ActionsIn, OutBufs, VecCore};
use std::collections::BTreeMap;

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

/// Level boost: every hand type scores about 16x the blind requirement, so any play clears it.
fn boost(e: &mut EnvCore) {
    let req = e.game.blind.as_ref().unwrap().chips;
    let b = if req.is_finite() { (16.0 * req).sqrt().max(1.0) } else { 1e150 };
    for h in HAND_TYPES {
        e.game.levels.debug_set_chips_mult(h, b * 4.0, b / 4.0);
    }
}

/// The scripted player: boost every hand level so the first play clears the blind (the formula of
/// `endless_env.rs`), play the first (forced + leading) cards, cash out, leave the shop.
fn scripted(e: &mut EnvCore) -> Action {
    match e.game.state {
        State::BlindSelect => Action::SelectBlind,
        State::SelectingHand => {
            boost(e);
            let mut pos: Vec<usize> =
                (0..e.game.hand.len()).filter(|&i| e.game.hand[i].forced_selection).collect();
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
    }
}

/// A random legal action, biased towards leaving shops / selecting blinds so episodes get going.
fn random_legal(e: &EnvCore, rng: &mut Rng) -> Action {
    let legal = e.legal_actions();
    let prog: Vec<&Action> = legal
        .iter()
        .filter(|a| matches!(a, Action::SelectBlind | Action::CashOut | Action::EndShop | Action::SkipPack))
        .collect();
    if !prog.is_empty() && rng.below(100) < 45 {
        return prog[rng.below(prog.len())].clone();
    }
    // in a round, mostly play (random hands die fast otherwise): longer episodes, more of the game
    let plays: Vec<&Action> = legal.iter().filter(|a| matches!(a, Action::Play(_))).collect();
    if !plays.is_empty() && rng.below(100) < 70 {
        return plays[rng.below(plays.len())].clone();
    }
    legal[rng.below(legal.len())].clone()
}

fn global(f: &[f32]) -> &[f32] {
    let fs = OBS_F_FIELDS[9];
    assert_eq!(fs.name, "global");
    &f[fs.offset..fs.offset + fs.len]
}

fn obs_of(e: &EnvCore) -> (Vec<f32>, Vec<i64>) {
    let mut f = vec![0f32; OBS_F];
    let mut ids = vec![0i64; OBS_I];
    e.obs_into(&mut f, &mut ids);
    (f, ids)
}

/// `a` and `b` stepped with the same action: every observable equal, bit for bit.
fn assert_same_step(a: &EnvCore, b: &EnvCore, oa: &StepOut, ob: &StepOut, ctx: &str) {
    assert_eq!(oa.reward.to_bits(), ob.reward.to_bits(), "{ctx}: reward");
    assert_eq!(oa.terminated, ob.terminated, "{ctx}: terminated");
    assert_eq!(oa.truncated, ob.truncated, "{ctx}: truncated");
    assert_eq!(oa.blind_cleared, ob.blind_cleared, "{ctx}: blind_cleared");
    assert_eq!(a.masks(), b.masks(), "{ctx}: masks");
    let (fa, ia) = obs_of(a);
    let (fb, ib) = obs_of(b);
    assert!(fa.iter().zip(&fb).all(|(x, y)| x.to_bits() == y.to_bits()), "{ctx}: float obs");
    assert_eq!(ia, ib, "{ctx}: id obs");
    assert_eq!(a.game.ante, b.game.ante, "{ctx}: ante");
    assert_eq!(a.game.won, b.game.won, "{ctx}: won");
    assert_eq!(a.goal_reached, b.goal_reached, "{ctx}: goal_reached");
}

/// Random-legal play of `plain` (no goal key) and `other` side by side: the actions come from
/// `plain`, both envs must agree on everything, every step.
/// With `boosted` both envs get the level boost before every hand decision, so random play (shops,
/// packs, consumables, discards) goes through many antes instead of dying in the first round.
fn compare_random_episode(
    plain: &mut EnvCore,
    other: &mut EnvCore,
    seed: &str,
    rng: &mut Rng,
    boosted: bool,
    ctx: &str,
) -> usize {
    plain.reset(seed);
    other.reset(seed);
    let mut steps = 0;
    while !plain.done && steps < 3000 {
        if boosted && plain.game.state == State::SelectingHand {
            boost(plain);
            boost(other);
        }
        let a = random_legal(plain, rng);
        let op = plain.step(&a).unwrap();
        let oo = other.step(&a).unwrap();
        assert_same_step(plain, other, &op, &oo, &format!("{ctx} step {steps}"));
        assert_eq!(plain.done, other.done);
        steps += 1;
    }
    steps
}

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

#[test]
fn explicit_goal_8_is_step_for_step_identical_to_no_key() {
    let mut rng = Rng(0x600D);
    let mut total = 0usize;
    let mut terminal = 0usize;
    for version in [3u8, 4] {
        for ep in 0..160u64 {
            let mut cfg = EnvConfig::default().with_obs_version(version);
            cfg.deck = (ep % 15) as u8;
            cfg.stake = 1 + (ep % 8) as u8;
            cfg.unlock_mode = if ep % 2 == 0 { UnlockMode::Random } else { UnlockMode::Fresh };
            cfg.reward.score_coef = if ep % 3 == 0 { 0.03 } else { 0.0 };
            let mut with = cfg.clone();
            with.goal_ante = Some(8);
            let mut plain = EnvCore::new(cfg);
            let mut goal8 = EnvCore::new(with);
            total += compare_random_episode(
                &mut plain,
                &mut goal8,
                &seed_from_int(70_000 + ep),
                &mut rng,
                ep % 2 == 1,
                &format!("v{version} ep {ep}"),
            );
            terminal += 1;
        }
    }
    assert!(total > 5_000, "only {total} steps compared");
    assert_eq!(terminal, 320);
}

#[test]
fn explicit_goal_8_wins_identically_on_a_boosted_run() {
    // Random play dies long before ante 8; the boosted run reaches the win and ends there.
    let mut plain = EnvCore::new(EnvConfig::default().with_obs_version(4));
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = Some(8);
    let mut goal8 = EnvCore::new(cfg);
    for s in [3u64, 4] {
        let seed = seed_from_int(s);
        plain.reset(&seed);
        goal8.reset(&seed);
        let mut steps = 0;
        while !plain.done {
            let a = scripted(&mut plain);
            let a2 = scripted(&mut goal8);
            assert_eq!(a, a2);
            let op = plain.step(&a).unwrap();
            let oo = goal8.step(&a2).unwrap();
            assert_same_step(&plain, &goal8, &op, &oo, &format!("seed {s} step {steps}"));
            steps += 1;
        }
        assert!(plain.goal_reached && goal8.goal_reached);
        assert_eq!(plain.game.ante, 9);
        assert!(plain.game.won);
    }
}

// ---------------------------------------------------------------------------
// Termination, win bonus and progress reward
// ---------------------------------------------------------------------------

/// Closed form of the progress reward of a boosted run through antes 1..=`last`: every blind pays
/// `blind_base * ante / goal`, each boss `boss_extra * ante / goal`.
fn progress(cfg: &EnvConfig, goal: i32, last: i32) -> f64 {
    let r = &cfg.reward;
    (1..=last).map(|a| (3.0 * r.blind_base + r.boss_extra) * a as f64 / goal as f64).sum()
}

struct Walk {
    total: f64,
    steps: u32,
    /// (ante before the step, terminated, reward) of every boss-clearing step.
    boss_steps: Vec<(i32, bool, f64)>,
    terminated_at_ante: i32,
}

fn walk(cfg: EnvConfig, seed: u64) -> (EnvCore, Walk) {
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(seed));
    let mut w = Walk { total: 0.0, steps: 0, boss_steps: vec![], terminated_at_ante: 0 };
    while !e.done {
        let a = scripted(&mut e);
        let pre_ante = e.game.ante;
        let out = e.step(&a).unwrap();
        w.total += out.reward;
        w.steps += 1;
        if out.blind_cleared && e.game.ante > pre_ante {
            w.boss_steps.push((pre_ante, out.terminated, out.reward));
        }
        assert!(!out.truncated, "step cap hit at step {}", w.steps);
        assert!(w.steps < 100_000);
    }
    w.terminated_at_ante = e.game.ante;
    (e, w)
}

#[test]
fn goal_3_ends_right_after_the_ante_3_boss_with_the_win_bonus() {
    for seed in [5u64, 6, 7] {
        let mut cfg = EnvConfig::default().with_obs_version(4);
        cfg.goal_ante = Some(3);
        let (e, w) = walk(cfg.clone(), seed);
        assert_eq!(e.game.ante, 4, "the boss of ante 3 fell: the ante is now 4");
        assert!(!e.game.won, "the engine's win (ante 9) is not what ended this run");
        assert!(e.goal_reached);
        assert_eq!(e.goal_ante(), 3);
        assert_eq!(w.boss_steps.len(), 3);
        assert!(w.boss_steps[..2].iter().all(|b| !b.1), "no termination before the goal");
        assert_eq!(w.boss_steps[2].0, 3);
        assert!(w.boss_steps[2].1, "terminated on the ante-3 boss");
        let expect = progress(&cfg, 3, 3) + cfg.reward.win_bonus;
        assert!((w.total - expect).abs() < 1e-9, "seed {seed}: total {} vs closed form {expect}", w.total);
        // the ante-3 boss step pays exactly base + boss_extra at full scale plus the bonus
        let last = w.boss_steps[2].2;
        assert!((last - (cfg.reward.blind_base + cfg.reward.boss_extra + cfg.reward.win_bonus)).abs() < 1e-9);
    }
}

#[test]
fn goal_1_ends_after_the_first_boss() {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = Some(1);
    let (e, w) = walk(cfg.clone(), 9);
    assert_eq!(e.game.ante, 2);
    assert!(e.goal_reached);
    let expect = progress(&cfg, 1, 1) + cfg.reward.win_bonus;
    assert!((w.total - expect).abs() < 1e-9);
}

#[test]
fn default_run_still_ends_at_the_ante_8_win_with_the_old_closed_form() {
    let cfg = EnvConfig::default().with_obs_version(4);
    let (e, w) = walk(cfg.clone(), 5);
    assert_eq!(e.game.ante, 9);
    assert!(e.game.won && e.goal_reached);
    assert_eq!(e.goal, None, "no key: the goal is the game's own horizon");
    assert_eq!(e.goal_ante(), 8);
    let expect = progress(&cfg, 8, 8) + cfg.reward.win_bonus;
    assert!((w.total - expect).abs() < 1e-9, "{} vs {expect}", w.total);
}

#[test]
fn goal_10_runs_past_the_ante_8_win_and_ends_after_the_ante_10_boss() {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = Some(10);
    cfg.max_steps = 100_000;
    let (e, w) = walk(cfg.clone(), 5);
    assert_eq!(e.game.ante, 11);
    assert!(e.game.won, "the engine's own win (ante 9) happened on the way");
    assert!(e.goal_reached);
    assert_eq!(w.boss_steps.len(), 10);
    let ante8 = w.boss_steps[7];
    assert_eq!(ante8.0, 8);
    assert!(!ante8.1, "clearing the ante-8 boss must not terminate at goal 10");
    assert!(
        (ante8.2 - (cfg.reward.blind_base + cfg.reward.boss_extra) * 0.8).abs() < 1e-9,
        "the first win pays nothing special: {}",
        ante8.2
    );
    assert!(w.boss_steps[..9].iter().all(|b| !b.1));
    assert_eq!(w.boss_steps[9].0, 10);
    assert!(w.boss_steps[9].1);
    let expect = progress(&cfg, 10, 10) + cfg.reward.win_bonus;
    assert!((w.total - expect).abs() < 1e-9, "{} vs {expect}", w.total);
}

#[test]
fn goal_16_walk_and_step_count() {
    // A boosted run is the cheapest possible path (4 steps per blind); the step count is reported so the
    // README can say how much of `max_steps` a deep goal needs at minimum.
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = Some(16);
    cfg.max_steps = 100_000;
    let (e, w) = walk(cfg.clone(), 11);
    assert_eq!(e.game.ante, 17);
    assert!(e.goal_reached);
    let expect = progress(&cfg, 16, 16) + cfg.reward.win_bonus;
    assert!((w.total - expect).abs() < 1e-8);
    println!("goal 16 boosted minimum path: {} steps", w.steps);
    assert!(w.steps < 400);
}

#[test]
fn endless_keeps_running_past_the_goal_but_pays_the_bonus_once() {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = Some(3);
    cfg.endless = true;
    cfg.max_steps = 100_000;
    let mut e = EnvCore::new(cfg.clone());
    e.reset(&seed_from_int(5));
    let mut bonus_steps = 0;
    let mut steps = 0;
    while !e.done && e.game.ante <= 6 {
        let a = scripted(&mut e);
        let pre_ante = e.game.ante;
        let out = e.step(&a).unwrap();
        steps += 1;
        if pre_ante == 3 && e.game.ante == 4 {
            bonus_steps += 1;
            assert!(!out.terminated, "endless: no termination at the goal");
            assert!(e.goal_reached);
            assert!(out.reward >= cfg.reward.win_bonus);
        }
        assert!(steps < 5000);
    }
    assert_eq!(bonus_steps, 1);
    assert!(!e.done);
    assert!(e.goal_reached, "the flag stays up for the rest of the episode");
}

/// Endless run with only the win bonus paying: after every crossing of the goal the ante is lowered
/// by one in the shop, exactly what Hieroglyph / Petroglyph do (`apply_voucher`: `ante -= 1`), so the
/// ante crosses the goal upward again. Returns (number of crossings, number of bonuses paid).
fn bonus_farm(goal: Option<i32>, crossings_wanted: usize) -> (usize, usize) {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = goal;
    cfg.endless = true;
    cfg.max_steps = 100_000;
    cfg.reward = balatro_env::core::RewardConfig {
        win_bonus: 1000.0,
        blind_base: 0.0,
        boss_extra: 0.0,
        score_coef: 0.0,
        loss_frac_scale: 0.0,
        ..cfg.reward.clone()
    };
    let g = goal.unwrap_or(8);
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(5));
    let (mut crossings, mut bonuses, mut steps) = (0, 0, 0);
    while !e.done && crossings < crossings_wanted {
        let a = scripted(&mut e);
        let pre_ante = e.game.ante;
        let out = e.step(&a).unwrap();
        steps += 1;
        assert!(steps < 20_000);
        assert!(!out.terminated, "endless never terminates at the goal");
        if out.reward >= 999.0 {
            bonuses += 1;
        }
        if pre_ante <= g && e.game.ante > g {
            crossings += 1;
            // the voucher: ante -1 (shop state, before the next blind is chosen)
            e.game.ante -= 1;
            e.game.item_ctx.ante = e.game.ante as i64;
        }
    }
    (crossings, bonuses)
}

#[test]
fn endless_win_bonus_is_paid_once_even_if_the_ante_is_lowered_and_recrosses_the_goal() {
    for goal in [None, Some(3), Some(10)] {
        let (crossings, bonuses) = bonus_farm(goal, 3);
        assert_eq!(crossings, 3, "goal {goal:?}: the scenario must re-cross the goal");
        assert_eq!(bonuses, 1, "goal {goal:?}: the bonus is paid once per episode");
    }
}

fn rung(kind: balatro_env::vecenv::RungKind, ante: Option<i32>) -> balatro_env::vecenv::Rung {
    balatro_env::vecenv::Rung {
        id: 0,
        kind,
        jokers: vec![],
        joker_pool: vec![],
        n_jokers: 0,
        hand: vec![],
        consumables: vec![],
        levels: vec![],
        deck: vec![],
        shop_jokers: vec![],
        ante,
        win_ante: None,
        wall: None,
        dollars: 15.0,
        boss: "bl_ox".to_string(),
    }
}

#[test]
fn an_explicit_goal_below_a_rung_start_ante_is_rejected() {
    use balatro_env::vecenv::{check_rungs_against_goal, RungKind};
    let start6 = [rung(RungKind::Start, Some(6))];
    // no goal key: every rung is accepted, the goal follows the rung's horizon (unchanged behaviour)
    assert!(check_rungs_against_goal(&EnvConfig::default(), &start6).is_ok());
    let mut cfg = EnvConfig::default();
    cfg.goal_ante = Some(3);
    let err = check_rungs_against_goal(&cfg, &start6).unwrap_err();
    assert!(err.contains("ante 6") && err.contains("goal ante 3"), "{err}");
    cfg.goal_ante = Some(6);
    assert!(check_rungs_against_goal(&cfg, &start6).is_ok(), "goal == start ante can still fire");
    // a mix is judged by its lowest ante
    cfg.goal_ante = None;
    cfg.goal_mix = Some(vec![(4, 0.5), (12, 0.5)]);
    assert!(check_rungs_against_goal(&cfg, &start6).is_err());
    cfg.goal_mix = Some(vec![(8, 0.5), (12, 0.5)]);
    assert!(check_rungs_against_goal(&cfg, &start6).is_ok());
    // default start ante is 8, a shop rung's 9
    cfg.goal_ante = Some(7);
    cfg.goal_mix = None;
    assert!(check_rungs_against_goal(&cfg, &[rung(RungKind::Start, None)]).is_err());
    assert!(check_rungs_against_goal(&cfg, &[rung(RungKind::Shop, None)]).is_err());
    assert!(check_rungs_against_goal(&cfg, &[rung(RungKind::Hand, None)]).is_ok());
    // a goal equal to the engine's win ante fires through `Game::won` from any start ante: a shop rung
    // (ante 9, win ante 8) with goal 8 works today and stays accepted; a start rung's own win_ante too
    cfg.goal_ante = Some(8);
    assert!(check_rungs_against_goal(&cfg, &[rung(RungKind::Shop, None)]).is_ok());
    let mut s9 = rung(RungKind::Start, Some(9));
    s9.win_ante = Some(10);
    cfg.goal_ante = Some(10);
    assert!(check_rungs_against_goal(&cfg, &[s9.clone()]).is_ok());
    cfg.goal_ante = Some(8);
    assert!(check_rungs_against_goal(&cfg, &[s9]).is_err());
}

#[test]
fn goal_flag_resets_with_the_episode_and_info_tracks_it() {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = Some(2);
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(5));
    assert!(!e.goal_reached);
    while !e.done {
        let a = scripted(&mut e);
        e.step(&a).unwrap();
    }
    assert!(e.goal_reached);
    e.reset(&seed_from_int(6));
    assert!(!e.goal_reached, "a new episode starts without the flag");
    assert_eq!(e.goal_ante(), 2);
}

#[test]
fn a_lost_run_does_not_reach_the_goal() {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = Some(12);
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(5));
    let mut rng = Rng(1);
    while !e.done {
        let a = random_legal(&e, &mut rng);
        e.step(&a).unwrap();
    }
    assert!(!e.goal_reached);
    assert!(e.game.ante < 12);
}

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

#[test]
fn horizon_columns_follow_the_goal_and_nothing_else_changes() {
    for version in [3u8, 4] {
        for goal in [1i32, 3, 8, 10, 12, 16, 24] {
            let base = EnvConfig::default().with_obs_version(version);
            let mut cfg = base.clone();
            cfg.goal_ante = Some(goal);
            let mut plain = EnvCore::new(base);
            let mut g = EnvCore::new(cfg);
            let mut rng = Rng(goal as u64 * 31 + version as u64);
            for ep in 0..4u64 {
                let seed = seed_from_int(900 + ep);
                plain.reset(&seed);
                g.reset(&seed);
                for step in 0..80 {
                    let (fp, ip) = obs_of(&plain);
                    let (fg, ig) = obs_of(&g);
                    assert_eq!(ip, ig);
                    let (gp, gg) = (global(&fp), global(&fg));
                    let ante = g.game.ante as f32;
                    assert_eq!(gg[G_ANTE].to_bits(), (ante / goal as f32).to_bits(), "v{version} G={goal} step {step}");
                    assert_eq!(gg[G_WIN_ANTE].to_bits(), (goal as f32 / 8.0).to_bits());
                    // the whole row except those two columns is the plain env's, bit for bit:
                    // the goal reads the game, never feeds it (no RNG stream is touched).
                    let g0 = OBS_F_FIELDS[9].offset;
                    for (i, (x, y)) in fp.iter().zip(&fg).enumerate() {
                        if i == g0 + G_ANTE || i == g0 + G_WIN_ANTE {
                            continue;
                        }
                        assert_eq!(x.to_bits(), y.to_bits(), "v{version} G={goal} step {step} col {i}");
                    }
                    assert_eq!(gp[G_ANTE].to_bits(), (ante / 8.0).to_bits());
                    assert_eq!(plain.masks(), g.masks());
                    if plain.done {
                        break;
                    }
                    let a = random_legal(&plain, &mut rng);
                    let op = plain.step(&a).unwrap();
                    let og = g.step(&a).unwrap();
                    assert_eq!(plain.game.ante, g.game.ante);
                    assert_eq!(op.terminated, og.terminated);
                    assert_eq!(op.blind_cleared, og.blind_cleared);
                }
            }
        }
    }
}

#[test]
fn horizon_columns_after_the_ante_advances() {
    // Boosted walk: the ante column reads ante / G at every ante, up to and past the goal.
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_ante = Some(5);
    cfg.endless = true;
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(5));
    let mut seen = [false; 8];
    while !e.done && e.game.ante <= 7 {
        let (f, _) = obs_of(&e);
        let gl = global(&f);
        assert_eq!(gl[G_ANTE].to_bits(), (e.game.ante as f32 / 5.0).to_bits());
        assert_eq!(gl[G_WIN_ANTE].to_bits(), (5.0f32 / 8.0).to_bits());
        seen[e.game.ante as usize] = true;
        let a = scripted(&mut e);
        e.step(&a).unwrap();
    }
    assert!(seen[1..=7].iter().all(|&s| s));
}

// ---------------------------------------------------------------------------
// Mix
// ---------------------------------------------------------------------------

fn mix_8_10_12_16() -> Vec<(i32, f64)> {
    vec![(8, 0.6), (10, 0.15), (12, 0.15), (16, 0.1)]
}

#[test]
fn mix_shares_follow_the_weights() {
    let mix = mix_8_10_12_16();
    let n = 4000u64;
    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for i in 0..n {
        *counts.entry(mix_goal(&seed_from_int(i), &mix)).or_default() += 1;
    }
    assert_eq!(counts.len(), 4);
    for (g, w) in &mix {
        let share = counts[g] as f64 / n as f64;
        assert!((share - w).abs() < 0.03, "goal {g}: share {share} vs weight {w}");
    }
}

#[test]
fn mix_draw_is_independent_of_the_stake_draw() {
    let goals = mix_8_10_12_16();
    let stakes = [1.0, 1.0];
    let mut by_stake = [[0usize; 2]; 2]; // [stake index][goal == 8]
    for i in 0..6000u64 {
        let s = seed_from_int(100_000 + i);
        let st = mix_choice(&s, MIX_SALT_STAKE, &stakes);
        let g8 = (mix_goal(&s, &goals) == 8) as usize;
        by_stake[st][g8] += 1;
    }
    for st in 0..2 {
        let n = (by_stake[st][0] + by_stake[st][1]) as f64;
        let p = by_stake[st][1] as f64 / n;
        assert!((p - 0.6).abs() < 0.04, "stake index {st}: P(goal 8) = {p}");
    }
}

#[test]
fn env_reset_draws_the_same_goal_as_mix_goal_and_replays() {
    let mix = mix_8_10_12_16();
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_mix = Some(mix.clone());
    cfg.goal_ante = Some(3); // the mix wins over the fixed goal
    let mut e = EnvCore::new(cfg);
    for i in 0..200u64 {
        let seed = seed_from_int(i);
        e.reset(&seed);
        assert_eq!(e.goal, Some(mix_goal(&seed, &mix)));
        assert_eq!(e.goal_ante(), mix_goal(&seed, &mix));
        let (f, _) = obs_of(&e);
        assert_eq!(global(&f)[G_WIN_ANTE].to_bits(), (e.goal_ante() as f32 / 8.0).to_bits());
    }
}

#[test]
fn vec_env_goals_do_not_depend_on_threads_or_env_order() {
    let mix = mix_8_10_12_16();
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_mix = Some(mix.clone());
    let n = 24usize;
    let seeds: Vec<String> = (0..192u64).map(|i| seed_from_int(40_000 + i)).collect();
    let run = |threads: Option<usize>, reversed: bool| -> BTreeMap<String, (i32, u8)> {
        let mut vec = VecCore::new(n, cfg.clone(), threads).unwrap();
        let mut out = OutBufs::new(n);
        let mut m = BTreeMap::new();
        for chunk in seeds.chunks(n) {
            let mut c: Vec<String> = chunk.to_vec();
            if reversed {
                c.reverse();
            }
            let ptrs = out.ptrs();
            vec.reset_arrays(&c, &ptrs);
            for (i, s) in c.iter().enumerate() {
                m.insert(s.clone(), (out.final_goal[i], out.final_goal_reached[i]));
            }
        }
        m
    };
    let a = run(None, false);
    let b = run(Some(1), false);
    let c = run(Some(4), true);
    assert_eq!(a, b);
    assert_eq!(a, c);
    for (s, (g, reached)) in &a {
        assert_eq!(*g, mix_goal(s, &mix));
        assert_eq!(*reached, 0);
    }
    assert!(a.values().map(|v| v.0).collect::<std::collections::BTreeSet<_>>().len() >= 3);
}

#[test]
fn episodes_that_draw_goal_8_are_identical_to_plain_episodes() {
    let mix = mix_8_10_12_16();
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.stake = 2;
    let mut mixed_cfg = cfg.clone();
    mixed_cfg.goal_mix = Some(mix.clone());
    let mut plain = EnvCore::new(cfg);
    let mut mixed = EnvCore::new(mixed_cfg);
    let mut rng = Rng(77);
    let mut compared = 0usize;
    let mut steps = 0usize;
    let mut other = 0usize;
    for i in 0..400u64 {
        let seed = seed_from_int(5_000 + i);
        if mix_goal(&seed, &mix) != 8 {
            other += 1;
            continue;
        }
        steps += compare_random_episode(&mut plain, &mut mixed, &seed, &mut rng, i % 2 == 1, &format!("seed {i}"));
        compared += 1;
        if compared == 120 {
            break;
        }
    }
    assert_eq!(compared, 120);
    assert!(other > 20);
    assert!(steps > 2_000);
    // and a boosted, deeper run through the mix: the goal-8 draw wins at ante 8 exactly like plain
    let seed = (0..200u64).map(seed_from_int).find(|s| mix_goal(s, &mix) == 8).unwrap();
    plain.reset(&seed);
    mixed.reset(&seed);
    while !plain.done {
        let a = scripted(&mut plain);
        let a2 = scripted(&mut mixed);
        let op = plain.step(&a).unwrap();
        let om = mixed.step(&a2).unwrap();
        assert_same_step(&plain, &mixed, &op, &om, "boosted");
    }
    assert!(mixed.done && mixed.goal_reached && mixed.game.ante == 9);
}

#[test]
fn episodes_that_draw_a_deeper_goal_play_the_same_game() {
    // A goal-12 draw is the same shuffled game as a plain one until the plain one ends: identical hands,
    // shops and masks (the goal never touches an RNG stream); only the termination differs.
    let mix = vec![(12, 1.0)];
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.endless = true; // so the plain env does not stop at ante 8 either
    let mut mixed_cfg = cfg.clone();
    mixed_cfg.goal_mix = Some(mix);
    cfg.max_steps = 100_000;
    mixed_cfg.max_steps = 100_000;
    let mut plain = EnvCore::new(cfg);
    let mut mixed = EnvCore::new(mixed_cfg);
    plain.reset(&seed_from_int(5));
    mixed.reset(&seed_from_int(5));
    let mut steps = 0;
    while !plain.done && !mixed.done {
        let a = scripted(&mut plain);
        let a2 = scripted(&mut mixed);
        assert_eq!(a, a2);
        plain.step(&a).unwrap();
        mixed.step(&a2).unwrap();
        assert_eq!(plain.masks(), mixed.masks());
        assert_eq!(plain.game.dollars, mixed.game.dollars);
        assert_eq!(plain.game.jokers.len(), mixed.game.jokers.len());
        assert_eq!(plain.game.boss, mixed.game.boss);
        steps += 1;
        if mixed.game.ante > 13 {
            break;
        }
    }
    assert!(steps > 100);
    assert!(mixed.goal_reached == (mixed.game.ante > 12));
}

// ---------------------------------------------------------------------------
// Vec env outputs
// ---------------------------------------------------------------------------

#[test]
fn vec_outputs_label_finished_episodes_with_their_goal() {
    let n = 3usize;
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.goal_mix = Some(vec![(1, 1.0), (2, 1.0), (3, 1.0)]);
    cfg.max_steps = 5000;
    let mut vec = VecCore::new(n, cfg, Some(2)).unwrap();
    let mut out = OutBufs::new(n);
    let seeds: Vec<String> = (0..n as u64).map(|i| seed_from_int(60 + i)).collect();
    let ptrs = out.ptrs();
    vec.reset_arrays(&seeds, &ptrs);
    let mut finished = 0;
    let mut goals_seen = std::collections::BTreeSet::new();
    for step in 0..400 {
        let mut a_type = vec![0i64; n];
        let mut a_sub = vec![-1i64; n];
        let mut a_ptr = vec![-1i64; n];
        let mut a_tgt = vec![-1i64; n * MAX_TGT];
        let mut a_ntgt = vec![0i64; n];
        let mut goal_before = vec![0i32; n];
        let mut ante_before = vec![0i32; n];
        for i in 0..n {
            let core = &mut vec.slots[i].core;
            goal_before[i] = core.goal_ante();
            ante_before[i] = core.game.ante;
            let a = scripted(core);
            let (t, s, p, tg, nt) = balatro_env::vecenv::encode_row(core, &a).expect("encodable");
            a_type[i] = t;
            a_sub[i] = s;
            a_ptr[i] = p;
            a_tgt[i * MAX_TGT..(i + 1) * MAX_TGT].copy_from_slice(&tg);
            a_ntgt[i] = nt;
        }
        let act = ActionsIn { a_type: &a_type, a_sub: &a_sub, a_ptr: &a_ptr, a_tgt: &a_tgt, a_ntgt: &a_ntgt };
        let ptrs = out.ptrs();
        vec.step_arrays(&act, &ptrs).expect("step");
        for i in 0..n {
            assert_eq!(out.final_goal[i], goal_before[i], "step {step} env {i}");
            if out.terminated[i] == 1 {
                finished += 1;
                goals_seen.insert(out.final_goal[i]);
                assert_eq!(out.final_goal_reached[i], 1);
                assert_eq!(out.final_ante[i], goal_before[i] + 1, "env {i}: ended on the boss of its goal");
                assert_eq!(out.final_won[i], 0, "a goal below 8 never sets the engine's win");
            } else {
                assert_eq!(out.final_goal_reached[i], 0);
            }
            // the row's obs describes the CURRENT (possibly freshly reset) episode
            let fs = OBS_F_FIELDS[9];
            let g = &out.obs_f[i * OBS_F + fs.offset..i * OBS_F + fs.offset + fs.len];
            assert_eq!(g[G_WIN_ANTE].to_bits(), (vec.slots[i].core.goal_ante() as f32 / 8.0).to_bits());
        }
        if finished >= 12 {
            break;
        }
    }
    assert!(finished >= 12);
    assert!(goals_seen.len() >= 2, "{goals_seen:?}");
}
