//! ESP tests that need the real env: legality over full games, the fairness
//! contract (decisions are a function of public information only), and the kinds
//! mask. The rule-by-rule unit tests are in `expert/src/rule_tests.rs`.

use balatro_env::core::{Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::expert_py::{lane_decide, legal_from_masks};
use balatro_expert::{kind, Expert, Params, Rule};

fn cfg(stake: u8) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(4);
    c.unlock_mode = UnlockMode::Random;
    c.stake = stake;
    c.auto_order = true;
    c
}

/// Play one game with the ESP; `each(core, masks, expert, step)` is called before every action.
fn play(
    core: &mut EnvCore,
    seed: &str,
    kinds: u32,
    mut each: impl FnMut(&EnvCore, &balatro_env::core::Masks, usize),
    ex: &mut Expert,
) -> (u32, u32) {
    core.reset(seed);
    ex.new_game();
    let mut masks = core.masks();
    let (mut steps, mut illegal) = (0u32, 0u32);
    while !core.done && steps < 6000 {
        each(core, &masks, steps as usize);
        let o = lane_decide(ex, core, &masks, kinds);
        if o.illegal {
            illegal += 1;
            eprintln!("ILLEGAL {seed}: {}", o.note);
        }
        let a = o.action.unwrap_or_else(|| core.legal_actions_upto(1).into_iter().next().unwrap());
        let (_, post) = core.step_masked(&a, Some(&masks)).unwrap();
        masks = post;
        steps += 1;
    }
    (steps, illegal)
}

#[test]
fn expert_actions_are_always_legal_over_full_games() {
    let mut total = 0;
    for &stake in &[1u8, 4, 8] {
        let mut core = EnvCore::new(cfg(stake));
        let mut ex = Expert::new(Params::default());
        for i in 0..20 {
            let seed = format!("LEGAL{stake}{i:03}");
            let (steps, illegal) = play(&mut core, &seed, kind::ALL, |_, _, _| {}, &mut ex);
            assert_eq!(illegal, 0, "illegal expert action in {seed}");
            assert!(steps < 6000, "{seed} did not terminate");
            total += steps;
        }
    }
    eprintln!("legality: {total} steps, 0 illegal");
}

#[test]
fn partial_kinds_answer_only_their_decisions_and_stay_legal() {
    let mut core = EnvCore::new(cfg(1));
    for &(mask, name) in &[(kind::SHOP, "shop"), (kind::HAND, "hand"), (kind::BLIND | kind::PACK, "blind+pack")] {
        let mut ex = Expert::new(Params::default());
        let mut answered_wrong = 0;
        for i in 0..6 {
            let seed = format!("KINDS{name}{i}");
            core.reset(&seed);
            ex.new_game();
            let mut masks = core.masks();
            let mut steps = 0;
            while !core.done && steps < 6000 {
                let o = lane_decide(&mut ex, &core, &masks, mask);
                assert!(!o.illegal, "{name}: {}", o.note);
                let k = balatro_expert::act::kind_of_state(core.game.state);
                if (k & mask == 0) && o.action.is_some() {
                    answered_wrong += 1;
                }
                let a = o.action.unwrap_or_else(|| core.legal_actions_upto(1).into_iter().next().unwrap());
                let (_, post) = core.step_masked(&a, Some(&masks)).unwrap();
                masks = post;
                steps += 1;
            }
        }
        assert_eq!(answered_wrong, 0, "{name}: answered a decision kind that was not selected");
    }
}

fn decision(g: &balatro_engine::game::Game, masks: &balatro_env::core::Masks) -> Option<(balatro_expert::Act, Rule, String)> {
    let mut ex = Expert::new(Params::default());
    ex.decide(g, &legal_from_masks(masks), kind::ALL).map(|o| (o.act, o.rule, o.note))
}

/// T-FAIR: the decision of a fresh expert is identical after `Game::determinize`
/// re-samples every hidden thing (draw order, face-down identities, RNG), and
/// after the leak fields (next boss / skip tags / shop voucher, draw order) are
/// overwritten.
#[test]
fn decisions_do_not_depend_on_hidden_information() {
    let mut states = 0usize;
    let mut facedown_states = 0usize;
    let mut postboss_states = 0usize;
    let mut compared = 0usize;
    let mut naive_diffs = 0usize; // negative control: a leaky bot would be caught
    for &stake in &[1u8, 8] {
        let mut core = EnvCore::new(cfg(stake));
        let mut ex = Expert::new(Params::default());
        for i in 0..24 {
            let seed = format!("FAIR{stake}{i:03}");
            play(
                &mut core,
                &seed,
                kind::ALL,
                |c, masks, step| {
                    if step % 3 != 0 {
                        return;
                    }
                    states += 1;
                    let base = decision(&c.game, masks);
                    if c.game.hand.iter().any(|x| x.face_down) {
                        facedown_states += 1;
                    }
                    for &s in &[11u64, 4242, 987_654_321] {
                        let mut g2 = c.game.clone();
                        g2.determinize(s);
                        if c.game.state == balatro_engine::game::State::SelectingHand {
                            let naive = |g: &balatro_engine::game::Game| {
                                let t = g.preview_subsets();
                                (0..t.len()).filter(|&i| t[i].valid).max_by(|&a, &b| t[a].score.partial_cmp(&t[b].score).unwrap()).map(|i| t[i].score.to_bits())
                            };
                            if naive(&c.game) != naive(&g2) {
                                naive_diffs += 1;
                            }
                        }
                        assert_eq!(base, decision(&g2, masks), "determinize({s}) changed the decision on {seed} step {step} ({:?})", c.game.state);
                        compared += 1;
                    }
                    // overwrite the leak fields
                    let mut g3 = c.game.clone();
                    g3.deck.cards.reverse();
                    let post_boss = matches!(g3.state, balatro_engine::game::State::Shop | balatro_engine::game::State::PackOpen)
                        && !g3.blind_requirements().boss_known;
                    if post_boss {
                        postboss_states += 1;
                        g3.boss = if g3.boss == "bl_wall" { "bl_needle".into() } else { "bl_wall".into() };
                        g3.tag_small = "tag_economy".into();
                        g3.tag_big = "tag_investment".into();
                        g3.voucher = "v_antimatter".into();
                    }
                    assert_eq!(base, decision(&g3, masks), "leak fields changed the decision on {seed} step {step}");
                    compared += 1;
                },
                &mut ex,
            );
        }
    }
    eprintln!("fairness: {states} states, {compared} determinized/overwritten comparisons, {facedown_states} with face-down cards, {postboss_states} post-boss shop/pack states");
    assert!(states >= 1500, "too few states: {states}");
    assert!(facedown_states > 0 && postboss_states > 0);
    eprintln!("negative control: the raw-game best preview changed in {naive_diffs} determinized comparisons");
    assert!(naive_diffs > 0, "the test would not detect a leaky decision rule");
}

#[test]
fn the_expert_never_moves_jokers_when_the_env_orders_them() {
    // auto_order masks move_joker (budget 0 without a Dagger): the expert must not try
    let mut core = EnvCore::new(cfg(1));
    let mut ex = Expert::new(Params::default());
    let mut moves = 0;
    play(&mut core, "ORDER001", kind::ALL, |_, _, _| {}, &mut ex);
    core.reset("ORDER002");
    let mut masks = core.masks();
    while !core.done {
        let o = lane_decide(&mut ex, &core, &masks, kind::ALL);
        let a = o.action.unwrap_or_else(|| core.legal_actions_upto(1).into_iter().next().unwrap());
        if matches!(a, Action::MoveJoker(..)) {
            moves += 1;
        }
        masks = core.step_masked(&a, Some(&masks)).unwrap().1;
    }
    assert_eq!(moves, 0);
}
