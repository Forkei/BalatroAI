//! In-round tactician (`balatro_engine::tactics`) and its env wiring.
//!
//! * the solver never mutates the Game nor its RNG (state + rng digest) on >= 2,000 states;
//! * hidden-information invariance: two states identical in everything public but with a
//!   different true draw order / face-down identities give the IDENTICAL decision for the
//!   same solver seed (built with `Game::determinize`), with teeth (a leaky MaxPlay on the
//!   real hand would differ on some pairs);
//! * every decision is legal under the env's own masks / validation (forced cards, Psychic,
//!   face-down cards) on >= 20,000 states across decks / stakes / bosses;
//! * determinism; MaxPlay equals the argmax of the exact preview;
//! * env wiring: `tactician` config keys, override scopes, shadow mode, reproducibility.

use balatro_engine::game::State;
use balatro_engine::solver;
use balatro_engine::tactics::{sample_world, Choice, Scope, Tactician, TacticianKind, TacticsConfig};
use balatro_env::core::*;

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

const BOSSES: [&str; 28] = [
    "bl_hook", "bl_ox", "bl_house", "bl_wall", "bl_wheel", "bl_arm", "bl_club", "bl_fish",
    "bl_psychic", "bl_goad", "bl_water", "bl_window", "bl_manacle", "bl_eye", "bl_mouth",
    "bl_plant", "bl_serpent", "bl_pillar", "bl_needle", "bl_head", "bl_tooth", "bl_flint",
    "bl_mark", "bl_final_acorn", "bl_final_leaf", "bl_final_vessel", "bl_final_heart",
    "bl_final_bell",
];
const FACE_DOWN: [&str; 4] = ["bl_fish", "bl_house", "bl_mark", "bl_wheel"];

fn cfg_for(ep: u64, pool: &[&str], rush: bool) -> EnvConfig {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.deck = (ep % 15) as u8;
    cfg.stake = [1u8, 3, 5, 8][((ep / 15) % 4) as usize];
    cfg.unlock_mode = if ep % 3 == 0 { UnlockMode::Full } else { UnlockMode::Random };
    cfg.max_steps = 500;
    if (rush || ep % 2 == 1) && !pool.is_empty() {
        cfg.force_boss = Some(pool[(ep / 2) as usize % pool.len()].to_string());
    }
    cfg.auto_order = ep % 4 != 3;
    cfg
}

/// Policy step: plays are mostly the best raw play, with discards and random actions
/// mixed in; the round score is sometimes topped up so antes advance fast.
fn step_policy(e: &mut EnvCore, rng: &mut Rng, rush: bool) -> bool {
    if e.done {
        return false;
    }
    let state = e.game.state;
    if state == State::SelectingHand && rush {
        // rush to the boss: top the round score up so the first best play clears small / big
        if let Some(b) = e.game.blind.as_ref() {
            if b.kind != balatro_engine::game::BlindKind::Boss {
                e.game.chips = (b.chips - 1.0).max(0.0);
            }
        }
    } else if state == State::SelectingHand && rng.unit() < 0.25 {
        if let Some(b) = e.game.blind.as_ref() {
            e.game.chips = (b.chips * rng.unit() * 0.9).max(0.0);
        }
    }
    let legal = e.legal_actions();
    if legal.is_empty() {
        return false;
    }
    let a = match state {
        State::SelectingHand if rng.unit() < 0.7 => {
            let (subset, _) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
            let a = Action::Play(subset);
            if e.validate(&a).is_ok() { a } else { legal[rng.below(legal.len())].clone() }
        }
        State::BlindSelect => {
            if rng.unit() < 0.1 && legal.contains(&Action::SkipBlind) {
                Action::SkipBlind
            } else {
                Action::SelectBlind
            }
        }
        State::RoundEval => Action::CashOut,
        _ => {
            let w = |a: &Action| -> f64 {
                match (state, a) {
                    (State::Shop, Action::EndShop) => 1.5,
                    (State::Shop, Action::Buy(_)) => 10.0,
                    (State::Shop, Action::OpenPack(_)) => 7.0,
                    (State::Shop, Action::Reroll) => 1.0,
                    (State::Shop, Action::BuyAndUse(_)) => 2.0,
                    (State::PackOpen, Action::PickPackCard(..)) => 5.0,
                    (State::PackOpen, Action::SkipPack) => 0.7,
                    (_, Action::SellJoker(_) | Action::SellConsumable(_)) => 0.1,
                    (_, Action::MoveJoker(..)) => 0.05,
                    (State::SelectingHand, Action::Play(_)) => 0.05,
                    (State::SelectingHand, Action::Discard(_)) => 0.1,
                    _ => 0.3,
                }
            };
            let total: f64 = legal.iter().map(w).sum();
            let mut t = rng.unit() * total;
            let mut pick = legal.last().unwrap().clone();
            for a in &legal {
                t -= w(a);
                if t <= 0.0 {
                    pick = a.clone();
                    break;
                }
            }
            pick
        }
    };
    e.step(&a).expect("legal action rejected");
    true
}

/// Visit `quota` SelectingHand states (every one with probability `p_take`).
fn harvest(
    quota: usize,
    pool: &[&str],
    rush: bool,
    p_take: f64,
    seed0: u64,
    mut visit: impl FnMut(&mut EnvCore, usize),
) -> usize {
    let mut n = 0usize;
    let mut ep = 0u64;
    while n < quota {
        let cfg = cfg_for(ep, pool, rush);
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(seed0 + ep));
        let mut rng = Rng((seed0 + ep) ^ 0xA5A5_5A5A_1234_4321);
        for _ in 0..400 {
            if e.done || n >= quota {
                break;
            }
            if e.game.state == State::SelectingHand && rng.unit() < p_take {
                visit(&mut e, n);
                n += 1;
            }
            if !step_policy(&mut e, &mut rng, rush) {
                break;
            }
        }
        ep += 1;
    }
    n
}

fn tac(kind: TacticianKind, k: usize) -> Tactician {
    Tactician::new(TacticsConfig { kind, k_worlds: k, ..TacticsConfig::default() })
}

fn digest(g: &balatro_engine::game::Game) -> (String, u64) {
    (format!("{g:?}"), g.rng.digest())
}

fn to_action(c: &Choice) -> Action {
    match c {
        Choice::Play(p) => Action::Play(p.clone()),
        Choice::Discard(p) => Action::Discard(p.clone()),
    }
}

#[test]
fn solver_never_mutates_the_game_or_its_rng() {
    let mut tacs: Vec<Tactician> = vec![tac(TacticianKind::MaxPlay, 8), tac(TacticianKind::Lookahead1, 8), tac(TacticianKind::Rollout, 8)];
    let mut decisions = 0usize;
    let n = harvest(2400, &ALL_BOSS_POOL, false, 0.5, 11, |e, i| {
        let before = digest(&e.game);
        let seed = 1000 + i as u64;
        for (ti, t) in tacs.iter_mut().enumerate() {
            for scope in [Scope::Plays, Scope::Hand] {
                if (i + ti) % 2 == 0 || scope == Scope::Hand {
                    if t.decide(&e.game, seed, scope).is_some() {
                        decisions += 1;
                    }
                }
            }
        }
        // the world sampler works on a clone too
        let _ = sample_world(&e.game, seed);
        assert_eq!(before, digest(&e.game), "state {i}: the real game changed");
    });
    assert!(n >= 2000 && decisions >= 2000, "n={n} decisions={decisions}");
}

const ALL_BOSS_POOL: [&str; 28] = BOSSES;

#[test]
fn hidden_information_cannot_change_the_decision() {
    let mut tacs: Vec<Tactician> = vec![tac(TacticianKind::MaxPlay, 8), tac(TacticianKind::Lookahead1, 6), tac(TacticianKind::Rollout, 6)];
    let (mut pairs, mut with_fd, mut order_differs, mut leaky_differs) = (0usize, 0usize, 0usize, 0usize);
    let mut decided = 0usize;
    // half the episodes use face-down bosses, the rest anything
    let mut visit = |e: &mut EnvCore, i: usize| {
        let a = &e.game;
        let mut b = a.clone();
        b.determinize(0xBEEF_0000 + i as u64);
        let fd_a = a.face_down_hand_slots();
        assert_eq!(fd_a, b.face_down_hand_slots());
        // the PUBLIC part is identical: face-up hand cards, jokers, levels, money, blind
        for (x, y) in a.hand.iter().zip(&b.hand) {
            if !x.face_down {
                assert_eq!(format!("{x:?}"), format!("{y:?}"));
            }
        }
        assert_eq!(a.deck.cards.len(), b.deck.cards.len());
        assert_eq!(a.dollars, b.dollars);
        assert_eq!(format!("{:?}", a.levels), format!("{:?}", b.levels));
        pairs += 1;
        with_fd += !fd_a.is_empty() as usize;
        let ids = |g: &balatro_engine::game::Game| g.deck.cards.iter().map(|c| c.sort_id).collect::<Vec<_>>();
        order_differs += (ids(a) != ids(&b)) as usize;
        // teeth: the REAL-hand preview argmax differs between the two worlds' hands
        // when a face-down card is in hand (what a leaky MaxPlay would read)
        let argmax = |g: &balatro_engine::game::Game| -> Option<usize> {
            let p = g.preview_subsets();
            (0..p.len()).filter(|&j| p[j].valid).max_by(|&x, &y| {
                p[x].score.partial_cmp(&p[y].score).unwrap().then(y.cmp(&x))
            })
        };
        if !fd_a.is_empty() && a.hand.len() <= 8 && argmax(a) != argmax(&b) {
            leaky_differs += 1;
        }
        let seed = 77 + i as u64;
        for t in tacs.iter_mut() {
            for scope in [Scope::Plays, Scope::Hand] {
                let da = t.decide(a, seed, scope);
                let db = t.decide(&b, seed, scope);
                match (da, db) {
                    (Some(x), Some(y)) => {
                        decided += 1;
                        assert_eq!(x.choice, y.choice, "state {i} {:?} {scope:?}: decision depends on hidden info", t.cfg.kind);
                        assert_eq!(x.n_sims, y.n_sims);
                        assert_eq!(x.value.to_bits(), y.value.to_bits());
                    }
                    (None, None) => {}
                    _ => panic!("state {i}: one side decided, the other did not"),
                }
            }
        }
        // the candidate set is invariant too
        let ca = tacs[2].candidate_set(a, seed, Scope::Hand);
        let cb = tacs[2].candidate_set(&b, seed, Scope::Hand);
        assert_eq!(ca, cb);
    };
    let half = 700;
    harvest(half, &FACE_DOWN, true, 0.6, 31, &mut visit);
    harvest(half, &ALL_BOSS_POOL, false, 0.4, 5031, &mut visit);
    assert!(pairs >= 1400 && decided >= 4000, "pairs={pairs} decided={decided}");
    assert!(with_fd >= 300, "only {with_fd} pairs had a face-down card in hand");
    assert!(order_differs as f64 > 0.9 * pairs as f64, "the hidden draw order barely differed");
    assert!(leaky_differs >= 3, "teeth: a leaky solver would not have been caught ({leaky_differs})");
    eprintln!("pairs {pairs}, face-down {with_fd}, order differs {order_differs}, leaky argmax differs {leaky_differs}, decisions {decided}");
}

#[test]
fn every_decision_is_legal_under_the_env_masks() {
    let mut tacs: Vec<Tactician> = vec![tac(TacticianKind::MaxPlay, 4), tac(TacticianKind::Lookahead1, 4), tac(TacticianKind::Rollout, 4)];
    let (mut forced, mut psychic, mut fd, mut discards, mut plays, mut none) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut decks, mut stakes) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut body = |e: &mut EnvCore, i: usize| {
        let g = &e.game;
        decks.insert(e.config.deck);
        stakes.insert(e.config.stake);
        forced += g.hand.iter().any(|c| c.forced_selection) as usize;
        fd += g.hand.iter().any(|c| c.face_down) as usize;
        psychic += g.blind.as_ref().and_then(|b| b.boss.as_ref()).is_some_and(|b| b.name == "The Psychic") as usize;
        let ti = i % 3;
        for scope in [Scope::Plays, Scope::Hand] {
            let d = tacs[ti].decide(&e.game, 9000 + i as u64, scope);
            let Some(d) = d else {
                none += 1;
                continue;
            };
            let a = to_action(&d.choice);
            if let Err(err) = e.validate(&a) {
                panic!("state {i} {:?} {scope:?}: illegal decision {a:?}: {err}", tacs[ti].cfg.kind);
            }
            if scope == Scope::Plays {
                assert!(d.choice.is_play(), "Plays scope returned a discard");
            }
            match d.choice {
                Choice::Play(_) => plays += 1,
                Choice::Discard(_) => discards += 1,
            }
        }
    };
    let mut n = harvest(13_000, &ALL_BOSS_POOL, false, 0.5, 91, &mut body);
    n += harvest(7_500, &ALL_BOSS_POOL, true, 0.5, 6091, &mut body);
    eprintln!("n={n} plays={plays} discards={discards} none={none} forced={forced} psychic={psychic} face_down={fd} decks={} stakes={:?}", decks.len(), stakes);
    assert!(n >= 20_000);
    assert!(forced > 100 && psychic > 100 && fd > 600 && discards > 500);
    assert_eq!(decks.len(), 15);
}

#[test]
fn deterministic_in_state_seed_and_config() {
    let mut a = tac(TacticianKind::Rollout, 8);
    let mut b = tac(TacticianKind::Rollout, 8);
    let mut same_seed_diff_seed = 0usize;
    harvest(400, &ALL_BOSS_POOL, false, 0.5, 4242, |e, i| {
        let s = 5 + i as u64;
        let x = a.decide(&e.game, s, Scope::Hand);
        let y = b.decide(&e.game, s, Scope::Hand);
        let z = a.decide(&e.game, s, Scope::Hand);
        match (&x, &y, &z) {
            (Some(x), Some(y), Some(z)) => {
                assert_eq!(x.choice, y.choice);
                assert_eq!(x.choice, z.choice);
                assert_eq!(x.value.to_bits(), y.value.to_bits());
            }
            (None, None, None) => {}
            _ => panic!("nondeterministic decision"),
        }
        if let (Some(x), Some(w)) = (&x, a.decide(&e.game, s + 999, Scope::Hand)) {
            same_seed_diff_seed += (x.choice != w.choice) as usize;
        }
    });
    eprintln!("decision changed with the solver seed in {same_seed_diff_seed} / 400 states");
}

#[test]
fn maxplay_equals_the_argmax_of_the_preview() {
    let mut t = tac(TacticianKind::MaxPlay, 8);
    let mut checked = 0usize;
    harvest(1500, &ALL_BOSS_POOL, false, 0.5, 777, |e, i| {
        let g = &e.game;
        if g.hand.iter().any(|c| c.face_down) || g.hand.len() > 8 {
            return;
        }
        let Some(d) = t.decide(g, i as u64, Scope::Plays) else { return };
        let p = g.preview_subsets();
        let best = p.iter().filter(|x| x.valid).map(|x| x.score).fold(f64::NEG_INFINITY, f64::max);
        let chosen = g.preview_play(d.choice.positions(), balatro_engine::preview::PreviewMode::LuckFree);
        assert!(chosen.valid);
        assert_eq!(chosen.score, best, "state {i}: MaxPlay did not pick the argmax");
        assert!(d.choice.is_play());
        checked += 1;
    });
    assert!(checked >= 800, "checked {checked}");
}

fn env_cfg(kind: &str, scope: Scope, shadow: bool) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(4);
    c.auto_order = true;
    c.tactician = match kind {
        "maxplay" => Some(TacticianKind::MaxPlay),
        "lookahead" => Some(TacticianKind::Lookahead1),
        "rollout" => Some(TacticianKind::Rollout),
        _ => None,
    };
    c.tactician_k = 4;
    c.tactician_scope = scope;
    c.tactician_shadow = shadow;
    c
}

fn run_with_policy(cfg: EnvConfig, seed: u64, steps: usize) -> (Vec<(f64, bool)>, EnvCore) {
    let mut e = EnvCore::new(cfg);
    let mut ep = 0u64;
    e.reset(&seed_from_int(seed));
    let mut rng = Rng(seed ^ 0x5151);
    let mut trace = Vec::new();
    for _ in 0..steps {
        if e.done {
            ep += 1;
            e.reset(&seed_from_int(seed + ep));
        }
        // the SAME action stream regardless of the tactician
        let legal = e.legal_actions();
        let st = e.game.state;
        let a = match st {
            State::SelectingHand => {
                let (s, _) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
                if rng.unit() < 0.35 && e.game.discards_left > 0 {
                    let n = e.game.hand.len().min(3);
                    Action::Discard((0..n).collect())
                } else {
                    Action::Play(s)
                }
            }
            State::BlindSelect => Action::SelectBlind,
            State::RoundEval => Action::CashOut,
            _ => legal.iter().find(|a| matches!(a, Action::EndShop | Action::SkipPack)).cloned().unwrap_or_else(|| legal[0].clone()),
        };
        let a = if e.validate(&a).is_ok() { a } else { legal[rng.below(legal.len())].clone() };
        let out = e.step(&a).unwrap();
        trace.push((out.reward, e.done));
    }
    (trace, e)
}

#[test]
fn env_wiring_scopes_shadow_and_reproducibility() {
    // 1. default config has no tactician and no stats
    let e0 = EnvCore::new(EnvConfig::default());
    assert!(e0.tac.is_none() && e0.tac_stats.is_empty());

    // 2. shadow mode does not change the trajectory (same actions applied) but records stats
    let (t_none, _) = run_with_policy(env_cfg("none", Scope::Plays, false), 3, 400);
    let (t_shadow, es) = run_with_policy(env_cfg("rollout", Scope::Plays, true), 3, 400);
    assert_eq!(t_none, t_shadow, "shadow mode changed the game");
    let total: u64 = (0..TS_HANDS * TS_DISCARDS).map(|c| es.tac_stats[c * TS_FIELDS + TSF_N]).sum();
    assert!(total > 10, "shadow mode recorded {total} decisions");
    let in_c: u64 = (0..TS_HANDS * TS_DISCARDS).map(|c| es.tac_stats[c * TS_FIELDS + TSF_IN_CANDS]).sum();
    assert!(in_c > 0);

    // 3. an active tactician reproduces: same seed, same trajectory; and it does change the game
    let (a1, e1) = run_with_policy(env_cfg("rollout", Scope::Hand, false), 5, 400);
    let (a2, e2) = run_with_policy(env_cfg("rollout", Scope::Hand, false), 5, 400);
    assert_eq!(a1, a2);
    let no_ns = |v: &Vec<u64>| -> Vec<u64> {
        v.iter().enumerate().map(|(i, &x)| if i % TS_FIELDS == TSF_NS { 0 } else { x }).collect()
    };
    assert_eq!(no_ns(&e1.tac_stats), no_ns(&e2.tac_stats));
    let over: u64 = (0..TS_HANDS * TS_DISCARDS).map(|c| e1.tac_stats[c * TS_FIELDS + TSF_OVERRIDDEN]).sum();
    assert!(over > 0, "the tactician never overrode anything");
    assert_eq!(e1.tac_rejects, 0, "validator rejected tactician actions");

    // 4. MaxPlay + Plays scope: the executed play is the argmax; discards stay the policy's
    let mut e = EnvCore::new(env_cfg("maxplay", Scope::Plays, false));
    e.reset(&seed_from_int(8));
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    let chips0 = e.game.chips;
    let p = e.game.preview_subsets();
    let best = p.iter().filter(|x| x.valid).map(|x| x.score).fold(0.0, f64::max);
    let out = e.step(&Action::Play(vec![e.game.hand.len() - 1])).unwrap();
    let lp = out.last_play.unwrap();
    assert_eq!(lp.score, best, "play was not replaced by the argmax");
    assert!(e.game.chips - chips0 >= best || e.game.state != State::SelectingHand);
    let mut e = EnvCore::new(env_cfg("maxplay", Scope::Plays, false));
    e.reset(&seed_from_int(8));
    e.step(&Action::SelectBlind).unwrap();
    let hl = e.game.discards_left;
    e.step(&Action::Discard(vec![0])).unwrap();
    assert_eq!(e.game.discards_left, hl - 1, "Plays scope must leave discards alone");

    // 5. MaxPlay + Hand scope turns a discard into the best play
    let mut e = EnvCore::new(env_cfg("maxplay", Scope::Hand, false));
    e.reset(&seed_from_int(8));
    e.step(&Action::SelectBlind).unwrap();
    let hl = e.game.hands_left;
    let dl = e.game.discards_left;
    e.step(&Action::Discard(vec![0])).unwrap();
    assert_eq!(e.game.discards_left, dl);
    assert_eq!(e.game.hands_left, hl - 1, "Hand scope: the discard should have become a play");

    // 6. non-hand actions are never touched
    let mut e = EnvCore::new(env_cfg("rollout", Scope::Hand, false));
    e.reset(&seed_from_int(8));
    let before = e.tac_calls;
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.tac_calls, before);

    // 7. tactician_max_ante: no override (and no solver call) above the cap
    let mut cfg = env_cfg("maxplay", Scope::Hand, false);
    cfg.tactician_max_ante = 1;
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(8));
    e.step(&Action::SelectBlind).unwrap();
    e.game.ante = 2;
    let (hl, dl, calls) = (e.game.hands_left, e.game.discards_left, e.tac_calls);
    e.step(&Action::Discard(vec![0])).unwrap();
    assert_eq!((e.game.hands_left, e.game.discards_left, e.tac_calls), (hl, dl - 1, calls), "above the cap the policy's discard stands");
}

/// Single-thread cost per decision (run: `cargo test --release --test tactics -- --ignored bench --nocapture`).
/// States come from the harvest policy (random-ish jokers): the real per-decision
/// numbers on the net's own games are in the shadow statistics (docs/TACTICS.md).
#[test]
#[ignore]
fn bench_cost_per_decision() {
    let mut states: Vec<balatro_engine::game::Game> = Vec::new();
    harvest(1500, &ALL_BOSS_POOL, false, 0.5, 123, |e, _| states.push(e.game.clone()));
    let cases: [(&str, TacticianKind, usize, Scope); 8] = [
        ("maxplay", TacticianKind::MaxPlay, 1, Scope::Plays),
        ("lookahead k8", TacticianKind::Lookahead1, 8, Scope::Hand),
        ("lookahead k32", TacticianKind::Lookahead1, 32, Scope::Hand),
        ("rollout k8 plays", TacticianKind::Rollout, 8, Scope::Plays),
        ("rollout k8 hand", TacticianKind::Rollout, 8, Scope::Hand),
        ("rollout k16 hand", TacticianKind::Rollout, 16, Scope::Hand),
        ("rollout k32 hand", TacticianKind::Rollout, 32, Scope::Hand),
        ("rollout k64 hand", TacticianKind::Rollout, 64, Scope::Hand),
    ];
    for (name, kind, k, scope) in cases {
        let mut t = tac(kind, k);
        let t0 = std::time::Instant::now();
        let (mut sims, mut cands, mut short, mut n) = (0usize, 0usize, 0usize, 0usize);
        for (i, g) in states.iter().enumerate() {
            if let Some(d) = t.decide(g, i as u64, scope) {
                sims += d.n_sims;
                cands += d.n_candidates;
                short += d.shortcut as usize;
                n += 1;
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / states.len() as f64;
        eprintln!(
            "{name:<18} {us:>9.1} us/decision  (n={n}, shortcut {short}, mean cands {:.1}, mean sims {:.1}, {:.2} us/sim)",
            cands as f64 / n as f64,
            sims as f64 / n as f64,
            if sims > 0 { us * n as f64 / sims as f64 } else { 0.0 }
        );
    }
}
