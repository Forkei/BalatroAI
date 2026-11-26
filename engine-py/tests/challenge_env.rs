//! The challenge hook of the environment (the development log 29.26, work package 4): the per-episode
//! `challenge` / `challenge_mix` draw is a pure function of the seed, a challenge episode is what the
//! game's challenge menu starts (stake 1, the Challenge Deck, the challenge's own kit; the stake / deck /
//! kit keys do not reach it), every observation field the net reads is TRUE in a challenge episode, and a
//! random legal play over all 20 challenges never meets an illegal action, an empty mask or a non-finite
//! observation. Plain episodes stay bit-identical to a build without the keys.

use balatro_engine::challenge::{starting_param, RuleValue, CHALLENGES, CHALLENGE_DECK_IDX};
use balatro_engine::game::State;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode, N_CHALLENGES};
use balatro_env::packed::*;
use balatro_env::spec::*;
use balatro_env::vecenv::{encode_row, ActionsIn, OutBufs, Rung, RungKind, VecCore};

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

fn fnv(h: &mut u64, x: u64) {
    *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01B3);
}

/// The training env: revision 5 with the engine's joker order.
fn cfg(challenge: Option<usize>, version: u8) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(version);
    c.challenge = challenge.map(|i| i as u8);
    c.auto_order = true;
    c.max_steps = 1_000_000;
    c
}

/// Hash of what the agent sees: the packed observation row.
fn obs_hash(e: &EnvCore) -> u64 {
    let mut f = vec![0f32; OBS_F];
    let mut i = vec![0i64; OBS_I];
    e.obs_into(&mut f, &mut i);
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    f.iter().for_each(|x| fnv(&mut h, x.to_bits() as u64));
    i.iter().for_each(|x| fnv(&mut h, *x as u64));
    h
}

fn has_custom(ci: usize, id: &str) -> bool {
    CHALLENGES[ci].custom.iter().any(|r| r.id == id)
}

fn name(ci: usize) -> &'static str {
    CHALLENGES[ci].id
}

#[test]
fn the_challenge_count_is_the_table() {
    assert_eq!(N_CHALLENGES, CHALLENGES.len());
}

#[test]
fn the_draw_is_a_pure_function_of_the_seed_and_follows_its_weights() {
    // a fixed challenge is every episode's challenge, whatever the seed
    for ci in [0usize, 7, 19] {
        let c = cfg(Some(ci), 4);
        for i in 0..50 {
            assert_eq!(c.challenge_for(&seed_from_int(i)), Some(ci as u8));
        }
    }
    // no key, no challenge
    assert_eq!(cfg(None, 4).challenge_for("ABCDEFGH"), None);
    // a mix: 20 challenge weights 1..=20 and a plain share of 10
    let mut w = [0.0f64; N_CHALLENGES + 1];
    for (i, x) in w.iter_mut().enumerate().take(N_CHALLENGES) {
        *x = (i + 1) as f64;
    }
    w[N_CHALLENGES] = 10.0;
    let total: f64 = w.iter().sum();
    let mut c = cfg(None, 4);
    c.challenge_mix = Some(w);
    let n = 40_000u64;
    let mut count = [0usize; N_CHALLENGES + 1];
    for i in 0..n {
        let s = seed_from_int(1000 + i);
        let a = c.challenge_for(&s);
        assert_eq!(a, c.challenge_for(&s), "the draw of {s} is not repeatable");
        count[a.map_or(N_CHALLENGES, |x| x as usize)] += 1;
    }
    for (i, &k) in count.iter().enumerate() {
        let (got, want) = (k as f64 / n as f64, w[i] / total);
        assert!((got - want).abs() < 0.008, "bucket {i}: share {got:.4}, weight says {want:.4}");
    }
    // a challenge whose weight is zero is never drawn; a plain-only mix draws none
    let mut only = [0.0f64; N_CHALLENGES + 1];
    only[3] = 1.0;
    only[N_CHALLENGES] = 1.0;
    c.challenge_mix = Some(only);
    for i in 0..2000 {
        let a = c.challenge_for(&seed_from_int(i));
        assert!(a == Some(3) || a.is_none(), "{a:?}");
    }
    let mut plain = [0.0f64; N_CHALLENGES + 1];
    plain[N_CHALLENGES] = 1.0;
    c.challenge_mix = Some(plain);
    assert!((0..500).all(|i| c.challenge_for(&seed_from_int(i)).is_none()));
}

#[test]
fn a_challenge_episode_is_the_menu_start_whatever_the_stake_deck_and_kit_keys_say() {
    for ci in 0..N_CHALLENGES {
        for k in 0..2u64 {
            let seed = seed_from_int(77 + 13 * k + ci as u64);
            // the same challenge under decoys: another stake, a deck mix, a stake mix, a start kit
            let mut a = cfg(Some(ci), 5);
            a.stake = 6;
            a.deck = 3;
            a.stake_mix = Some([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
            let mut dm = [0.0; 15];
            dm[9] = 1.0;
            a.deck_mix = Some(dm);
            let b = cfg(Some(ci), 5);
            let mut ea = EnvCore::new(a);
            let mut eb = EnvCore::new(b);
            ea.reset(&seed);
            eb.reset(&seed);
            assert_eq!(ea.challenge, Some(ci as u8));
            assert_eq!(ea.game.stake, 1, "{}: a challenge runs at stake 1", name(ci));
            assert_eq!(ea.game.deck_id, CHALLENGE_DECK_IDX, "{}: the Challenge Deck", name(ci));
            assert_eq!(
                obs_hash(&ea),
                obs_hash(&eb),
                "{}: the stake / deck keys reached a challenge episode",
                name(ci)
            );
            // reset is repeatable
            ea.reset(&seed);
            assert_eq!(obs_hash(&ea), obs_hash(&eb), "{}: reset is not repeatable", name(ci));
            // the kit is the challenge's own
            let def = &CHALLENGES[ci];
            assert_eq!(ea.game.jokers.len(), def.jokers.len(), "{}: kit jokers", name(ci));
            let mut have: Vec<&str> = ea.game.jokers.iter().map(|j| j.kind.key()).collect();
            let mut want: Vec<&str> = def.jokers.iter().map(|j| j.id).collect();
            have.sort();
            want.sort();
            assert_eq!(have, want, "{}: kit jokers", name(ci));
            for j in def.jokers.iter().filter(|j| j.pinned) {
                assert!(
                    ea.game.jokers.iter().any(|x| x.kind.key() == j.id && x.pinned),
                    "{}: {} must be pinned",
                    name(ci),
                    j.id
                );
            }
        }
    }
}

#[test]
fn a_mix_keeps_plain_episodes_plain_and_challenge_episodes_challenge() {
    let mut w = [1.0f64; N_CHALLENGES + 1];
    w[N_CHALLENGES] = 8.0; // a plain game one time in two
    let mut c = EnvConfig::default().with_obs_version(5);
    c.challenge_mix = Some(w);
    c.stake = 3;
    c.deck = 2;
    c.unlock_mode = UnlockMode::Random;
    let mut e = EnvCore::new(c.clone());
    let (mut ch, mut plain) = (0, 0);
    for i in 0..120u64 {
        let seed = seed_from_int(5000 + i);
        e.reset(&seed);
        assert_eq!(e.challenge, c.challenge_for(&seed), "the env and challenge_for disagree on {seed}");
        match e.challenge {
            Some(ci) => {
                ch += 1;
                assert_eq!((e.game.stake, e.game.deck_id), (1, CHALLENGE_DECK_IDX), "{}", name(ci as usize));
            }
            None => {
                plain += 1;
                assert_eq!((e.game.stake, e.game.deck_id), (3, 2), "a plain episode follows stake / deck");
            }
        }
    }
    assert!(ch > 30 && plain > 30, "{ch} challenge / {plain} plain episodes");
}

#[test]
fn plain_episodes_are_bit_identical_with_and_without_the_keys() {
    // `challenge_mix` with only the plain share, and `challenge: None`, change nothing for any seed.
    for version in [3u8, 4, 5] {
        let base = {
            let mut c = EnvConfig::default().with_obs_version(version);
            c.stake = 4;
            c.deck = 1;
            c
        };
        let mut with_mix = base.clone();
        let mut only_plain = [0.0f64; N_CHALLENGES + 1];
        only_plain[N_CHALLENGES] = 1.0;
        with_mix.challenge_mix = Some(only_plain);
        let (mut a, mut b) = (EnvCore::new(base), EnvCore::new(with_mix));
        for i in 0..6u64 {
            let seed = seed_from_int(31 + i);
            a.reset(&seed);
            b.reset(&seed);
            assert!(b.challenge.is_none());
            assert_eq!(obs_hash(&a), obs_hash(&b), "obs_version {version}, seed {seed}");
            // and a few identical steps
            let mut rng = Rng(i + 1);
            for _ in 0..40 {
                if a.done {
                    break;
                }
                let acts = a.legal_actions();
                let act = acts[rng.below(acts.len())].clone();
                a.step(&act).unwrap();
                b.step(&act).unwrap();
                assert_eq!(obs_hash(&a), obs_hash(&b), "obs_version {version}, seed {seed}");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Observation truthfulness
// ---------------------------------------------------------------------------------------------

/// `GX_PAYOUT` back to dollars: log2(1 + $) / 8.
fn shown_payout(e: &EnvCore) -> f64 {
    let o = e.obs();
    2f64.powf(8.0 * o.g_x[GX_PAYOUT] as f64) - 1.0
}

fn small_pays_nothing_by_rule(ci: usize) -> bool {
    CHALLENGES[ci].custom.iter().any(|r| {
        r.id == "no_reward" || (r.id == "no_reward_specific" && r.value == RuleValue::Str("Small"))
    })
}

#[test]
fn the_start_observation_tells_the_rules_that_it_has_a_column_for() {
    for version in [4u8, 5] {
        for ci in 0..N_CHALLENGES {
            let def = &CHALLENGES[ci];
            let mut e = EnvCore::new(cfg(Some(ci), version));
            e.reset(&seed_from_int(900 + ci as u64));
            let o = e.obs();
            let g = &o.global;
            let want = |id: &str, dflt: f64| starting_param(def, id).unwrap_or(dflt);
            let what = format!("{} (obs_version {version})", def.id);
            // the numbers the starting parameters set
            assert_eq!(g[G_HANDS_LEFT] as f64, want("hands", 4.0), "{what}: hands");
            assert_eq!(g[G_DISCARDS_LEFT] as f64, want("discards", 3.0), "{what}: discards (the Challenge Deck has 3)");
            assert_eq!(g[G_HAND_SIZE] * MAX_HAND as f32, want("hand_size", 8.0) as f32, "{what}: hand size");
            // (a Negative kit joker adds its slot)
            let negatives = def.jokers.iter().filter(|j| j.edition == Some("negative")).count() as f32;
            assert_eq!(
                g[G_JOKER_SLOTS] * MAX_JOKERS as f32,
                want("joker_slots", 5.0) as f32 + negatives,
                "{what}: joker slots"
            );
            assert_eq!(g[G_CONS_SLOTS] * MAX_CONS as f32, want("consumable_slots", 2.0) as f32, "{what}: consumable slots");
            assert_eq!(e.game.dollars, want("dollars", 4.0), "{what}: money");
            // stake 1, and no deck one-hot (the Challenge Deck is none of the 15)
            assert_eq!(g[G_STAKE], 1.0 / 8.0, "{what}: stake");
            assert!(g[G_DECK_ID..G_DECK_ID + G_DECK_ID_LEN].iter().all(|&x| x == 0.0), "{what}: deck one-hot");
            assert_eq!(o.g_x[GX_STAKE], 1.0, "{what}: stake one-hot");
            // interest: a `no_interest` challenge shows none (amount, cap, bracket and both distances)
            let no_interest = has_custom(ci, "no_interest");
            let interest = [g[G_INTEREST_AMOUNT], g[G_INTEREST_CAP], g[G_INTEREST_BRACKET]];
            if no_interest {
                assert_eq!(interest, [0.0; 3], "{what}: interest columns under no_interest");
                assert_eq!((o.g_x[GX_TO_INTEREST], o.g_x[GX_ABOVE_CAP]), (0.0, 0.0), "{what}");
            } else {
                assert_eq!(g[G_INTEREST_AMOUNT], 1.0, "{what}: interest amount");
                assert!(g[G_INTEREST_CAP] > 0.0, "{what}: interest cap");
            }
            // the Small blind's payout
            assert_eq!(
                o.g_x[GX_SMALL_NO_PAY] != 0.0,
                small_pays_nothing_by_rule(ci),
                "{what}: GX_SMALL_NO_PAY"
            );
            // eternal offers
            assert_eq!(o.g_x[GX_ETERNAL_ON] != 0.0, has_custom(ci, "all_eternal"), "{what}: GX_ETERNAL_ON");
            // eternal / debuffed kit jokers show through the joker columns
            for (slot, j) in e.game.jokers.iter().enumerate() {
                let row = &o.jokers[slot * F_JOKER..(slot + 1) * F_JOKER];
                assert_eq!(row[J_ETERNAL] != 0.0, j.eternal, "{what}: joker {slot} eternal");
            }
        }
    }
}

/// What the lane does next toward the next blind select, or None when it is there.
fn advance_action(e: &EnvCore) -> Option<Action> {
    let legal = e.legal_actions();
    let pick = |f: &dyn Fn(&Action) -> bool| legal.iter().find(|a| f(a)).cloned();
    match e.game.state {
        State::BlindSelect | State::SelectingHand | State::GameOver => None,
        State::RoundEval => pick(&|a| matches!(a, Action::CashOut)),
        State::Shop => pick(&|a| matches!(a, Action::EndShop)),
        State::PackOpen => pick(&|a| matches!(a, Action::SkipPack))
            .or_else(|| pick(&|a| matches!(a, Action::PickPackCard(..)))),
    }
}

/// The payout the observation promises is the payout the engine pays. Per challenge, per blind (Small,
/// Big, Boss) and at a spread of money: the projection read in the hand, then the blind is beaten by
/// one clean card and the engine's own `round_eval_dollars` compared. Money, bosses that take or reset
/// money (The Tooth, The Ox) and card-borne payouts are kept out of the comparison, not the rules.
#[test]
fn the_projected_payout_is_the_payout_under_every_challenges_rules() {
    let mut compared = 0;
    let mut under_rule = 0;
    for ci in 0..N_CHALLENGES {
        for k in 0..3u64 {
            let mut e = EnvCore::new(cfg(Some(ci), 5));
            e.reset(&seed_from_int(2300 + 7 * ci as u64 + k));
            for blind in 0..3usize {
                assert_eq!(e.game.state, State::BlindSelect, "{}", name(ci));
                e.game.dollars = [0.0, 7.0, 13.0][((k as usize) + blind) % 3];
                e.step(&Action::SelectBlind).unwrap();
                if e.game.state != State::SelectingHand {
                    break;
                }
                let boss_key = e.game.blind.as_ref().unwrap().key.clone();
                let shown = shown_payout(&e);
                let need = e.game.blind.as_ref().unwrap().chips;
                e.game.chips = need;
                // a clean card: no enhancement, no seal, no edition (nothing that pays or breaks)
                let clean = e.game.hand.iter().position(|c| {
                    c.enhancement == balatro_engine::card::Enhancement::None
                        && c.seal.is_none()
                        && c.edition.is_none()
                        && !c.debuff
                        && !c.face_down
                });
                let Some(idx) = clean else { break };
                let money_boss = boss_key == "bl_tooth" || boss_key == "bl_ox";
                e.step(&Action::Play(vec![idx])).unwrap();
                if e.game.state != State::RoundEval {
                    break;
                }
                if !money_boss {
                    let paid = e.game.round_eval_dollars;
                    assert!(
                        (shown - paid).abs() < 0.05,
                        "{} blind {blind} ({boss_key}): the observation says ${shown:.3}, the engine pays ${paid}",
                        name(ci)
                    );
                    compared += 1;
                    if has_custom(ci, "no_reward")
                        || has_custom(ci, "no_reward_specific")
                        || has_custom(ci, "no_extra_hand_money")
                        || has_custom(ci, "no_interest")
                    {
                        under_rule += 1;
                    }
                }
                while let Some(a) = advance_action(&e) {
                    e.step(&a).unwrap();
                }
            }
        }
    }
    assert!(compared >= 100, "only {compared} blinds compared");
    assert!(under_rule >= 20, "only {under_rule} of them under a payout rule");
}

// ---------------------------------------------------------------------------------------------
// Random legal play over all 20 challenges
// ---------------------------------------------------------------------------------------------

/// A random legal action, biased toward moving on (so the walk reaches shops, packs and later antes).
fn random_action(e: &EnvCore, rng: &mut Rng) -> Action {
    let legal = e.legal_actions();
    assert!(!legal.is_empty());
    // with the solver on, a hand is nearly always played (the solver then picks the cards)
    if e.config.tactician.is_some() && e.game.state == State::SelectingHand && rng.below(100) < 97 {
        if let Some(a) = legal.iter().find(|a| matches!(a, Action::Play(_))) {
            return a.clone();
        }
    }
    if rng.below(100) < 55 {
        let prog: Vec<&Action> = legal
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    Action::SelectBlind
                        | Action::CashOut
                        | Action::EndShop
                        | Action::SkipPack
                        | Action::Buy(_)
                        | Action::BuyAndUse(_)
                        | Action::OpenPack(_)
                        | Action::PickPackCard(..)
                        | Action::UseConsumable(..)
                )
            })
            .collect();
        if !prog.is_empty() {
            return prog[rng.below(prog.len())].clone();
        }
    }
    legal[rng.below(legal.len())].clone()
}

/// The pinned jokers are the leftmost ones (cardarea.lua:528), whatever the policy and `auto_order` did.
fn assert_pinned_left(e: &EnvCore, what: &str) {
    let mut seen_free = false;
    for j in &e.game.jokers {
        if !j.pinned {
            seen_free = true;
        } else {
            assert!(!seen_free, "{what}: a pinned joker is not leftmost");
        }
    }
}

#[test]
fn random_legal_play_over_all_20_challenges_stays_legal_and_finite() {
    let mut total_steps = 0usize;
    let mut deepest = 0;
    let mut report = String::new();
    for ci in 0..N_CHALLENGES {
        for k in 0..3u64 {
            let version = if k == 0 { 4u8 } else { 5 };
            let mut c = cfg(Some(ci), version);
            if k > 0 {
                // the solver plays the hands (its choices replace the random ones): the walk reaches the
                // later antes, the shops and the rules that only act there
                c.tactician = Some(balatro_engine::tactics::TacticianKind::MaxPlay);
                c.tactician_scope = balatro_engine::tactics::Scope::Hand;
            }
            let mut e = EnvCore::new(c);
            e.reset(&seed_from_int(31_000 + 100 * ci as u64 + k));
            let mut rng = Rng(0xC0FFEE ^ (ci as u64) << 8 ^ k);
            let mut f = vec![0f32; OBS_F];
            let mut ids = vec![0i64; OBS_I];
            for step in 0..1500 {
                if e.done {
                    break;
                }
                let what = format!("{} seed {k} step {step} ({:?})", name(ci), e.game.state);
                let legal = e.legal_actions();
                assert!(!legal.is_empty(), "{what}: no legal action");
                let m = e.masks();
                assert!(m.action_type.iter().any(|&b| b), "{what}: empty action-type mask");
                assert_pinned_left(&e, &what);
                if step % 3 == 0 {
                    e.obs_into(&mut f, &mut ids);
                    if let Some(i) = f.iter().position(|x| !x.is_finite()) {
                        panic!("{what}: obs_f[{i}] is not finite");
                    }
                }
                let a = random_action(&e, &mut rng);
                e.validate(&a).unwrap_or_else(|err| panic!("{what}: legal action {a:?} fails validation: {err}"));
                // (walks 1 and 2 clear most blinds by setting the round's chips to the requirement before a
                // play, so they reach the antes, shops and packs where the later rules act)
                if k > 0 && matches!(a, Action::Play(_)) && rng.below(100) < 93 {
                    if let Some(b) = e.game.blind.as_ref() {
                        e.game.chips = b.chips;
                    }
                }
                e.step(&a).unwrap_or_else(|err| panic!("{what}: legal action {a:?} rejected: {err}"));
                total_steps += 1;
            }
            deepest = deepest.max(e.game.ante);
            report += &format!("{} k{k}: ante {} state {:?} done {}
", name(ci), e.game.ante, e.game.state, e.done);
        }
    }
    assert!(total_steps > 4_000, "only {total_steps} steps
{report}");
    assert!(deepest >= 8, "the walks never got past ante {deepest}
{report}");
}

/// Fragile's glass cards shatter until the deck is empty. A blind selected then ends the run (the real game's
/// `update_selecting_hand`, game.lua:3056-3058; engine `tests/empty_deal.rs`) instead of leaving a state with only
/// sells that the environment's stall guard truncated (43 of the 200 Fragile games of the cold test, before the fix).
#[test]
fn a_shattered_fragile_deck_ends_the_run_and_does_not_stall_the_environment() {
    let ci = CHALLENGES.iter().position(|c| c.id == "c_fragile_1").unwrap();
    for version in [4u8, 5] {
        let mut e = EnvCore::new(cfg(Some(ci), version));
        e.reset(&seed_from_int(777));
        assert_eq!(e.game.state, State::BlindSelect);
        e.game.deck.cards.clear();
        let out = e.step(&Action::SelectBlind).unwrap();
        assert!(out.terminated && !out.truncated, "obs_version {version}: terminated {} truncated {}", out.terminated, out.truncated);
        assert_eq!(e.game.state, State::GameOver);
    }
}

// ---------------------------------------------------------------------------------------------
// The vector env: auto-reset, rungs, wall starts
// ---------------------------------------------------------------------------------------------

fn rung(kind: RungKind, ante: Option<i32>) -> Rung {
    Rung {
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
fn challenge_episodes_stay_out_of_rungs_and_wall_starts_and_are_reported() {
    use balatro_env::wallstart::WallCfg;
    let n = 8usize;
    let mut c = EnvConfig::default().with_obs_version(5);
    let mut mix = [1.0f64; N_CHALLENGES + 1];
    mix[N_CHALLENGES] = 20.0; // about half of the episodes are plain
    c.challenge_mix = Some(mix);
    c.stake_mix = Some([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    c.auto_order = true;
    c.max_steps = 2000;
    // every plain episode would start at ante 6 (a rung) or be restored from a snapshot (wall start)
    c.wall_starts = Some(WallCfg {
        prob: 0.9,
        take: 1.0,
        stakes: vec![1, 6, 7, 8],
        ante_lo: 1,
        ante_hi: 8,
        cap: 64,
        resample: true,
        seed: 3,
    });
    let mut vc = VecCore::new(n, c.clone(), Some(2)).unwrap();
    vc.rungs = vec![rung(RungKind::Start, Some(6))];
    vc.rung_cum = vec![0.9];
    let mut out = OutBufs::new(n);
    let seeds: Vec<String> = (0..n as u64).map(|i| seed_from_int(777 + i)).collect();
    let p = out.ptrs();
    vc.reset_arrays(&seeds, &p);
    let mut rng = Rng(9);
    let (mut ch_seen, mut plain_seen) = (0usize, 0usize);
    let mut restored_total = 0usize;
    for _ in 0..900 {
        // every lane's current episode: a challenge one is a fresh challenge start at stake 1
        for i in 0..n {
            let core = &vc.slots[i].core;
            if vc.slots[i].ws.origin == 0 {
                assert_eq!(core.challenge, core.config.challenge_for(&core.seed), "lane {i}");
            } else {
                // a wall-start restore (its seed is a re-sampled world's): only ever a plain episode
                assert!(core.challenge.is_none(), "lane {i}: a challenge episode was restored from the wall ring");
            }
            if let Some(ci) = core.challenge {
                assert_eq!(core.game.stake, 1, "lane {i}: {}", name(ci as usize));
                assert_eq!(core.game.deck_id, CHALLENGE_DECK_IDX);
                assert_eq!(core.last_rung, -1, "a challenge episode was seeded from a rung");
                assert_eq!(vc.slots[i].ws.origin, 0, "a challenge episode was restored from a wall snapshot");
            }
        }
        let (mut t, mut s, mut pp, mut g, mut k) =
            (vec![-1i64; n], vec![-1i64; n], vec![-1i64; n], vec![-1i64; n * MAX_TGT], vec![0i64; n]);
        for i in 0..n {
            let core = &mut vc.slots[i].core;
            // (most plays beat their blind, so the lanes reach later antes, where a wall start is taken)
            let legal: Vec<Action> = core.legal_actions().into_iter().filter(|a| encode_row(core, a).is_some()).collect();
            let a = &legal[rng.below(legal.len())];
            if matches!(a, Action::Play(_)) && rng.below(100) < 90 {
                if let Some(b) = core.game.blind.as_ref() {
                    core.game.chips = b.chips;
                }
            }
            let (tt, ss, ppp, gg, kk) = encode_row(core, a).unwrap();
            t[i] = tt;
            s[i] = ss;
            pp[i] = ppp;
            g[i * MAX_TGT..i * MAX_TGT + 3].copy_from_slice(&gg);
            k[i] = kk;
        }
        let act = ActionsIn { a_type: &t, a_sub: &s, a_ptr: &pp, a_tgt: &g, a_ntgt: &k };
        let ptrs = out.ptrs();
        vc.step_arrays(&act, &ptrs).unwrap();
        for i in 0..n {
            let fin = out.final_challenge[i];
            assert!((-1..N_CHALLENGES as i32).contains(&fin), "final_challenge {fin}");
            if out.terminated[i] != 0 || out.truncated[i] != 0 {
                if fin >= 0 {
                    ch_seen += 1;
                } else {
                    plain_seen += 1;
                }
            }
        }
    }
    restored_total += vc.wall.as_ref().map_or(0, |w| w.restored as usize);
    assert!(restored_total >= 3, "no wall start was ever restored: the test would prove nothing");
    // half of the seeds draw a challenge; a wall restore must not take their place (without the guard in
    // `step_slot` the share of finished challenge episodes falls to about 8%)
    assert!(
        ch_seen * 4 >= ch_seen + plain_seen,
        "{ch_seen} challenge / {plain_seen} plain episodes finished: wall restores replaced challenge draws"
    );
    assert!(ch_seen >= 3 && plain_seen >= 3, "{ch_seen} challenge / {plain_seen} plain episodes finished");
}
