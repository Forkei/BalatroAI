//! Tests of the packed layout and the lean vec-env core (`vecenv.rs`):
//! `obs_into` / `Masks::write_into` == `obs()` / `masks()`; the vec env's
//! cached masks never go stale; `step_arrays` == plain per-env `EnvCore`
//! stepping (shadow envs) bit for bit, including auto-reset and fallbacks.

use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::packed::*;

use balatro_env::vecenv::{ActionsIn, OutBufs, VecCore};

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

/// Encode an engine action as the array API's (type, sub, ptr, tgt, ntgt).
fn encode(core: &EnvCore, a: &Action) -> Option<(i64, i64, i64, [i64; 3], i64)> {
    balatro_env::vecenv::encode_row(core, a)
}

/// Random legal action that the array encoding can express (None if no
/// legal action is encodable).
fn pick(e: &EnvCore, rng: &mut Rng) -> Option<Action> {
    let legal = e.legal_actions();
    // Bias towards progress so episodes get past the first shop.
    let prog: Vec<&Action> = legal
        .iter()
        .filter(|a| {
            matches!(
                a,
                Action::SelectBlind | Action::CashOut | Action::EndShop | Action::SkipPack
            )
        })
        .collect();
    if !prog.is_empty() && rng.below(100) < 45 {
        return Some(prog[rng.below(prog.len())].clone());
    }
    let enc: Vec<&Action> = legal.iter().filter(|a| encode(e, a).is_some()).collect();
    if enc.is_empty() {
        None
    } else {
        Some(enc[rng.below(enc.len())].clone())
    }
}

fn check_row_equals_obs(out: &OutBufs, i: usize, e: &EnvCore) {
    let o = e.obs();
    let f = &out.obs_f[i * OBS_F..(i + 1) * OBS_F];
    let ids = &out.obs_i[i * OBS_I..(i + 1) * OBS_I];
    let fv: [(&str, &Vec<f32>); 16] = [
        ("hand", &o.hand),
        ("jokers", &o.jokers),
        ("consumables", &o.consumables),
        ("shop", &o.shop),
        ("pack", &o.pack),
        ("pack_effect", &o.pack_effect),
        ("deck_remaining", &o.deck_remaining),
        ("deck_aux", &o.deck_aux),
        ("deck_mods", &o.deck_mods),
        ("global", &o.global),
        ("sub_play", &o.sub_play),
        ("g_pv", &o.g_pv),
        ("shop_x", &o.shop_x),
        ("pack_x", &o.pack_x),
        ("jokers_x", &o.jokers_x),
        ("g_x", &o.g_x),
    ];
    for (k, (name, v)) in fv.iter().enumerate() {
        let fs = OBS_F_FIELDS[k];
        assert_eq!(fs.name, *name);
        let got = &f[fs.offset..fs.offset + fs.len];
        assert_eq!(got.len(), v.len(), "{name}");
        for (a, b) in got.iter().zip(v.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "obs field {name}");
        }
    }
    let iv: [(&str, &Vec<i64>); 5] = [
        ("jokers_id", &o.jokers_id),
        ("consumables_id", &o.consumables_id),
        ("shop_id", &o.shop_id),
        ("pack_id", &o.pack_id),
        ("global_ids", &o.global_ids),
    ];
    for (k, (name, v)) in iv.iter().enumerate() {
        let fs = OBS_I_FIELDS[k];
        assert_eq!(fs.name, *name);
        assert_eq!(&ids[fs.offset..fs.offset + fs.len], &v[..], "{name}");
    }
    let m = e.masks();
    let b = &out.mask_b[i * MASK_B..(i + 1) * MASK_B];
    let mi = &out.mask_i[i * MASK_I..(i + 1) * MASK_I];
    let bv: [(&str, Vec<bool>); 11] = [
        ("action_type_mask", m.action_type.to_vec()),
        ("card_mask", m.card.to_vec()),
        ("card_forced_mask", m.card_forced.to_vec()),
        ("joker_mask", m.joker_sell.to_vec()),
        ("joker_move_mask", m.joker_move.to_vec()),
        ("consumable_sell_mask", m.consumable_sell.to_vec()),
        ("consumable_use_mask", m.consumable_use.to_vec()),
        ("shop_mask", m.shop_buy.to_vec()),
        ("shop_buy_and_use_mask", m.shop_buy_and_use.to_vec()),
        ("pack_open_mask", m.pack_open.to_vec()),
        ("pack_mask", m.pack_pick.to_vec()),
    ];
    for (k, (name, v)) in bv.iter().enumerate() {
        let fs = MASK_B_FIELDS[k];
        assert_eq!(fs.name, *name);
        let got: Vec<bool> = b[fs.offset..fs.offset + fs.len].iter().map(|&x| x != 0).collect();
        assert_eq!(&got, v, "{name}");
        assert!(b[fs.offset..fs.offset + fs.len].iter().all(|&x| x <= 1));
    }
    let sb: Vec<i32> = m.select_bounds.iter().flatten().copied().collect();
    let tb: Vec<i32> = m.use_target_bounds.iter().flatten().copied().collect();
    assert_eq!(&mi[MASK_I_FIELDS[0].offset..MASK_I_FIELDS[0].offset + 4], &sb[..]);
    assert_eq!(&mi[MASK_I_FIELDS[1].offset..MASK_I_FIELDS[1].offset + 8], &tb[..]);
}

#[test]
fn packed_row_equals_obs_and_masks_over_episodes() {
    packed_row_equals_obs_and_masks(3);
}

#[test]
fn packed_row_equals_obs_and_masks_over_episodes_v4() {
    packed_row_equals_obs_and_masks(4);
}

fn packed_row_equals_obs_and_masks(version: u8) {
    // obs_into / write_into must equal obs() / masks() on every state of a set
    // of random episodes over several decks/stakes.
    let mut rng = Rng(0xABCD);
    let mut out = OutBufs::new(1);
    let mut checked = 0usize;
    for ep in 0..60u64 {
        let mut cfg = EnvConfig::default().with_obs_version(version);
        cfg.deck = (ep % 15) as u8;
        cfg.stake = 1 + (ep % 8) as u8;
        cfg.unlock_mode = if ep % 2 == 0 { UnlockMode::Random } else { UnlockMode::Full };
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(5000 + ep));
        for _ in 0..120 {
            if e.done {
                break;
            }
            e.obs_into(&mut out.obs_f[..], &mut out.obs_i[..]);
            e.masks().write_into(&mut out.mask_b[..], &mut out.mask_i[..]);
            check_row_equals_obs(&out, 0, &e);
            checked += 1;
            let Some(a) = pick(&e, &mut rng) else { break };
            e.step(&a).unwrap();
        }
    }
    assert!(checked > 300, "only {checked} states checked");
}

#[test]
fn legal_actions_upto_is_a_prefix_of_legal_actions() {
    let mut rng = Rng(2024);
    let mut checked = 0;
    for ep in 0..40u64 {
        let mut cfg = EnvConfig::default();
        cfg.deck = (ep % 15) as u8;
        cfg.unlock_mode = UnlockMode::Full;
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(777 + ep));
        for _ in 0..150 {
            if e.done {
                break;
            }
            let full = e.legal_actions();
            for cap in [0usize, 1, 2, 3, 7, 50] {
                let part = e.legal_actions_upto(cap);
                assert_eq!(part, full[..cap.min(full.len())].to_vec(), "cap {cap}");
            }
            checked += 1;
            let Some(a) = pick(&e, &mut rng) else { break };
            e.step(&a).unwrap();
        }
    }
    assert!(checked > 300);
}

#[test]
fn step_masked_returns_exported_masks() {
    // The post-step masks returned by step_masked == masks() afterwards,
    // INCLUDING the all-default masks of a finished episode; pre-supplied
    // masks give the same result as rebuilding.
    let mut rng = Rng(77);
    let mut n_done = 0;
    for ep in 0..30u64 {
        let mut cfg = EnvConfig::default();
        cfg.deck = (ep % 15) as u8;
        cfg.max_steps = if ep % 5 == 0 { 25 } else { 10_000 };
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(9000 + ep));
        let mut pre = e.masks();
        for _ in 0..400 {
            let Some(a) = pick(&e, &mut rng) else { break };
            let (out, post) = e.step_masked(&a, Some(&pre)).unwrap();
            assert_eq!(post, e.masks(), "post-step masks differ from masks()");
            if out.terminated || out.truncated {
                n_done += 1;
                break;
            }
            pre = post;
        }
    }
    assert!(n_done >= 10);
}

#[test]
fn vec_step_arrays_matches_shadow_envs() {
    vec_step_arrays_matches_shadow(3);
}

#[test]
fn vec_step_arrays_matches_shadow_envs_v4() {
    vec_step_arrays_matches_shadow(4);
}

fn vec_step_arrays_matches_shadow(version: u8) {
    let n = 12usize;
    let mut cfg = EnvConfig::default().with_obs_version(version);
    cfg.unlock_mode = UnlockMode::Random;
    cfg.max_steps = 150; // exercise truncation + auto-reset often
    cfg.reward.score_coef = 0.02;
    cfg.reward.deck_quality_coef = 0.01;
    let mut vec = VecCore::new(n, cfg.clone(), Some(3)).unwrap();
    let seeds: Vec<String> = (0..n).map(|i| seed_from_int(31_000 + i as u64)).collect();
    let mut out = OutBufs::new(n);
    let ptrs = out.ptrs();
    vec.reset_arrays(&seeds, &ptrs);

    let mut shadows: Vec<EnvCore> = seeds
        .iter()
        .map(|s| {
            let mut e = EnvCore::new(cfg.clone());
            e.reset(s);
            e
        })
        .collect();
    for i in 0..n {
        check_row_equals_obs(&out, i, &shadows[i]);
    }

    let mut rng = Rng(4242);
    let mut episodes_finished = 0usize;
    let mut fallbacks = 0usize;
    for step in 0..320 {
        let mut a_type = vec![0i64; n];
        let mut a_sub = vec![-1i64; n];
        let mut a_ptr = vec![-1i64; n];
        let mut a_tgt = vec![-1i64; n * MAX_TGT];
        let mut a_ntgt = vec![0i64; n];
        let mut expect: Vec<Action> = Vec::new();
        for i in 0..n {
            let fallback = rng.below(20) == 0;
            if fallback {
                a_type[i] = -1;
                expect.push(shadows[i].legal_actions().into_iter().next().unwrap());
                fallbacks += 1;
                continue;
            }
            let a = pick(&shadows[i], &mut rng).expect("an encodable action");
            let (t, s, p, tg, nt) = encode(&shadows[i], &a).unwrap();
            a_type[i] = t;
            a_sub[i] = s;
            a_ptr[i] = p;
            a_tgt[i * MAX_TGT..(i + 1) * MAX_TGT].copy_from_slice(&tg);
            a_ntgt[i] = nt;
            expect.push(a);
        }
        let act = ActionsIn {
            a_type: &a_type,
            a_sub: &a_sub,
            a_ptr: &a_ptr,
            a_tgt: &a_tgt,
            a_ntgt: &a_ntgt,
        };
        balatro_env::vecenv::validate_actions(&act, n).unwrap();
        let ptrs = out.ptrs();
        let n_done = vec.step_arrays(&act, &ptrs).expect("step");
        let fin = vec.finished();
        assert_eq!(fin.len(), n_done);
        episodes_finished += n_done;
        for i in 0..n {
            let r = shadows[i].step(&expect[i]).unwrap();
            assert_eq!(out.reward[i].to_bits(), (r.reward as f32).to_bits(), "reward env {i} step {step}");
            assert_eq!(out.terminated[i], r.terminated as u8);
            assert_eq!(out.truncated[i], r.truncated as u8);
            assert_eq!(out.blind_cleared[i], r.blind_cleared as u8);
            assert_eq!(out.fallback[i], (a_type[i] < 0) as u8);
            assert_eq!(out.final_ante[i], shadows[i].game.ante);
            assert_eq!(out.final_won[i], shadows[i].game.won as u8);
            if r.terminated || r.truncated {
                let f = fin.iter().find(|f| f.0 == i).expect("finished entry");
                assert_eq!(f.1, shadows[i].seed, "played seed");
                shadows[i].reset(&f.2);
                assert_eq!(vec.slots[i].core.seed, f.2);
            } else {
                assert!(fin.iter().all(|f| f.0 != i));
            }
            check_row_equals_obs(&out, i, &shadows[i]);
            // The vec env's cached masks are exactly the real masks.
            assert_eq!(vec.slots[i].masks, vec.slots[i].core.masks(), "stale mask cache env {i}");
        }
    }
    assert!(episodes_finished >= 10, "only {episodes_finished} episodes finished");
    assert!(fallbacks > 20);
}

#[test]
fn vec_rejects_bad_encodings_and_illegal_actions() {
    let n = 2usize;
    let mut vec = VecCore::new(n, EnvConfig::default(), None).unwrap();
    let mut out = OutBufs::new(n);
    let seeds: Vec<String> = (0..n).map(|i| seed_from_int(i as u64)).collect();
    let ptrs = out.ptrs();
    vec.reset_arrays(&seeds, &ptrs);
    let mk = |t0: i64, t1: i64| (vec![t0, t1], vec![0i64; 2], vec![0i64; 2], vec![0i64; 2 * MAX_TGT], vec![0i64; 2]);
    // reserved type 16 -> Reserved; 99 -> Value
    for (t, reserved) in [(16i64, true), (99, false)] {
        let (a, s, p, g, k) = mk(0, t);
        let act = ActionsIn { a_type: &a, a_sub: &s, a_ptr: &p, a_tgt: &g, a_ntgt: &k };
        match balatro_env::vecenv::validate_actions(&act, n) {
            Err(balatro_env::vecenv::ActionError::Reserved(_)) => assert!(reserved),
            Err(balatro_env::vecenv::ActionError::Value(_)) => assert!(!reserved),
            Ok(()) => panic!("accepted"),
        }
    }
    // Play in BlindSelect -> engine rejects (lowest env index reported).
    let (a, mut s, p, g, k) = mk(2, 2);
    s[0] = 0;
    s[1] = 0;
    let act = ActionsIn { a_type: &a, a_sub: &s, a_ptr: &p, a_tgt: &g, a_ntgt: &k };
    balatro_env::vecenv::validate_actions(&act, n).unwrap();
    // Poison the per-env outputs and the finish records: a rejected row must
    // leave neither stale values nor a stale `take_finished` entry behind.
    out.reward.iter_mut().for_each(|x| *x = 7.0);
    out.terminated.iter_mut().for_each(|x| *x = 1);
    out.truncated.iter_mut().for_each(|x| *x = 1);
    out.blind_cleared.iter_mut().for_each(|x| *x = 1);
    out.fallback.iter_mut().for_each(|x| *x = 1);
    for sl in vec.slots.iter_mut() {
        sl.fin = Some(("stale".into(), "stale".into()));
    }
    let ptrs = out.ptrs();
    match vec.step_arrays(&act, &ptrs) {
        Err(balatro_env::vecenv::StepError::Illegal { env, .. }) => assert_eq!(env, 0),
        Ok(_) => panic!("illegal play accepted"),
    }
    assert!(vec.finished().is_empty(), "stale finish record survived a rejected step");
    for i in 0..n {
        assert_eq!(out.reward[i], 0.0);
        assert_eq!(
            (out.terminated[i], out.truncated[i], out.blind_cleared[i], out.fallback[i]),
            (0, 0, 0, 0)
        );
        assert_eq!(out.final_ante[i], vec.slots[i].core.game.ante);
        check_row_equals_obs(&out, i, &vec.slots[i].core);
    }
    // The cache survives a rejected action.
    for sl in &vec.slots {
        assert_eq!(sl.masks, sl.core.masks());
    }
}

#[test]
fn curriculum_seed_stream_matches_dict_semantics() {
    // Every step consumes one auto-seed per env (even those that do not
    // reset); with a curriculum pool, draws rotate through the pool.
    let n = 4usize;
    let mut vec = VecCore::new(n, EnvConfig::default(), None).unwrap();
    vec.curr_seeds = vec!["HARDSEED".to_string(), "HARDSEE2".to_string()];
    vec.curr_prob = 1.0;
    vec.plan_step();
    // prob 1.0: every env draws from the pool, rotating, no auto seed used.
    assert_eq!(vec.auto_seed, 0);
    assert_eq!(vec.curr_idx, n);
    vec.curr_prob = 0.0;
    vec.plan_step();
    assert_eq!(vec.auto_seed, n as u64);
}

/// Drive a fresh env (hand rung with a trivial wall) to an open booster pack.
fn env_with_open_pack(seed: u64) -> Option<EnvCore> {
    use balatro_engine::game::State;
    let mut cfg = EnvConfig::default();
    cfg.unlock_mode = UnlockMode::Full;
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(seed));
    e.game.select_blind();
    e.build_hand_rung(&[], &[], &[], &[], Some(2), Some(1.0), 0).ok()?;
    for _ in 0..40 {
        e.game.dollars = e.game.dollars.max(100.0);
        let legal = e.legal_actions();
        let a = if let Some(a) = legal.iter().find(|a| matches!(a, Action::OpenPack(_))) {
            a.clone()
        } else if let Some(a) = legal.iter().find(|a| matches!(a, Action::Play(_))) {
            a.clone()
        } else if let Some(a) = legal.iter().find(|a| matches!(a, Action::CashOut)) {
            a.clone()
        } else {
            return None;
        };
        e.step(&a).ok()?;
        if e.game.state == State::PackOpen {
            return Some(e);
        }
    }
    None
}

/// Rust `decode_row` must keep The Death's two targets in click order and sort
/// every other target set (the Python `actions_to_dicts` rule), for a pack
/// card as well as a consumable. Decided on the live card's center key.
#[test]
fn decode_pack_pick_death_keeps_order_others_sorted() {
    use balatro_env::vecenv::decode_row;
    let mut e = (0..40)
        .find_map(|s| {
            let e = env_with_open_pack(900 + s)?;
            (e.game.pack.as_ref()?.cards.len() >= 2).then_some(e)
        })
        .expect("an open pack with >= 2 cards");
    {
        let p = e.game.pack.as_mut().unwrap();
        p.cards[0].card.center_key = "c_death".to_string();
        p.cards[1].card.center_key = "c_hanged_man".to_string();
    }
    let t = |ptr: i64, tg: [i64; 3], n: i64| {
        let at = [balatro_env::spec::A_PICK_PACK_CARD as i64];
        let (sub, p, ntgt) = ([-1i64], [ptr], [n]);
        let act = ActionsIn { a_type: &at, a_sub: &sub, a_ptr: &p, a_tgt: &tg, a_ntgt: &ntgt };
        match decode_row(&e, &act, 0).expect("decodes").0 {
            Action::PickPackCard(i, targets) => (i, targets),
            other => panic!("unexpected {other:?}"),
        }
    };
    assert_eq!(t(0, [5, 2, -1], 2), (0, vec![5, 2]), "Death: order preserved");
    assert_eq!(t(0, [2, 5, -1], 2), (0, vec![2, 5]));
    assert_eq!(t(1, [5, 2, -1], 2), (1, vec![2, 5]), "other cards: sorted ascending");
    assert_eq!(t(1, [3, -1, -1], 1), (1, vec![3]));
    // Untargeted pick: no targets, nothing to sort.
    assert_eq!(t(1, [-1, -1, -1], 0), (1, vec![]));

    // Same rule for an inventory consumable (Death vs another tarot).
    e.game.consumables.clear();
    e.set_consumables(&["c_death".to_string(), "c_hanged_man".to_string()]).unwrap();
    let u = |ptr: i64, tg: [i64; 3]| {
        let at = [balatro_env::spec::A_USE_CONSUMABLE as i64];
        let (sub, p, ntgt) = ([-1i64], [ptr], [2i64]);
        let act = ActionsIn { a_type: &at, a_sub: &sub, a_ptr: &p, a_tgt: &tg, a_ntgt: &ntgt };
        match decode_row(&e, &act, 0).expect("decodes").0 {
            Action::UseConsumable(i, targets) => (i, targets),
            other => panic!("unexpected {other:?}"),
        }
    };
    assert_eq!(u(0, [6, 1, -1]), (0, vec![6, 1]));
    assert_eq!(u(1, [6, 1, -1]), (1, vec![1, 6]));
}
