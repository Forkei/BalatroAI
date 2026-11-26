//! `start_kit` env config: the sampler is a pure function of (seed, config),
//! follows its weights, always builds a legal start, never touches the game's
//! RNG streams, and a kit episode plays like any other (random legal rollouts).

use balatro_engine::content;
use balatro_engine::start_kit::{KitJoker, StartKit};
use balatro_env::core::{EnvConfig, EnvCore};
use balatro_env::kit::{make_sampler, KitConfig, KitSampler};
use balatro_env::spec::{MAX_CONS, MAX_JOKERS};

fn sampler(prob: f64) -> KitSampler {
    make_sampler(
        prob,
        Some(vec![1.0, 2.0, 2.0, 1.0]),
        Some(vec![2.0, 1.0]),
        Some(vec![1.0, 1.0, 1.0]),
        15,
        false,
    )
    .unwrap()
}

#[test]
fn sampler_is_a_pure_function_of_seed_and_config() {
    let s = sampler(1.0);
    for i in 0..200 {
        let seed = format!("KIT{i:05}");
        for deck in 0..15u8 {
            assert_eq!(s.kit_for(&seed, deck), s.kit_for(&seed, deck), "{seed} deck {deck}");
        }
    }
    // different seeds give different kits
    let a: Vec<_> = (0..50).map(|i| s.kit_for(&format!("KIT{i:05}"), 0)).collect();
    assert!(a.windows(2).any(|w| w[0] != w[1]));
}

#[test]
fn sampler_follows_its_weights_and_the_gate() {
    let n = 6000;
    let s = sampler(0.3);
    let mut kits = 0usize;
    let mut jokers = [0usize; 4];
    let mut vouchers = [0usize; 2];
    let mut n_kit = 0usize;
    for i in 0..n {
        let seed = format!("W{i:06}");
        if let Some(k) = s.kit_for(&seed, 0) {
            kits += 1;
            // counts are measured on non-empty kits only; compare ratios loosely
            jokers[k.jokers.len().min(3)] += 1;
            vouchers[(!k.vouchers.is_empty()) as usize] += 1;
            n_kit += 1;
        }
    }
    // gate 0.3 (a gated-in kit can still be empty: P(empty) is small here)
    let f = kits as f64 / n as f64;
    assert!((f - 0.3).abs() < 0.03, "kit share {f}");
    // n_jokers weights 1:2:2:1 over 0..=3; the 0-joker bucket also holds kits that
    // only have vouchers / consumables / dollars, so check the ordering only.
    assert!(jokers[1] > jokers[3] && jokers[2] > jokers[3], "{jokers:?}");
    assert!(vouchers[0] > vouchers[1], "n_vouchers weights 2:1: {vouchers:?} of {n_kit}");
    // prob >= 1: everyone (non-empty) gets one; prob 0: nobody.
    assert!((0..300).filter(|i| sampler(1.0).kit_for(&format!("W{i}"), 0).is_some()).count() > 250);
    assert!((0..300).all(|i| sampler(0.0).kit_for(&format!("W{i}"), 0).is_none()));
}

#[test]
fn sampled_kits_are_legal_starts_on_every_deck() {
    let s = make_sampler(1.0, Some(vec![0.0; 6].into_iter().chain([1.0]).collect()), Some(vec![0.0, 1.0, 1.0]),
        Some(vec![0.0, 0.0, 0.0, 1.0]), 20, false).unwrap();
    let pool_j = balatro_env::kit::kit_joker_pool();
    assert_eq!(pool_j.len(), content::JOKERS.len(), "every joker is implemented");
    for i in 0..300 {
        let seed = format!("LEGAL{i:04}");
        for deck in 0..15u8 {
            let Some(k) = s.kit_for(&seed, deck) else { continue };
            k.validate().unwrap();
            let key = content::BACKS[deck as usize].key;
            let (slots, free) = balatro_engine::start_kit::deck_start_slots(key);
            let ant = usize::from(k.vouchers.iter().any(|v| v == "v_antimatter"));
            let cb = usize::from(k.vouchers.iter().any(|v| v == "v_crystal_ball"));
            assert!(k.jokers.len() <= slots + ant, "{seed} {key}: {} jokers", k.jokers.len());
            assert!(k.consumables.len() <= free + cb, "{seed} {key}: {} consumables", k.consumables.len());
            let mut keys: Vec<&str> = k.jokers.iter().map(|j| j.key.as_str()).collect();
            keys.sort();
            keys.dedup();
            assert_eq!(keys.len(), k.jokers.len(), "jokers are distinct");
            assert!(k.jokers.iter().all(|j| j.edition.is_none() && !j.eternal), "no stickers or editions");
            // a tier-2 voucher always has its tier-1 before it
            for (pos, v) in k.vouchers.iter().enumerate() {
                if let Some(t1) = balatro_engine::start_kit::voucher_requires(v) {
                    assert!(k.vouchers[..pos].iter().any(|x| x == t1), "{seed}: {v} without {t1}");
                }
            }
            assert!(k.dollars >= 0.0 && k.dollars <= 20.0);
            // the kit the env builds fits the slots (a legal start)
            let g = balatro_engine::game::Game::new_run_kit(&seed, None, Default::default(), 1, deck, &k);
            assert!(g.jokers.len() as i64 <= g.joker_slots, "{seed} {key}: jokers {} > slots {}", g.jokers.len(), g.joker_slots);
            assert!(g.consumables.len() <= g.consumable_slots, "{seed} {key}: consumables");
        }
    }
}

#[test]
fn sampler_does_not_touch_the_game_streams() {
    // The same seed on a plain env and on a kit env share every stream the
    // kit does not use: the first blind-select boss / tags are identical when
    // the kit has no vouchers (a voucher changes the first shop voucher draw).
    let s = make_sampler(1.0, Some(vec![0.0, 0.0, 1.0]), None, Some(vec![0.0, 1.0]), 5, false).unwrap();
    for i in 0..30 {
        let seed = format!("STREAM{i:03}");
        let mut plain = EnvCore::new(EnvConfig::default());
        plain.reset(&seed);
        let mut kit = EnvCore::new(EnvConfig { start_kit: Some(KitConfig::Sampler(s.clone())), ..EnvConfig::default() });
        kit.reset(&seed);
        assert_eq!(plain.game.boss, kit.game.boss, "{seed}");
        assert_eq!(plain.game.voucher, kit.game.voucher, "{seed}");
        assert_eq!(plain.game.tag_small, kit.game.tag_small, "{seed}");
        assert_eq!(plain.game.tag_big, kit.game.tag_big, "{seed}");
        assert_eq!(kit.game.jokers.len(), 2, "{seed}");
        assert_eq!(kit.game.consumables.len(), 1, "{seed}");
    }
}

#[test]
fn explicit_kit_env_matches_the_engine_and_the_observation_shows_it() {
    let kit = StartKit {
        jokers: vec![
            KitJoker::plain("j_baron"),
            KitJoker { key: "j_mime".into(), edition: Some(balatro_engine::item_gen::Edition::Negative), eternal: true, pinned: false },
        ],
        consumables: vec!["c_fool".into()],
        vouchers: vec!["v_paint_brush".into()],
        dollars: 10.0,
    };
    let mut e = EnvCore::new(EnvConfig { start_kit: Some(KitConfig::Explicit(kit.clone())), ..EnvConfig::default() });
    e.reset("EXPLICIT1");
    let g = balatro_engine::game::Game::new_run_kit("EXPLICIT1", None, Default::default(), 1, 0, &kit);
    assert_eq!(e.game.dollars, 14.0);
    assert_eq!(e.game.jokers.len(), 2);
    assert!(e.game.jokers[1].eternal);
    assert_eq!(e.game.joker_slots, 6); // negative joker
    assert_eq!(e.game.hand_size, 9); // Paint Brush
    assert_eq!(e.game.voucher, g.voucher);
    let o = e.obs();
    // visible through the ordinary joker / consumable observation
    assert!(o.jokers_id.iter().filter(|&&x| x > 0).count() == 2);
    assert!(o.consumables_id.iter().filter(|&&x| x > 0).count() == 1);
    // shapes are the ones of a plain start
    let mut p = EnvCore::new(EnvConfig::default());
    p.reset("EXPLICIT1");
    let po = p.obs();
    assert_eq!(o.global.len(), po.global.len());
    assert_eq!(o.jokers.len(), po.jokers.len());
    assert_eq!(o.hand.len(), po.hand.len());
}

/// Random legal rollouts of kit episodes: every deck, stake 1 and 8, kits with
/// every voucher (ante 0 / -1 starts), over-limit jokers: no panic, legal
/// actions always exist, every enumerated action validates.
#[test]
fn kit_episodes_survive_random_legal_play() {
    let all_vouchers: Vec<String> = content::VOUCHERS.iter().map(|c| c.key.to_string()).collect();
    let jokers: Vec<KitJoker> = content::JOKERS.iter().take(12).map(|c| KitJoker::plain(c.key)).collect();
    let kits = [
        StartKit { vouchers: all_vouchers.clone(), ..Default::default() },
        StartKit { vouchers: vec!["v_hieroglyph".into(), "v_petroglyph".into()], dollars: 20.0, ..Default::default() },
        StartKit { jokers: jokers[..MAX_JOKERS].to_vec(), ..Default::default() },
        StartKit {
            consumables: ["c_hermit", "c_black_hole", "c_wraith", "c_soul"].map(String::from).to_vec(),
            ..Default::default()
        },
        StartKit { jokers: jokers[..3].to_vec(), consumables: vec!["c_temperance".into()], dollars: -3.0, ..Default::default() },
    ];
    assert!(MAX_CONS >= 4);
    let mut lcg: u64 = 0x1234_5678;
    for (ki, kit) in kits.iter().enumerate() {
        kit.validate().unwrap();
        for deck in [0u8, 4, 5, 7, 9, 14] {
            for stake in [1u8, 8] {
                let mut e = EnvCore::new(EnvConfig {
                    start_kit: Some(KitConfig::Explicit(kit.clone())),
                    stake,
                    deck,
                    ..EnvConfig::default()
                });
                e.reset(&format!("FUZZ{ki}{deck}{stake}"));
                for _ in 0..500 {
                    if e.done {
                        break;
                    }
                    let actions = e.legal_actions();
                    assert!(!actions.is_empty(), "kit {ki} deck {deck} stake {stake}: no legal action");
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let a = &actions[((lcg >> 33) as usize) % actions.len()];
                    e.validate(a).unwrap_or_else(|err| panic!("kit {ki}: {a:?} invalid: {err}"));
                    e.step(a).unwrap_or_else(|err| panic!("kit {ki}: {a:?} rejected: {err}"));
                    let _ = e.obs();
                }
            }
        }
    }
}

/// A sampled kit is a legal start: it never holds a voucher that moves the ante
/// counter (Hieroglyph / Petroglyph) unless the sampler asks for them, and
/// when it does, they do come up.
#[test]
fn sampler_leaves_out_the_ante_shifting_vouchers_by_default() {
    let weights = |shift: bool| {
        make_sampler(1.0, None, Some(vec![0.0, 0.0, 0.0, 1.0]), None, 0, shift).unwrap()
    };
    let (plain, shifted) = (weights(false), weights(true));
    let (mut with_plain, mut with_shift) = (0usize, 0usize);
    for i in 0..400 {
        let seed = format!("SHIFT{i:04}");
        let held = |s: &KitSampler| {
            s.kit_for(&seed, 0)
                .map(|k| k.vouchers.iter().any(|v| v == "v_hieroglyph" || v == "v_petroglyph"))
                .unwrap_or(false)
        };
        with_plain += usize::from(held(&plain));
        with_shift += usize::from(held(&shifted));
    }
    assert_eq!(with_plain, 0, "default sampler drew an ante-shifting voucher");
    assert!(with_shift > 20, "opt-in sampler never drew one: {with_shift}");
}
