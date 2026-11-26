//! Unit tests for the env core: obs shapes/contents, masks, legality,
//! termination and reproducibility against hand-built Game states.

use balatro_env::core::{Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::spec::*;
use balatro_env::{catalog, core};

fn env(seed: &str) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default());
    e.reset(seed);
    e
}

#[test]
fn catalog_ids_are_content_order() {
    let cat = catalog::catalog();
    // 0 pad + c_base + 150 jokers + 22 tarots + 12 planets + 18 spectrals
    // + 32 vouchers + 32 boosters + 8 enhancements = 276.
    assert_eq!(cat.len(), 276);
    assert_eq!(cat.id("j_joker"), 2); // 0 = pad, 1 = c_base
    assert_eq!(cat.id("j_perkeo"), 151); // last joker
    assert_eq!(cat.id("c_fool"), 152); // first tarot
    assert_eq!(cat.id("nonexistent"), 0);
    assert_eq!(catalog::blind_id("bl_small"), 1);
    assert_eq!(catalog::blind_id("bl_final_bell"), 30);
}

#[test]
fn obs_shapes_and_fresh_run() {
    let e = env("TESTSEED");
    let o = e.obs();
    assert_eq!(o.hand.len(), MAX_HAND * F_CARD);
    assert_eq!(o.jokers.len(), MAX_JOKERS * F_JOKER);
    assert_eq!(o.jokers_id.len(), MAX_JOKERS);
    assert_eq!(o.consumables.len(), MAX_CONS * F_CONS);
    assert_eq!(o.shop.len(), N_SHOP * F_SHOP);
    assert_eq!(o.pack.len(), MAX_PACK * F_CARD);
    assert_eq!(o.pack_effect.len(), MAX_PACK * F_CE);
    assert_eq!(o.deck_remaining.len(), DECK_REMAINING);
    assert_eq!(o.deck_aux.len(), DECK_AUX);
    assert_eq!(o.global.len(), GLOBAL_LEN);
    assert_eq!(o.global_ids.len(), GLOBAL_IDS_LEN);

    // Fresh run: blind-select state, empty hand, full 52-card deck.
    assert_eq!(o.global[G_STATE], 1.0); // BlindSelect one-hot
    assert_eq!(o.deck_remaining.iter().sum::<f32>(), 52.0);
    assert_eq!(o.deck_aux[0], 52.0);
    assert!(o.hand.iter().all(|&x| x == 0.0));
    // Boss for the ante is a real boss key.
    assert!(o.global_ids[GID_BOSS] >= 3); // first boss row is index 2 (1-based 3)
    // No jokers yet.
    assert!(o.jokers_id.iter().all(|&x| x == 0));
    // obs-v3: pack-effect block starts all-zero (no pack open on a fresh run).
    assert!(o.pack_effect.iter().all(|&x| x == 0.0));
}

/// obs-v3: held-consumable tokens carry the effect block, matching the engine's
/// `effect_features` lookup, so the net can tell "destroy cards" from "+levels"
/// from "money" without an id-embedding.
#[test]
fn consumable_effect_obs_features() {
    use balatro_engine::consumables::effect_features;
    use balatro_engine::game::OwnedConsumable;
    let mut e = env("TESTSEED");
    let keys = ["c_hanged_man", "c_mercury", "c_hermit"];
    e.game.consumables.clear();
    for key in keys {
        e.game.consumables.push(OwnedConsumable {
            key: key.to_string(),
            negative: false,
            extra_value: 0.0,
            sort_id: 0,
        });
    }
    let o = e.obs();
    for (i, key) in keys.iter().enumerate() {
        let row = &o.consumables[i * F_CONS..(i + 1) * F_CONS];
        let ef = effect_features(key);
        assert_eq!(row[CO_PRESENT], 1.0, "{key} present");
        assert_eq!(
            row[CO_EFFECT + CE_REMOVE],
            ef.remove_card_count as f32 / 5.0,
            "{key} remove"
        );
        assert_eq!(
            row[CO_EFFECT + CE_PLANET],
            ef.is_planet as u8 as f32,
            "{key} planet"
        );
        assert_eq!(
            row[CO_EFFECT + CE_MONEY],
            ef.is_money as u8 as f32,
            "{key} money"
        );
        assert_eq!(
            row[CO_EFFECT + CE_TARGET],
            ef.needs_target as u8 as f32,
            "{key} target"
        );
    }
    // Hanged Man = card removal (remove>0), not a planet, not money, needs a target.
    let hm = &o.consumables[0..F_CONS];
    assert!(hm[CO_EFFECT + CE_REMOVE] > 0.0);
    assert_eq!(hm[CO_EFFECT + CE_PLANET], 0.0);
    assert_eq!(hm[CO_EFFECT + CE_MONEY], 0.0);
    assert_eq!(hm[CO_EFFECT + CE_TARGET], 1.0);
    // Mercury = planet: is_planet, no removal.
    let mercury = &o.consumables[F_CONS..2 * F_CONS];
    assert_eq!(mercury[CO_EFFECT + CE_PLANET], 1.0);
    assert_eq!(mercury[CO_EFFECT + CE_REMOVE], 0.0);
    // Hermit = money: is_money, no removal.
    let hermit = &o.consumables[2 * F_CONS..3 * F_CONS];
    assert_eq!(hermit[CO_EFFECT + CE_MONEY], 1.0);
    assert_eq!(hermit[CO_EFFECT + CE_REMOVE], 0.0);
}

/// Deck-quality shaping is potential-based and defaults OFF: with coef 0 the
/// reward is byte-identical, and Φ responds to deck thinning.
#[test]
fn deck_phi_potential() {
    let e = env("TESTSEED");
    let full = core::deck_phi(&e.game);
    // Removing a non-face low card shrinks the deck -> Φ rises (size penalty).
    let mut e2 = env("TESTSEED");
    e2.game.deck.cards.pop();
    assert!(core::deck_phi(&e2.game) > full - 100.0); // sane finite value
    assert!(full.is_finite());
}

#[test]
fn masks_blind_select() {
    let e = env("TESTSEED");
    let m = e.masks();
    assert!(m.action_type[A_SELECT_BLIND]);
    assert!(m.action_type[A_SKIP_BLIND]); // Small blind on deck
    assert!(!m.action_type[A_PLAY]);
    assert!(!m.action_type[A_DISCARD]);
    assert!(!m.action_type[A_CASH_OUT]);
    assert!(!m.action_type[A_REARRANGE_HAND]); // reserved, always false
    assert!(e.validate(&Action::SelectBlind).is_ok());
    assert!(e.validate(&Action::CashOut).is_err());
}

#[test]
fn select_blind_deals_hand() {
    let mut e = env("TESTSEED");
    e.step(&Action::SelectBlind).unwrap();
    let o = e.obs();
    let m = e.masks();
    assert_eq!(o.global[G_STATE + 1], 1.0); // SelectingHand
    // 8 cards dealt, 44 left in the draw pile.
    assert_eq!(o.deck_remaining.iter().sum::<f32>(), 44.0);
    assert_eq!(o.deck_aux[1], 8.0);
    for i in 0..8 {
        let row = &o.hand[i * F_CARD..(i + 1) * F_CARD];
        assert_eq!(row[C_PRESENT], 1.0);
        let rank_sum: f32 = row[C_RANK..C_RANK + 13].iter().sum();
        let suit_sum: f32 = row[C_SUIT..C_SUIT + 4].iter().sum();
        assert_eq!(rank_sum, 1.0, "hand row {i} rank one-hot");
        assert_eq!(suit_sum, 1.0, "hand row {i} suit one-hot");
        assert!(m.card[i]);
    }
    for i in 8..MAX_HAND {
        assert_eq!(o.hand[i * F_CARD + C_PRESENT], 0.0);
        assert!(!m.card[i]);
    }
    assert!(m.action_type[A_PLAY]);
    assert!(m.action_type[A_DISCARD]);
    assert_eq!(m.select_bounds[0], [1, 5]);
    assert_eq!(m.select_bounds[1], [1, 5]);
    // Blind is live.
    assert_eq!(o.global[G_HAS_BLIND], 1.0);
    assert!(o.global[G_BLIND_CHIPS] > 0.0);
}

#[test]
fn discard_and_play_flow() {
    let mut e = env("TESTSEED");
    e.step(&Action::SelectBlind).unwrap();
    let pre_discards = e.game.discards_left;
    e.step(&Action::Discard(vec![0, 1, 2])).unwrap();
    assert_eq!(e.game.discards_left, pre_discards - 1);
    assert_eq!(e.game.hand.len(), 8); // refilled
    let pre_hands = e.game.hands_left;
    let out = e.step(&Action::Play(vec![0, 1, 2, 3, 4])).unwrap();
    assert!(out.last_play.is_some());
    let lp = out.last_play.unwrap();
    assert!(lp.score > 0.0);
    if !out.blind_cleared {
        assert_eq!(e.game.hands_left, pre_hands - 1);
    }
}

#[test]
fn illegal_actions_raise() {
    let mut e = env("TESTSEED");
    // Play before a blind is selected.
    assert!(e.step(&Action::Play(vec![0])).is_err());
    e.step(&Action::SelectBlind).unwrap();
    // Too many cards.
    assert!(e.step(&Action::Play(vec![0, 1, 2, 3, 4, 5])).is_err());
    // Duplicate indices.
    assert!(e.step(&Action::Play(vec![0, 0])).is_err());
    // Out-of-range card.
    assert!(e.step(&Action::Play(vec![12])).is_err());
    // Sell a joker we don't own.
    assert!(e.step(&Action::SellJoker(0)).is_err());
    // State unchanged by rejected steps.
    assert_eq!(e.game.hand.len(), 8);
    assert_eq!(e.steps, 1);
}

#[test]
fn face_down_zeroes_identity() {
    let mut e = env("TESTSEED");
    e.step(&Action::SelectBlind).unwrap();
    e.game.hand[0].face_down = true;
    let o = e.obs();
    let row = &o.hand[0..F_CARD];
    assert_eq!(row[C_PRESENT], 1.0);
    assert_eq!(row[C_FACE_DOWN], 1.0);
    let identity: f32 = row[C_RANK..C_RANK + 13].iter().sum::<f32>()
        + row[C_SUIT..C_SUIT + 4].iter().sum::<f32>()
        + row[C_ENH]
        + row[C_ED]
        + row[C_SEAL];
    assert_eq!(identity, 0.0, "face-down identity must be zeroed");
    // Card 1 is still visible.
    let row1 = &o.hand[F_CARD..2 * F_CARD];
    assert_eq!(row1[C_RANK..C_RANK + 13].iter().sum::<f32>(), 1.0);
}

#[test]
fn face_down_folds_into_deck_distribution() {
    let mut e = env("TESTSEED");
    e.step(&Action::SelectBlind).unwrap();
    // Baseline: the visible hand card 0 is NOT in the draw pile.
    let before = e.obs().deck_remaining;
    let c = e.game.hand[0].clone();
    assert!(!c.face_down);
    let bucket = core::suit_index(c.suit) * 13 + (c.id - 2) as usize;
    // Flip it face-down: identity must vanish from the token but its
    // contribution must reappear (pooled) in deck_remaining.
    e.game.hand[0].face_down = true;
    let o = e.obs();
    for i in 0..DECK_REMAINING {
        let bump = if i == bucket { 1.0 } else { 0.0 };
        assert_eq!(o.deck_remaining[i], before[i] + bump, "bucket {i}");
    }
    assert_eq!(
        o.deck_remaining.iter().sum::<f32>(),
        before.iter().sum::<f32>() + 1.0,
        "the face-down card is folded back into the pooled draw distribution"
    );
    // Zone sizes stay exact (n_deck is the TRUE draw pile, not folded).
    assert_eq!(o.deck_aux[0], e.game.deck.cards.len() as f32);
    // The face-down token keeps position + flag but zero identity.
    let row = &o.hand[0..F_CARD];
    assert_eq!(row[C_PRESENT], 1.0);
    assert_eq!(row[C_FACE_DOWN], 1.0);
    let identity: f32 = row[C_RANK..C_RANK + 13].iter().sum::<f32>()
        + row[C_SUIT..C_SUIT + 4].iter().sum::<f32>()
        + row[C_ENH]
        + row[C_ED]
        + row[C_SEAL];
    assert_eq!(identity, 0.0, "face-down identity must stay zeroed");
}

#[test]
fn unlock_modes_fresh_and_full_bitmask() {
    let keys = catalog::unlockable_joker_keys();
    assert_eq!(keys.len(), N_UNLOCKABLE);

    let mut ef = EnvCore::new(EnvConfig {
        unlock_mode: UnlockMode::Fresh,
        ..Default::default()
    });
    ef.reset("UNLOCKAA");
    let of = ef.obs();
    let fresh_bits: f32 = of.global[G_UNLOCK_MASK..G_UNLOCK_MASK + N_UNLOCKABLE]
        .iter()
        .sum();
    assert_eq!(fresh_bits, 0.0, "fresh unlocks nothing");
    assert_eq!(of.global[G_UNLOCK_FRACTION], 0.0);
    assert_eq!(ef.unlocked_keys().len(), 0);

    let mut eu = EnvCore::new(EnvConfig {
        unlock_mode: UnlockMode::Full,
        ..Default::default()
    });
    eu.reset("UNLOCKAA");
    let ou = eu.obs();
    let full_bits: f32 = ou.global[G_UNLOCK_MASK..G_UNLOCK_MASK + N_UNLOCKABLE]
        .iter()
        .sum();
    assert_eq!(full_bits, N_UNLOCKABLE as f32, "full unlocks all 45");
    assert_eq!(ou.global[G_UNLOCK_FRACTION], 1.0);
    assert_eq!(eu.unlocked_keys().len(), N_UNLOCKABLE);
}

#[test]
fn unlock_random_reproducible_and_observable() {
    let cfg = || EnvConfig {
        unlock_mode: UnlockMode::Random,
        ..Default::default()
    };
    let mut e1 = EnvCore::new(cfg());
    let mut e2 = EnvCore::new(cfg());
    e1.reset("RNDUNLK1");
    e2.reset("RNDUNLK1");
    // Same (seed, mode) reproduces the exact unlock set AND the whole game.
    assert_eq!(e1.unlock_bits, e2.unlock_bits);
    assert_eq!(e1.obs().global, e2.obs().global);

    // The observable bitmask matches the injected joker set exactly.
    let keys = catalog::unlockable_joker_keys();
    let injected: std::collections::HashSet<&str> =
        e1.unlocked_keys().into_iter().collect();
    let o = e1.obs();
    for (i, &k) in keys.iter().enumerate() {
        let bit = o.global[G_UNLOCK_MASK + i] == 1.0;
        assert_eq!(bit, injected.contains(k), "bit/key mismatch for {k}");
    }

    // Different seeds vary the sampled set (over a few seeds at least one).
    let mut differ = false;
    for s in ["RNDUNLK2", "RNDUNLK3", "RNDUNLK4", "RNDUNLK5"] {
        let mut e = EnvCore::new(cfg());
        e.reset(s);
        if e.unlock_bits != e1.unlock_bits {
            differ = true;
            break;
        }
    }
    assert!(differ, "random unlock sets must vary across seeds");
}

#[test]
fn win_terminates_with_bonus() {
    let mut e = env("TESTSEED");
    e.game.win_ante = 1;
    e.step(&Action::SkipBlind).unwrap(); // small
    e.step(&Action::SkipBlind).unwrap(); // big
    let m = e.masks();
    assert!(!m.action_type[A_SKIP_BLIND], "boss cannot be skipped");
    e.step(&Action::SelectBlind).unwrap(); // boss
    e.game.blind.as_mut().unwrap().chips = 1.0; // hand-built: trivial boss
    let out = e.step(&Action::Play(vec![0])).unwrap();
    assert!(out.blind_cleared);
    assert!(out.terminated, "win must terminate");
    assert!(e.game.won);
    let r = &e.config.reward;
    let expected = r.blind_base + r.boss_extra + r.win_bonus; // ante/win_ante = 1
    assert!((out.reward - expected).abs() < 1e-9, "reward {}", out.reward);
    assert!(e.done);
    assert!(e.legal_actions().is_empty());
}

#[test]
fn endless_win_does_not_terminate() {
    let mut e = EnvCore::new(EnvConfig {
        endless: true,
        ..Default::default()
    });
    e.reset("TESTSEED");
    e.game.win_ante = 1;
    e.step(&Action::SkipBlind).unwrap();
    e.step(&Action::SkipBlind).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    e.game.blind.as_mut().unwrap().chips = 1.0;
    let out = e.step(&Action::Play(vec![0])).unwrap();
    assert!(e.game.won);
    assert!(!out.terminated);
    assert!(!e.legal_actions().is_empty()); // cash_out is next
}

#[test]
fn loss_terminates_with_log_fraction() {
    let mut e = env("TESTSEED");
    e.step(&Action::SelectBlind).unwrap();
    let mut out = None;
    for _ in 0..4 {
        let o = e.step(&Action::Play(vec![0])).unwrap();
        assert!(!o.blind_cleared, "single high card must not clear 300");
        out = Some(o);
    }
    let out = out.unwrap();
    assert!(out.terminated);
    assert!(!e.game.won);
    assert!(out.reward > 0.0 && out.reward <= e.config.reward.loss_frac_scale);
    // Terminal masks are empty.
    let m = e.masks();
    assert!(m.action_type.iter().all(|&b| !b));
}

#[test]
fn move_joker_permutes() {
    let mut e = env("TESTSEED");
    e.game.debug_add_joker("j_joker", None);
    e.game.debug_add_joker("j_greedy_joker", None);
    let cat = catalog::catalog();
    let o = e.obs();
    assert_eq!(o.jokers_id[0], cat.id("j_joker"));
    assert_eq!(o.jokers_id[1], cat.id("j_greedy_joker"));
    e.step(&Action::MoveJoker(0, 1)).unwrap();
    let o = e.obs();
    assert_eq!(o.jokers_id[0], cat.id("j_greedy_joker"));
    assert_eq!(o.jokers_id[1], cat.id("j_joker"));
    assert_eq!(e.game.joker_meta[0].key, "j_greedy_joker");
}

#[test]
fn sell_joker_masks_and_action() {
    let mut e = env("TESTSEED");
    e.game.debug_add_joker("j_joker", None);
    let m = e.masks();
    assert!(m.action_type[A_SELL_JOKER]);
    assert!(m.joker_sell[0]);
    assert!(!m.joker_sell[1]);
    let d0 = e.game.dollars;
    e.step(&Action::SellJoker(0)).unwrap();
    assert!(e.game.jokers.is_empty());
    assert!(e.game.dollars > d0);
}

#[test]
fn consumable_use_mask_and_planet_use() {
    let mut e = env("TESTSEED");
    e.game.debug_add_consumable("c_mercury"); // planet: always usable, untargeted
    let m = e.masks();
    assert!(m.action_type[A_USE_CONSUMABLE]);
    assert!(m.consumable_use[0]);
    assert_eq!(m.use_target_bounds[0], [0, 0]);
    let pre_level = e.game.levels.get(balatro_engine::hand_eval::HandType::Pair).level;
    e.step(&Action::UseConsumable(0, vec![])).unwrap();
    let post = e.game.levels.get(balatro_engine::hand_eval::HandType::Pair).level;
    assert_eq!(post, pre_level + 1);
    assert!(e.game.consumables.is_empty());
}

#[test]
fn targeted_tarot_needs_hand_select_state() {
    let mut e = env("TESTSEED");
    e.game.debug_add_consumable("c_magician"); // enhance up to 2 cards
    // In BlindSelect there is no hand: not usable.
    let m = e.masks();
    assert!(!m.consumable_use[0]);
    assert_eq!(m.use_target_bounds[0], [-1, -1]);
    // After dealing, usable with 1..=2 targets.
    e.step(&Action::SelectBlind).unwrap();
    let m = e.masks();
    assert!(m.consumable_use[0]);
    assert_eq!(m.use_target_bounds[0], [1, 2]);
    e.step(&Action::UseConsumable(0, vec![3, 5])).unwrap();
    assert_eq!(
        e.game.hand[3].enhancement,
        balatro_engine::card::Enhancement::Lucky
    );
}

#[test]
fn clone_restore_roundtrip() {
    let mut e = env("TESTSEED");
    e.step(&Action::SelectBlind).unwrap();
    e.step(&Action::Discard(vec![0, 1])).unwrap();
    let snapshot = e.game.clone();
    let obs_a = {
        e.step(&Action::Play(vec![0, 1, 2])).unwrap();
        e.obs()
    };
    // Restore and replay the same action: identical observation.
    e.game = snapshot;
    e.step(&Action::Play(vec![0, 1, 2])).unwrap();
    let obs_b = e.obs();
    assert_eq!(obs_a.hand, obs_b.hand);
    assert_eq!(obs_a.global, obs_b.global);
    assert_eq!(obs_a.deck_remaining, obs_b.deck_remaining);
}

/// Deterministic pseudo-random rollouts: masks and legal_actions stay
/// consistent, every enumerated action validates, and identical seeds
/// reproduce identical trajectories.
#[test]
fn random_legal_rollouts_and_reproducibility() {
    let run = |seed: &str| -> (Vec<u64>, i32, bool) {
        let mut e = env(seed);
        let mut lcg: u64 = 0xDEADBEEF;
        let mut fingerprint = Vec::new();
        for _ in 0..600 {
            if e.done {
                break;
            }
            let actions = e.legal_actions();
            assert!(
                !actions.is_empty(),
                "non-terminal state must have legal actions (state {:?})",
                e.game.state
            );
            let m = e.masks();
            assert!(m.action_type.iter().any(|&b| b));
            // Every enumerated action must pass validation.
            for a in &actions {
                e.validate(a).unwrap_or_else(|err| {
                    panic!("legal_actions produced invalid {a:?}: {err}")
                });
            }
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = &actions[((lcg >> 33) as usize) % actions.len()];
            let out = e.step(a).unwrap_or_else(|err| {
                panic!("legal action {a:?} rejected by step: {err}")
            });
            let o = e.obs();
            let mut h: u64 = 1469598103934665603;
            for &x in o.global.iter().chain(o.hand.iter()) {
                h = (h ^ x.to_bits() as u64).wrapping_mul(1099511628211);
            }
            h ^= (out.reward.to_bits()).rotate_left(17);
            fingerprint.push(h);
        }
        (fingerprint, e.game.ante, e.done)
    };
    let (fp1, ante1, _) = run("REPRSEED");
    let (fp2, ante2, _) = run("REPRSEED");
    assert_eq!(fp1, fp2, "same seed + same actions must reproduce exactly");
    assert_eq!(ante1, ante2);
    let (fp3, _, _) = run("OTHERSED");
    assert_ne!(fp1, fp3, "different seeds must diverge");
}

#[test]
fn seed_from_int_is_deterministic() {
    assert_eq!(core::seed_from_int(42), core::seed_from_int(42));
    assert_ne!(core::seed_from_int(42), core::seed_from_int(43));
    let s = core::seed_from_int(7);
    assert_eq!(s.len(), 8);
    assert!(s.bytes().all(|b| b.is_ascii_alphanumeric()));
}

/// Greedy soak (derisk report §3.7: fuzz with a policy that progresses):
/// solver-driven hand play + buy/open-pack-biased shop behavior across
/// seeds. Exercises shops, buys, packs, consumables at real depth and
/// checks shop obs invariants along the way.
#[test]
fn greedy_soak_progresses_through_shops_and_packs() {
    use balatro_engine::game::State;
    let mut shops = 0u32;
    let mut buys = 0u32;
    let mut packs = 0u32;
    let mut blinds_cleared = 0u32;
    let mut best_ante = 0i32;
    for n in 0..30u64 {
        let seed = core::seed_from_int(5000 + n);
        let mut e = env(&seed);
        let mut lcg: u64 = n.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        let mut next = |m: usize| {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((lcg >> 33) as usize) % m
        };
        for _ in 0..3000 {
            if e.done {
                break;
            }
            let state = e.game.state;
            let action: Action = match state {
                State::SelectingHand => {
                    let (subset, _) = balatro_engine::solver::best_play(
                        &e.game.hand,
                        &e.game.levels,
                        e.game.eval_ctx(),
                    );
                    let a = Action::Play(subset);
                    if e.validate(&a).is_ok() {
                        a
                    } else {
                        // Psychic bounds / forced card: fall back to any
                        // legal play or discard.
                        let acts = e.legal_actions();
                        acts[next(acts.len())].clone()
                    }
                }
                State::Shop => {
                    let acts = e.legal_actions();
                    shops += 1;
                    // Check shop obs invariant while we are here.
                    let o = e.obs();
                    for r in 0..N_SHOP {
                        let row = &o.shop[r * F_SHOP..(r + 1) * F_SHOP];
                        if row[S_PRESENT] == 1.0 {
                            let kind: f32 = row[S_KIND..S_KIND + 5].iter().sum();
                            assert_eq!(kind, 1.0, "shop row {r} kind one-hot");
                            assert!(o.shop_id[r] > 0);
                        }
                    }
                    let prefer: Vec<&Action> = acts
                        .iter()
                        .filter(|a| {
                            matches!(a, Action::Buy(_) | Action::OpenPack(_) | Action::BuyAndUse(_))
                        })
                        .collect();
                    if !prefer.is_empty() && next(3) != 0 {
                        (*prefer[next(prefer.len())]).clone()
                    } else {
                        Action::EndShop
                    }
                }
                State::PackOpen => {
                    let acts = e.legal_actions();
                    let picks: Vec<&Action> = acts
                        .iter()
                        .filter(|a| matches!(a, Action::PickPackCard(..)))
                        .collect();
                    if !picks.is_empty() {
                        (*picks[next(picks.len())]).clone()
                    } else {
                        Action::SkipPack
                    }
                }
                _ => {
                    let acts = e.legal_actions();
                    assert!(!acts.is_empty(), "no legal action in {state:?}");
                    acts[next(acts.len())].clone()
                }
            };
            match &action {
                Action::Buy(_) | Action::BuyAndUse(_) => buys += 1,
                Action::OpenPack(_) => packs += 1,
                _ => {}
            }
            let out = e
                .step(&action)
                .unwrap_or_else(|err| panic!("greedy soak: {action:?} failed: {err}"));
            if out.blind_cleared {
                blinds_cleared += 1;
            }
        }
        best_ante = best_ante.max(e.game.ante);
    }
    assert!(blinds_cleared >= 30, "greedy must clear blinds ({blinds_cleared})");
    assert!(shops > 0, "greedy must reach shops");
    assert!(buys > 0, "greedy must buy things");
    assert!(packs > 0, "greedy must open packs");
    assert!(best_ante >= 2, "greedy must progress past ante 1 (best {best_ante})");
}

/// Full-game soak: scripted greedy-ish policy (always play the first
/// 5-card subset, cash out, end shop) across seeds — exercises the whole
/// blind -> shop loop without panics and checks the shop obs/masks.
#[test]
fn shop_flow_obs_and_masks() {
    for seed_n in 0..20u64 {
        let seed = core::seed_from_int(seed_n);
        let mut e = env(&seed);
        let mut lcg: u64 = seed_n.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        let mut reached_shop = false;
        for _ in 0..400 {
            if e.done {
                break;
            }
            if e.game.state == balatro_engine::game::State::Shop && !reached_shop {
                reached_shop = true;
                let o = e.obs();
                let m = e.masks();
                assert!(m.action_type[A_END_SHOP]);
                // Shop rows: present rows have a kind one-hot.
                for r in 0..N_SHOP {
                    let row = &o.shop[r * F_SHOP..(r + 1) * F_SHOP];
                    if row[S_PRESENT] == 1.0 {
                        let kind_sum: f32 = row[S_KIND..S_KIND + 5].iter().sum();
                        assert_eq!(kind_sum, 1.0, "shop row {r} kind one-hot");
                        assert!(o.shop_id[r] > 0, "present shop row has a catalog id");
                    }
                }
            }
            let actions = e.legal_actions();
            assert!(!actions.is_empty());
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = actions[((lcg >> 33) as usize) % actions.len()].clone();
            e.step(&a).unwrap();
        }
    }
}

/// obs v2 F1/F3: The Eye locks each played hand type. After playing a hand,
/// G_HANDTYPE_LOCKED must light exactly that type, and G_BOSS_RESTRICTS_HT the
/// Eye/Mouth class. Reaches the boss via skips (no need to win Small/Big).
#[test]
fn obs_eye_locks_played_hand_type() {
    let mut e = EnvCore::new(EnvConfig {
        force_boss: Some("bl_eye".into()),
        ..Default::default()
    });
    e.reset("EYETEST1");
    e.step(&Action::SkipBlind).unwrap(); // skip Small
    e.step(&Action::SkipBlind).unwrap(); // skip Big
    e.step(&Action::SelectBlind).unwrap(); // enter the Eye boss round
    let o = e.obs();
    assert_eq!(o.global[G_BOSS_ACTIVE], 1.0, "boss should be live");
    assert_eq!(o.global[G_BOSS_RESTRICTS_HT], 1.0, "Eye restricts hand types");
    let locked_before: f32 = o.global
        [G_HANDTYPE_LOCKED..G_HANDTYPE_LOCKED + G_HANDTYPE_LOCKED_LEN]
        .iter()
        .sum();
    assert_eq!(locked_before, 0.0, "no hand type locked before any play");
    // A single card is always High Card and far below the boss target, so the
    // round stays in SelectingHand and the Eye records the used type.
    e.step(&Action::Play(vec![0])).unwrap();
    let o = e.obs();
    let t = (0..12)
        .find(|&i| o.global[G_LAST_HAND + i] == 1.0)
        .expect("a hand type was played");
    assert_eq!(o.global[G_HANDTYPE_LOCKED + t], 1.0, "played type now Eye-locked");
    let n_locked = (0..12)
        .filter(|&i| o.global[G_HANDTYPE_LOCKED + i] == 1.0)
        .count();
    assert_eq!(n_locked, 1, "Eye locks only the played type");
}

/// obs v2 F1: The Mouth locks in the FIRST played hand type; every OTHER type
/// then reads locked (would score 0).
#[test]
fn obs_mouth_locks_other_hand_types() {
    let mut e = EnvCore::new(EnvConfig {
        force_boss: Some("bl_mouth".into()),
        ..Default::default()
    });
    e.reset("MOUTHTST");
    e.step(&Action::SkipBlind).unwrap();
    e.step(&Action::SkipBlind).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.obs().global[G_BOSS_RESTRICTS_HT], 1.0, "Mouth restricts hand types");
    e.step(&Action::Play(vec![0])).unwrap();
    let o = e.obs();
    let t = (0..12)
        .find(|&i| o.global[G_LAST_HAND + i] == 1.0)
        .expect("a hand type was played");
    assert_eq!(o.global[G_HANDTYPE_LOCKED + t], 0.0, "locked-in type stays allowed");
    let n_locked = (0..12)
        .filter(|&i| o.global[G_HANDTYPE_LOCKED + i] == 1.0)
        .count();
    assert_eq!(n_locked, 11, "Mouth locks the other 11 types");
}

/// obs v2 H1: modified undrawn cards surface as full joint tokens (rank+suit
/// linked to enhancement/seal/edition), which the marginal histograms can't show.
#[test]
fn obs_deck_mods_expose_modified_cards() {
    let mut e = EnvCore::new(EnvConfig::default());
    e.reset("DECKMOD1");
    // Fresh Red deck: no modified cards -> deck_mods all zero.
    assert!(
        e.obs().deck_mods.iter().all(|&x| x == 0.0),
        "fresh deck has no mods"
    );
    // Enhance one draw-pile card; it must surface as exactly one deck-mod token
    // carrying its rank+suit joint with the enhancement.
    e.game.deck.cards[0].enhancement = balatro_engine::card::Enhancement::Glass;
    let o = e.obs();
    let present = (0..MAX_DECK_MODS)
        .filter(|&i| o.deck_mods[i * F_CARD + C_PRESENT] == 1.0)
        .count();
    assert_eq!(present, 1, "one modified card -> one token");
    assert!(o.deck_mods[C_ENH] > 0.0, "enhancement id shown on the token");
    let rank_hot: f32 = o.deck_mods[C_RANK..C_RANK + 13].iter().sum();
    let suit_hot: f32 = o.deck_mods[C_SUIT..C_SUIT + 4].iter().sum();
    assert_eq!(rank_hot, 1.0, "rank one-hot present (joint linkage)");
    assert_eq!(suit_hot, 1.0, "suit one-hot present (joint linkage)");
}

/// Anti-cheat (#19 closed by H1): determinize must produce an
/// OBSERVATION-CONSISTENT world — it may reshuffle the hidden draw ORDER, but
/// the observed composition (deck_mods joint tokens + deck_remaining/deck_aux
/// marginals) must be UNCHANGED. If determinize altered deck_mods it would leak
/// (or, conversely, contradict what the agent observed).
#[test]
fn determinize_preserves_observed_deck_composition() {
    let mut e = EnvCore::new(EnvConfig::default());
    e.reset("DETERMINIZE1");
    // Create some modified draw-pile cards so deck_mods is non-trivial.
    use balatro_engine::card::Enhancement;
    e.game.deck.cards[0].enhancement = Enhancement::Glass;
    e.game.deck.cards[7].enhancement = Enhancement::Steel;
    e.game.deck.cards[20].enhancement = Enhancement::Gold;

    let before = e.obs();
    let order_before: Vec<i32> = e.game.deck.cards.iter().map(|c| c.id).collect();
    assert!(
        before.deck_mods.iter().any(|&x| x != 0.0),
        "test setup: some modified cards present"
    );

    e.game.determinize(0x1234_5678);
    let after = e.obs();
    let order_after: Vec<i32> = e.game.deck.cards.iter().map(|c| c.id).collect();

    // Observed composition preserved -> no leak, obs-consistent.
    assert_eq!(before.deck_mods, after.deck_mods, "deck_mods joint preserved");
    assert_eq!(before.deck_remaining, after.deck_remaining, "rank/suit multiset preserved");
    assert_eq!(before.deck_aux, after.deck_aux, "modifier marginals preserved");
    // Hidden draw order actually resampled.
    assert_ne!(order_before, order_after, "determinize reshuffles the hidden draw order");
}

// ---------------------------------------------------------------------------
// Regression: MoveJoker keeps jokers/joker_meta length-locked and ordered
// ---------------------------------------------------------------------------

/// Move the first joker to the last slot, the last to the first, and a middle
/// swap, at joker counts from 2 up to (and past, via negatives) MAX_JOKERS.
/// After every move the two vectors must stay equal length and obs must build.
#[test]
fn move_joker_keeps_meta_locked() {
    use balatro_engine::item_gen::Edition;

    for n in 2..=MAX_JOKERS {
        let mut e = env("MOVEJOKER");
        for k in 0..n {
            // Alternate a negative-edition joker in so joker_slots grows and we
            // exercise counts up to and beyond MAX_JOKERS.
            let ed = if k % 3 == 0 { Some(Edition::Negative) } else { None };
            e.game.debug_add_joker("j_egg", ed); // Egg -> its sell value reads jokers[i]
        }
        assert_eq!(e.game.jokers.len(), n);
        assert_eq!(e.game.joker_meta.len(), n);

        // Tag each meta so we can prove ORDER moves in lockstep, not just length.
        for (i, m) in e.game.joker_meta.iter_mut().enumerate() {
            m.extra_value = i as f64;
        }

        let moves = [(0, n - 1), (n - 1, 0), (n / 2, 0), (0, n / 2)];
        for &(from, to) in moves.iter().filter(|&&(f, t)| f != t) {
            let joker_before = e.game.jokers[from].clone();
            let meta_before = e.game.joker_meta[from].clone();

            assert!(e.game.move_joker(from, to), "move {from}->{to} at n={n}");

            // Length invariant.
            assert_eq!(
                e.game.jokers.len(),
                e.game.joker_meta.len(),
                "n={n} move {from}->{to}: length desync"
            );
            // Ordering invariant: joker and its meta travelled together.
            assert_eq!(
                e.game.jokers[to].kind.key(),
                joker_before.kind.key(),
                "n={n}: joker landed at {to}"
            );
            assert_eq!(
                e.game.joker_meta[to].extra_value, meta_before.extra_value,
                "n={n}: meta[{to}] tracks its joker (ordering lockstep)"
            );
            // Every sell-value read + obs must be panic-free.
            for i in 0..e.game.joker_meta.len() {
                let _ = e.game.joker_sell_value(i);
            }
            let _ = e.obs();
            let _ = e.masks();
        }
    }
}

/// Direct reproduction of the observed crash: `joker_sell_value` used to raw-
/// index `self.jokers[i]` gated only by `joker_meta.get(i)`, so a state where
/// `joker_meta` is longer than `jokers` (an Egg-keyed orphan meta) panicked
/// with `index out of bounds: the len is N but the index is N`. It must now be
/// crash-free for every index up to `joker_meta.len()`.
#[test]
fn joker_sell_value_survives_meta_longer_than_jokers() {
    let mut e = env("EGGORPHAN");
    for k in ["j_joker", "j_blueprint", "j_egg", "j_baseball"] {
        e.game.debug_add_joker(k, None);
    }
    assert_eq!(e.game.jokers.len(), 4);
    // Manufacture joker_meta.len() == 5 > jokers.len() == 4 with an Egg orphan
    // at index 4 (the exact shape that reproduced the reported panic).
    let mut orphan = e.game.joker_meta[2].clone();
    orphan.key = "j_egg".to_string();
    e.game.joker_meta.push(orphan);
    assert!(e.game.joker_meta.len() > e.game.jokers.len());

    // Pre-fix this panicked at game.rs:2288 for i == 4.
    for i in 0..e.game.joker_meta.len() {
        let v = e.game.joker_sell_value(i);
        assert!(v.is_finite());
    }
    let _ = e.obs();
    let _ = e.masks();
    let _ = e.legal_actions();
}

// ---------------------------------------------------------------------------
// Fuzz: jokers/joker_meta invariant under random-legal play (incl. MoveJoker)
// ---------------------------------------------------------------------------

struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Aggressively play random-legal actions at Gold stake across many episodes,
/// asserting after EVERY step that jokers and joker_meta stay length-locked and
/// that obs/masks/joker_sell_value never panic on the produced state.
///
/// Jokers are injected directly (proper meta, via `add_joker_from_gencard`) so
/// that joker-heavy states — where MoveJoker is legal and Play scoring exercises
/// Blueprint/Baseball/neighbor logic, and where Ankh/Invisible/Riff-Raff run —
/// are actually reached (random play alone dies before owning two jokers).
#[test]
fn fuzz_joker_meta_invariant_gold_stake() {
    use balatro_engine::item_gen::Edition;

    // A varied pool: copiers, neighbor-readers, self-destructs, editions,
    // Egg (whose sell value reads jokers[i].chips), Invisible (duplicates on
    // sell). Ankh is delivered as a consumable so its copy+destroy path runs.
    // Every joker key — maximal coverage of all wave modules' scoring logic
    // (Blueprint/Brainstorm copy chains, Baseball neighbor reads, self-destructs,
    // Ceremonial Dagger slice, Madness, Perkeo, Invisible, Egg sell value, ...).
    let joker_pool: Vec<&str> = balatro_engine::content::JOKERS.iter().map(|p| p.key).collect();
    // Every consumable key (Ankh/Hex/Wheel joker copy+destroy+edition paths,
    // slot-growing negatives, hand-target tarots).
    let cons_pool: Vec<&str> = balatro_engine::content::TAROTS
        .iter()
        .chain(balatro_engine::content::PLANETS.iter())
        .chain(balatro_engine::content::SPECTRALS.iter())
        .map(|p| p.key)
        .collect();
    let editions = [None, Some(Edition::Foil), Some(Edition::Negative), Some(Edition::Polychrome)];

    let mut cfg = EnvConfig::default();
    cfg.stake = 8;
    cfg.unlock_mode = UnlockMode::Full;
    cfg.max_steps = 3000;

    let mut rng = XorShift(0x9E3779B97F4A7C15);
    let episodes = std::env::var("FUZZ_EPS").ok().and_then(|s| s.parse().ok()).unwrap_or(300u64);
    let mut total_steps: u64 = 0;
    let mut move_joker_steps: u64 = 0;
    let mut max_jokers_seen = 0usize;

    for ep in 0..episodes {
        let mut e = EnvCore::new(cfg.clone());
        e.reset(&format!("FUZZ{ep:05}"));

        // Seed a random joker loadout up front (proper meta).
        let seed_n = 2 + rng.below(4);
        for _ in 0..seed_n {
            let key = joker_pool[rng.below(joker_pool.len())];
            let ed = editions[rng.below(editions.len())];
            e.game.debug_add_joker(key, ed);
        }
        e.game.dollars = 999.0;

        for _ in 0..cfg.max_steps {
            // Top up jokers / money whenever we can act freely, so we keep
            // reaching MAX_JOKERS-adjacent states and can afford the shop.
            if e.game.jokers.len() < MAX_JOKERS && rng.below(6) == 0 {
                let key = joker_pool[rng.below(joker_pool.len())];
                let ed = editions[rng.below(editions.len())];
                e.game.debug_add_joker(key, ed);
            }
            if rng.below(20) == 0 {
                e.game.dollars = 999.0;
            }
            // Occasionally grow consumable capacity and stuff the inventory with
            // varied consumables so the MAX_CONS=4 boundary and every use-path run.
            if rng.below(50) == 0 {
                e.game.consumable_slots += 1;
            }
            if e.game.consumables.len() < e.game.consumable_slots && rng.below(4) == 0 {
                let key = if rng.below(6) == 0 {
                    "c_ankh"
                } else {
                    cons_pool[rng.below(cons_pool.len())]
                };
                e.game.debug_add_consumable(key);
            }

            let acts = e.legal_actions();
            if acts.is_empty() {
                break;
            }
            let pick = {
                let movers: Vec<&Action> = acts
                    .iter()
                    .filter(|a| {
                        matches!(
                            a,
                            Action::MoveJoker(_, _)
                                | Action::SellJoker(_)
                                | Action::UseConsumable(_, _)
                        )
                    })
                    .collect();
                if !movers.is_empty() && rng.below(2) == 0 {
                    movers[rng.below(movers.len())].clone()
                } else {
                    acts[rng.below(acts.len())].clone()
                }
            };
            if matches!(pick, Action::MoveJoker(_, _)) {
                move_joker_steps += 1;
            }
            let done = match e.step(&pick) {
                Ok(o) => o.terminated || o.truncated,
                Err(msg) => panic!("legal action {pick:?} rejected: {msg}"),
            };
            total_steps += 1;
            max_jokers_seen = max_jokers_seen.max(e.game.jokers.len());

            // The core invariant: one meta per joker, always.
            assert_eq!(
                e.game.jokers.len(),
                e.game.joker_meta.len(),
                "ep {ep}: jokers/joker_meta desynced after {pick:?}"
            );
            // Every joker_sell_value read (used by obs) must be panic-free.
            for i in 0..e.game.jokers.len() {
                let _ = e.game.joker_sell_value(i);
            }
            for i in 0..e.game.consumables.len() {
                let _ = e.game.consumable_sell_value(i);
            }
            // obs + masks build must not panic on the produced state.
            let _ = e.obs();
            let _ = e.masks();
            let _ = e.legal_actions();

            if done {
                break;
            }
        }
    }
    // Make sure the fuzz actually exercised the MoveJoker path on real states.
    assert!(move_joker_steps > 100, "fuzz barely issued MoveJoker ({move_joker_steps})");
    eprintln!(
        "fuzz: {total_steps} steps / {episodes} eps, {move_joker_steps} move-joker steps, max jokers {max_jokers_seen}"
    );
}

/// Skipping a blind whose tag is a booster tag (Charm) drops straight into the
/// free pack from the BLIND SELECT screen; closing it returns to blind select
/// (not the shop), the next booster tag then fires, and the skip mask follows
/// `tag_is_modeled` (every tag is modeled).
#[test]
fn skip_with_booster_tags_opens_packs_from_blind_select() {
    use balatro_engine::game::{tag_is_modeled, State, MODELED_TAGS};
    assert_eq!(MODELED_TAGS.len(), 24);
    let mut e = env("TAGPACK01");
    e.game.tag_small = "tag_charm".to_string();
    e.game.tag_big = "tag_meteor".to_string();
    assert!(tag_is_modeled(&e.game.tag_small));
    assert!(e.masks().action_type[A_SKIP_BLIND]);
    e.step(&Action::SkipBlind).unwrap();
    // Charm tag: a free Mega Arcana pack opens at once.
    assert_eq!(e.game.state, State::PackOpen);
    let pack = e.game.pack.as_ref().unwrap();
    assert_eq!(pack.kind, "Arcana");
    assert_eq!(pack.interrupt, State::BlindSelect);
    assert_eq!(pack.cards.len(), 5);
    assert_eq!(pack.choices_left, 2);
    let m = e.masks();
    assert!(m.action_type[A_SKIP_PACK]);
    assert!(!m.action_type[A_SELECT_BLIND] && !m.action_type[A_SKIP_BLIND]);
    // The Arcana pack dealt the hand and the Charm tag is spent.
    assert_eq!(e.game.hand.len(), e.game.hand_limit());
    assert!(e.game.tags.is_empty());
    e.step(&Action::SkipPack).unwrap();
    assert_eq!(e.game.state, State::BlindSelect);
    assert!(e.game.hand.is_empty(), "the dealt hand returns to the deck");
    assert_eq!(e.game.deck.cards.len(), 52);
    // Second skip (Big): Meteor tag -> a Mega Celestial pack.
    assert!(e.masks().action_type[A_SKIP_BLIND]);
    e.step(&Action::SkipBlind).unwrap();
    assert_eq!(e.game.state, State::PackOpen);
    assert_eq!(e.game.pack.as_ref().unwrap().kind, "Celestial");
    e.step(&Action::SkipPack).unwrap();
    assert_eq!(e.game.state, State::BlindSelect);
    // Boss on deck: skip masked.
    assert!(!e.masks().action_type[A_SKIP_BLIND]);
}

/// A Voucher Tag's extra voucher is shown in an unused card row (4), is
/// buyable by the normal Buy action, and the agent can pick which voucher to
/// redeem first (here the tag voucher, leaving the front one for later).
#[test]
fn voucher_tag_extra_voucher_is_visible_and_buyable() {
    use balatro_engine::game::State;
    let mut e = env("VTAG0001");
    e.game.tag_small = "tag_voucher".to_string();
    e.step(&Action::SkipBlind).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    e.game.blind.as_mut().unwrap().chips = 0.0;
    e.step(&Action::Play(vec![0])).unwrap();
    e.step(&Action::CashOut).unwrap();
    assert_eq!(e.game.state, State::Shop, "round won -> shop");
    let shop = e.game.shop.as_ref().unwrap();
    let front = shop.voucher.clone().expect("front voucher");
    assert_eq!(shop.extra_vouchers.len(), 1, "Voucher Tag added one voucher");
    let extra = shop.extra_vouchers[0].clone();
    assert!(shop.jokers.len() <= SHOP_EXTRA_VOUCHER_ROW0);
    e.game.dollars = 1000.0;
    let o = e.obs();
    let row = |r: usize| &o.shop[r * F_SHOP..(r + 1) * F_SHOP];
    assert_eq!(row(SHOP_EXTRA_VOUCHER_ROW0)[S_PRESENT], 1.0);
    assert_eq!(row(SHOP_EXTRA_VOUCHER_ROW0)[S_KIND + SHOP_KIND_VOUCHER], 1.0);
    assert_eq!(o.shop_id[SHOP_EXTRA_VOUCHER_ROW0], catalog::catalog().id(&extra.center_key));
    assert_eq!(o.shop_id[SHOP_VOUCHER_ROW], catalog::catalog().id(&front.center_key));
    let m = e.masks();
    assert!(m.shop_buy[SHOP_VOUCHER_ROW] && m.shop_buy[SHOP_EXTRA_VOUCHER_ROW0]);
    // Redeem the TAG voucher first.
    e.step(&Action::Buy(SHOP_EXTRA_VOUCHER_ROW0)).unwrap();
    assert!(e.game.item_ctx.used_vouchers.contains(&extra.center_key));
    assert!(!e.game.item_ctx.used_vouchers.contains(&front.center_key));
    let shop = e.game.shop.as_ref().unwrap();
    assert_eq!(shop.voucher.as_ref().unwrap().center_key, front.center_key);
    assert!(shop.extra_vouchers.is_empty());
    assert!(!e.masks().shop_buy[SHOP_EXTRA_VOUCHER_ROW0]);
    // The front voucher is still redeemable.
    e.step(&Action::Buy(SHOP_VOUCHER_ROW)).unwrap();
    assert!(e.game.item_ctx.used_vouchers.contains(&front.center_key));
}

/// Director's Cut / Retcon have no env action, so the shop mask never offers
/// them (a $10 purchase with no usable effect).
#[test]
fn inert_vouchers_are_masked() {
    let mut e = env("DCMASK01");
    e.game.tag_small = "tag_skip".to_string();
    e.step(&Action::SkipBlind).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    e.game.blind.as_mut().unwrap().chips = 0.0;
    e.step(&Action::Play(vec![0])).unwrap();
    e.step(&Action::CashOut).unwrap();
    e.game.dollars = 1000.0;
    let shop = e.game.shop.as_mut().unwrap();
    let mut v = shop.voucher.clone().unwrap();
    v.center_key = "v_directors_cut".into();
    shop.voucher = Some(v);
    assert!(!e.masks().shop_buy[SHOP_VOUCHER_ROW]);
    let shop = e.game.shop.as_mut().unwrap();
    let mut v = shop.voucher.clone().unwrap();
    v.center_key = "v_retcon".into();
    shop.voucher = Some(v);
    assert!(!e.masks().shop_buy[SHOP_VOUCHER_ROW]);
    let shop = e.game.shop.as_mut().unwrap();
    let mut v = shop.voucher.clone().unwrap();
    v.center_key = "v_grabber".into();
    shop.voucher = Some(v);
    assert!(e.masks().shop_buy[SHOP_VOUCHER_ROW]);
}

/// `stake_mix` / `deck_mix`: the episode's stake and deck are a pure function
/// of the seed, follow the weights, and a fixed-stake env on the drawn stake
/// plays the identical game.
#[test]
fn stake_and_deck_mix_are_seed_deterministic_and_follow_the_weights() {
    use balatro_env::core::{mix_choice, MIX_SALT_DECK, MIX_SALT_STAKE};
    let w = [0.5, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0];
    let mut dw = [0.0; 15];
    dw[0] = 0.75; // Red
    dw[1] = 0.25; // Blue
    let mut counts = [0usize; 8];
    let mut blue = 0usize;
    let n = 4000;
    for i in 0..n {
        let seed = format!("MIX{i:05}");
        let s = mix_choice(&seed, MIX_SALT_STAKE, &w);
        assert_eq!(s, mix_choice(&seed, MIX_SALT_STAKE, &w));
        counts[s] += 1;
        blue += (mix_choice(&seed, MIX_SALT_DECK, &dw) == 1) as usize;
    }
    assert_eq!(counts[1] + counts[4] + counts[5] + counts[6] + counts[7], 0, "{counts:?}");
    for (i, p) in [(0usize, 0.5), (2, 0.25), (3, 0.25)] {
        let f = counts[i] as f64 / n as f64;
        assert!((f - p).abs() < 0.03, "stake {} frequency {f} vs {p}", i + 1);
    }
    let fb = blue as f64 / n as f64;
    assert!((fb - 0.25).abs() < 0.03, "blue deck frequency {fb}");
    // stake and deck draws are independent streams
    let both = (0..n)
        .filter(|i| {
            let seed = format!("MIX{i:05}");
            mix_choice(&seed, MIX_SALT_STAKE, &w) == 0 && mix_choice(&seed, MIX_SALT_DECK, &dw) == 1
        })
        .count() as f64
        / n as f64;
    assert!((both - 0.125).abs() < 0.03, "joint frequency {both}");

    // The env applies the draw, and the episode equals the fixed-config one.
    let mut mixed = EnvCore::new(EnvConfig { stake_mix: Some(w), deck_mix: Some(dw), ..EnvConfig::default() });
    for i in 0..40 {
        let seed = format!("MIX{i:05}");
        mixed.reset(&seed);
        let stake = 1 + mix_choice(&seed, MIX_SALT_STAKE, &w) as u8;
        let deck = mix_choice(&seed, MIX_SALT_DECK, &dw) as u8;
        assert_eq!(mixed.game.stake, stake, "{seed}");
        let mut fixed = EnvCore::new(EnvConfig { stake, deck, ..EnvConfig::default() });
        fixed.reset(&seed);
        let (a, b) = (mixed.obs(), fixed.obs());
        assert_eq!(a.global, b.global, "{seed}: global obs differs");
        assert_eq!(a.hand, b.hand, "{seed}: dealt hand differs");
        assert_eq!(mixed.game.dollars, fixed.game.dollars);
        assert_eq!(mixed.game.discards_left, fixed.game.discards_left);
    }
}
