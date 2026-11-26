//! Env revision 5, env layer (the engine parity is in `rev5_parity.rs`): unlock sampling, the
//! boss-reroll action, the next boss and tags in the post-boss shop, the new information
//! columns and the Psychic / Aura masks, and that revisions 3 and 4 are untouched.

use balatro_engine::game::{BlindState, State};
use balatro_env::catalog;
use balatro_env::core::{
    select_unlock_groups, select_unlocks, seed_from_int, Action, EnvConfig, EnvCore, UnlockMode,
};
use balatro_env::spec::*;

fn cfg(v: u8) -> EnvConfig {
    EnvConfig::default().with_obs_version(v)
}

fn env(v: u8, mode: UnlockMode, seed: &str) -> EnvCore {
    let mut c = cfg(v);
    c.unlock_mode = mode;
    let mut e = EnvCore::new(c);
    e.reset(seed);
    e
}

// ---------------------------------------------------------------------------
// (a) (b) unlock sampling
// ---------------------------------------------------------------------------

#[test]
fn unlock_groups_keep_the_joker_bits_of_every_seed() {
    let (mut fresh, mut full, mut mid) = (0, 0, 0);
    for n in 0..3000u64 {
        let seed = seed_from_int(n);
        let one = select_unlocks(&seed, UnlockMode::Random, 0.25, 0.25, N_UNLOCKABLE);
        let groups = select_unlock_groups(
            &seed,
            UnlockMode::Random,
            0.25,
            0.25,
            &[N_UNLOCKABLE, N_UNLOCKABLE_VOUCHERS, N_DISCOVERABLE_TAGS],
        );
        assert_eq!(groups[0], one, "joker bits changed for {seed}");
        assert_eq!(groups[1].len(), N_UNLOCKABLE_VOUCHERS);
        assert_eq!(groups[2].len(), N_DISCOVERABLE_TAGS);
        // the branch is shared: a fresh profile has nothing unlocked anywhere, a full one everything
        let counts: Vec<usize> = groups.iter().map(|g| g.iter().filter(|&&b| b).count()).collect();
        if counts.iter().all(|&c| c == 0) && one.iter().all(|&b| !b) {
            fresh += 1;
        } else if groups.iter().all(|g| g.iter().all(|&b| b)) {
            full += 1;
        } else {
            mid += 1;
        }
    }
    // 25% fresh / 25% full / 50% middle (the middle can also land on all-false by chance, rarely)
    assert!((650..900).contains(&fresh), "fresh branch {fresh}/3000");
    assert!((650..900).contains(&full), "full branch {full}/3000");
    assert!((1400..1700).contains(&mid), "middle branch {mid}/3000");
    // fixed modes
    for (mode, want) in [(UnlockMode::Fresh, false), (UnlockMode::Full, true)] {
        let g = select_unlock_groups("ABCD1234", mode, 0.25, 0.25, &[45, 16, 5]);
        assert!(g.iter().flatten().all(|&b| b == want));
    }
}

#[test]
fn revision_5_hands_the_profile_to_the_engine() {
    let vk = catalog::unlockable_voucher_keys();
    assert_eq!(vk.len(), N_UNLOCKABLE_VOUCHERS);
    assert!(vk.contains(&"v_antimatter") && vk.contains(&"v_retcon"));
    let tc = catalog::discoverable_tag_centers();
    assert_eq!(tc.len(), N_DISCOVERABLE_TAGS);

    // Full: every tier-2 voucher unlocked, every gated tag's center discovered
    let e = env(5, UnlockMode::Full, "FULL0001");
    assert!(e.voucher_unlock_bits.iter().all(|&b| b) && e.tag_discovered_bits.iter().all(|&b| b));
    for k in vk {
        assert!(e.game.item_ctx.unlocked_extra.contains(*k), "{k}");
    }
    for k in &tc {
        assert!(e.game.item_ctx.discovered.contains(*k), "{k}");
    }
    let o = e.obs();
    assert!(o.g_r5[R5_VOUCHER_UNLOCK..R5_VOUCHER_UNLOCK + N_UNLOCKABLE_VOUCHERS].iter().all(|&x| x == 1.0));
    assert!(o.g_r5[R5_TAG_DISCOVERED..R5_TAG_DISCOVERED + N_DISCOVERABLE_TAGS].iter().all(|&x| x == 1.0));
    assert_eq!(e.unlocked_voucher_keys().len(), 16);

    // Fresh: none
    let e = env(5, UnlockMode::Fresh, "FRESH001");
    assert!(e.game.item_ctx.unlocked_extra.is_empty() && e.game.item_ctx.discovered.is_empty());
    assert!(e.obs().g_r5[..R5_OWN_DIRECTORS].iter().all(|&x| x == 0.0));

    // Random: the engine's sets are exactly the reported bits
    let mut saw_partial = false;
    for n in 0..200u64 {
        let e = env(5, UnlockMode::Random, &seed_from_int(n));
        let want_v = e.unlocked_voucher_keys();
        let got_v: usize = vk.iter().filter(|k| e.game.item_ctx.unlocked_extra.contains(**k)).count();
        assert_eq!(want_v.len(), got_v, "seed {n}");
        let want_t = e.discovered_tag_centers();
        let got_t: usize = tc.iter().filter(|k| e.game.item_ctx.discovered.contains(**k)).count();
        assert_eq!(want_t.len(), got_t, "seed {n}");
        let o = e.obs();
        let bits: usize = o.g_r5[R5_VOUCHER_UNLOCK..R5_VOUCHER_UNLOCK + N_UNLOCKABLE_VOUCHERS].iter().filter(|&&x| x == 1.0).count();
        assert_eq!(bits, got_v);
        saw_partial |= got_v > 0 && got_v < 16;
    }
    assert!(saw_partial);

    // Below revision 5 nothing about the profile changes: the engine gets the joker unlocks alone.
    for v in [3u8, 4] {
        let e = env(v, UnlockMode::Full, "FULL0001");
        for k in vk {
            assert!(!e.game.item_ctx.unlocked_extra.contains(*k), "rev {v}: {k} unlocked");
        }
        assert!(e.game.item_ctx.discovered.is_empty());
        assert!(e.voucher_unlock_bits.iter().all(|&b| !b));
        assert!(e.obs().g_r5.iter().all(|&x| x == 0.0), "rev {v}: g_r5 not zero");
        assert!(e.obs().tok_r5.iter().all(|&x| x == 0.0));
    }
}

// ---------------------------------------------------------------------------
// (c) boss reroll
// ---------------------------------------------------------------------------

fn at_blind_select(v: u8, seed: &str) -> EnvCore {
    env(v, UnlockMode::Fresh, seed)
}

#[test]
fn the_boss_reroll_action_is_legal_exactly_when_the_button_is() {
    for v in [3u8, 4, 5] {
        let mut e = at_blind_select(v, "REROLL01");
        assert_eq!(e.game.state, State::BlindSelect);
        // no voucher: no button at any revision
        assert!(!e.masks().action_type[A_REROLL_BOSS]);
        e.game.debug_give_voucher("v_directors_cut");
        e.game.dollars = 9.0;
        assert!(!e.masks().action_type[A_REROLL_BOSS], "rev {v}: $9 cannot pay $10");
        e.game.dollars = 10.0;
        let on = e.masks().action_type[A_REROLL_BOSS];
        assert_eq!(on, v >= 5, "rev {v}: legal with the voucher and $10");
        assert_eq!(e.legal_actions().contains(&Action::RerollBoss), v >= 5);
        if v < 5 {
            assert!(e.step(&Action::RerollBoss).is_err(), "rev {v}: reroll_boss must be rejected");
            continue;
        }
        let boss0 = e.game.boss.clone();
        let mut twin = e.game.clone();
        let out = e.step(&Action::RerollBoss).expect("reroll_boss");
        assert_eq!(out.reward, 0.0);
        assert!(twin.reroll_boss());
        assert_eq!(e.game.boss, twin.boss, "the env step is the engine's reroll");
        assert_eq!(e.game.dollars, 0.0);
        assert!(e.game.boss_rerolled);
        assert_ne!(e.game.boss, boss0, "the new boss differs from the one drawn at its first use");
        // Director's Cut: once per ante, even with money
        e.game.dollars = 100.0;
        assert!(!e.masks().action_type[A_REROLL_BOSS]);
        // Retcon: unlimited
        e.game.debug_give_voucher("v_retcon");
        assert!(e.masks().action_type[A_REROLL_BOSS]);
        for _ in 0..3 {
            e.game.dollars = 25.0;
            assert!(e.masks().action_type[A_REROLL_BOSS]);
            e.step(&Action::RerollBoss).unwrap();
        }
        // only on the blind-select screen
        e.step(&Action::SelectBlind).unwrap();
        assert!(!e.masks().action_type[A_REROLL_BOSS]);
        let o = e.obs();
        assert_eq!(o.g_r5[R5_OWN_DIRECTORS], 1.0);
        assert_eq!(o.g_r5[R5_OWN_RETCON], 1.0);
        assert_eq!(o.g_r5[R5_BOSS_REROLLED], 1.0);
        assert_eq!(o.g_r5[R5_BOSS_REROLL_AVAIL], 1.0);
    }
}

#[test]
fn both_boss_reroll_vouchers_are_buyable_only_at_revision_5() {
    for v in [4u8, 5] {
        for key in ["v_directors_cut", "v_retcon"] {
            let mut e = at_blind_select(v, "BUYDC001");
            e.game.dollars = 200.0;
            e.step(&Action::SelectBlind).unwrap();
            e.game.blind.as_mut().unwrap().chips = 0.0;
            e.step(&Action::Play(vec![0, 1, 2, 3, 4])).unwrap();
            e.step(&Action::CashOut).unwrap();
            // put the voucher on offer
            let mut shop = e.game.shop.take().unwrap();
            let mut gc = shop.voucher.clone().unwrap();
            gc.center_key = key.to_string();
            gc.cost = 10;
            shop.voucher = Some(gc);
            e.game.shop = Some(shop);
            assert_eq!(e.masks().shop_buy[SHOP_VOUCHER_ROW], v >= 5, "rev {v} {key}");
        }
    }
}

#[test]
fn a_boss_reroll_does_not_touch_older_revisions_bit_for_bit() {
    // The same scripted game at revision 4 and 5 (nothing that differs is used): the observation
    // arrays that exist since revision 4 are identical.
    let run = |v: u8| -> Vec<Vec<u32>> {
        let mut e = env(v, UnlockMode::Fresh, "SAMEAS04");
        let mut trace = Vec::new();
        for _ in 0..40 {
            if e.done {
                break;
            }
            let o = e.obs();
            let mut w: Vec<u32> = Vec::new();
            for a in [&o.hand, &o.jokers, &o.shop, &o.global, &o.sub_play, &o.g_pv, &o.shop_x, &o.g_x, &o.deck_remaining] {
                w.extend(a.iter().map(|x| x.to_bits()));
            }
            trace.push(w);
            let a = e.legal_actions().into_iter().find(|a| !matches!(a, Action::RerollBoss)).unwrap();
            let a = match e.game.state {
                State::BlindSelect => Action::SelectBlind,
                State::RoundEval => Action::CashOut,
                State::Shop => Action::EndShop,
                _ => a,
            };
            e.step(&a).unwrap();
        }
        trace
    };
    let (a, b) = (run(4), run(5));
    assert_eq!(a.len(), b.len());
    // revision 5 differs in the post-boss shop only (nothing reached here: ante 1 plays)
    assert!(a == b, "revision 5 changed an observation of an ante-1 game");
}

// ---------------------------------------------------------------------------
// (d) the post-boss shop
// ---------------------------------------------------------------------------

fn play_to_post_boss_shop(e: &mut EnvCore) {
    for _ in 0..3 {
        e.step(&Action::SelectBlind).unwrap();
        e.game.blind.as_mut().unwrap().chips = 0.0;
        e.step(&Action::Play(vec![0, 1, 2, 3, 4])).unwrap();
        e.step(&Action::CashOut).unwrap();
        if e.game.blind_states.iter().all(|s| *s == BlindState::Upcoming) {
            return;
        }
        e.step(&Action::EndShop).unwrap();
    }
    panic!("never reached the post-boss shop");
}

#[test]
fn the_post_boss_shop_shows_the_next_boss_and_tags_at_revision_5_only() {
    for seed_n in 0..12u64 {
        let seed = seed_from_int(500 + seed_n);
        let mut e4 = env(4, UnlockMode::Fresh, &seed);
        let mut e5 = env(5, UnlockMode::Fresh, &seed);
        play_to_post_boss_shop(&mut e4);
        play_to_post_boss_shop(&mut e5);
        assert_eq!(e4.game.boss, e5.game.boss, "the two revisions play the same game");
        let (o4, o5) = (e4.obs(), e5.obs());
        // revision 4: hidden
        assert_eq!(o4.global_ids[GID_BOSS], 0);
        assert!(o4.global[G_TAG_SMALL..G_TAG_SMALL + 24].iter().all(|&x| x == 0.0));
        assert_eq!(o4.g_pv[PV_BOSS_KNOWN], 0.0);
        // revision 5: the boss the game has drawn and both offered tags
        let boss_id = balatro_env::catalog::blind_id(&e5.game.boss);
        assert_eq!(o5.global_ids[GID_BOSS], boss_id, "next boss id");
        let ts = balatro_env::catalog::tag_index(&e5.game.tag_small).unwrap();
        let tb = balatro_env::catalog::tag_index(&e5.game.tag_big).unwrap();
        assert_eq!(o5.global[G_TAG_SMALL + ts], 1.0);
        assert_eq!(o5.global[G_TAG_BIG + tb], 1.0);
        assert_eq!(o5.g_pv[PV_BOSS_KNOWN], 1.0);
        // the requirement of that boss
        let mult = balatro_engine::content::BLINDS.iter().find(|b| b.key == e5.game.boss).unwrap().mult;
        let want = balatro_engine::game::get_blind_amount(e5.game.ante, e5.game.scaling) * mult * e5.game.ante_scaling as f64;
        assert_eq!(o5.g_pv[PV_L_REQ_BOSS], balatro_env::obs_v4::lg16(want));
        // what the shop showed is what the blind-select screen shows after it: nothing is redrawn
        let (boss, small, big) = (e5.game.boss.clone(), e5.game.tag_small.clone(), e5.game.tag_big.clone());
        e5.step(&Action::EndShop).unwrap();
        assert_eq!((boss, small, big), (e5.game.boss.clone(), e5.game.tag_small.clone(), e5.game.tag_big.clone()));
        let o5b = e5.obs();
        assert_eq!(o5b.global_ids[GID_BOSS], boss_id);
        assert_eq!(o5b.global[G_TAG_SMALL + ts], 1.0);
    }
}

// ---------------------------------------------------------------------------
// (e) information columns
// ---------------------------------------------------------------------------

use balatro_engine::card::{Card, Edition, Enhancement, Suit};
use balatro_engine::item_gen::{Edition as GenEdition, GenCard};

fn one_hot_at(o: &[f32], start: usize, n: usize) -> Option<usize> {
    let hot: Vec<usize> = (0..n).filter(|&i| o[start + i] != 0.0).collect();
    (hot.len() == 1 && o[start + hot[0]] == 1.0).then(|| hot[0])
}

#[test]
fn the_orbital_hand_is_observed_at_blind_select_and_in_the_post_boss_shop() {
    use balatro_env::core::hand_type_index;
    // blind select of ante 1
    for v in [4u8, 5] {
        let mut e = env(v, UnlockMode::Fresh, "ORBIT001");
        e.game.tag_small = "tag_orbital".into();
        let o = e.obs();
        if v == 4 {
            assert!(o.g_r5.iter().all(|&x| x == 0.0));
            continue;
        }
        let want = hand_type_index(e.game.orbital_choices[0]);
        assert_eq!(one_hot_at(&o.g_r5, R5_ORBITAL_SMALL, 12), Some(want));
        assert!(o.g_r5[R5_ORBITAL_BIG..R5_ORBITAL_BIG + 12].iter().all(|&x| x == 0.0), "Big tag is not Orbital");
        e.game.tag_big = "tag_orbital".into();
        let o = e.obs();
        assert_eq!(one_hot_at(&o.g_r5, R5_ORBITAL_BIG, 12), Some(hand_type_index(e.game.orbital_choices[1])));
    }
    // the post-boss shop: the hand the next ante's tag will level, before the screen is built
    let mut checked = 0;
    for n in 0..30u64 {
        let mut e = env(5, UnlockMode::Fresh, &seed_from_int(900 + n));
        play_to_post_boss_shop(&mut e);
        assert!(!e.game.orbital_drawn(), "the next ante's orbital hands are not drawn before its blind-select screen");
        e.game.tag_small = "tag_orbital".into();
        e.game.tag_big = "tag_orbital".into();
        let digest = e.game.rng.digest();
        let o = e.obs();
        assert_eq!(digest, e.game.rng.digest(), "observing must not advance the RNG");
        let shown = e.game.orbital_choices_shown();
        assert_eq!(one_hot_at(&o.g_r5, R5_ORBITAL_SMALL, 12), Some(hand_type_index(shown[0])));
        assert_eq!(one_hot_at(&o.g_r5, R5_ORBITAL_BIG, 12), Some(hand_type_index(shown[1])));
        // and it is the hand the real draw makes when the screen is built
        e.step(&Action::EndShop).unwrap();
        assert!(e.game.orbital_drawn());
        assert_eq!(e.game.orbital_choices, shown, "look-ahead differs from the real draw (seed {n})");
        let o2 = e.obs();
        assert_eq!(one_hot_at(&o2.g_r5, R5_ORBITAL_SMALL, 12), Some(hand_type_index(shown[0])));
        checked += 1;
    }
    assert_eq!(checked, 30);
}

fn shop_card(center: &str, front: Option<&str>, edition: Option<GenEdition>, todo: Option<usize>) -> GenCard {
    GenCard {
        center_key: center.into(),
        front_key: front.map(str::to_string),
        edition,
        cost: 1,
        todo_pick: todo,
        eternal: false,
        perishable: false,
        rental: false,
        seq: 0,
        couponed: false,
    }
}

fn to_shop(v: u8, seed: &str) -> EnvCore {
    let mut e = env(v, UnlockMode::Fresh, seed);
    e.game.dollars = 100.0;
    e.step(&Action::SelectBlind).unwrap();
    e.game.blind.as_mut().unwrap().chips = 0.0;
    e.step(&Action::Play(vec![0, 1, 2, 3, 4])).unwrap();
    e.step(&Action::CashOut).unwrap();
    assert_eq!(e.game.state, State::Shop);
    e
}

#[test]
fn shop_playing_cards_show_rank_suit_enhancement_and_edition() {
    for v in [4u8, 5] {
        let mut e = to_shop(v, "SHOPPC01");
        {
            let shop = e.game.shop.as_mut().unwrap();
            shop.jokers.clear();
            shop.jokers.push(shop_card("m_glass", Some("H_K"), Some(GenEdition::Foil), None));
            shop.jokers.push(shop_card("c_base", Some("S_2"), None, None));
            shop.jokers.push(shop_card("m_lucky", Some("D_T"), Some(GenEdition::Polychrome), None));
        }
        let o = e.obs();
        if v == 4 {
            assert!(o.tok_r5.iter().all(|&x| x == 0.0));
            continue;
        }
        let row = |i: usize| &o.tok_r5[(R5T_SHOP0 + i) * F_CARD..(R5T_SHOP0 + i + 1) * F_CARD];
        let r0 = row(0);
        assert_eq!(one_hot_at(r0, C_RANK, 13), Some(11), "K");
        assert_eq!(one_hot_at(r0, C_SUIT, 4), Some(1), "hearts");
        assert_eq!((r0[C_ENH], r0[C_ED], r0[C_SEAL], r0[C_PRESENT]), (4.0, 1.0, 0.0, 1.0), "glass, foil");
        let r1 = row(1);
        assert_eq!(one_hot_at(r1, C_RANK, 13), Some(0));
        assert_eq!(one_hot_at(r1, C_SUIT, 4), Some(0));
        assert_eq!((r1[C_ENH], r1[C_ED]), (0.0, 0.0));
        let r2 = row(2);
        assert_eq!(one_hot_at(r2, C_RANK, 13), Some(8), "10");
        assert_eq!((r2[C_ENH], r2[C_ED]), (8.0, 3.0));
        // the observation says what the purchase delivers
        assert!(e.step(&Action::Buy(0)).is_ok());
        let bought: &Card = e.game.deck.cards.first().unwrap();
        assert_eq!((bought.id, bought.suit, bought.enhancement, bought.edition), (13, Suit::Hearts, Enhancement::Glass, Some(Edition::Foil)));
        // other kinds of shop rows leave their token zero
        let o2 = e.obs();
        assert!(o2.tok_r5[(R5T_SHOP0 + MAX_SHOP_CARDS) * F_CARD..(R5T_SHOP0 + N_SHOP) * F_CARD].iter().all(|&x| x == 0.0));
    }
}

#[test]
fn a_shop_to_do_list_shows_its_target_hand() {
    let mut seen = std::collections::BTreeSet::new();
    for pick in 1..=9usize {
        let mut e = to_shop(5, "TODOSHP1");
        e.game.dollars = 100.0;
        let slots_free = e.game.joker_slots - e.game.jokers.len() as i64;
        assert!(slots_free >= 1);
        {
            let shop = e.game.shop.as_mut().unwrap();
            shop.jokers.clear();
            shop.jokers.push(shop_card("j_todo_list", None, None, Some(pick)));
            shop.jokers.push(shop_card("j_joker", None, None, None));
        }
        let o = e.obs();
        let x = o.shop_x[3 /* SX_TODO_HAND */] ;
        assert_eq!(o.shop_x[SX_TODO_HAND], x);
        assert!(x > 0.0, "pick {pick}: no hand shown");
        assert_eq!(o.shop_x[F_SHOP_X + SX_TODO_HAND], 0.0, "only the To Do List row");
        e.step(&Action::Buy(0)).unwrap();
        let owned = e.game.jokers.last().unwrap().to_do_hand.expect("the bought To Do List has its hand");
        assert_eq!(((owned.index() + 1) as f32) / 12.0, x, "the shop shows the hand the purchase gives (pick {pick})");
        seen.insert(owned.index());
        // revision 4: nothing in the column
        let mut e4 = to_shop(4, "TODOSHP1");
        {
            let shop = e4.game.shop.as_mut().unwrap();
            shop.jokers.clear();
            shop.jokers.push(shop_card("j_todo_list", None, None, Some(pick)));
        }
        assert_eq!(e4.obs().shop_x[SX_TODO_HAND], 0.0);
    }
    assert!(seen.len() >= 5, "{seen:?}");
}

#[test]
fn hikers_chips_and_the_long_modified_card_list_reach_the_deck_view() {
    // Hiker's permanent chips on an otherwise plain card
    for v in [4u8, 5] {
        let mut e = env(v, UnlockMode::Fresh, "HIKER001");
        e.game.deck.cards[7].perma_bonus = 12.0;
        let o = e.obs();
        let rows: Vec<usize> = (0..MAX_DECK_MODS).filter(|&i| o.deck_mods[i * F_CARD + C_PRESENT] != 0.0).collect();
        if v == 4 {
            assert!(rows.is_empty(), "a Hiker card was a modified card at revision 4");
        } else {
            assert_eq!(rows.len(), 1);
            let r = &o.deck_mods[rows[0] * F_CARD..(rows[0] + 1) * F_CARD];
            assert!((r[C_PERMA] - balatro_env::spec::l2(12.0)).abs() < 1e-6);
            assert_eq!(r[C_ENH], 0.0);
        }
    }
    // a deck of 122 modified cards: 40 rows in deck_mods, the next 72 in tok_r5, the rest counted
    let mut e = env(5, UnlockMode::Fresh, "HIKER002");
    let mut extra = Vec::new();
    for c in e.game.deck.cards.iter_mut() {
        c.enhancement = Enhancement::Bonus;
    }
    for i in 0..70 {
        let mut c = e.game.deck.cards[i % 52];
        c.enhancement = if i % 3 == 0 { Enhancement::Steel } else { Enhancement::Bonus };
        extra.push(c);
    }
    e.game.deck.cards.extend(extra);
    let total = e.game.deck.cards.len();
    assert_eq!(total, 122);
    let o = e.obs();
    let mut want: Vec<&Card> = e.game.deck.cards.iter().collect();
    want.sort_by_key(|c| {
        (c.id as i64, balatro_env::core::suit_index(c.suit) as i64, balatro_env::core::enhancement_id(c.enhancement), 0i64, 0i64)
    });
    let rank_suit = |row: &[f32]| (one_hot_at(row, C_RANK, 13).unwrap(), one_hot_at(row, C_SUIT, 4).unwrap(), row[C_ENH]);
    for i in 0..MAX_DECK_MODS {
        let c = want[i];
        let got = rank_suit(&o.deck_mods[i * F_CARD..(i + 1) * F_CARD]);
        assert_eq!(got, ((c.id - 2) as usize, balatro_env::core::suit_index(c.suit), balatro_env::core::enhancement_id(c.enhancement) as f32), "row {i}");
    }
    for i in 0..MAX_DECK_MODS_X {
        let c = want[MAX_DECK_MODS + i];
        let r = (R5T_DECK_X0 + i) * F_CARD;
        let got = rank_suit(&o.tok_r5[r..r + F_CARD]);
        assert_eq!(got, ((c.id - 2) as usize, balatro_env::core::suit_index(c.suit), balatro_env::core::enhancement_id(c.enhancement) as f32), "extra row {i}");
    }
    let over = total - MAX_DECK_MODS - MAX_DECK_MODS_X;
    assert_eq!(over, 10);
    assert!((o.g_r5[R5_DECK_MODS_OVERFLOW] - 10.0 / 16.0).abs() < 1e-6);
    assert!((o.g_r5[R5_DECK_MODS_TOTAL] - ((1.0 + total as f32).log2() / 8.0)).abs() < 1e-6);
    // revision 4 keeps its 40 rows and nothing else
    let mut e4 = env(4, UnlockMode::Fresh, "HIKER002");
    e4.game.deck.cards = e.game.deck.cards.clone();
    assert!(e4.obs().tok_r5.iter().all(|&x| x == 0.0));
}

#[test]
fn the_discard_pile_composition_leaves_out_cards_discarded_face_down() {
    let mut e = env(5, UnlockMode::Fresh, "DISCARD1");
    e.build_boss_round("bl_fish", 8).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    // a first hand, played face up, goes to the discard pile
    e.game.blind.as_mut().unwrap().chips = 1e300;
    let played: Vec<Card> = vec![e.game.hand[0]];
    e.step(&Action::Play(vec![0])).unwrap();
    assert!(e.game.hand.iter().any(|c| c.face_down), "The Fish deals face down after a hand");
    let fd = e.game.hand.iter().position(|c| c.face_down).unwrap();
    let up = e.game.hand.iter().position(|c| !c.face_down).unwrap();
    let (c_fd, c_up) = (e.game.hand[fd], e.game.hand[up]);
    let mut pos = vec![fd, up];
    pos.sort_unstable();
    e.step(&Action::Discard(pos)).unwrap();
    assert_eq!(e.game.discard_pile.len(), 3);
    let o = e.obs();
    // composition: the played card and the face-up discard; not the card thrown away unseen
    let count = |c: &Card| o.g_r5[R5_DISCARD_REMAINING + balatro_env::core::suit_index(c.suit) * 13 + (c.id - 2) as usize];
    let total: f32 = o.g_r5[R5_DISCARD_REMAINING..R5_DISCARD_REMAINING + DECK_REMAINING].iter().sum();
    assert_eq!(total, 2.0, "two cards known");
    assert_eq!(o.g_r5[R5_DISCARD_AUX], 2.0 / 52.0);
    assert!(count(&played[0]) >= 1.0 && count(&c_up) >= 1.0);
    let same_as_hidden = [played[0], c_up].iter().filter(|c| c.id == c_fd.id && c.suit == c_fd.suit).count();
    assert_eq!(count(&c_fd), same_as_hidden as f32, "the unseen discard is not in the composition");
    // the true zone size stays exact
    assert_eq!(o.deck_aux[2], 3.0);
    // at the end of the round the pile is empty and the tracking is cleared
    e.game.blind.as_mut().unwrap().chips = 0.0;
    e.step(&Action::Play(vec![0])).unwrap();
    assert!(e.blind_discards.is_empty() && e.game.discard_pile.is_empty());
    // revision 4: nothing
    let mut e4 = env(4, UnlockMode::Fresh, "DISCARD1");
    e4.build_boss_round("bl_fish", 8).unwrap();
    assert!(e4.obs().g_r5.iter().all(|&x| x == 0.0));
}

// ---------------------------------------------------------------------------
// (f) masks
// ---------------------------------------------------------------------------

#[test]
fn the_psychic_no_longer_forces_a_five_card_play_at_revision_5() {
    for v in [4u8, 5] {
        let mut e = env(v, UnlockMode::Fresh, "PSYCHIC1");
        e.build_boss_round("bl_psychic", 8).unwrap();
        let m = e.masks();
        assert_eq!(m.select_bounds[0], if v == 4 { [5, 5] } else { [1, 5] }, "rev {v}");
        // discards stay [1, 5] at every revision
        assert_eq!(m.select_bounds[1], [1, 5]);
        let r = e.step(&Action::Play(vec![0]));
        assert_eq!(r.is_ok(), v == 5, "rev {v}");
        if v == 5 {
            // the previewed score of the short play is rejected (0) for the policy to see
            let o = e.obs();
            assert!(o.g_pv[PV_VALID] == 1.0);
        }
    }
    // the preview of a one-card play under The Psychic reads as rejected
    let e = {
        let mut e = env(5, UnlockMode::Fresh, "PSYCHIC1");
        e.build_boss_round("bl_psychic", 8).unwrap();
        e
    };
    let o = e.obs();
    let r = balatro_env::subsets::index_of(&[0]).expect("the one-card subset {0} is in the table");
    let row = &o.sub_play[r * F_SUB_PLAY..(r + 1) * F_SUB_PLAY];
    assert_eq!((row[SP_OK], row[SP_REJECTED], row[SP_N_PLAYED]), (1.0, 1.0, 0.2));
}

#[test]
fn aura_can_target_a_face_down_card_at_revision_5() {
    for v in [4u8, 5] {
        let mut e = env(v, UnlockMode::Fresh, "AURA0001");
        e.step(&Action::SelectBlind).unwrap();
        e.game.debug_add_consumable("c_aura");
        // every editionless card face down
        for c in e.game.hand.iter_mut() {
            c.face_down = true;
            c.edition = None;
        }
        let m = e.masks();
        assert_eq!(m.consumable_use[0], v == 5, "rev {v}: Aura usable with only hidden candidates");
        if v == 5 {
            let before: Vec<_> = e.game.hand.iter().map(|c| c.edition.is_some()).collect();
            assert!(before.iter().all(|&b| !b));
            e.step(&Action::UseConsumable(0, vec![2])).unwrap();
            assert!(e.game.hand[2].edition.is_some(), "the edition lands on the hidden card");
            assert!(e.game.consumables.is_empty());
            // and a hidden card that already has an edition: nothing happens, no error
            e.game.debug_add_consumable("c_aura");
            let snapshot: Vec<_> = e.game.hand.iter().map(|c| (c.id, c.edition.is_some(), c.face_down)).collect();
            let stream = e.game.rng.stream_value("aura");
            e.step(&Action::UseConsumable(0, vec![2])).unwrap();
            let after: Vec<_> = e.game.hand.iter().map(|c| (c.id, c.edition.is_some(), c.face_down)).collect();
            assert_eq!(snapshot, after);
            assert_eq!(e.game.consumables.len(), 1, "the Aura is not used up");
            assert_eq!(stream, e.game.rng.stream_value("aura"));
        }
    }
}

// ---------------------------------------------------------------------------
// honesty: the revision-5 observation reads public state only
// ---------------------------------------------------------------------------

struct Mix(u64);
impl Mix {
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

fn fields5(o: &balatro_env::core::Obs) -> Vec<(&'static str, Vec<u32>)> {
    let f = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    vec![
        ("hand", f(&o.hand)), ("jokers", f(&o.jokers)), ("shop", f(&o.shop)), ("pack", f(&o.pack)),
        ("deck_remaining", f(&o.deck_remaining)), ("deck_aux", f(&o.deck_aux)), ("deck_mods", f(&o.deck_mods)),
        ("global", f(&o.global)), ("sub_play", f(&o.sub_play)), ("g_pv", f(&o.g_pv)), ("shop_x", f(&o.shop_x)),
        ("pack_x", f(&o.pack_x)), ("jokers_x", f(&o.jokers_x)), ("g_x", f(&o.g_x)), ("g_r5", f(&o.g_r5)),
        ("tok_r5", f(&o.tok_r5)),
        ("global_ids", o.global_ids.iter().map(|&x| x as u32).collect()),
    ]
}

/// Revision-5 columns must be functions of what the player sees: not of the draw order, of which
/// card sits behind a face-down slot, or of the RNG's future. The ONE exception is the Orbital
/// hand of an offered tag before its blind-select screen is built: the real game draws it when
/// the player opens Run Info, so it is visible on request (`orbital_choices_shown`); the test
/// permits exactly those 24 columns to move under an RNG change, and only while an Orbital tag is
/// on offer.
#[test]
fn the_revision_5_observation_reads_public_state_only() {
    let mut states = 0usize;
    let mut facedown_states = 0usize;
    let mut rng_changes = 0usize;
    let mut identities_swapped = 0usize;
    for ep in 0..60u64 {
        let mut c = cfg(5);
        c.unlock_mode = UnlockMode::Random;
        c.max_steps = 300;
        c.deck = (ep % 15) as u8;
        if ep % 3 == 0 {
            c.force_boss = Some(["bl_fish", "bl_house", "bl_mark", "bl_wheel"][(ep / 3) as usize % 4].to_string());
        }
        let mut e = EnvCore::new(c);
        e.reset(&seed_from_int(4_000 + ep));
        let mut mix = Mix(ep + 1);
        for _ in 0..300 {
            if e.done {
                break;
            }
            let o = e.obs();
            let base = fields5(&o);
            states += 1;
            if e.game.hand.iter().any(|c| c.face_down) {
                facedown_states += 1;
            }
            // (i) draw order, and which card sits behind each face-down slot
            let mut a = e.clone();
            a.game.deck.cards.reverse();
            let fd: Vec<usize> = (0..a.game.hand.len()).filter(|&k| a.game.hand[k].face_down).collect();
            for k in fd {
                if a.game.deck.cards.is_empty() {
                    break;
                }
                let j = mix.below(a.game.deck.cards.len());
                std::mem::swap(&mut a.game.hand[k], &mut a.game.deck.cards[j]);
                a.game.hand[k].face_down = true;
                a.game.deck.cards[j].face_down = false;
            }
            // non-vacuity: some face-down slot really holds another card now
            if (0..a.game.hand.len()).any(|k| a.game.hand[k].face_down && (a.game.hand[k].id, a.game.hand[k].suit, a.game.hand[k].enhancement) != (e.game.hand[k].id, e.game.hand[k].suit, e.game.hand[k].enhancement)) {
                identities_swapped += 1;
            }
            let oa = fields5(&a.obs());
            for ((name, x), (_, y)) in base.iter().zip(oa.iter()) {
                // the deck views fold the face-down pool into the same multiset, so they agree too
                assert_eq!(x, y, "revision-5 field {name} reads the draw order or a hidden identity");
            }
            // (ii) the RNG's future (a different run seed after the fact)
            let mut b = e.clone();
            b.game.rng = balatro_engine::rng::BalatroRng::new(&format!("ZZ{:06}", ep * 977 % 1_000_000));
            let ob = fields5(&b.obs());
            let orbital_on_offer = (e.game.tag_small == "tag_orbital" || e.game.tag_big == "tag_orbital") && !e.game.orbital_drawn();
            for ((name, x), (_, y)) in base.iter().zip(ob.iter()) {
                if x == y {
                    continue;
                }
                assert!(orbital_on_offer && *name == "g_r5", "field {name} reads the RNG future");
                let diff: Vec<usize> = (0..x.len()).filter(|&i| x[i] != y[i]).collect();
                assert!(diff.iter().all(|&i| (R5_ORBITAL_SMALL..R5_ORBITAL_SMALL + 24).contains(&i)), "{diff:?}");
                rng_changes += 1;
            }
            // advance with a random legal action (progress-biased)
            let legal = e.legal_actions();
            let pick = match e.game.state {
                State::BlindSelect => Action::SelectBlind,
                State::RoundEval => Action::CashOut,
                State::Shop if mix.below(4) == 0 => legal[mix.below(legal.len())].clone(),
                State::Shop => Action::EndShop,
                State::SelectingHand => {
                    let g = &e.game;
                    let (subset, _) = balatro_engine::solver::best_play(&g.hand, &g.levels, g.eval_ctx());
                    if mix.below(6) == 0 && g.discards_left > 0 {
                        Action::Discard(vec![0])
                    } else {
                        Action::Play(subset)
                    }
                }
                _ => legal[mix.below(legal.len())].clone(),
            };
            let pick = if e.validate(&pick).is_ok() { pick } else { legal[0].clone() };
            e.step(&pick).unwrap();
        }
    }
    eprintln!("honesty: {states} states, {facedown_states} with face-down cards, {rng_changes} orbital look-aheads moved with the RNG");
    assert!(states > 1000 && facedown_states > 25, "{states} {facedown_states}");
    assert!(identities_swapped > 15, "the test never changed a hidden identity ({identities_swapped})");
}
