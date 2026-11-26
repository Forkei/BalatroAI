//! Env revision 5, capacity (the development log section 22): 32 hand tokens, 24 jokers, 16
//! consumables and 8 Voucher-Tag vouchers are seen, counted and addressable; the rows past the old
//! capacities live in the `x5` arrays. Revisions 3 and 4 keep their capacities (and clip, as
//! always): `golden_digest.rs` pins every byte of them.

use balatro_engine::card::Card;
use balatro_engine::deck::sort_hand_desc;
use balatro_engine::game::{State, Tag};
use balatro_env::catalog;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore};
use balatro_env::spec::*;

fn env(v: u8, seed: u64) -> EnvCore {
    let mut c = EnvConfig::default().with_obs_version(v);
    c.max_steps = 100_000;
    let mut e = EnvCore::new(c);
    e.reset(&seed_from_int(seed));
    e
}

fn keys(list: &[&str], n: usize) -> Vec<String> {
    (0..n).map(|i| list[i % list.len()].to_string()).collect()
}

const JOKERS: [&str; 8] =
    ["j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_jolly", "j_zany", "j_mad"];

#[test]
fn twenty_four_jokers_are_seen_sold_and_moved_at_revision_5_and_clipped_before() {
    for (v, want) in [(3u8, MAX_JOKERS), (4, MAX_JOKERS), (5, MAX_JOKERS_R5)] {
        let mut e = env(v, 1);
        e.game.joker_slots = 40;
        e.set_jokers(&keys(&JOKERS, MAX_JOKERS_R5)).unwrap();
        let o = e.obs();
        let shown = o.jokers_id.iter().chain(&o.x5_id[X5I_JOKERS..X5I_JOKERS + JOK_X5]).filter(|&&i| i != 0).count();
        assert_eq!(shown, want, "revision {v}");
        let m = e.masks();
        let sellable = (0..MAX_JOKERS_R5).filter(|&i| m.joker_sell_at(i)).count();
        assert_eq!(sellable, want, "revision {v}");
        if v == 5 {
            // the last joker (index 23): its id and row are in the last x5 row, with its position column
            let last = MAX_JOKERS_R5 - 1;
            let want_id = catalog::catalog().id(JOKERS[last % 8]);
            assert_eq!(o.x5_id[X5I_JOKERS + last - MAX_JOKERS], want_id);
            let r = last - MAX_JOKERS;
            let row = &o.x5[X5_JOKERS + r * F_JOKER..X5_JOKERS + (r + 1) * F_JOKER];
            assert_eq!(row[J_PRESENT], 1.0);
            assert!((row[J_POS] - last as f32 / MAX_JOKERS as f32).abs() < 1e-6, "J_POS keeps its old scale");
            assert!(m.joker_move_x.iter().all(|&b| b));
            // sell the last joker and move the 12th to the front
            e.validate(&Action::SellJoker(last)).unwrap();
            let key12 = e.game.joker_meta[12].key.clone();
            e.step(&Action::MoveJoker(12, 0)).unwrap();
            assert_eq!(e.game.joker_meta[0].key, key12);
            let before = e.game.jokers.len();
            e.step(&Action::SellJoker(last)).unwrap();
            assert_eq!(e.game.jokers.len(), before - 1);
            // the clipping counter is zero while everything fits, and counts the rest beyond
            assert_eq!(e.obs().x5[X5_G + X5G_CLIP_JOKERS], 0.0);
            e.set_jokers(&keys(&JOKERS, MAX_JOKERS_R5 + 4)).unwrap();
            assert!((e.obs().x5[X5_G + X5G_CLIP_JOKERS] - 4.0 / 8.0).abs() < 1e-6);
        } else {
            assert!(e.validate(&Action::SellJoker(12)).is_err(), "revision {v} cannot address joker 12");
            assert!(m.joker_sell_x.iter().all(|&b| !b) && o.x5_id.iter().all(|&i| i == 0));
        }
    }
}

#[test]
fn sixteen_consumables_are_seen_used_and_sold_at_revision_5() {
    for (v, want) in [(4u8, MAX_CONS), (5, MAX_CONS_R5)] {
        let mut e = env(v, 2);
        e.step(&Action::SelectBlind).unwrap();
        let ks = keys(&["c_strength", "c_hermit", "c_temperance", "c_pluto"], MAX_CONS_R5);
        e.set_consumables(&ks).unwrap();
        let o = e.obs();
        let shown = o.consumables_id.iter().chain(&o.x5_id[X5I_CONS..X5I_CONS + CONS_X5]).filter(|&&i| i != 0).count();
        assert_eq!(shown, want, "revision {v}");
        let m = e.masks();
        assert_eq!((0..MAX_CONS_R5).filter(|&i| m.consumable_sell_at(i)).count(), want);
        if v == 5 {
            // the last consumable (a planet, untargeted) can be used: its bounds are (0,0), its id is in x5
            let last = MAX_CONS_R5 - 1;
            assert_eq!(m.use_bounds_at(last), [0, 0]);
            assert_eq!(o.x5_id[X5I_CONS + last - MAX_CONS], catalog::catalog().id("c_pluto"));
            assert_eq!(o.x5[X5_CONS + (last - MAX_CONS) * F_CONS + CO_PRESENT], 1.0);
            // consumable 4 is a Strength (targeted): bounds (1, 2) in the x5 bounds
            assert_eq!(m.use_bounds_at(4), [1, 2]);
            e.validate(&Action::UseConsumable(4, vec![3])).unwrap();
            let levels = e.game.levels.get(balatro_engine::hand_eval::HandType::HighCard).level;
            e.step(&Action::UseConsumable(last, vec![])).unwrap();
            assert_eq!(e.game.consumables.len(), MAX_CONS_R5 - 1, "Pluto was used");
            assert!(e.game.levels.get(balatro_engine::hand_eval::HandType::HighCard).level > levels);
            e.step(&Action::SellConsumable(6)).unwrap();
            assert_eq!(e.game.consumables.len(), MAX_CONS_R5 - 2);
        } else {
            assert!(e.validate(&Action::SellConsumable(5)).is_err());
        }
    }
}

#[test]
fn thirty_two_hand_tokens_are_shown_and_the_rest_is_counted_as_clipped() {
    let mut e = env(5, 3);
    e.step(&Action::SelectBlind).unwrap();
    for (n, clipped) in [(24usize, 0usize), (32, 0), (40, 8)] {
        let mut hand: Vec<Card> = e.game.hand.clone();
        let mut extra: Vec<Card> = Vec::new();
        for i in 0..n.saturating_sub(hand.len()) {
            let mut c = e.game.deck.cards[i % e.game.deck.cards.len()].clone();
            c.sort_id = 90_000 + i as u64;
            c.unique_val = 0.5 + i as f64 * 1e-6;
            extra.push(c);
        }
        hand.extend(extra);
        hand.truncate(n);
        sort_hand_desc(&mut hand);
        e.game.hand = hand;
        e.reach.clear();
        let o = e.obs();
        let present = (0..MAX_HAND).filter(|&k| o.hand[k * F_CARD + C_PRESENT] == 1.0).count()
            + (0..HAND_X5).filter(|&k| o.x5[X5_HAND + k * F_CARD + C_PRESENT] == 1.0).count();
        assert_eq!(present, n.min(MAX_HAND_R5), "n={n}");
        let m = e.masks();
        assert_eq!((0..MAX_HAND_R5).filter(|&k| m.card_at(k)).count(), n.min(MAX_HAND_R5));
        assert!((o.x5[X5_G + X5G_CLIP_HAND] - clipped as f32 / 8.0).abs() < 1e-6, "n={n}");
        assert!((o.x5[X5_G + X5G_OUTSIDE] - (n.min(MAX_HAND_R5) - HAND_WINDOW) as f32 / 16.0).abs() < 1e-6);
        // the last visible card is playable once reached
        assert!(m.card_at(n.min(MAX_HAND_R5) - 1));
        e.validate(&Action::Play(vec![n.min(MAX_HAND_R5) - 1])).unwrap();
        // beyond the token rows nothing can be addressed
        if n > MAX_HAND_R5 {
            assert!(e.validate(&Action::Play(vec![MAX_HAND_R5])).is_err());
        }
    }
    // revision 4 shows 16 tokens, as before
    let e4 = env(4, 3);
    assert_eq!(e4.hand_cap(), MAX_HAND);
}

/// Every Voucher-Tag voucher is shown (up to 8) and buyable, whichever row it sits in.
#[test]
fn eight_voucher_tag_vouchers_are_shown_and_each_is_buyable_at_revision_5() {
    for v in [4u8, 5] {
        let mut e = env(v, 5);
        for _ in 0..7 {
            e.game.tags.push(Tag { key: "tag_voucher".to_string(), triggered: false, orbital_hand: None });
        }
        e.step(&Action::SelectBlind).unwrap();
        e.game.blind.as_mut().unwrap().chips = 0.0;
        e.step(&Action::Play(vec![0])).unwrap();
        e.step(&Action::CashOut).unwrap();
        assert_eq!(e.game.state, State::Shop);
        e.game.dollars = 100_000.0;
        let shop = e.game.shop.as_ref().unwrap();
        let n_extra = shop.extra_vouchers.len();
        let all: Vec<String> = shop.extra_vouchers.iter().map(|c| c.center_key.clone()).collect();
        assert!(n_extra >= 6, "seven Voucher Tags add six or seven vouchers, got {n_extra}");
        let o = e.obs();
        let m = e.masks();
        let shown = (0..N_SHOP).filter(|&r| o.shop[r * F_SHOP + S_KIND + SHOP_KIND_VOUCHER] == 1.0).count()
            + (0..VOUCH_X5).filter(|&r| o.x5[X5_SHOP + r * F_SHOP + S_KIND + SHOP_KIND_VOUCHER] == 1.0).count();
        let front = usize::from(shop.voucher.is_some());
        let expect = if v == 5 { front + n_extra.min(MAX_EXTRA_VOUCHERS_R5) } else { front + n_extra.min(N_EXTRA_VOUCHER_ROWS) };
        assert_eq!(shown, expect, "revision {v}");
        if v == 5 {
            assert!(n_extra <= MAX_EXTRA_VOUCHERS_R5);
            // the third extra voucher (index 2) sits in x5 shop row 0 and Buy(N_SHOP) redeems exactly it
            assert_eq!(o.x5_id[X5I_SHOP], catalog::catalog().id(&all[2]));
            assert!(m.shop_buy_x[0] && m.shop_buy_at(N_SHOP));
            e.validate(&Action::Buy(N_SHOP)).unwrap();
            e.step(&Action::Buy(N_SHOP)).unwrap();
            assert!(e.game.item_ctx.used_vouchers.contains(&all[2]), "bought {all:?}, owns {:?}", e.game.item_ctx.used_vouchers);
            // the later ones shift down (the engine removes the bought voucher)
            let o2 = e.obs();
            assert_eq!(o2.x5_id[X5I_SHOP], catalog::catalog().id(&all[3]));
        } else {
            assert!(e.validate(&Action::Buy(N_SHOP)).is_err());
        }
    }
}

/// The automatic joker order (`auto_order`) at the new joker counts: the search limit passed by
/// the env is 120 orders (exhaustive up to 5 jokers; the engine's own default `EXHAUSTIVE_LIMIT`
/// of 720 is for callers that do not pass one), a hill-climb beyond, and it must terminate
/// quickly with a full row of jokers.
#[test]
fn auto_order_handles_the_full_joker_row() {
    use std::time::Instant;
    let mut c = EnvConfig::default().with_obs_version(5);
    c.auto_order = true;
    c.max_steps = 100_000;
    let mut e = EnvCore::new(c);
    e.reset(&seed_from_int(8));
    e.game.joker_slots = 40;
    // 24 DISTINCT jokers (no interchangeable pairs to collapse), copiers among them
    let list = [
        "j_joker", "j_blueprint", "j_baron", "j_mime", "j_greedy_joker", "j_brainstorm", "j_steel_joker", "j_photograph",
        "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
        "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty", "j_half", "j_banner", "j_mystic_summit",
    ];
    assert_eq!(list.len(), MAX_JOKERS_R5);
    e.set_jokers(&keys(&list, MAX_JOKERS_R5)).unwrap();
    let t = Instant::now();
    e.step(&Action::SelectBlind).unwrap();
    let dt = t.elapsed().as_secs_f64();
    assert!(e.order_searches >= 1, "the macro order ran");
    assert_eq!(e.game.jokers.len(), MAX_JOKERS_R5);
    let mut seen: Vec<String> = e.game.joker_meta.iter().map(|m| m.key.clone()).collect();
    seen.sort();
    let mut want = keys(&list, MAX_JOKERS_R5);
    want.sort();
    assert_eq!(seen, want, "the order is a permutation of the same jokers");
    println!("auto_order with {MAX_JOKERS_R5} jokers (macro + per-hand, one step): {dt:.3}s");
    assert!(dt < 10.0, "{MAX_JOKERS_R5}-joker order search took {dt}s");
}
