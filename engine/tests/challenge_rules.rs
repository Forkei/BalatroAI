//! The money and shop rules of the challenges, as the engine holds them (the development log 29.26, package 2):
//! `no_reward` / `no_reward_specific`, `no_extra_hand_money`, `no_interest`, `no_shop_jokers`, `inflation`,
//! `discard_cost`, `all_eternal`, `set_eternal_ante` / `set_joker_slots_ante`. The comparison with the real game
//! (every rule, every trap, full runs) is `joker_branch_parity.rs::challenge_scenarios_match_the_oracle`; this file
//! pins what a reader can check against challenges.lua and the Lua by eye, and that a PLAIN run takes none of the
//! branches.

use balatro_engine::challenge::{challenge_by_id, CHALLENGES};
use balatro_engine::game::{BlindKind, Game, State};
use std::collections::HashSet;

fn new(id: &str) -> Game {
    Game::new_run_challenge_id(id, "CHRULES1")
}

fn at_stake(id: &str, stake: u8) -> Game {
    Game::new_run_challenge_cfg(challenge_by_id(id).unwrap(), "CHRULES1", None, HashSet::new(), HashSet::new(), stake)
}

/// Select the blind on deck, win it with the first hand and cash out: the shop.
fn to_shop(g: &mut Game) {
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 0.0;
    g.play(vec![0]);
    assert_eq!(g.state, State::RoundEval);
    g.cash_out();
    assert_eq!(g.state, State::Shop);
}

#[test]
fn the_blind_reward_table_is_shared_with_the_stake() {
    use BlindKind::*;
    let row = |g: &Game| [g.no_blind_reward(Small), g.no_blind_reward(Big), g.no_blind_reward(Boss)];
    assert_eq!(row(&new("c_omelette_1")), [true, true, true]);
    assert_eq!(row(&new("c_cruelty_1")), [true, true, false]);
    // the Red stake (2+) already zeroes the Small blind: Cruelty adds Big, Omelette adds Big and Boss
    assert_eq!(row(&at_stake("c_cruelty_1", 2)), [true, true, false]);
    assert_eq!(row(&at_stake("c_omelette_1", 3)), [true, true, true]);
    assert_eq!(row(&at_stake("c_blast_off_1", 2)), [true, false, false]);
    assert_eq!(row(&new("c_blast_off_1")), [false, false, false]);
    // a plain run: stake only
    assert_eq!(row(&Game::new_run("CHRULES1")), [false, false, false]);
    // the payout of the selected blind follows
    let mut g = new("c_cruelty_1");
    g.select_blind();
    assert_eq!(g.blind.as_ref().unwrap().dollars, 0.0);
    let mut g = Game::new_run("CHRULES1");
    g.select_blind();
    assert_eq!(g.blind.as_ref().unwrap().dollars, 3.0);
}

#[test]
fn the_round_end_money_rules() {
    // Omelette pays nothing at the round end: no blind, no hands, no interest, even with 50 dollars in hand
    let mut g = new("c_omelette_1");
    g.select_blind();
    g.dollars = 50.0;
    g.blind.as_mut().unwrap().chips = 0.0;
    g.play(vec![0]);
    assert!(g.hands_left > 0);
    assert_eq!(g.round_eval_dollars, 0.0, "no_reward, no_extra_hand_money, no_interest");
    // Cruelty: no Small / Big blind reward but the hands and the interest pay
    let mut g = new("c_cruelty_1");
    g.select_blind();
    g.dollars = 50.0;
    g.blind.as_mut().unwrap().chips = 0.0;
    g.play(vec![0]);
    assert_eq!(g.round_eval_dollars, 3.0 + 5.0, "3 hands left + $5 interest (cap 25)");
    // Mad World: hands and interest off, blind reward on
    let mut g = new("c_mad_world_1");
    g.select_blind();
    g.dollars = 50.0;
    g.blind.as_mut().unwrap().chips = 0.0;
    g.play(vec![0]);
    assert_eq!(g.round_eval_dollars, 3.0);
    // a plain run pays all three
    let mut g = Game::new_run("CHRULES1");
    g.select_blind();
    g.dollars = 50.0;
    g.blind.as_mut().unwrap().chips = 0.0;
    g.play(vec![0]);
    assert_eq!(g.round_eval_dollars, 3.0 + 3.0 + 5.0);
}

#[test]
fn only_the_listed_challenges_carry_the_item_rules() {
    for def in CHALLENGES {
        let g = new(def.id);
        let no_jokers = matches!(def.id, "c_bram_poker_1" | "c_jokerless_1");
        assert_eq!(g.item_ctx.joker_rate == 0.0, no_jokers, "{}: joker_rate", def.id);
        assert_eq!(g.item_ctx.all_eternal, def.id == "c_non_perishable_1", "{}: all_eternal", def.id);
        assert_eq!(g.no_interest, matches!(def.id, "c_omelette_1" | "c_mad_world_1"), "{}: no_interest", def.id);
        assert_eq!(g.challenge_rule("inflation"), def.id == "c_inflation_1");
    }
    let g = Game::new_run("CHRULES1");
    assert!(g.item_ctx.joker_rate > 0.0 && !g.item_ctx.all_eternal && g.challenge.is_none());
}

#[test]
fn inflation_counts_purchases_vouchers_and_packs_but_not_rerolls_or_sales() {
    let mut g = new("c_inflation_1");
    to_shop(&mut g);
    g.dollars = 200.0;
    assert_eq!(g.item_ctx.inflation, 0.0);
    // a voucher: charged at the old price, then the sweep raises the prices of the row
    let vprice = g.shop.as_ref().unwrap().voucher.as_ref().unwrap().cost;
    let before = g.dollars;
    assert!(g.buy_voucher_at(0));
    assert_eq!(before - g.dollars, vprice as f64);
    assert_eq!(g.item_ctx.inflation, 1.0);
    // a reroll does not inflate
    assert!(g.reroll());
    assert_eq!(g.item_ctx.inflation, 1.0);
    // the row is repriced: every card costs what `Card:set_cost` says at inflation 1
    for c in &g.shop.as_ref().unwrap().jokers {
        let base = balatro_engine::item_gen::center_cost(&c.center_key);
        let ed = match c.edition {
            Some(balatro_engine::item_gen::Edition::Holo) => 3,
            Some(balatro_engine::item_gen::Edition::Foil) => 2,
            Some(balatro_engine::item_gen::Edition::Polychrome) | Some(balatro_engine::item_gen::Edition::Negative) => 5,
            None => 0,
        };
        let want = ((base.max(1) + 1 + ed) as f64 + 0.5).floor() as i64;
        assert_eq!(c.cost, if c.rental { 1 } else { want }, "{}", c.center_key);
    }
    // a pack: charged at the price shown, then inflation 2
    let pprice = g.shop.as_ref().unwrap().boosters[0].cost;
    let before = g.dollars;
    assert!(g.buy_pack(0));
    assert_eq!(before - g.dollars, pprice as f64);
    assert_eq!(g.item_ctx.inflation, 2.0);
    g.pack_skip();
    // a plain run never inflates
    let mut p = Game::new_run("CHRULES1");
    to_shop(&mut p);
    p.dollars = 200.0;
    assert!(p.buy_voucher_at(0));
    assert_eq!(p.item_ctx.inflation, 0.0);
}

#[test]
fn discard_cost_is_charged_per_player_discard() {
    let mut g = new("c_golden_needle_1");
    g.select_blind();
    assert_eq!(g.dollars, 10.0);
    g.discard(vec![0, 1]);
    assert_eq!(g.dollars, 9.0);
    g.discard(vec![0]);
    assert_eq!(g.dollars, 8.0);
    // no money gate: below the bankrupt line (-20 with the Credit Card)
    g.dollars = -20.0;
    g.discard(vec![0]);
    assert_eq!(g.dollars, -21.0);
    // a plain run's discard is free
    let mut p = Game::new_run("CHRULES1");
    p.select_blind();
    let d = p.dollars;
    p.discard(vec![0]);
    assert_eq!(p.dollars, d);
}

#[test]
fn typecast_fires_when_the_ante_4_boss_falls() {
    let mut g = new("c_typecast_1");
    g.debug_add_joker("j_joker", None);
    g.debug_add_joker("j_gros_michel", Some(balatro_engine::item_gen::Edition::Negative));
    assert_eq!(g.joker_slots, 6);
    // ante 4 boss
    g.ante = 4;
    g.item_ctx.ante = 4;
    g.blind_states = [
        balatro_engine::game::BlindState::Defeated,
        balatro_engine::game::BlindState::Defeated,
        balatro_engine::game::BlindState::Select,
    ];
    g.blind_on_deck = BlindKind::Boss;
    g.select_blind();
    assert_eq!(g.blind.as_ref().unwrap().kind, BlindKind::Boss);
    g.blind.as_mut().unwrap().chips = 0.0;
    g.hands_left = 4;
    g.play(vec![0]);
    // eternal where the center allows it (Joker yes, Gros Michel no), the limit assigned 0 (not -jokers held)
    assert!(g.jokers[0].eternal);
    assert!(!g.jokers[1].eternal, "Gros Michel is not eternal_compat");
    assert_eq!(g.joker_slots, 0);
    assert_eq!(g.ante, 5);
    // losing the Negative one now gives -1
    assert!(g.sell_joker(1));
    assert_eq!(g.joker_slots, -1);
}

#[test]
fn typecast_does_not_fire_at_another_ante_or_on_a_small_blind() {
    let mut g = new("c_typecast_1");
    g.debug_add_joker("j_joker", None);
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 0.0;
    g.play(vec![0]);
    assert!(!g.jokers[0].eternal);
    assert_eq!(g.joker_slots, 5);
}
