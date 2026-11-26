//! Unit tests of the decision rules, each built from a constructed state.
//! (The full-game legality, fairness and path-equivalence tests live in
//! `engine-py/tests/expert_tests.rs`, where the real env masks exist.)

use crate::act::{kind, ty, Act, Legal};
use crate::cons;
use crate::cx::{Cx, Memory};
use crate::jokerval::offer_value;
use crate::params::Params;
use crate::reason::Rule;
use crate::view::PublicView;
use crate::{blind, packs, shop};
use balatro_engine::game::{Game, PackItem, PackState, State};
use balatro_engine::item_gen::GenCard;

fn gcard(key: &str, cost: i64) -> GenCard {
    GenCard {
        center_key: key.to_string(),
        front_key: None,
        edition: None,
        cost,
        todo_pick: None,
        eternal: false,
        perishable: false,
        rental: false,
        seq: 0,
        couponed: false,
    }
}

/// A shop state after the small blind at ante 1.
fn shop_state(seed: &str) -> Game {
    let mut g = Game::new_run(seed);
    g.select_blind();
    g.chips = 1.0e9;
    let t = g.preview_subsets();
    let best = (0..t.len()).filter(|&i| t[i].valid).max_by(|&a, &b| t[a].score.partial_cmp(&t[b].score).unwrap()).unwrap();
    g.play(balatro_engine::preview::SUBSETS[best].to_vec());
    assert_eq!(g.state, State::RoundEval);
    g.cash_out();
    assert_eq!(g.state, State::Shop);
    g
}

/// Approximation of the env masks for shop states (enough for these tests).
fn legal_shop(g: &Game) -> Legal {
    let mut l = Legal::default();
    l.action_type[ty::END_SHOP] = true;
    let shop = g.shop.as_ref().unwrap();
    let free = (g.jokers.len() as i64) < g.joker_slots;
    for (i, c) in shop.jokers.iter().enumerate().take(6) {
        let set = balatro_engine::item_gen::center_set(&c.center_key).unwrap_or("Default");
        let afford = c.cost as f64 <= g.dollars - g.bankrupt_at;
        l.shop_buy[i] = afford && (set != "Joker" || free);
        l.shop_buy_and_use[i] = afford && matches!(set, "Planet");
    }
    if let Some(v) = &shop.voucher {
        l.shop_buy[6] = v.cost as f64 <= g.dollars - g.bankrupt_at;
    }
    for (i, p) in shop.boosters.iter().enumerate().take(2) {
        l.pack_open[i] = p.cost as f64 <= g.dollars - g.bankrupt_at;
    }
    l.action_type[ty::REROLL] = g.dollars - g.bankrupt_at >= g.reroll_cost;
    for i in 0..g.jokers.len() {
        l.joker_sell[i] = !g.jokers[i].eternal;
        l.joker_move[i] = true;
    }
    l.action_type[ty::MOVE_JOKER] = g.jokers.len() >= 2;
    l
}

fn decide_shop(g: &Game, legal: &Legal, kinds: u32) -> (Act, Rule) {
    let p = Params::default();
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(g), legal, p: &p, mem: &mut mem, kinds };
    let o = shop::decide(&mut cx);
    (o.act, o.rule)
}

#[test]
fn blind_skips_for_investment_only_with_a_board_that_can_clear_the_ante() {
    let mut g = Game::new_run("RULE0001");
    let mut legal = Legal::default();
    legal.action_type[ty::SELECT_BLIND] = true;
    legal.action_type[ty::SKIP_BLIND] = true;
    g.tag_small = "tag_investment".into();
    let p = Params::default();
    // no jokers: the board cannot beat the boss, so play the blind
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    assert_eq!(blind::decide(&mut cx).act, Act::SelectBlind);
    // a strong board: skip
    for k in ["j_cavendish", "j_cavendish", "j_joker", "j_joker", "j_gros_michel"] {
        g.debug_add_joker(k, None);
    }
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    let o = blind::decide(&mut cx);
    assert_eq!((o.act, o.rule), (Act::SkipBlind, Rule::BlindSkipTag));
    // a tag that prices below payout + shop + margin is not worth a skip
    g.tag_small = "tag_negative".into();
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    assert_eq!(blind::decide(&mut cx).act, Act::SelectBlind);
}

#[test]
fn blind_tag_values_follow_the_card_text() {
    let mut g = Game::new_run("RULE0002");
    g.dollars = 18.0;
    let legal = Legal::default();
    let p = Params::default();
    let mut mem = Memory::default();
    let cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    use balatro_engine::game::BlindKind;
    assert_eq!(blind::tag_value(&cx, "tag_economy", BlindKind::Small), 18.0);
    assert_eq!(blind::tag_value(&cx, "tag_investment", BlindKind::Small), 25.0);
    assert_eq!(blind::tag_value(&cx, "tag_skip", BlindKind::Small), 5.0);
    // the 16 tags beyond the original 8 are priced since the tag wave
    assert!(blind::tag_value(&cx, "tag_negative", BlindKind::Small) > 10.0);
    assert!(blind::tag_value(&cx, "tag_charm", BlindKind::Small) > 4.0);
}

#[test]
fn every_modeled_tag_is_priced_without_nonsense() {
    let g = Game::new_run("RULE0004");
    let legal = Legal::default();
    let p = Params::default();
    let mut mem = Memory::default();
    let cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    use balatro_engine::game::{BlindKind, MODELED_TAGS};
    for t in MODELED_TAGS {
        assert!(crate::knowledge::tag_modeled(t), "{t}");
        let v = blind::tag_value(&cx, t, BlindKind::Small);
        assert!(v.is_finite() && v >= 0.0, "{t} {v}");
        // counters are zero on a fresh run (Handy, Garbage), Double needs a second tag,
        // Orbital depends on the hand; everything else has a positive price
        if !matches!(t, "tag_handy" | "tag_garbage" | "tag_double" | "tag_orbital" | "tag_economy") {
            assert!(v > 0.0, "{t} is not priced");
        }
    }
    // TagOther = 0 restores "never skip for the pack / edition / joker tags"
    let mut p0 = Params::default();
    p0.set(crate::params::P::TagOther, 0.0);
    let cx0 = Cx { v: PublicView::new(&g), legal: &legal, p: &p0, mem: &mut Memory::default(), kinds: kind::ALL };
    assert_eq!(blind::tag_value(&cx0, "tag_negative", BlindKind::Small), 0.0);
}

/// Defaults with the boss-aware adequacy switched on (it is off by default: it
/// measured null on TUNE, see README "Measured").
fn boss_on() -> Params {
    let mut p = Params::default();
    p.set(crate::params::P::BossPace, 1.0);
    p.set(crate::params::P::BossHands, 1.0);
    p
}

fn adequacy_under(g: &Game, p: &Params, boss: &str) -> f64 {
    let legal = Legal::default();
    let mut mem = Memory::default();
    let cx = Cx { v: PublicView::new(g), legal: &legal, p, mem: &mut mem, kinds: kind::ALL };
    // same typical score and requirement for every boss: only the boss rules differ
    crate::economy::adequacy_vs(&cx, 1000.0, 1000.0, Some(boss))
}

#[test]
fn adequacy_counts_the_hands_a_boss_leaves() {
    // The review's finding: the ESP rated itself ~2.0 adequate against The Needle (one hand)
    // because adequacy counted four.
    let g = Game::new_run("RULE0101");
    let hpr = g.round_resets_hands as f64;
    let p = boss_on();
    let hook = adequacy_under(&g, &p, "bl_hook");
    let needle = adequacy_under(&g, &p, "bl_needle");
    let plain = crate::knowledge::boss_pace("bl_hook").1;
    assert!((needle / hook - plain.recip() / hpr).abs() < 1e-9, "needle {needle} hook {hook}");
    assert!(needle < 0.3 * hook);
    // Flint halves the base score, Water takes the discards: both lower than an inert boss
    assert!(adequacy_under(&g, &p, "bl_flint") < adequacy_under(&g, &p, "bl_ox"));
    assert!(adequacy_under(&g, &p, "bl_water") < adequacy_under(&g, &p, "bl_ox"));
    // BossPace = 0 ignores boss rules (the v0 behaviour)
    let mut p0 = Params::default();
    p0.set(crate::params::P::BossPace, 0.0);
    p0.set(crate::params::P::BossHands, 0.0);
    assert!((adequacy_under(&g, &p0, "bl_needle") - adequacy_under(&g, &p0, "bl_ox")).abs() < 1e-12);
}

#[test]
fn a_board_that_clears_four_hands_does_not_skip_into_the_needle() {
    let mut legal = Legal::default();
    legal.action_type[ty::SELECT_BLIND] = true;
    legal.action_type[ty::SKIP_BLIND] = true;
    let mut g = Game::new_run("RULE0102");
    g.tag_small = "tag_investment".into();
    for k in ["j_cavendish", "j_cavendish", "j_joker", "j_joker", "j_gros_michel"] {
        g.debug_add_joker(k, None);
    }
    let adequacy = |g: &Game| {
        let p = boss_on();
        let mut mem = Memory::default();
        let cx = Cx { v: PublicView::new(g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
        let t = crate::view::calc::typical_score(&cx.v, &[]);
        use balatro_engine::game::BlindKind;
        crate::economy::adequacy_of_blind(&cx, t, BlindKind::Boss)
            .min(crate::economy::adequacy_of_blind(&cx, t, BlindKind::Big))
    };
    g.boss = "bl_hook".into();
    let with_hook = adequacy(&g);
    g.boss = "bl_needle".into();
    let with_needle = adequacy(&g);
    assert!(with_needle < with_hook, "{with_needle} vs {with_hook}");
    // a skip bar between the two: skip before the Hook, play before the Needle
    let mut p = boss_on();
    p.set(crate::params::P::SkipMinAdequacy, ((with_hook + with_needle) / 2.0) as f32);
    let decide = |g: &Game| {
        let mut mem = Memory::default();
        let mut cx = Cx { v: PublicView::new(g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
        blind::decide(&mut cx).act
    };
    assert_eq!(decide(&g), Act::SelectBlind);
    g.boss = "bl_hook".into();
    assert_eq!(decide(&g), Act::SkipBlind);
}

#[test]
fn the_reserve_shrinks_before_a_boss_the_board_cannot_beat() {
    // Spend, do not hoard, when the boss on deck is out of reach.
    let mut g = shop_state("RULE0103");
    g.ante = 4;
    g.dollars = 80.0;
    for k in ["j_cavendish", "j_joker", "j_gros_michel"] {
        g.debug_add_joker(k, None);
    }
    let legal = Legal::default();
    let reserve_of = |g: &Game, adeq_spend: f32| {
        let mut p = boss_on();
        p.set(crate::params::P::AdeqSpend, adeq_spend);
        let mut mem = Memory::default();
        let mut cx = Cx { v: PublicView::new(g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
        crate::economy::reserve(&mut cx)
    };
    g.boss = "bl_hook".into();
    assert!(g.blind_requirements().boss_known, "the shop after the small blind knows the boss");
    let mut strict = false;
    for a in [1.2f32, 2.0, 3.0, 4.0] {
        let hook = reserve_of(&g, a);
        g.boss = "bl_needle".into();
        let needle = reserve_of(&g, a);
        g.boss = "bl_hook".into();
        assert!(needle <= hook, "AdeqSpend {a}: {needle} vs {hook}");
        strict |= needle < hook;
    }
    assert!(strict, "no AdeqSpend made the Needle shrink the reserve");
}

#[test]
fn the_shop_buys_a_voucher_tag_voucher_from_its_extra_row() {
    let mut g = shop_state("RULE0104");
    g.dollars = 40.0;
    {
        let shop = g.shop.as_mut().unwrap();
        shop.jokers.clear();
        shop.boosters.clear();
        shop.voucher = None;
        shop.extra_vouchers = vec![gcard("v_grabber", 10)];
    }
    let mut legal = legal_shop(&g);
    legal.shop_buy[crate::act::SHOP_EXTRA_VOUCHER_ROW0] = true;
    let (act, rule) = decide_shop(&g, &legal, kind::ALL);
    assert_eq!((act, rule), (Act::Buy(crate::act::SHOP_EXTRA_VOUCHER_ROW0), Rule::ShopBuyVoucher));
}

#[test]
fn shop_buys_a_strong_joker_and_leaves_when_nothing_is_worth_it() {
    let mut g = shop_state("RULE0003");
    g.dollars = 30.0;
    g.shop.as_mut().unwrap().jokers = vec![gcard("j_cavendish", 4)];
    g.shop.as_mut().unwrap().voucher = None;
    g.shop.as_mut().unwrap().boosters.clear();
    let legal = legal_shop(&g);
    let (a, r) = decide_shop(&g, &legal, kind::ALL);
    assert_eq!((a, r), (Act::Buy(0), Rule::ShopBuyJoker));
    // nothing on offer, little money: leave
    let mut g = shop_state("RULE0003");
    g.dollars = 3.0;
    g.shop.as_mut().unwrap().jokers.clear();
    g.shop.as_mut().unwrap().voucher = None;
    g.shop.as_mut().unwrap().boosters.clear();
    let legal = legal_shop(&g);
    assert_eq!(decide_shop(&g, &legal, kind::ALL).0, Act::EndShop);
}

#[test]
fn shop_sells_a_destructive_joker() {
    let mut g = shop_state("RULE0004");
    g.debug_add_joker("j_ceremonial", None);
    g.shop.as_mut().unwrap().jokers.clear();
    let legal = legal_shop(&g);
    let (a, r) = decide_shop(&g, &legal, kind::ALL);
    assert_eq!((a, r), (Act::SellJoker(0), Rule::ShopSellWeak));
}

#[test]
fn shop_buys_a_top_voucher() {
    let mut g = shop_state("RULE0005");
    g.dollars = 40.0;
    g.shop.as_mut().unwrap().jokers.clear();
    g.shop.as_mut().unwrap().boosters.clear();
    g.shop.as_mut().unwrap().voucher = Some(gcard("v_grabber", 10));
    let legal = legal_shop(&g);
    assert_eq!(decide_shop(&g, &legal, kind::ALL), (Act::Buy(6), Rule::ShopBuyVoucher));
}

#[test]
fn hand_size_above_the_nameable_slots_is_not_bought() {
    // The env names only 8 hand slots: Paint Brush / Palette and the hand-size
    // jokers are a handicap here, so the shop passes them even with money to spare.
    let mut g = shop_state("RULE0012");
    g.dollars = 60.0;
    {
        let shop = g.shop.as_mut().unwrap();
        shop.jokers.clear();
        shop.boosters.clear();
        shop.voucher = Some(gcard("v_paint_brush", 10));
        shop.jokers.push(gcard("j_juggler", 4));
        shop.jokers.push(gcard("j_troubadour", 6));
    }
    let legal = legal_shop(&g);
    let p = Params::default();
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    assert!(shop::voucher_value(&cx, "v_paint_brush") < 10.0);
    assert!(shop::voucher_value(&cx, "v_grabber") > 10.0);
    for k in ["j_juggler", "j_troubadour", "j_turtle_bean"] {
        let v = offer_value(&mut cx, k, None, false, false, false);
        assert!(v < p.f(crate::params::P::MinJokerValue), "{k}: {v}");
    }
    let (a, r) = decide_shop(&g, &legal, kind::ALL);
    assert!(!matches!(r, Rule::ShopBuyVoucher | Rule::ShopBuyJoker), "{a:?} {r:?}");
}

#[test]
fn shop_buys_a_tier_one_voucher_with_money_to_spare() {
    // Clearance Sale / Overstock / Wasteful ... are worth more than their $10
    // (VoucherTier1): v1 never bought one, v2 does (HOLD-2000 +0.026).
    let mut g = shop_state("RULE0013");
    g.dollars = 40.0;
    g.shop.as_mut().unwrap().jokers.clear();
    g.shop.as_mut().unwrap().boosters.clear();
    g.shop.as_mut().unwrap().voucher = Some(gcard("v_clearance_sale", 10));
    let legal = legal_shop(&g);
    assert_eq!(decide_shop(&g, &legal, kind::ALL), (Act::Buy(6), Rule::ShopBuyVoucher));
}

#[test]
fn shop_rerolls_only_with_spare_money() {
    let mut g = shop_state("RULE0006");
    g.shop.as_mut().unwrap().jokers.clear();
    g.shop.as_mut().unwrap().voucher = None;
    g.shop.as_mut().unwrap().boosters.clear();
    g.dollars = 40.0;
    let legal = legal_shop(&g);
    assert_eq!(decide_shop(&g, &legal, kind::ALL).1, Rule::ShopReroll);
    g.dollars = 6.0;
    let legal = legal_shop(&g);
    assert_eq!(decide_shop(&g, &legal, kind::ALL).0, Act::EndShop);
}

#[test]
fn stake_stickers_lower_a_jokers_value() {
    let g = shop_state("RULE0007");
    let legal = legal_shop(&g);
    let p = Params::default();
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    let plain = offer_value(&mut cx, "j_green_joker", None, false, false, false);
    let perishable = offer_value(&mut cx, "j_green_joker", None, false, true, false);
    let rental = offer_value(&mut cx, "j_green_joker", None, false, false, true);
    assert!(perishable < plain && rental < plain, "{plain} {perishable} {rental}");
}

#[test]
fn decay_flat_and_xmult_knowledge_moves_values_the_right_way() {
    use crate::params::P;
    let mut g = shop_state("RULE0011");
    g.ante = 4;
    let legal = legal_shop(&g);
    let value = |p: &Params, key: &str| {
        let mut mem = Memory::default();
        let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p, mem: &mut mem, kinds: kind::ALL };
        offer_value(&mut cx, key, None, false, false, false)
    };
    // p0: the four knobs neutral (the v0 valuation); p: on
    let mut p0 = Params::default();
    p0.set(P::DecayWeight, 0.0);
    p0.set(P::ShopStateFrac, 1.0);
    p0.set(P::FlatFade, 0.0);
    p0.set(P::XmultBonus, 0.0);
    let mut p = Params::default();
    p.set(P::DecayWeight, 1.0);
    p.set(P::ShopStateFrac, 0.6);
    p.set(P::FlatFade, 0.1);
    p.set(P::XmultBonus, 10.0);
    // decaying (Popcorn), flattered (Blue Joker) and flat (Jolly) jokers lose value; xmult gains
    for k in ["j_popcorn", "j_blue_joker", "j_jolly"] {
        let (a, b) = (value(&p0, k), value(&p, k));
        assert!(a <= 0.0 || b < a, "{k}: {a} -> {b}");
    }
    assert!((value(&p, "j_cavendish") - value(&p0, "j_cavendish") - 10.0).abs() < 1e-9);
    // a joker none of the classes touch is unchanged
    assert_eq!(value(&p, "j_green_joker"), value(&p0, "j_green_joker"));
    // neutral defaults: the v0 valuation
    assert_eq!(crate::jokerval::calc_factor(
        &Cx { v: PublicView::new(&g), legal: &legal, p: &p0, mem: &mut Memory::default(), kinds: kind::ALL },
        "j_popcorn"), 1.0);
}

#[test]
fn jokers_are_seated_in_the_engines_order_when_the_host_leaves_it_to_us() {
    let mut g = shop_state("RULE0008");
    g.debug_add_joker("j_cavendish", None);
    g.debug_add_joker("j_joker", None);
    g.shop.as_mut().unwrap().jokers.clear();
    g.shop.as_mut().unwrap().voucher = None;
    g.shop.as_mut().unwrap().boosters.clear();
    g.dollars = 0.0;
    let legal = legal_shop(&g);
    // xmult before +mult is the wrong way round
    let (a, r) = decide_shop(&g, &legal, kind::ALL);
    assert_eq!(r, Rule::ShopMoveJoker, "{a:?}");
    // the host that keeps ordering for itself gets none
    assert_eq!(decide_shop(&g, &legal, kind::ALL & !kind::ORDER).0, Act::EndShop);
}

#[test]
fn consumable_plans() {
    let mut g = Game::new_run("RULE0009");
    g.select_blind();
    let legal = Legal::default();
    let p = Params::default();
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    // planets are always used
    assert!(cons::plan(&mut cx, "c_pluto", false, Some((0, 0))).unwrap().value > 0.0);
    // Hermit needs money to double
    assert!(cons::plan(&mut cx, "c_hermit", false, Some((0, 0))).is_none());
    // enhancement tarots take face-up hand cards, at most their limit
    let pl = cons::plan(&mut cx, "c_empress", true, Some((1, 2))).unwrap();
    assert!(!pl.targets.is_empty() && pl.targets.len() <= 2 && pl.targets.iter().all(|&i| i < 8));
    // Hanged Man thins only a big deck: this one has 52 cards, so it may act, but
    // never on more than 2 cards
    if let Some(pl) = cons::plan(&mut cx, "c_hanged_man", true, Some((1, 2))) {
        assert!(pl.targets.len() <= 2);
    }
    // gambles are never used
    assert!(cons::plan(&mut cx, "c_ankh", true, Some((0, 0))).is_none());
    assert!(cons::plan(&mut cx, "c_hex", true, Some((0, 0))).is_none());
    drop(cx);
    g.dollars = 20.0;
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    assert!(cons::plan(&mut cx, "c_hermit", false, Some((0, 0))).is_some());
}

#[test]
fn celestial_pack_value_is_the_expected_best_planet_and_planets_grow_with_the_ante() {
    use crate::params::P;
    let mut g = shop_state("RULE0012");
    g.shop.as_mut().unwrap().jokers.clear();
    let legal = legal_shop(&g);
    let mut p = Params::default();
    p.set(P::CelestialCalc, 1.0);
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    // the pool: the nine base planets (no secret hand played yet)
    let pool = cons::celestial_pool(&cx);
    assert_eq!(pool.len(), 9, "{pool:?}");
    let vals: Vec<f64> = pool.iter().map(|k| cons::planet_gain(&mut cx, k)).collect();
    let (lo, hi) = (vals.iter().cloned().fold(f64::INFINITY, f64::min), vals.iter().cloned().fold(0.0, f64::max));
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    // the best of 3 lies between the pool mean and the pool max; bigger packs are worth more
    let n = cons::celestial_pack_ev(&mut cx, 3, 1);
    let j = cons::celestial_pack_ev(&mut cx, 5, 1);
    let m = cons::celestial_pack_ev(&mut cx, 5, 2);
    assert!(mean <= n + 1e-9 && n <= hi + 1e-9 && n >= lo, "{mean} {n} {hi}");
    assert!(j >= n - 1e-9 && m >= j - 1e-9, "{n} {j} {m}");
    // a pack shows all nine at most: choose 1 of 9 is the max
    assert!((cons::celestial_pack_ev(&mut cx, 9, 1) - hi).abs() < 1e-9);
    assert!((shop::shop_pack_value(&mut cx, "p_celestial_normal_1") - n).abs() < 1e-9);
    // off (the default): the PackCelestial table
    drop(cx);
    let p0 = Params::default();
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p0, mem: &mut mem, kinds: kind::ALL };
    assert_eq!(shop::shop_pack_value(&mut cx, "p_celestial_normal_1"), shop::pack_value(&cx, "p_celestial_normal_1"));
    // a held planet cannot be shown again
    drop(cx);
    g.debug_add_consumable("c_pluto");
    let mut mem = Memory::default();
    let cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    assert!(!cons::celestial_pool(&cx).contains(&"c_pluto"));
    drop(cx);
    // PlanetAnteGain: at ante 5 a planet gets the jokers' per-ante growth
    g.consumables.clear();
    g.ante = 5;
    let gain = |p: &Params| {
        let mut mem = Memory::default();
        let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p, mem: &mut mem, kinds: kind::ALL };
        cons::planet_gain(&mut cx, "c_mercury") - 1.0
    };
    let mut pa = Params::default();
    pa.set(P::PlanetAnteGain, 1.0);
    let mut pz = Params::default();
    pz.set(P::PlanetAnteGain, 0.0);
    let f = 1.0 + pa.f(P::CalcAnteGain) * 4.0;
    let (a, b) = (gain(&pz), gain(&pa));
    assert!(a > 0.0 && (b - a * f).abs() < 1e-9 * f.max(1.0) * a.max(1.0), "{a} {b} {f}");
}

#[test]
fn glyph_and_suit_tarot_knobs() {
    use crate::params::P;
    let g = shop_state("RULE0013");
    let legal = legal_shop(&g);
    let p0 = Params::default();
    let mut pt = Params::default();
    pt.set(P::GlyphValue, -1.0);
    let mut p = Params::default();
    p.set(P::GlyphValue, 5.0);
    p.set(P::SuitTarot, 0.0);
    let mut mem = Memory::default();
    let cxt = Cx { v: PublicView::new(&g), legal: &legal, p: &pt, mem: &mut mem, kinds: kind::ALL };
    // -1: Hieroglyph at its tier-0 value; v3 default (5): below its $10 price
    assert_eq!(shop::voucher_value(&cxt, "v_hieroglyph"), pt.f(P::VoucherTier0));
    drop(cxt);
    let mut mem = Memory::default();
    let cx0 = Cx { v: PublicView::new(&g), legal: &legal, p: &p0, mem: &mut mem, kinds: kind::ALL };
    assert!(shop::voucher_value(&cx0, "v_hieroglyph") < 10.0);
    let g1 = shop::voucher_value(&cx0, "v_grabber");
    drop(cx0);
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    assert_eq!(shop::voucher_value(&cx, "v_petroglyph"), 5.0);
    assert_eq!(shop::voucher_value(&cx, "v_grabber"), g1);
    drop(cx);
    // SuitTarot: on a dealt hand the main suit's tarot is planned by default, never with 0
    let mut h = Game::new_run("RULE0009");
    h.select_blind();
    let l = Legal::default();
    let planned = |p: &Params| {
        let mut mem = Memory::default();
        let mut cx = Cx { v: PublicView::new(&h), legal: &l, p, mem: &mut mem, kinds: kind::ALL };
        ["c_star", "c_moon", "c_sun", "c_world"].iter().filter(|k| cons::plan(&mut cx, k, true, Some((1, 3))).is_some()).count()
    };
    assert_eq!(planned(&p0), 1);
    assert_eq!(planned(&p), 0);
    // BuffoonFullFrac: a Buffoon pack with every slot full keeps that share of its value
    let mut f = g.clone();
    while (f.jokers.len() as i64) < f.joker_slots {
        f.debug_add_joker("j_joker", None);
    }
    let mut pb = Params::default();
    pb.set(P::BuffoonFullFrac, 0.8);
    let mut mem = Memory::default();
    let cx = Cx { v: PublicView::new(&f), legal: &legal, p: &pb, mem: &mut mem, kinds: kind::ALL };
    let full = shop::pack_value(&cx, "p_buffoon_normal_1");
    assert!((full - pb.f(P::BuffoonFullFrac) * pb.f(P::PackBuffoon)).abs() < 1e-9, "{full}");
}

#[test]
fn packs_take_the_planet_and_skip_gambles() {
    let mut g = shop_state("RULE0010");
    let pack = |keys: &[&str], kind: &'static str| PackState {
        key: "p_test".into(),
        kind,
        choices_left: 1,
        cards: keys.iter().map(|k| PackItem { card: gcard(k, 0), seal: None }).collect(),
        hand_dealt: false,
        interrupt: State::Shop,
    };
    g.pack = Some(pack(&["c_pluto", "c_jupiter"], "Celestial"));
    g.state = State::PackOpen;
    let mut legal = Legal::default();
    legal.action_type[ty::PICK_PACK_CARD] = true;
    legal.action_type[ty::SKIP_PACK] = true;
    legal.pack_pick[0] = true;
    legal.pack_pick[1] = true;
    let p = Params::default();
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    let o = packs::decide(&mut cx);
    assert!(matches!(o.act, Act::PickPack(_, _)) && o.rule == Rule::PackPickPlanet, "{o:?}");
    g.pack = Some(pack(&["c_ankh", "c_hex"], "Spectral"));
    let mut mem = Memory::default();
    let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: kind::ALL };
    assert_eq!(packs::decide(&mut cx).act, Act::SkipPack);
}
