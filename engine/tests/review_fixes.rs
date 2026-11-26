//! Regression tests for the engine fixes made after the adversarial review of
//! the start-kit package (the development log 12.13, "review follow-up").
//! Each fix is also covered against the real game by the `rev_*` / `fuzz:` /
//! `orbital:` scenarios of start_kit_parity.rs; the tests here pin the ones
//! the oracle scenarios reach only by luck (rental price, softlocked planets)
//! and give every fix a fast, self-contained check.

use balatro_engine::card::{Card, Enhancement, Suit};
use balatro_engine::content;
use balatro_engine::game::{Game, State};
use balatro_engine::item_gen::{get_current_pool, PoolType};

fn five_aces() -> Vec<Card> {
    [Suit::Hearts, Suit::Spades, Suit::Clubs, Suit::Diamonds, Suit::Hearts]
        .iter()
        .map(|&s| Card::new(14, s))
        .collect()
}

/// Start a run, select the small blind and win it with the hand `cards`
/// followed by 3 filler cards (positions 0..5 are played).
fn win_first_blind(g: &mut Game, cards: Vec<Card>) {
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 0.0;
    let mut hand = cards;
    while hand.len() < 8 {
        hand.push(Card::new(2, Suit::Clubs));
    }
    g.hand = hand;
    g.play(vec![0, 1, 2, 3, 4]);
}

/// F4: Planet X / Ceres / Eris stay out of every pool until their hand was
/// played (common_events.lua:2009), and come in once it was.
#[test]
fn softlocked_planet_enters_the_pool_after_its_hand_was_played() {
    let mut g = Game::new_run("PLANETX1");
    let mut rng = balatro_engine::rng::BalatroRng::new("poolprobe");
    let (pool, _) = get_current_pool(&mut rng, &g.item_ctx, PoolType::Planet, None, false, "pl1");
    assert!(!pool.iter().flatten().any(|k| *k == "c_planet_x"), "Planet X before the hand");
    // Five of a Kind (5 Aces, mixed suits).
    win_first_blind(&mut g, five_aces());
    assert!(g.item_ctx.played_hands.contains("Five of a Kind"));
    let (pool, _) = get_current_pool(&mut rng, &g.item_ctx, PoolType::Planet, None, false, "pl1");
    assert!(pool.iter().flatten().any(|k| *k == "c_planet_x"), "Planet X after the hand");
    assert!(!pool.iter().flatten().any(|k| *k == "c_ceres"), "Ceres needs a Flush House");
}

/// F1: a Mime owner is paid twice for a held Gold Card at the end of the round
/// (state_events.lua:187-205, card.lua:3387-3395); a Red Seal and a Mime stack.
#[test]
fn mime_doubles_held_gold_card_dollars() {
    let money = |mime: bool, red_seal: bool| -> f64 {
        let mut g = Game::new_run("MIMEGOLD");
        if mime {
            g.debug_add_joker("j_mime", None);
        }
        g.select_blind();
        g.blind.as_mut().unwrap().chips = 0.0;
        let mut gold = Card::new(9, Suit::Hearts);
        gold.enhancement = Enhancement::Gold;
        if red_seal {
            gold.seal = Some(balatro_engine::card::Seal::Red);
        }
        let mut hand = five_aces();
        hand.push(gold);
        while hand.len() < 8 {
            hand.push(Card::new(2, Suit::Clubs));
        }
        g.hand = hand;
        g.play(vec![0, 1, 2, 3, 4]);
        assert_eq!(g.state, State::RoundEval);
        g.dollars
    };
    let base = money(false, false);
    assert_eq!(money(true, false), base + 3.0, "Mime: second Gold Card payout");
    assert_eq!(money(false, true), base + 3.0, "Red Seal: second Gold Card payout");
    assert_eq!(money(true, true), base + 6.0, "Mime and Red Seal: three payouts");
}

/// F2: Erosion counts against `G.GAME.starting_deck_size` (game.lua:2375), the
/// size of the deck the run really started with: 40 on the Abandoned deck.
#[test]
fn starting_deck_size_is_the_built_deck() {
    for (i, b) in content::BACKS.iter().take(15).enumerate() {
        let g = Game::new_run_deck_staked("ERODED1", None, Default::default(), 1, i as u8);
        let want = if b.key == "b_abandoned" { 40 } else { 52 };
        assert_eq!(g.starting_deck_size, want, "{}", b.key);
        assert_eq!(g.joker_globals(&[]).starting_deck_size, want, "{}", b.key);
    }
}

/// F3: a rental shop joker costs $1 whatever a discount voucher does
/// (`if self.ability.rental then self.cost = 1`, card.lua:381 inside the
/// set_cost sweep the voucher triggers, card.lua:1917-1923).
#[test]
fn rental_shop_joker_keeps_its_flat_price_after_a_discount_voucher() {
    let mut g = Game::new_run_deck_staked("RENTAL01", None, Default::default(), 8, 0);
    win_first_blind(&mut g, five_aces());
    g.cash_out();
    assert_eq!(g.state, State::Shop);
    g.dollars = 200.0;
    {
        let shop = g.shop.as_mut().unwrap();
        assert!(shop.jokers.len() >= 2);
        shop.jokers[0].rental = true;
        shop.jokers[0].cost = 1;
        let v = shop.voucher.as_mut().unwrap();
        v.center_key = "v_clearance_sale".to_string();
        v.cost = 10;
    }
    g.item_ctx.used_vouchers.remove("v_clearance_sale");
    let other_before = g.shop.as_ref().unwrap().jokers[1].cost;
    assert!(g.buy_voucher());
    let shop = g.shop.as_ref().unwrap();
    assert_eq!(shop.jokers[0].cost, 1, "rental joker price after Clearance Sale");
    assert!(shop.jokers[1].cost < other_before, "the ordinary joker got the discount");
}

/// F7: a perishable joker whose tally hits 0 ends its add_to_deck effects at
/// once (set_debuff -> remove_from_deck(true), card.lua:527-531): Juggler's
/// hand size goes away at the end of that round, and selling the debuffed
/// joker later does not remove it a second time.
#[test]
fn expired_perishable_juggler_drops_its_hand_size_once() {
    let mut g = Game::new_run("PERISH01");
    g.debug_add_joker("j_juggler", None);
    assert_eq!(g.hand_size, 9);
    g.jokers[0].perishable = true;
    g.jokers[0].perish_tally = 1;
    win_first_blind(&mut g, five_aces());
    assert_eq!(g.state, State::RoundEval);
    assert!(g.jokers[0].debuff);
    assert_eq!(g.hand_size, 8, "Juggler's +1 ended with its tally");
    g.cash_out();
    assert!(g.sell_joker(0));
    assert_eq!(g.hand_size, 8, "selling the expired joker must not subtract again");
}

/// Set_ability replaces the ability table, which drops `played_this_ante`
/// (card.lua:223-250): Midas Mask and Vampire clear it on the cards they change.
#[test]
fn midas_and_vampire_drop_the_played_this_ante_flag() {
    use balatro_engine::jokers_wave6b::{midas_before, vampire_before};
    let mut jk = balatro_engine::jokers::Joker::by_key("j_vampire").unwrap();
    let mut play = vec![Card::new(13, Suit::Hearts), Card::new(5, Suit::Spades)];
    play[0].played_this_ante = true;
    play[1].played_this_ante = true;
    play[1].enhancement = Enhancement::Bonus;
    midas_before(&mut play, &[0, 1], false);
    assert_eq!(play[0].enhancement, Enhancement::Gold);
    assert!(!play[0].played_this_ante, "Midas Mask: face card");
    assert!(play[1].played_this_ante, "not a face card: untouched");
    vampire_before(&mut jk, &mut play, &[0, 1]);
    assert_eq!(play[1].enhancement, Enhancement::None);
    assert!(!play[1].played_this_ante, "Vampire: enhanced card");
}
