//! The challenge start in the engine: the Challenge Deck, the replaced start parameters, the kit with its
//! pinned joker, the restrictions, the signed joker slots (the development log 29.26). The oracle comparisons
//! (the same runs through the real game) are `joker_branch_parity.rs::challenge_scenarios_match_the_oracle` and
//! `challenge_pool_parity.rs`; this file pins the facts a reader can check against challenges.lua by eye.

use balatro_engine::card::{Edition as CEdition, Enhancement, Seal};
use balatro_engine::challenge::{banned_keys, challenge_by_id, CHALLENGES, CHALLENGE_DECK_IDX};
use balatro_engine::game::{Game, State};
use balatro_engine::item_gen::Edition;

fn new(id: &str) -> Game {
    Game::new_run_challenge_id(id, "CHENGINE")
}

#[test]
fn every_challenge_starts_on_the_challenge_deck_at_white_stake() {
    for def in CHALLENGES {
        let g = new(def.id);
        assert_eq!(g.deck_id, CHALLENGE_DECK_IDX, "{}", def.id);
        assert_eq!(balatro_engine::content::BACKS[g.deck_id as usize].key, "b_challenge");
        assert_eq!(g.stake, 1, "{}", def.id);
        assert_eq!(g.state, State::BlindSelect, "{}", def.id);
        assert_eq!(g.challenge.as_ref().unwrap().def.id, def.id);
        assert_eq!(g.ante, 1);
    }
}

/// The start parameters, from challenges.lua: (id, hands, discards, dollars, hand size, joker slots incl.
/// the Negative kit jokers, consumable slots). Base (`get_starting_params`): 4 / 3 (the Challenge Deck is NOT
/// the Red deck) / $4 / 8 / 5 / 2.
#[test]
fn start_parameters_replace_the_defaults() {
    let want: &[(&str, u32, u32, f64, i64, i64, usize)] = &[
        ("c_omelette_1", 4, 3, 4.0, 8, 5, 2),
        ("c_city_1", 4, 3, 4.0, 8, 5, 2),
        ("c_rich_1", 4, 3, 100.0, 8, 5, 2),
        ("c_knife_1", 4, 3, 4.0, 8, 5, 2),
        ("c_xray_1", 4, 3, 4.0, 8, 5, 2),
        ("c_mad_world_1", 4, 3, 4.0, 8, 6, 2), // Pareidolia is Negative
        ("c_luxury_1", 4, 3, 4.0, 10, 5, 2),
        ("c_non_perishable_1", 4, 3, 4.0, 8, 5, 2),
        ("c_medusa_1", 4, 3, 4.0, 8, 5, 2),
        ("c_double_nothing_1", 4, 3, 4.0, 8, 5, 2),
        ("c_typecast_1", 4, 3, 4.0, 8, 5, 2),
        ("c_inflation_1", 4, 3, 4.0, 8, 5, 2),
        ("c_bram_poker_1", 4, 3, 4.0, 8, 5, 2),
        ("c_fragile_1", 4, 3, 4.0, 8, 7, 2), // two Negative Oops! All 6s
        ("c_monolith_1", 4, 3, 4.0, 8, 6, 2), // Negative Marble Joker
        ("c_blast_off_1", 2, 2, 4.0, 8, 4, 2),
        ("c_five_card_1", 4, 6, 4.0, 5, 7, 2),
        ("c_golden_needle_1", 1, 6, 10.0, 8, 5, 2),
        ("c_cruelty_1", 4, 3, 4.0, 8, 3, 2),
        ("c_jokerless_1", 4, 3, 4.0, 8, 0, 2),
    ];
    assert_eq!(want.len(), 20);
    for &(id, hands, discards, dollars, hand_size, slots, cons) in want {
        let g = new(id);
        assert_eq!(g.hands_left, hands, "{id}: hands");
        assert_eq!(g.round_resets_hands, hands, "{id}: round_resets hands");
        assert_eq!(g.discards_left, discards, "{id}: discards");
        assert_eq!(g.round_resets_discards, discards, "{id}: round_resets discards");
        assert_eq!(g.dollars, dollars, "{id}: dollars");
        assert_eq!(g.hand_size, hand_size, "{id}: hand size");
        assert_eq!(g.joker_slots, slots, "{id}: joker slots");
        assert_eq!(g.consumable_slots, cons, "{id}: consumable slots");
    }
}

#[test]
fn the_kit_is_built_in_order_with_stickers() {
    let g = new("c_mad_world_1");
    let keys: Vec<&str> = g.joker_meta.iter().map(|m| m.key.as_str()).collect();
    assert_eq!(keys, ["j_pareidolia", "j_business"]);
    assert_eq!(g.jokers[0].edition, Some(CEdition::Negative));
    assert!(g.jokers[0].eternal && g.jokers[1].eternal);
    // Bram Poker: Vampire, two Tarots, two vouchers (Magic Trick, Illusion): consumables in order, vouchers applied
    let g = new("c_bram_poker_1");
    let cons: Vec<&str> = g.consumables.iter().map(|c| c.key.as_str()).collect();
    assert_eq!(cons, ["c_empress", "c_emperor"]);
    assert!(g.item_ctx.used_vouchers.contains("v_magic_trick") && g.item_ctx.used_vouchers.contains("v_illusion"));
    // the first shop voucher is drawn from a pool that already excludes them
    assert_ne!(g.voucher, "v_magic_trick");
    assert_ne!(g.voucher, "v_illusion");
    // Rich get Richer: Seed Money and Money Tree raise the interest cap (+ $50 each: 25 -> 50 -> 100)
    let g = new("c_rich_1");
    assert_eq!(g.interest_cap, 100.0);
}

#[test]
fn only_on_a_knifes_edge_pins_a_joker() {
    for def in CHALLENGES {
        let g = new(def.id);
        let pinned = g.jokers.iter().filter(|j| j.pinned).count();
        assert_eq!(pinned, usize::from(def.id == "c_knife_1"), "{}", def.id);
    }
    let g = new("c_knife_1");
    assert!(g.jokers[0].pinned && g.jokers[0].eternal);
    assert_eq!(g.jokers[0].kind.key(), "j_ceremonial");
}

#[test]
fn the_pinned_joker_stays_leftmost() {
    let mut g = new("c_knife_1");
    for key in ["j_joker", "j_greedy_joker", "j_blueprint"] {
        g.debug_add_joker(key, None);
    }
    let order = |g: &Game| g.jokers.iter().map(|j| j.kind.key()).collect::<Vec<_>>();
    assert_eq!(order(&g), ["j_ceremonial", "j_joker", "j_greedy_joker", "j_blueprint"]);
    // a drop on slot 0 lands behind the pinned joker; dragging the pinned joker itself changes nothing
    assert!(g.move_joker(2, 0));
    assert_eq!(order(&g), ["j_ceremonial", "j_greedy_joker", "j_joker", "j_blueprint"]);
    assert!(!g.move_joker(0, 3), "the pinned sort undoes the drag: no move");
    assert_eq!(order(&g), ["j_ceremonial", "j_greedy_joker", "j_joker", "j_blueprint"]);
    assert!(!g.move_joker(1, 0), "slot 1 onto the pinned slot: it lands on slot 1 again");
    assert!(g.move_joker(3, 1));
    assert_eq!(order(&g), ["j_ceremonial", "j_blueprint", "j_greedy_joker", "j_joker"]);
    // metas moved in lockstep
    let metas: Vec<&str> = g.joker_meta.iter().map(|m| m.key.as_str()).collect();
    assert_eq!(metas, ["j_ceremonial", "j_blueprint", "j_greedy_joker", "j_joker"]);
}

#[test]
fn the_joker_order_search_keeps_the_pinned_block_first() {
    let mut g = new("c_knife_1");
    for key in ["j_joker", "j_greedy_joker", "j_blueprint", "j_mime"] {
        g.debug_add_joker(key, None);
    }
    let plan = g.joker_order_plan();
    // Dagger (pinned) + its right neighbour are one atomic head block: the other three are free
    let all = plan.all_permitted_orders();
    assert!(!all.is_empty());
    for o in &all {
        assert_eq!(&o[..2], &[0, 1], "the pinned head block moved: {o:?}");
    }
    assert_eq!(all.len(), 6, "3! orders of the three free jokers");
    assert!(!g.joker_order_allowed(&[1, 0, 2, 3, 4]));
    assert!(!g.joker_order_allowed(&[2, 3, 0, 1, 4]));
    assert!(g.joker_order_allowed(&[0, 1, 3, 4, 2]));
    // apply_joker_order refuses an arrangement the area cannot hold, and applies a legal one
    let before: Vec<&str> = g.jokers.iter().map(|j| j.kind.key()).collect();
    assert!(!g.apply_joker_order(&[1, 0, 2, 3, 4]));
    assert_eq!(g.jokers.iter().map(|j| j.kind.key()).collect::<Vec<_>>(), before);
    assert!(g.apply_joker_order(&[0, 1, 4, 3, 2]));
    assert_eq!(
        g.jokers.iter().map(|j| j.kind.key()).collect::<Vec<_>>(),
        ["j_ceremonial", "j_joker", "j_mime", "j_blueprint", "j_greedy_joker"]
    );
    // the macro never returns an order that moves the head block
    if let Some(c) = g.best_joker_order_macro() {
        assert_eq!(&c.order[..2], &[0, 1]);
    }
}

#[test]
fn joker_slots_are_signed() {
    // Jokerless starts at 0; a Negative joker raises the limit, selling it takes it back to 0
    let mut g = new("c_jokerless_1");
    assert_eq!(g.joker_slots, 0);
    g.debug_add_joker("j_joker", Some(Edition::Negative));
    assert_eq!(g.joker_slots, 1);
    // Typecast at the ante-4 boss: `card_limit = 0` directly; losing a Negative joker then gives -1
    g.joker_slots = 0;
    assert!(g.sell_joker(0));
    assert_eq!(g.joker_slots, -1);
    g.debug_add_joker("j_joker", Some(Edition::Negative));
    assert_eq!(g.joker_slots, 0);
}

#[test]
fn the_restrictions_are_written_to_banned_keys() {
    for def in CHALLENGES {
        let g = new(def.id);
        let want: std::collections::BTreeSet<String> = banned_keys(def).iter().map(|s| s.to_string()).collect();
        let got: std::collections::BTreeSet<String> = g.item_ctx.banned_keys.iter().cloned().collect();
        assert_eq!(got, want, "{}", def.id);
    }
    let g = new("c_fragile_1");
    assert_eq!(g.item_ctx.banned_keys.len(), 10 + 8 + 4 + 2 + 1); // tarots / spectrals, 8 standard packs, jokers, vouchers, tag
    assert!(new("c_omelette_1").item_ctx.banned_keys.contains("v_seed_money"));
    // the banned first boss / voucher / tags are never drawn (a draw of a banned key is resampled)
    for seed in ["A", "B", "C", "D", "E", "F", "G", "H"] {
        let g = Game::new_run_challenge_id("c_jokerless_1", seed);
        for k in [&g.boss, &g.voucher, &g.tag_small, &g.tag_big] {
            assert!(!g.item_ctx.banned_keys.contains(k.as_str()), "{seed}: {k} is banned");
        }
        let g = Game::new_run_challenge_id("c_fragile_1", seed);
        assert_ne!(g.tag_small, "tag_standard");
        assert_ne!(g.tag_big, "tag_standard");
    }
}

#[test]
fn the_challenge_deck_is_built_from_the_card_list() {
    // 15 Minute City: no 2, 3 or Ace, a second J / Q / K per suit
    let g = new("c_city_1");
    assert_eq!(g.deck.cards.len(), 52);
    assert!(g.deck.cards.iter().all(|c| !matches!(c.id, 2 | 3 | 14)));
    assert_eq!(g.deck.cards.iter().filter(|c| c.id == 13).count(), 8);
    assert_eq!(g.starting_deck_size, 52);
    // Mad World: 2-9 of each suit, 32 cards (Erosion reads the size)
    let g = new("c_mad_world_1");
    assert_eq!(g.deck.cards.len(), 32);
    assert_eq!(g.starting_deck_size, 32);
    assert!(g.deck.cards.iter().all(|c| (2..=9).contains(&c.id)));
    // Medusa: the twelve J / Q / K are stone cards (the Stone Joker gate is open from the start)
    let g = new("c_medusa_1");
    assert_eq!(g.deck.cards.iter().filter(|c| c.enhancement == Enhancement::Stone).count(), 12);
    assert!(g.item_ctx.deck_enhancements.contains("m_stone"));
    // Fragile: 52 glass cards; Double or Nothing: 52 Red Seals
    let g = new("c_fragile_1");
    assert!(g.deck.cards.iter().all(|c| c.enhancement == Enhancement::Glass));
    assert!(g.item_ctx.deck_enhancements.contains("m_glass"));
    let g = new("c_double_nothing_1");
    assert!(g.deck.cards.iter().all(|c| c.seal == Some(Seal::Red)));
    // creation order: sort ids 1..=n, all distinct
    let mut ids: Vec<u64> = g.deck.cards.iter().map(|c| c.sort_id).collect();
    ids.sort_unstable();
    assert_eq!(ids, (1..=52).collect::<Vec<u64>>());
    assert_eq!(g.next_card_index, 52);
}

#[test]
fn every_modifier_of_the_20_is_modelled_and_the_test_entry_is_not_loaded() {
    // `rules.modifiers` the engine cannot apply would be stored by the Lua (`starting_params[id]`) and silently
    // ignored here: the constructor refuses them. The 20 never use one.
    for def in CHALLENGES {
        for m in def.modifiers {
            assert!(balatro_engine::challenge::SUPPORTED_MODIFIERS.contains(&m.id));
        }
    }
    assert!(challenge_by_id("c_test_1").is_none(), "the commented-out TEST entry is not a challenge");
}
