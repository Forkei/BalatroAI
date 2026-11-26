//! A blind selected with no card left in the deck ends the round at once, like the real game
//! (the development log 29.26, package 4). Fragile's glass cards shatter until the deck is gone; the deal then
//! draws nothing and `Game:update_selecting_hand` calls `end_round()` (game.lua:3056-3058), hands left or not:
//! a loss, and a score of 0 is no Mr. Bones save. Before the fix the engine left the player in SelectingHand
//! with an empty hand and only the sells, and the environment's stall guard truncated the episode.
//!
//! Oracle: `tools/review24/gen_emptydeal.lua` (one LuaJIT process per scenario, `tools/review24/emptydeal_regen.sh`),
//! fixture `fixtures/review24_emptydeal.tsv`. `--features legacy_empty_deal` restores the stall (this test then
//! fails on the `select_blind` rows).

use balatro_engine::game::{Game, State};

const FIXTURE: &str = include_str!("fixtures/review24_emptydeal.tsv");

fn state_name(g: &Game) -> &'static str {
    match g.state {
        State::BlindSelect => "BLIND_SELECT",
        State::SelectingHand => "SELECTING_HAND",
        State::RoundEval => "ROUND_EVAL",
        State::Shop => "SHOP",
        State::GameOver => "GAME_OVER",
        State::PackOpen => "PACK",
    }
}

fn row(sc: &str, step: &str, g: &Game) -> String {
    let jokers = if g.jokers.is_empty() {
        "-".to_string()
    } else {
        g.jokers.iter().map(|j| j.kind.key().to_string()).collect::<Vec<_>>().join(",")
    };
    format!(
        "ED\t{sc}\t{step}\t{}\t{}\t{}\t{}\t{}\t{}\t{jokers}\t{}",
        state_name(g),
        g.hands_left,
        g.discards_left,
        g.hand.len(),
        g.deck.cards.len(),
        g.dollars,
        g.round
    )
}

fn replay() -> Vec<String> {
    let mut out = Vec::new();
    for sc in ["deal", "deal_bones", "deal_big"] {
        let mut g = Game::new_run("EMPTYD01");
        if sc == "deal_bones" {
            g.debug_add_joker("j_mr_bones", None);
        }
        if sc == "deal_big" {
            g.select_blind();
            g.chips = g.blind.as_ref().unwrap().chips;
            g.play(vec![0]);
            assert_eq!(g.state, State::RoundEval);
            g.cash_out();
            g.end_shop();
            assert_eq!(g.state, State::BlindSelect);
        }
        g.deck.cards.clear();
        out.push(row(sc, "before", &g));
        g.select_blind();
        out.push(row(sc, "select_blind", &g));
    }
    out
}

#[test]
fn an_empty_deck_at_the_blind_select_ends_the_round_like_the_real_game() {
    let theirs: Vec<&str> = FIXTURE.lines().collect();
    let mine = replay();
    assert_eq!(mine.len(), theirs.len());
    let bad: Vec<String> = mine
        .iter()
        .zip(&theirs)
        .filter(|(a, b)| a.as_str() != b.trim_end())
        .map(|(a, b)| format!("engine {a}\n oracle {b}"))
        .collect();
    assert!(bad.is_empty(), "{} of {} rows differ:\n{}", bad.len(), mine.len(), bad.join("\n"));
}
