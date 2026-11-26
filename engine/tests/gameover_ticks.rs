//! The round that loses the run still counts a perishable tally down, like the real game (the development log 29.28).
//! `end_round` runs `calculate_rental` and `calculate_perishable` on every joker BEFORE its game-over branch
//! (state_events.lua:99-110 vs :115). The first lockstep on a fully unlocked profile (UW448BFW) ended with a tally of 2 in the
//! game and 3 in the engine. The rent does NOT land at a game over (`ease_dollars` is an event, and the game-over overlay
//! pauses the event queue first: the oracle's dollars stay put); a saved round (Mr. Bones) is an ordinary round end and pays it.
//!
//! Oracle: `tools/lockstep/gen_gameover.lua` (one LuaJIT process per scenario, `tools/lockstep/regen_gameover.sh`), fixture
//! `fixtures/gameover_ticks.tsv`. `--features legacy_gameover_ticks` restores the old final state (the perishable rows then fail).

use balatro_engine::game::{Game, State};

const FIXTURE: &str = include_str!("fixtures/gameover_ticks.tsv");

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

fn add(g: &mut Game, key: &str, flags: &str) {
    g.debug_add_joker(key, None);
    let j = g.jokers.last_mut().unwrap();
    if flags.contains('p') {
        j.perishable = true;
        j.perish_tally = 5; // G.GAME.perishable_rounds
    }
    if flags.contains('r') {
        j.rental = true;
    }
    if flags.contains('1') {
        j.perish_tally = 1;
    }
}

fn row(sc: &str, g: &Game) -> String {
    let jokers: Vec<String> = g
        .jokers
        .iter()
        .map(|j| {
            format!(
                "{}:{}:{}:{}",
                j.kind.key(),
                if j.perishable { j.perish_tally.to_string() } else { "-".to_string() },
                j.debuff as u8,
                j.rental as u8
            )
        })
        .collect();
    format!(
        "GO\t{sc}\t{}\t{}\t{}\t{}",
        state_name(g),
        g.dollars,
        g.chips,
        if jokers.is_empty() { "-".to_string() } else { jokers.join(";") }
    )
}

fn replay(sc: &str) -> String {
    let mut g = Game::new_run("GOVR0001");
    match sc {
        "go_perish" => add(&mut g, "j_joker", "p"),
        "go_perish_last" => add(&mut g, "j_joker", "p1"),
        "go_rental" => add(&mut g, "j_joker", "r"),
        "go_rental_perish_two" => {
            add(&mut g, "j_joker", "rp");
            add(&mut g, "j_greedy_joker", "r");
            add(&mut g, "j_lusty_joker", "p");
        }
        "go_plain" => add(&mut g, "j_joker", ""),
        "go_bones_saved" | "go_bones_lost" => {
            add(&mut g, "j_mr_bones", "");
            add(&mut g, "j_joker", "rp");
        }
        other => panic!("unknown scenario {other}"),
    }
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 2000.0; // unbeatable with four single cards; the 25% line of Mr. Bones is 500
    for i in 1..=4 {
        if i == 4 && sc == "go_bones_saved" {
            g.chips = 600.0;
        }
        g.play(vec![0]);
    }
    row(sc, &g)
}

#[test]
fn the_losing_round_counts_perishables_down_like_the_real_game() {
    let want: Vec<&str> = FIXTURE.lines().collect();
    assert_eq!(want.len(), 7, "fixture lost scenarios");
    let mut bad = Vec::new();
    for line in &want {
        let sc = line.split('\t').nth(1).unwrap();
        let got = replay(sc);
        if got != *line {
            bad.push(format!("{sc}\n  oracle {line}\n  engine {got}"));
        }
    }
    assert!(bad.is_empty(), "{} scenarios differ from the real game:\n{}", bad.len(), bad.join("\n"));
}
