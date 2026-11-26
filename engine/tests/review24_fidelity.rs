//! Section 24.9: fidelity findings of the revision-5 review, against the REAL game.
//!
//! F1 (orbital hands are stored per ante): `tools/review24/gen_orbital.lua` runs the verbatim game
//! under LuaJIT (fixture `fixtures/review24_orbital.tsv`): Hieroglyph is bought in the first shop
//! of ante 2, the next blind select is ante 1 again, whose three hands were drawn already, so the
//! real game draws nothing, the 'orbital' stream stays put, and an Orbital tag taken there levels
//! the stored hand. Before the fix the engine re-drew all three hands.

use balatro_engine::game::Game;
use balatro_engine::hand_eval::HandType;

const ORBITAL: &str = include_str!("fixtures/review24_orbital.tsv");

const HANDS: [HandType; 12] = [
    HandType::HighCard,
    HandType::Pair,
    HandType::TwoPair,
    HandType::ThreeOfAKind,
    HandType::Straight,
    HandType::Flush,
    HandType::FullHouse,
    HandType::FourOfAKind,
    HandType::StraightFlush,
    HandType::FiveOfAKind,
    HandType::FlushHouse,
    HandType::FlushFive,
];

fn row(seed: &str, step: &str, g: &Game) -> String {
    let lv: Vec<String> = HANDS.iter().map(|&h| g.levels.get(h).level.to_string()).collect();
    let os = g.rng.stream_value("orbital").map(|v| v);
    let o = if g.orbital_drawn() {
        let c = g.orbital_choices_shown();
        format!("{}/{}/{}", c[0].name(), c[1].name(), c[2].name())
    } else {
        "-".to_string()
    };
    format!("{seed}\t{step}\t{}\t{}\t{o}\t{}", lv.join(","), os.map(|v| format!("{v:.17}")).unwrap_or("-".into()), g.ante)
}

fn round(g: &mut Game) {
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 0.0;
    g.play(vec![0, 1, 2, 3, 4]);
    g.cash_out();
}

fn replay(seed: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut g = Game::new_run(seed);
    out.push(row(seed, "start", &g));
    for _ in 0..3 {
        round(&mut g);
        g.end_shop();
    }
    out.push(row(seed, "ante2_blind_select", &g));
    round(&mut g);
    out.push(row(seed, "ante2_small_shop", &g));
    g.debug_give_voucher("v_hieroglyph");
    out.push(row(seed, "hieroglyph", &g));
    g.end_shop();
    out.push(row(seed, "ante1_again_select", &g));
    g.tag_big = "tag_orbital".into();
    g.skip_blind();
    out.push(row(seed, "skip_big_orbital", &g));
    for i in 1..=3 {
        round(&mut g);
        out.push(row(seed, &format!("afterround{i}"), &g));
        g.end_shop();
        out.push(row(seed, &format!("afterselect{i}"), &g));
    }
    out
}

/// Compare a replayed row with the oracle row; the stream value is compared as a float (the
/// oracle prints `%.17g`).
fn same(engine: &str, oracle: &str) -> bool {
    let a: Vec<&str> = engine.split('\t').collect();
    let b: Vec<&str> = oracle.split('\t').collect();
    a.len() == b.len()
        && a.iter().zip(&b).enumerate().all(|(i, (x, y))| {
            if i == 3 && *x != "-" && *y != "-" {
                x.parse::<f64>().ok() == y.parse::<f64>().ok()
            } else {
                x == y
            }
        })
}

#[test]
fn orbital_hands_are_stored_per_ante_like_the_real_game() {
    let mut seeds: Vec<String> = Vec::new();
    for l in ORBITAL.lines() {
        let s = l.split('\t').nth(1).unwrap().to_string();
        if !seeds.contains(&s) {
            seeds.push(s);
        }
    }
    assert!(seeds.len() >= 4);
    let mut n = 0;
    let mut bad = Vec::new();
    for s in &seeds {
        let mine = replay(s);
        let theirs: Vec<&str> = ORBITAL
            .lines()
            .filter(|l| l.split('\t').nth(1) == Some(s.as_str()))
            .map(|l| l.strip_prefix("ORB\t").unwrap())
            .collect();
        assert_eq!(mine.len(), theirs.len(), "{s}: row count");
        for (a, b) in mine.iter().zip(&theirs) {
            n += 1;
            if !same(a, b) {
                bad.push(format!("engine {a}\n oracle {b}"));
            }
        }
    }
    assert!(bad.is_empty(), "{} of {n} rows differ:\n{}", bad.len(), bad.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// F-training-1: hand AND deck empty while selecting -> end_round() (game.lua:3056-3058).
// `tools/review24/gen_emptyhand.lua`, fixture `fixtures/review24_emptyhand.tsv`.
// ---------------------------------------------------------------------------------------------

use balatro_engine::game::State;

const EMPTYHAND: &str = include_str!("fixtures/review24_emptyhand.tsv");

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

fn eh_row(sc: &str, step: &str, g: &Game) -> String {
    let jokers = if g.jokers.is_empty() {
        "-".to_string()
    } else {
        g.jokers.iter().map(|j| j.kind.key().to_string()).collect::<Vec<_>>().join(",")
    };
    format!(
        "{sc}\t{step}\t{}\t{}\t{}\t{}\t{}\t{}\t{jokers}",
        state_name(g),
        g.hands_left,
        g.discards_left,
        g.hand.len(),
        g.deck.cards.len(),
        g.dollars
    )
}

/// The scenario setup of the generator: blind selected, deck emptied, hand trimmed.
fn eh_start(hand_n: usize) -> Game {
    let mut g = Game::new_run("EMPTYH01");
    g.select_blind();
    g.deck.cards.clear();
    g.hand.truncate(hand_n);
    g.blind.as_mut().unwrap().chips = 1000.0;
    g
}

fn eh_replay() -> Vec<String> {
    let mut out = Vec::new();
    let mut g = eh_start(7);
    out.push(eh_row("play", "start", &g));
    g.play(vec![0, 1, 2]);
    out.push(eh_row("play", "play3", &g));
    g.play(vec![0, 1, 2]);
    out.push(eh_row("play", "play3b", &g));
    g.play(vec![0]);
    out.push(eh_row("play", "play1", &g));

    let mut g = eh_start(7);
    out.push(eh_row("discard", "start", &g));
    g.discard(vec![0, 1, 2, 3, 4]);
    out.push(eh_row("discard", "discard5", &g));
    g.discard(vec![0, 1]);
    out.push(eh_row("discard", "discard2", &g));

    let mut g = eh_start(7);
    out.push(eh_row("bones", "start", &g));
    g.debug_add_joker("j_mr_bones", None);
    g.chips = 300.0;
    out.push(eh_row("bones", "with_bones", &g));
    g.play(vec![0, 1, 2]);
    out.push(eh_row("bones", "play3", &g));
    g.play(vec![0, 1, 2]);
    out.push(eh_row("bones", "play3b", &g));
    g.play(vec![0]);
    out.push(eh_row("bones", "play1", &g));

    let mut g = eh_start(2);
    out.push(eh_row("hanged", "start", &g));
    g.debug_add_consumable("c_hanged_man");
    assert!(g.use_consumable(0, vec![0, 1]));
    out.push(eh_row("hanged", "use_hanged_man", &g));
    out
}

#[test]
fn an_empty_hand_with_an_empty_deck_ends_the_round_like_the_real_game() {
    let theirs: Vec<&str> = EMPTYHAND.lines().map(|l| l.strip_prefix("EH\t").unwrap()).collect();
    let mine = eh_replay();
    assert_eq!(mine.len(), theirs.len());
    let bad: Vec<String> = mine
        .iter()
        .zip(&theirs)
        .filter(|(a, b)| a.as_str() != **b)
        .map(|(a, b)| format!("engine {a}\n oracle {b}"))
        .collect();
    assert!(bad.is_empty(), "{} of {} rows differ:\n{}", bad.len(), mine.len(), bad.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// F-fidelity-2: the arrangement search sees only the first 32 hand slots. Beyond that the search
// does not run (identity arrangement), so the preview the net reads is exact for the arrangement
// the play really scores. Before: with 33+ cards the previews of the search path left the cards
// from slot 32 out and differed from the play by a few parts in 10^4.
// ---------------------------------------------------------------------------------------------

use balatro_engine::card::Enhancement;

fn big_held_game(n_cards: usize, seed: &str) -> Game {
    let mut g = Game::new_run(seed);
    g.joker_slots = 8;
    g.debug_add_joker("j_baron", None);
    g.debug_add_joker("j_shoot_the_moon", None);
    g.debug_add_joker("j_raised_fist", None);
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 1.0e300;
    g.hand.clear();
    for i in 0..5 {
        g.debug_add_hand_card(["S_A", "H_A", "C_A", "D_A", "S_A"][i], Enhancement::None, None);
    }
    for i in 0..n_cards - 5 {
        let f = if i % 2 == 0 { "S_K" } else { "H_Q" };
        let e = if i % 3 == 0 { Enhancement::Steel } else { Enhancement::None };
        g.debug_add_hand_card(f, e, None);
    }
    g
}

#[test]
fn huge_hands_preview_exactly_the_arrangement_the_play_scores() {
    for n in [20usize, 33, 43, 48] {
        let mut g = big_held_game(n, "BIGHELD1");
        let pos = [0usize, 1, 2, 3, 4];
        let best = g.best_card_order(&pos).expect("playable");
        if n > balatro_engine::card_order::SEARCH_MAX_HAND {
            assert!(!best.changed, "n={n}: no search above the cap");
        }
        let preview = best.preview.score;
        assert!(g.apply_card_order(&pos, &best.order));
        let before = g.chips;
        g.play(pos.to_vec());
        let scored = g.chips - before;
        assert_eq!(scored, preview, "n={n}: the play scores what the preview showed");
    }
}
