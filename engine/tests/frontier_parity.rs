//! Frontier boards against the REAL game code. Fixture
//! tests/fixtures/frontier_vectors.tsv: every row is a complete board spec
//! (engine/src/frontier.rs `Board::to_spec`) played through the real
//! `evaluate_play` in the headless LuaJIT oracle
//! (tools/frontier/gen_vectors.lua), with the exact score recorded as %.17g
//! (or `inf` when the double overflowed: the game shows "naneinf").
//!
//! The test rebuilds each board in the engine and requires, bit for bit:
//!   * the luck-free preview of the designated play (`Board::score_played`),
//!   * the REAL `Game::play` of the same play on a clone (these boards use no
//!     luck-dependent effect, so the draws cannot matter),
//! to equal the oracle's hand name and score. The boards are the engine
//! library (E01..), the annealer's champions per budget, and overflow boards
//! whose score is >= 1.8e308.

use balatro_engine::frontier::Board;

fn parse_score(s: &str) -> f64 {
    match s {
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        "nan" => f64::NAN,
        _ => s.parse().unwrap(),
    }
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

#[test]
fn frontier_boards_match_oracle() {
    let fixture = include_str!("fixtures/frontier_vectors.tsv");
    let mut ws = Board::workspace();
    let mut n = 0;
    let mut overflow = 0;
    let mut fails: Vec<String> = Vec::new();
    for line in fixture.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f[0], "FR");
        let board = Board::parse(f[1]);
        let want_hand = f[2];
        let want = parse_score(f[3]);
        if want.is_infinite() {
            overflow += 1;
        }

        let pv = board.score_played(&mut ws);
        if pv.hand.name() != want_hand || !same(pv.score, want) {
            fails.push(format!(
                "[{}] preview: got {} {:e}, oracle {} {:e}",
                board.name,
                pv.hand.name(),
                pv.score,
                want_hand,
                want
            ));
        }

        // the real play on a clone
        board.apply(&mut ws);
        let mut g = ws.clone();
        let pos: Vec<usize> = (0..board.played_n).collect();
        let r = g.play(pos);
        if r.hand.name() != want_hand || !same(r.score, want) {
            fails.push(format!(
                "[{}] Game::play: got {} {:e}, oracle {} {:e}",
                board.name,
                r.hand.name(),
                r.score,
                want_hand,
                want
            ));
        }
        n += 1;
    }
    assert_eq!(n, fixture.lines().count(), "every fixture row is checked");
    assert!(n >= 60, "too few frontier boards: {n}");
    // review finding 1: a joker edition changes its sell value, which Swashbuckler sums
    assert!(
        fixture.lines().any(|l| l.contains("j_swashbuckler") && l.split('\t').nth(1).unwrap().split('|').nth(1).unwrap().contains('@')),
        "no Swashbuckler row with a joker edition in the fixture"
    );
    assert!(overflow >= 1, "no overflow (naneinf) board in the fixture");
    assert!(fails.is_empty(), "{} mismatches of {n}:\n{}", fails.len(), fails.join("\n"));
}
