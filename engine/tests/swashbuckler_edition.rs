//! REVIEW FINDING: Board::apply (src/frontier.rs ~446) builds JokerMeta with
//! `edition: None`, so `joker_sell_value` ignores joker editions and
//! Swashbuckler (mult = sum of the OTHER jokers' sell values) is scored low.
//! Oracle values: tools/frontier/gen_vectors.lua on the same specs
//! (sw1 = 192, sw2 = 128, adv26/37/38 in the review's random boards).
use balatro_engine::frontier::Board;

#[test]
fn swashbuckler_sees_joker_edition_in_sell_value() {
    let mut ws = Board::workspace();
    for (spec, want) in [
        ("sw1|j_swashbuckler+j_joker@polychrome|S_A|-|51xS_2|-|-|obs=0,hl=4,dl=4,ante=1,idol=-,slots=0,deck=red", 192.0),
        ("sw2|j_swashbuckler+j_joker@negative|S_A|-|51xS_2|-|-|obs=0,hl=4,dl=4,ante=1,idol=-,slots=0,deck=red", 128.0),
    ] {
        let b = Board::parse(spec);
        let pv = b.score_played(&mut ws);
        b.apply(&mut ws);
        let mut g = ws.clone();
        let r = g.play((0..b.played_n).collect());
        assert_eq!((pv.score, r.score), (want, want), "{}: preview/play vs LuaJIT oracle", b.name);
    }
}
