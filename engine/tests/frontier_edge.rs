//! The edge of endless play driven through the real round loop (review of the
//! naneinf-frontier study): a real overflow board (fixture row whose oracle score
//! is `inf`) clears the ante-38 blinds with an infinite score, then meets the NaN
//! blind of ante 39 and ends in GameOver without a panic.
use balatro_engine::frontier::Board;
use balatro_engine::game::{get_blind_amount, State};

/// Drive a real naneinf hand through the whole round loop at ante 38 -> 39.
#[test]
fn naneinf_run_through_ante_38_into_39() {
    let fixture = include_str!("fixtures/frontier_vectors.tsv");
    let line = fixture.lines().find(|l| l.split('\t').nth(3) == Some("inf")).unwrap();
    let board = Board::parse(line.split('\t').nth(1).unwrap());
    let mut ws = Board::workspace();
    board.apply(&mut ws);
    let mut g = ws.clone();
    g.ante = 38;
    g.blind.as_mut().unwrap().chips = get_blind_amount(38, 1) * 2.0;
    let r = g.play((0..board.played_n).collect());
    println!("score {} state {:?} chips {}", r.score, g.state, g.chips);
    assert!(r.score.is_infinite());
    assert_eq!(g.state, State::RoundEval, "ante 38 boss must clear on an infinite score");
    g.cash_out();
    println!("after cash_out {:?} ante {} dollars {}", g.state, g.ante, g.dollars);
    if g.state == State::Shop {
        g.end_shop();
    }
    println!("after end_shop {:?} ante {}", g.state, g.ante);
    g.select_blind();
    println!("blind chips {:?} state {:?} ante {}", g.blind.as_ref().map(|b| b.chips), g.state, g.ante);
}

#[test]
fn naneinf_full_loop_to_ante_39_and_game_over() {
    let fixture = include_str!("fixtures/frontier_vectors.tsv");
    let line = fixture.lines().find(|l| l.split('\t').nth(3) == Some("inf")).unwrap();
    let board = Board::parse(line.split('\t').nth(1).unwrap());
    let mut g = Board::workspace();
    board.apply(&mut g);
    g.ante = 38;
    g.blind.as_mut().unwrap().chips = get_blind_amount(38, 1);
    for step in 0..40 {
        match g.state {
            State::SelectingHand => {
                let bc = g.blind.as_ref().unwrap().chips;
                let ante = g.ante;
                board.apply(&mut g);
                g.ante = ante;
                g.hands_left = 1;
                g.blind.as_mut().unwrap().chips = bc;
                let r = g.play((0..board.played_n).collect());
                println!("step {step}: ante {} blind {:e} score {:e} -> {:?}", g.ante, bc, r.score, g.state);
            }
            State::RoundEval => g.cash_out(),
            State::Shop => g.end_shop(),
            State::BlindSelect => g.select_blind(),
            State::GameOver => { println!("step {step}: GAME OVER at ante {}", g.ante); break; }
            s => panic!("unexpected {s:?}"),
        }
    }
    assert_eq!(g.state, State::GameOver);
    assert_eq!(g.ante, 39);
}
