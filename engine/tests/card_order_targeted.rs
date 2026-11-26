//! Boards built around one position-specific joker, against brute force.

mod card_order_common;
use card_order_common::*;

#[test]
fn targeted_boards_raised_fist_photograph_hanging_chad() {
    for (kind, name, need) in [
        (0usize, "raised fist ties", 150usize),
        (1, "photograph", 400),
        (2, "photograph + hanging chad", 300),
    ] {
        let (boards, sensitive, misses) = run_targeted(3000, 0xC0FFEE ^ kind as u64, kind, true);
        eprintln!("targeted {name}: {boards} boards, {sensitive} order-sensitive, {misses} misses");
        assert_eq!(misses, 0, "{name}");
        assert!(sensitive >= need, "{name}: only {sensitive} sensitive boards");
    }
}
