//! Targeted teeth: Raised Fist ties, Photograph and Hanging Chad have their own boards,
//! because the random pool meets them rarely. Own test binary (process-wide ablation
//! switch), one test.

mod card_order_common;
use card_order_common::*;

#[test]
fn ablated_targeted_cases_are_caught() {
    for (kind, bit, name) in [(0usize, 4u8, "raised fist"), (1, 2, "photograph"), (2, 1, "hanging chad")] {
        assert_eq!(run_targeted(1500, 77 + kind as u64, kind, true).2, 0);
        balatro_engine::card_order::set_solver_ablation(bit);
        let misses = run_targeted(1500, 77 + kind as u64, kind, false).2;
        balatro_engine::card_order::set_solver_ablation(0);
        eprintln!("targeted ablation {name}: {misses} misses of 1500 boards");
        assert!(misses >= 10, "switching off {name} was not noticed on its own boards");
    }
}
