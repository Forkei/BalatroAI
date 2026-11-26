//! The static play / discard subset table the policy indexes with `a_sub`.
//!
//! One source of truth: `balatro_engine::preview::SUBSETS` (the nested table:
//! the original 218 "<= 5 of the first 8 hand slots" rows first, then the rows
//! containing slot 8, then those containing slot 9; 637 rows for the 10-slot
//! window). Identical to `policy.SUBSETS` (python); a test in `python/tests/`
//! proves the equality against the live Python table.
//!
//! Row indices speak WINDOW slots (see `core::HandPerm`), not necessarily real
//! hand positions.

pub use balatro_engine::preview::{Subset, N_SUBSETS, N_SUBSETS_BASE, SUBSET_SLOTS};

/// The full table.
pub fn table() -> &'static [Subset] {
    &balatro_engine::preview::SUBSETS
}

/// Index of the subset with exactly these (ascending) slots.
pub fn index_of(cards: &[usize]) -> Option<usize> {
    let want: Vec<u8> = cards.iter().map(|&x| x as u8).collect();
    table().iter().position(|s| s.idx[..s.len as usize] == want[..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_shape_and_order() {
        let t = table();
        assert_eq!(t.len(), N_SUBSETS);
        assert_eq!(N_SUBSETS, 637);
        assert_eq!(t[0].to_vec(), vec![0]);
        assert_eq!(t[7].to_vec(), vec![7]);
        assert_eq!(t[8].to_vec(), vec![0, 1]);
        assert_eq!(t[9].to_vec(), vec![0, 2]);
        assert_eq!(t[8 + 27].to_vec(), vec![6, 7]);
        assert_eq!(t[N_SUBSETS_BASE - 1].to_vec(), vec![3, 4, 5, 6, 7]);
        assert_eq!(t[N_SUBSETS_BASE].to_vec(), vec![8]);
        assert_eq!(t[N_SUBSETS - 1].to_vec(), vec![5, 6, 7, 8, 9]);
        // the original blocks: C(8,1..5) = 8, 28, 56, 70, 56
        let mut counts = [0usize; 6];
        for s in &t[..N_SUBSETS_BASE] {
            counts[s.len as usize] += 1;
        }
        assert_eq!(counts, [0, 8, 28, 56, 70, 56]);
        for s in t {
            let v = s.to_vec();
            assert!(v.windows(2).all(|p| p[0] < p[1]) && *v.last().unwrap() < SUBSET_SLOTS);
        }
        assert_eq!(index_of(&[0, 1, 2]), Some(8 + 28 + 0));
    }
}
