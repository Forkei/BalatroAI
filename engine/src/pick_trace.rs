//! DIAGNOSTIC (feature `pick_trace`): records every random pick over
//! jokers/consumables (and the Amber Acorn shuffle) together with whether
//! creation order (`sort_id`) differs from slot order for that pool. Used by
//! the golden-digest test to attribute digest changes to concrete picks.

use std::cell::RefCell;

thread_local! {
    static LOG: RefCell<Vec<(&'static str, bool, String)>> = const { RefCell::new(Vec::new()) };
}

/// Record one pick: `kind` names the Lua call site, `differs` is true when
/// the pool sorted by creation order is not the slot-order list; `ids` are
/// the pool's sort_ids in slot order.
pub fn note(kind: &'static str, differs: bool, ids: &[u64]) {
    LOG.with(|l| l.borrow_mut().push((kind, differs, format!("{ids:?}"))));
}

/// Drain this thread's log.
pub fn take() -> Vec<(&'static str, bool, String)> {
    LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
}
