"""The Rust subset table (engine preview::SUBSETS, engine-py/src/subsets.rs) ==
policy.SUBSETS, and the table is the NESTED hand-window table: the original 218
rows over slots 0..7 first and unchanged, then the rows that contain slot 8,
then those that contain slot 9."""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import balatro_env as be  # noqa: E402
from policy import BASE_WINDOW, HAND_WINDOW, N_SUB, N_SUB_BASE, SUBSETS  # noqa: E402


def test_rust_subsets_equal_python_table():
    spec = be.env_spec()
    rust = [tuple(s) for s in be.subsets_table()]
    assert len(rust) == N_SUB == spec["PACKED"]["N_SUBSETS"] == spec["N_SUB"]
    assert rust == [tuple(s) for s in SUBSETS]
    assert (spec["HAND_WINDOW"], spec["BASE_WINDOW"], spec["N_SUB_BASE"]) == (HAND_WINDOW, BASE_WINDOW, N_SUB_BASE)


def test_nested_table_prefix_is_the_original_table():
    old = []
    for size in range(1, 6):
        old.extend(itertools.combinations(range(8), size))
    assert len(old) == N_SUB_BASE == 218
    assert [tuple(s) for s in SUBSETS[:218]] == old          # same rows, same order
    n = {8: 218, 9: 218 + 163, 10: 218 + 163 + 256}
    assert HAND_WINDOW == 10 and N_SUB == n[10] == 637
    for w in (9, 10):
        block = SUBSETS[n[w - 1]:n[w]]
        assert all(s[-1] == w - 1 for s in block)             # every new row names the new slot
        assert len(set(block)) == len(block)
        assert set(SUBSETS[:n[w]]) == {c for k in range(1, 6) for c in itertools.combinations(range(w), k)}


if __name__ == "__main__":
    test_rust_subsets_equal_python_table()
    test_nested_table_prefix_is_the_original_table()
    print("subsets OK")
