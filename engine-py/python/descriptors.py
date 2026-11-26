"""Static semantic descriptor tables (docs/DESCRIPTORS.md, docs/V4_DESIGN.md D10).

The agent knows a joker only through a learned id embedding. These tables state
what each catalog item DOES, derived from the engine itself (probe battery over
the engine's own joker code, see ``engine/src/descriptors/``) plus a small
hand-reviewed flag layer with Lua cites. They are built once (lazily, ~2 s) in
the Rust extension and are bit-identical across runs and threads.

Wiring contract (no policy change here):

* ``catalog``  ``float32 [CATALOG_SIZE + 1, D]``  row ``i`` = catalog id ``i``
  (row 0 and the last row are zero padding, matching ``Embedding(CATALOG + 1)``).
  Columns are class-disjoint blocks (``b:`` base card, ``j:`` joker, ``c:``
  consumable, ``v:`` voucher, ``p:`` booster pack, ``m:`` enhancement); a row is
  zero outside its own block. ``blocks()`` gives the column slices.
* ``blind``    ``[N_BLINDS + 1, Db]``  indexed by blind id (1-based, 0 = none).
* ``tag``      ``[N_TAGS, Dt]``        indexed by tag index (0-based).
* ``voucher``  ``[N_VOUCHERS + 1, Dv]`` indexed by the 1-based voucher index.

Intended use: a zero-initialised ``nn.Linear(D, d_model, bias=False)`` added to
the id embedding of every token that carries a catalog id (jokers, consumables,
shop cards, pack contents, vouchers); ``blind`` / ``tag`` feed the global MLP.

CLI::

    python descriptors.py --audit j_baron          # non-zero columns of one item
    python descriptors.py --report                 # nearest neighbours + separation
    python descriptors.py --write-docs ../../docs/DESCRIPTORS.md
"""

from __future__ import annotations

import argparse
import functools
import sys

import numpy as np

import balatro_env as be

TABLES = ("catalog", "blind", "tag", "voucher")


@functools.lru_cache(maxsize=None)
def _raw(name: str):
    fn = {
        "catalog": be.desc_catalog,
        "blind": be.desc_blind,
        "tag": be.desc_tag,
        "voucher": be.desc_voucher,
    }[name]
    arr, cols = fn()
    arr.setflags(write=False)
    return arr, list(cols)


def table(name: str) -> np.ndarray:
    """Read-only float32 array of one table (shared; copy before mutating)."""
    return _raw(name)[0]


def columns(name: str) -> list[str]:
    """Column names of one table."""
    return list(_raw(name)[1])


def blocks() -> dict[str, slice]:
    """Class -> column slice of the catalog table."""
    return {c: slice(a, b) for c, a, b in be.desc_catalog_blocks()}


def keys(name: str) -> list[str]:
    """Row keys of a table (``""`` = padding row)."""
    if name == "catalog":
        return list(be.catalog_keys()) + [""]
    if name == "blind":
        return [""] + list(be.blind_keys())
    if name == "tag":
        return list(be.tag_keys())
    if name == "voucher":
        from balatro_env import env_spec  # noqa: F401  (voucher keys come from the catalog)

        cat = list(be.catalog_keys())
        return [""] + [k for k in cat if k.startswith("v_")]
    raise KeyError(name)


def deviations() -> list[tuple[str, str]]:
    """Engine-vs-Lua deviations the probes exposed (simulation bugs, not
    descriptor problems): ``(key, description)``."""
    return list(be.desc_deviations())


def alive_columns(name: str = "catalog", block: str | None = None) -> np.ndarray:
    """Indices of columns that are not constant over the rows of the table (or of
    one class block of the catalog). Constant columns carry no information."""
    arr = table(name)
    if block is not None:
        sl = blocks()[block]
        idx = np.arange(arr.shape[1])[sl]
    else:
        idx = np.arange(arr.shape[1])
    sub = arr[:, idx]
    return idx[(sub.max(0) != sub.min(0))]


def audit(key: str, name: str = "catalog") -> list[tuple[str, float]]:
    """``(column, value)`` of every non-zero entry of an item's row."""
    ks = keys(name)
    row = table(name)[ks.index(key)]
    cols = columns(name)
    return [(cols[i], float(row[i])) for i in np.nonzero(row)[0]]


def torch_tables(device=None, dtype=None):
    """The four tables as torch tensors (detached constants), plus names."""
    import torch

    dt = dtype or torch.float32
    out = {}
    for n in TABLES:
        t = torch.from_numpy(np.array(table(n))).to(dtype=dt)
        out[n] = t if device is None else t.to(device)
    out["columns"] = {n: columns(n) for n in TABLES}
    out["blocks"] = blocks()
    return out


# ---------------------------------------------------------------------------
# usefulness check (no GPU): nearest neighbours, additive vs multiplicative
# ---------------------------------------------------------------------------


def _joker_matrix():
    """Joker rows (150) of the catalog and their column names without prefix."""
    cat = table("catalog")
    ks = keys("catalog")
    sl = blocks()["j"]
    rows = [i for i, k in enumerate(ks) if k.startswith("j_")]
    m = cat[rows][:, sl]
    cols = [c.split(":", 1)[1] for c in columns("catalog")[sl]]
    return [ks[i] for i in rows], m, cols


def _cosine_neighbours(m: np.ndarray, k: int = 3):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    u = m / np.maximum(n, 1e-9)
    s = u @ u.T
    np.fill_diagonal(s, -2.0)
    nn = np.argsort(-s, axis=1)[:, :k]
    return nn, s


def classes(keys_j, m, cols):
    """Joker classes from the probe columns (not from names)."""
    ci = {c: i for i, c in enumerate(cols)}

    def col(name):
        return m[:, ci[name]]

    # A joker is multiplicative when any of its probed responses (hand, scored
    # card, held card, or the component its scaling moves) is an xmult.
    x = (col("pot_xmult") > 0) | (col("h_xmult_max") > 0) | (col("c_xmult") > 0) | (col("k_xmult") > 0) | (col("s_kind_xmult") > 0)
    additive = (
        (col("pot_chips") > 0) | (col("pot_mult") > 0) | (col("c_chips") > 0) | (col("c_mult") > 0)
        | (col("k_mult") > 0) | (col("s_kind_chips") > 0) | (col("s_kind_mult") > 0)
    ) & ~x
    suit = np.stack([col(f"c_suit_{s}") for s in ("spades", "hearts", "clubs", "diamonds")], 1).any(1) & ~np.stack(
        [col(f"c_rank_{r}") for r in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")], 1
    ).any(1)
    hand_keyed = np.stack([col(c) for c in cols if c.startswith("h_fires_")], 1).sum(1)
    return {
        "multiplicative": x,
        "additive": additive,
        "suit_keyed": suit,
        "hand_type_keyed": (hand_keyed > 0) & (hand_keyed < 12),
    }


def report() -> str:
    """Markdown: nearest neighbours and the additive/multiplicative separation."""
    ks, m, cols = _joker_matrix()
    nn, sim = _cosine_neighbours(m, 3)
    names = {k: n for k, n in zip(be.catalog_keys(), be.catalog_names())}
    cl = classes(ks, m, cols)
    out = []
    out.append("### Table sizes\n")
    out.append("| table | rows | columns (D) |")
    out.append("|---|---|---|")
    for nm, shape in [
        ("catalog (id-indexed, all classes)", table("catalog").shape),
        ("blind", table("blind").shape),
        ("tag", table("tag").shape),
        ("voucher", table("voucher").shape),
    ]:
        out.append(f"| {nm} | {shape[0]} | {shape[1]} |")
    for c, sl in blocks().items():
        out.append(f"| catalog block `{c}:` | - | {sl.stop - sl.start} |")
    out.append("")
    out.append("### Joker column groups\n")
    out.append("| group | columns | first columns |")
    out.append("|---|---|---|")
    groups = {}
    for name, grp in be.desc_columns("joker"):
        groups.setdefault(grp, []).append(name)
    for grp, names_ in groups.items():
        out.append(
            f"| `{grp}` | {len(names_)} | " + ", ".join(f"`{n}`" for n in names_[:6]) + (", ..." if len(names_) > 6 else "") + " |"
        )
    out.append("")
    out.append("### Nearest neighbours (cosine over the joker block, 3 per joker)\n")
    out.append("| joker | nearest 1 | nearest 2 | nearest 3 |")
    out.append("|---|---|---|---|")
    for i, k in enumerate(ks):
        nb = ", ".join(f"{names[ks[j]]} ({sim[i, j]:.2f})" for j in nn[i])
        cells = [f"{names[ks[j]]} ({sim[i, j]:.2f})" for j in nn[i]]
        out.append(f"| {names[k]} | " + " | ".join(cells) + " |")
        del nb
    out.append("")
    # clustering statistics
    out.append("### Do the classes cluster?\n")
    out.append("| class | members | mean share of the 3 nearest neighbours in the same class | share expected by chance |")
    out.append("|---|---|---|---|")
    for name, mask in cl.items():
        idx = np.nonzero(mask)[0]
        if len(idx) < 2:
            continue
        shares = [mask[nn[i]].mean() for i in idx]
        out.append(f"| {name} | {len(idx)} | {np.mean(shares):.2f} | {mask.mean():.2f} |")
    out.append("")
    # additive vs multiplicative separating dimensions
    add, mul = cl["additive"], cl["multiplicative"]
    out.append("### Additive vs multiplicative: separating dimensions\n")
    out.append(
        f"{int(add.sum())} additive jokers (+chips / +mult only, probe-derived) vs {int(mul.sum())} "
        "multiplicative jokers (any xmult response, hand / card / held / scaling). "
        "A column *separates* the two when its non-zero rate differs by at least 0.25 between the groups.\n"
    )
    rows = []
    n_proto = 0
    for ci, c in enumerate(cols):
        if c.startswith("proto_"):
            n_proto += 1  # rarity / cost / compat bits come from the prototype, not the probes
            continue
        a = float((m[add, ci] != 0).mean())
        b = float((m[mul, ci] != 0).mean())
        rows.append((abs(a - b), c, a, b, float(m[add, ci][m[add, ci] != 0].mean()) if (m[add, ci] != 0).any() else 0.0, float(m[mul, ci][m[mul, ci] != 0].mean()) if (m[mul, ci] != 0).any() else 0.0))
    rows.sort(reverse=True)
    sep25 = [r for r in rows if r[0] >= 0.25]
    sep50 = [r for r in rows if r[0] >= 0.50]
    out.append(f"* columns with a non-zero-rate gap >= 0.25: **{len(sep25)}** of {len(cols)}")
    out.append(f"* columns with a gap >= 0.50: **{len(sep50)}**")
    out.append(f"* columns that are non-zero for at least one joker: {int((m != 0).any(0).sum())} of {len(cols)}\n")
    xcols = [c for c in cols if "xmult" in c]
    acols = [c for c in cols if ("mult" in c or "chips" in c) and "xmult" not in c and not c.startswith("proto_") and not c.startswith("cp_")]
    out.append(
        f"The classes are read off these same probe columns, so for them the gap is partly by construction; "
        f"the non-circular evidence is the neighbour-share table above, which uses every column. "
        f"The kind of response (xmult vs +mult / +chips) is carried by {len(xcols)} xmult-specific columns "
        f"({', '.join(f'`{c}`' for c in xcols)}) against {len(acols)} +mult / +chips ones, "
        f"spread over the hand, scored-card, held-card, other-joker and scaling families.\n"
    )
    out.append("| column | non-zero rate additive | non-zero rate multiplicative | mean value (additive / multiplicative, non-zero only) |")
    out.append("|---|---|---|---|")
    for g, c, a, b, ma, mb in rows[:16]:
        out.append(f"| `{c}` | {a:.2f} | {b:.2f} | {ma:.2f} / {mb:.2f} |")
    out.append("")
    dead = [c for ci, c in enumerate(cols) if not (m[:, ci] != 0).any()]
    out.append(f"### Dead joker columns ({len(dead)})\n")
    out.append("Never non-zero for any of the 150 jokers (kept so the layout does not depend on the roster; "
               "`alive_columns()` drops them): " + ", ".join(f"`{c}`" for c in dead) + "\n")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", metavar="KEY", help="print the non-zero columns of one catalog item")
    ap.add_argument("--report", action="store_true", help="print the nearest-neighbour / separation report")
    ap.add_argument("--write-docs", metavar="PATH", help="replace the generated tail of docs/DESCRIPTORS.md")
    a = ap.parse_args(argv)
    if a.audit:
        for c, v in audit(a.audit):
            print(f"{c:36s} {v:.4f}")
    if a.report:
        print(report())
    if a.write_docs:
        marker = "<!-- GENERATED BELOW: python engine-py/python/descriptors.py --write-docs docs/DESCRIPTORS.md -->"
        with open(a.write_docs, encoding="utf8") as f:
            head = f.read()
        head = head.split(marker)[0].rstrip() + "\n\n"
        with open(a.write_docs, "w", encoding="utf8", newline="\n") as f:
            f.write(head + marker + "\n\n" + report() + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
