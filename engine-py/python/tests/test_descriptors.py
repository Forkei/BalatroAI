"""Descriptor tables as exported by balatro_env (engine/src/descriptors, docs/DESCRIPTORS.md).

The Rust suite (engine/tests/descriptors.rs) validates the tables against the Lua
and the probes; this file checks the numpy export: shapes, catalog-id alignment,
class-disjoint blocks, determinism across processes and threads, non-degeneracy,
spot-truth on the arrays, the audit CSVs, and the torch helper.
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

import balatro_env as be

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.dirname(HERE)
sys.path.insert(0, PY)
import descriptors as D  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SPEC = be.env_spec()
KEYS = list(be.catalog_keys())


def ln1p_scale(x, s):
    return math.copysign(math.log1p(abs(x)) / math.log1p(s), x) if x else 0.0


def gain(c=0.0, m=0.0, x=1.0):
    return math.log((100 + c) * (10 + m) * x / 1000.0)


def jcol(name):
    return D.columns("catalog").index("j:" + name)


def jval(key, col):
    return float(D.table("catalog")[KEYS.index(key), jcol(col)])


def test_raw_balatro_env_arrays_are_read_only():
    """The documented contract: every array balatro_env returns is read-only."""
    import balatro_env as be

    for fn in (be.desc_catalog, be.desc_blind, be.desc_tag, be.desc_voucher):
        arr, _ = fn()
        assert not arr.flags.writeable, fn.__name__
        with pytest.raises(ValueError):
            arr[0, 0] = 1.0


def test_shapes_and_alignment():
    cat = D.table("catalog")
    assert cat.dtype == np.float32
    assert cat.shape[0] == SPEC["CATALOG_SIZE"] + 1  # matches Embedding(CATALOG + 1)
    assert cat.shape[1] == len(D.columns("catalog"))
    assert not cat.flags.writeable
    # row 0 (padding) and the extra last row are zero
    assert not cat[0].any() and not cat[-1].any()
    assert D.table("blind").shape[0] == SPEC["N_BLINDS"] + 1
    assert not D.table("blind")[0].any()
    assert D.table("tag").shape[0] == SPEC["N_TAGS"]
    assert D.table("voucher").shape[0] == 33
    assert np.isfinite(cat).all()
    # names are unique per table
    for t in D.TABLES:
        cols = D.columns(t)
        assert len(set(cols)) == len(cols)
    # every real catalog id has a non-zero row; blinds / tags / vouchers too
    for i, k in enumerate(KEYS):
        if k:
            assert cat[i].any(), k
    for t in ("blind", "tag", "voucher"):
        arr = D.table(t)
        start = 0 if t == "tag" else 1
        assert all(arr[i].any() for i in range(start, arr.shape[0])), t


def test_class_blocks_are_disjoint():
    cat = D.table("catalog")
    bl = D.blocks()
    prefixes = {"b": ("c_base",), "j": "j_", "c": "c_", "v": "v_", "p": "p_", "m": "m_"}
    for i, k in enumerate(KEYS):
        if not k:
            continue
        if k == "c_base":
            own = "b"
        else:
            own = {"j_": "j", "v_": "v", "p_": "p", "m_": "m"}.get(k[:2])
            if own is None:  # c_* consumables (c_base handled above)
                own = "c"
        for c, sl in bl.items():
            if c != own:
                assert not cat[i, sl].any(), f"{k} has values in block {c}"
        assert cat[i, bl[own]].any(), k
    del prefixes


def test_deterministic_across_processes_and_threads():
    code = (
        "import hashlib, balatro_env as be\n"
        "a,_=be.desc_catalog(); b,_=be.desc_blind(); t,_=be.desc_tag(); v,_=be.desc_voucher()\n"
        "h=hashlib.sha256()\n"
        "for x in (a,b,t,v): h.update(x.tobytes())\n"
        "print(h.hexdigest())\n"
    )
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() for _ in range(2)]
    assert outs[0] == outs[1]
    here = hashlib.sha256()
    for n in D.TABLES:
        here.update(D.table(n).tobytes())
    assert here.hexdigest() == outs[0]
    # concurrent first-touch from many threads returns identical arrays
    res = []

    def work():
        res.append(be.desc_catalog()[0].tobytes())

    ts = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(res)) == 1 and res[0] == D.table("catalog").tobytes()


def test_non_degenerate_jokers():
    cat = D.table("catalog")
    cols = D.columns("catalog")
    rows = [i for i, k in enumerate(KEYS) if k.startswith("j_")]
    assert len(rows) == 150
    sub = cat[rows]
    # no two jokers share an identical row
    uniq = {r.tobytes() for r in sub}
    assert len(uniq) == 150
    # every joker has behavioural signal beyond the prototype fields
    beh = [i for i, c in enumerate(cols) if c.startswith("j:") and not c.startswith("j:proto_")]
    assert (sub[:, beh] != 0).any(1).all()


def test_spot_truth_on_the_arrays():
    # (key, column, expected) - Lua references in engine/tests/descriptors.rs
    g = gain
    checks = [
        ("j_joker", "h_mult_mean", ln1p_scale(4, 50)),  # card.lua:3980
        ("j_greedy_joker", "c_mult", ln1p_scale(3, 50)),  # card.lua:3217
        ("j_greedy_joker", "c_suit_diamonds", 1.0),
        ("j_greedy_joker", "c_suit_hearts", 0.0),
        ("j_baron", "k_xmult", ln1p_scale(0.5, 3)),  # card.lua:3287 held King x1.5
        ("j_baron", "k_rank_king", 1.0),
        ("j_blueprint", "o_copies_right", 1.0),  # card.lua:2304
        ("j_brainstorm", "o_copies_left", 1.0),  # card.lua:2321
        ("j_egg", "e_sell_total", ln1p_scale(3, 10)),  # card.lua:2985 +$3 sell value
        ("j_constellation", "s_use_planet", math.log(1.1)),  # card.lua:2727
        ("j_hologram", "s_add_cards", math.log(1.75)),  # card.lua:2456 (3 cards added)
        ("j_banner", "d_discards_left", g(90)),  # card.lua:3707
        ("j_mystic_summit", "d_discards_left", -g(0, 15)),  # card.lua:3694
        ("j_acrobat", "d_hands_left", -math.log(3)),  # card.lua:3688
        ("j_oops", "a_prob_ln", math.log(2)),  # card.lua:608
        ("j_gros_michel", "luck_p", 1 / 6),  # card.lua:3019
        ("j_bloodstone", "luck_p", 0.5),  # card.lua:3247
        ("j_8_ball", "c_rank_8", 1.0),  # card.lua:3106
        ("j_scary_face", "c_chips", ln1p_scale(30, 300)),  # card.lua:3136
        ("j_riff_raff", "b_jokers", ln1p_scale(2, 3)),  # card.lua:2529
        ("j_juggler", "a_hand_size", ln1p_scale(1, 3)),  # card.lua:586
        ("j_credit_card", "a_bankrupt", ln1p_scale(-20, 20)),  # card.lua:593
        ("j_chicot", "b_boss_disabled", 1.0),  # card.lua:2492
        ("j_luchador", "s_boss_disabled", 1.0),  # card.lua:2355
        ("j_mr_bones", "e_saves_from_loss", 1.0),  # card.lua:3047
        ("j_hack", "r_rank_low", 1.0),  # card.lua:3374
        ("j_dusk", "r_final_hand", 1.0),  # card.lua:3360
        ("j_mime", "r_held", 1.0),  # card.lua:3387
        ("j_four_fingers", "rule_four_fingers", 1.0),  # misc_functions.lua:524
        ("j_splash", "rule_splash", 1.0),  # state_events.lua:583
        ("j_cavendish", "h_xmult_mean", ln1p_scale(2, 3)),  # card.lua:3019 x3
        ("j_perkeo", "k_endshop_cons", ln1p_scale(1, 3)),  # card.lua:2413
        ("j_caino", "f_scales_on_destruction", 1.0),  # card.lua:2673
        ("j_matador", "f_acts_on_boss_blind", 1.0),  # card.lua:3719
    ]
    for key, col, want in checks:
        got = jval(key, col)
        assert abs(got - want) < 2e-3, f"{key}.{col}: {got} != {want}"
    # additive vs multiplicative jokers differ in the xmult columns
    assert jval("j_joker", "pot_xmult") == 0.0 and jval("j_cavendish", "pot_xmult") > 0.0
    assert jval("j_joker", "pot_mult") > 0.0
    # other classes
    ks = {k: i for i, k in enumerate(KEYS)}
    cols = D.columns("catalog")
    cat = D.table("catalog")

    def v(key, col):
        return float(cat[ks[key], cols.index(col)])

    assert abs(v("c_mercury", "c:cp_chips_per_level") - ln1p_scale(15, 300)) < 2e-3
    assert v("c_pluto", "c:cp_hand_high_card") == 1.0 and v("c_pluto", "c:cp_hand_pair") == 0.0
    assert abs(v("c_hermit", "c:cm_money") - ln1p_scale(10, 20)) < 2e-3
    assert abs(v("v_grabber", "v:v_hands") - ln1p_scale(1, 3)) < 2e-3
    assert abs(v("p_arcana_mega_1", "p:pk_choices") - ln1p_scale(2, 2)) < 2e-3
    assert v("m_gold", "m:m_held_dollars_eor") > 0 and v("m_glass", "m:m_break_p") == 0.25
    blind, bcols = be.desc_blind()
    bk = list(be.blind_keys())
    assert abs(blind[1 + bk.index("bl_wall"), bcols.index("bl_chip_mult")] - ln1p_scale(3, 5)) < 2e-3
    tag, tcols = be.desc_tag()
    assert tag[list(be.tag_keys()).index("tag_investment"), tcols.index("tt_eval")] == 1.0


def test_flag_probe_agreement_on_the_arrays():
    # hand-reviewed expectations (engine/src/descriptors/jflags.rs REVIEWED)
    exp = {
        "o_copies_right": {"j_blueprint"},
        "o_copies_left": {"j_brainstorm"},
        "b_boss_disabled": {"j_chicot"},
        "s_boss_disabled": {"j_luchador"},
        "e_saves_from_loss": {"j_mr_bones"},
        "rule_shortcut": {"j_shortcut"},
        "rule_smeared": {"j_smeared"},
        "rule_pareidolia": {"j_pareidolia"},
        "a_interest": {"j_to_the_moon"},
        "a_free_rerolls": {"j_chaos"},
        "x_expires_plays": {"j_ice_cream", "j_selzer"},
    }
    for col, want in exp.items():
        lit = {k for k in KEYS if k.startswith("j_") and jval(k, col) != 0.0}
        assert lit == want, (col, lit ^ want)


def test_audit_csv_is_fresh():
    """docs/descriptors/*.csv list every non-zero column per item; they must match the tables."""
    import csv

    path = os.path.join(ROOT, "docs", "descriptors", "jokers.csv")
    if not os.path.exists(path):
        pytest.skip("docs/descriptors not generated")
    cols = D.columns("catalog")
    with open(path, encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 150
    cat = D.table("catalog")
    for r in rows:
        want = {cols[i].split(":", 1)[1] for i in np.nonzero(cat[KEYS.index(r["key"])])[0]}
        got = {c.split("=")[0] for c in r["nonzero_columns"].split(";") if c}
        assert got == want, r["key"]


def test_nearest_neighbours_cluster():
    ks, m, cols = D._joker_matrix()
    nn, _ = D._cosine_neighbours(m, 3)
    idx = {k: i for i, k in enumerate(ks)}
    suits = {"j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker"}
    for k in suits:
        near = {ks[j] for j in nn[idx[k]]}
        assert len(near & suits) >= 2, (k, near)
    # Hand-type keyed jokers (Duo/Trio/Family/Order/Tribe, Jolly/Zany/..., Sly/Wily/...)
    # sit next to jokers keyed on the same hand types: the neighbours of The Tribe
    # (flush) are flush jokers, those of The Duo / Trio (pair / three of a kind) are
    # pair / trips jokers.
    flush = {"j_droll", "j_crafty", "j_tribe"}
    assert len({ks[j] for j in nn[idx["j_tribe"]]} & flush) >= 2
    pairish = {"j_duo", "j_trio", "j_jolly", "j_zany", "j_sly", "j_wily", "j_family", "j_mad", "j_clever"}
    for k in ("j_duo", "j_trio"):
        assert len({ks[j] for j in nn[idx[k]]} & pairish) >= 2, k
    cl = D.classes(ks, m, cols)
    mul = cl["multiplicative"]
    share = np.mean([mul[nn[i]].mean() for i in np.nonzero(mul)[0]])
    assert share > mul.mean() + 0.1  # xmult jokers sit next to xmult jokers


def test_torch_tables():
    torch = pytest.importorskip("torch")
    t = D.torch_tables()
    assert t["catalog"].shape == tuple(D.table("catalog").shape)
    assert t["catalog"].dtype == torch.float32
    assert not t["catalog"].requires_grad
    assert torch.equal(t["catalog"], torch.from_numpy(np.array(D.table("catalog"))))
    assert set(t["blocks"]) == {"b", "j", "c", "v", "p", "m"}


def test_deviations_listed():
    # The joker-branch fidelity sweep fixed every deviation the probes exposed
    # (Bootstraps, Matador, Caino, The Wheel, Stuntman): the list is empty and a
    # new entry must carry a real explanation.
    assert all(len(d) > 40 for _, d in D.deviations())
    assert not {"j_bootstraps", "j_matador", "j_caino", "bl_wheel"} & {k for k, _ in D.deviations()}
