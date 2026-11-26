"""kit_panel.py without a GPU: the item catalog, the one-item kits, the paired
table (synthetic rows), and the resumable rebuild of panel.csv."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_env as be  # noqa: E402
import evalkit  # noqa: E402
import kit_panel as kp  # noqa: E402


def test_catalog_items_and_kits():
    cat = kp.catalog()
    items = kp.select_items("all", cat)
    jokers = kp.select_items("jokers", cat)
    t1, t2 = kp.select_items("tier1", cat), kp.select_items("tier2", cat)
    assert len(jokers) == 150 and len(t1) == 16 and len(t2) == 16 and len(items) == 182
    # a tier-2 voucher is run together with its tier-1, in that order
    assert kp.item_kit("v_glow_up", cat) == {"vouchers": ["v_hone", "v_glow_up"]}
    assert kp.item_kit("v_hone", cat) == {"vouchers": ["v_hone"]}
    assert kp.item_kit("j_baron", cat) == {"jokers": ["j_baron"]}
    # every item's kit is a valid start_kit config for the engine
    for k in items:
        be.BalatroVecEnv(1, {"start_kit": kp.item_kit(k, cat)}, threads=1)
    # rarity and cost come from the engine's catalog
    assert cat["j_baron"]["rarity"] == 3 and cat["j_baron"]["cost"] == 8
    assert cat["v_hone"]["cost"] == 10
    assert kp.select_items("j_baron,jokers", cat).count("j_baron") == 1
    try:
        kp.select_items("j_nope", cat)
    except SystemExit:
        pass
    else:
        raise AssertionError("unknown item accepted")


def _rows(seeds, won, ante, blinds):
    return [dict(seed=s, won=w, final_ante=a, blinds=b, steps=1, moves=0, truncated=0, last_blind="")
            for s, w, a, b in zip(seeds, won, ante, blinds)]


def test_paired_has_blinds_and_the_table_is_rebuilt_from_rows_files(tmp_path):
    seeds = [f"S{i}" for i in range(40)]
    base = _rows(seeds, [0] * 40, [3] * 40, [8] * 40)
    up = _rows(seeds, [1] * 20 + [0] * 20, [5] * 20 + [3] * 20, [12] * 20 + [8] * 20)
    p = evalkit.paired(base, up)
    assert p["n"] == 40 and abs(p["d_win"] - 0.5) < 1e-9 and abs(p["d_blinds"] - 2.0) < 1e-9
    assert p["d_blinds_ci95"] > 0

    cat = kp.catalog()
    (tmp_path / "rows").mkdir()
    evalkit.write_rows(base, tmp_path / "baseline.csv")
    for key in ("j_baron", "v_hieroglyph"):
        kit = kp.item_kit(key, cat)
        (tmp_path / "rows" / f"{key}.kit.json").write_text(json.dumps(dict(kit, _label=None)))
        evalkit.write_rows(up, tmp_path / "rows" / f"{key}.csv")
    table = kp.write_panel(tmp_path, cat, evalkit.read_rows(tmp_path / "baseline.csv"))
    assert {r["key"] for r in table} == {"j_baron", "v_hieroglyph"}
    out = list(csv.DictReader(open(tmp_path / "panel.csv")))
    by = {r["key"]: r for r in out}
    assert list(out[0].keys()) == kp.COLUMNS
    assert by["j_baron"]["rarity"] == "3" and by["j_baron"]["n"] == "40"
    # the ante bookkeeping of Hieroglyph is reported and adjusted for
    assert by["v_hieroglyph"]["ante_shift"] == "-1"
    assert abs(float(by["v_hieroglyph"]["d_ante_adj"]) - (float(by["v_hieroglyph"]["d_ante"]) + 1)) < 1e-9
    assert abs(float(by["v_hieroglyph"]["d_blinds_adj"]) - (float(by["v_hieroglyph"]["d_blinds"]) - 3)) < 1e-9
    assert json.loads(by["j_baron"]["kit"]) == {"jokers": ["j_baron"]}
    # the markdown report runs on the table
    md = kp.report(tmp_path / "panel.csv", "d_win", top=1)
    assert "Largest 1 gains" in md and "Rank correlation" in md and "j_baron" in md


def test_kit_joker_tracking_columns(tmp_path):
    seeds = [f"S{i}" for i in range(10)]
    base = _rows(seeds, [0] * 10, [3] * 10, [8] * 10)
    kit = _rows(seeds, [1] * 10, [5] * 10, [12] * 10)
    for i, r in enumerate(kit):
        r["kit_gone_step"] = 1 if i < 7 else (30 if i < 9 else -1)   # sold first / later / never
        r["kit_held_b1"] = 0 if i < 7 else 1
    evalkit.write_rows(kit, tmp_path / "k.csv")
    back = evalkit.read_rows(tmp_path / "k.csv")
    assert back[0]["kit_gone_step"] == 1 and back[9]["kit_gone_step"] == -1
    row = kp.summarize_item("j_baron", {"jokers": ["j_baron"]}, kp.catalog(), base, back)
    assert row["sold_first"] == 0.7 and abs(row["held_b1"] - 0.3) < 1e-9
    # vouchers carry no tracking columns
    row = kp.summarize_item("v_hone", {"vouchers": ["v_hone"]}, kp.catalog(), base,
                            _rows(seeds, [1] * 10, [5] * 10, [12] * 10))
    assert row["sold_first"] == "" and row["held_b1"] == ""


def test_cash_control_columns(tmp_path):
    seeds = [f"S{i}" for i in range(20)]
    cat = kp.catalog()
    base = _rows(seeds, [0] * 20, [3] * 20, [8] * 20)
    cash = _rows(seeds, [1] * 10 + [0] * 10, [5] * 10 + [3] * 10, [12] * 10 + [8] * 10)   # what $4 buys
    item = _rows(seeds, [1] * 12 + [0] * 8, [5] * 12 + [3] * 8, [12] * 12 + [8] * 8)       # j_baron (cost 8 -> sells for $4)
    (tmp_path / "rows").mkdir()
    evalkit.write_rows(base, tmp_path / "baseline.csv")
    for key, kit, rows in (("cash_4", {"dollars": 4}, cash), ("j_baron", {"jokers": ["j_baron"]}, item)):
        (tmp_path / "rows" / f"{key}.kit.json").write_text(json.dumps(kit))
        evalkit.write_rows(rows, tmp_path / "rows" / f"{key}.csv")
    table = kp.write_panel(tmp_path, cat, base)
    assert [r["key"] for r in table] == ["j_baron"]          # controls are not items
    r = table[0]
    assert r["cash_control"] == "cash_4" and abs(r["d_win_vs_cash"] - 0.1) < 1e-9
    ctl = list(csv.DictReader(open(tmp_path / "cash_controls.csv")))
    assert ctl[0]["control"] == "cash_4" and float(ctl[0]["d_win"]) == 0.5
    md = kp.report(tmp_path / "panel.csv", "d_win_vs_cash", top=1)
    assert "j_baron" in md


def test_spearman_matches_a_known_case():
    rho, n, p = kp.spearman([1, 2, 3, 4, 5, 6], [2, 1, 4, 3, 6, 5])
    assert n == 6 and abs(rho - 0.8285714285714286) < 1e-9
    rho, _, _ = kp.spearman([1, 2, 3, 3, 5], [5, 4, 3, 3, 1])
    assert abs(rho + 1.0) < 1e-9


def test_line_fit_pools_the_controls_and_the_headline_vs_cash_uses_it(tmp_path):
    # exact line + noise-free: the fit recovers it and its prediction se is small
    pred = kp.line_fit(list(range(1, 11)), [0.01 * k for k in range(1, 11)], [0.03] * 10)
    v, se = pred(4)
    assert abs(v - 0.04) < 1e-12 and 0.0 < se < 0.03
    # a noisy control at k = 4 does not move the item's comparison by its noise
    seeds = [f"S{i}" for i in range(200)]
    rng = np.random.default_rng(0)
    cat = kp.catalog()
    base = _rows(seeds, [0] * 200, [3] * 200, [8] * 200)
    (tmp_path / "rows").mkdir()
    evalkit.write_rows(base, tmp_path / "baseline.csv")
    for k in range(1, 11):
        won = (rng.random(200) < 0.02 * k).astype(int).tolist()
        (tmp_path / "rows" / f"cash_{k}.kit.json").write_text(json.dumps({"dollars": k}))
        evalkit.write_rows(_rows(seeds, won, [3] * 200, [8] * 200), tmp_path / "rows" / f"cash_{k}.csv")
    item_won = (rng.random(200) < 0.08).astype(int).tolist()
    (tmp_path / "rows" / "j_baron.kit.json").write_text(json.dumps({"jokers": ["j_baron"]}))
    evalkit.write_rows(_rows(seeds, item_won, [3] * 200, [8] * 200), tmp_path / "rows" / "j_baron.csv")
    r = kp.write_panel(tmp_path, cat, base)[0]
    assert r["cash_mode"] == "fit"
    # 8 dollars sells for $4: the line says about +0.08 * ... and both columns exist
    assert "d_win_vs_rawcash" in r and "d_blinds_vs_cash_ci95" in r
    assert r["d_win_vs_cash_ci95"] >= r["d_win_ci95"] - 1e-9        # the fit's se only widens it
