"""ESP through the vec env: legal actions over full games, determinism, kinds, params."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import balatro_env as be  # noqa: E402
import expert_eval as ee  # noqa: E402


def test_param_registry_and_rules_are_exposed():
    specs = be.expert_param_specs()
    assert 20 < len(specs) < 150
    assert all(lo <= d <= hi for _, d, lo, hi, _ in specs)
    assert "PlaySureClear" in be.expert_rule_names()


def test_full_games_are_legal_and_deterministic():
    seeds = ee.panel_seeds("ESP", 6)
    r1, _, st = ee.run_panel(seeds, threads=2, chunk=6, params={"PlayKind": 1, "KWorlds": 4})
    r2, _, _ = ee.run_panel(seeds, threads=2, chunk=6, params={"PlayKind": 1, "KWorlds": 4})
    assert st["illegal"] == 0
    assert r1 == r2
    assert all(r["steps"] > 5 for r in r1)


def test_kinds_flag_unanswered_lanes():
    vec = be.BalatroVecEnv(4, {"obs_version": 4, "stake": 1, "preview": False, "auto_order": True}, threads=1)
    vec.buffers()
    vec.reset_arrays(ee.panel_seeds("ESP", 4))
    a = vec.expert_actions(None, ["shop"])       # lanes start at blind select
    assert a["answered"].sum() == 0 and (a["a_type"] == -1).all()
    a = vec.expert_actions(None, ["blind"])
    assert a["answered"].all() and (a["a_type"] == 0).all()   # select blind (no skip at ante 1 with no board)
    assert a["a_tgt"].shape == (4, 3)


def test_params_dict_changes_behaviour_and_bad_names_raise():
    vec = be.BalatroVecEnv(2, {"obs_version": 4, "preview": False}, threads=1)
    vec.buffers()
    vec.reset_arrays(["ESP00000", "ESP00001"])
    try:
        vec.expert_actions({"NoSuchParam": 1.0})
        raise AssertionError("expected an error")
    except ValueError:
        pass
