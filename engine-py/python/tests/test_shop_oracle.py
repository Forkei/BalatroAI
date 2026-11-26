"""End-to-end CPU smoke of shop_oracle.py with a tiny random-weight obs-v4
policy (d_model 64, 1 layer): 6 roots x 4 candidates x 8 worlds, an
interrupted rollout run that resumes, a second uninterrupted run that must give
the same results, and the analysis. Runs in well under 2 minutes on CPU."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import evalkit  # noqa: E402
import shop_oracle as so  # noqa: E402
from policy import BalatroPolicy  # noqa: E402


def tiny_ckpt(path: Path) -> None:
    """Random weights with a nudge so greedy play reaches shops: the score
    preview prior (best previewed play) and type-head biases towards progress."""
    torch.manual_seed(0)
    pol = BalatroPolicy(d_model=64, n_layers=1, n_heads=8, d_ff=128, d_trunk=128, obs_v4=True, pv_prior=512)
    with torch.no_grad():
        for t, b in {0: 10, 2: 10, 14: 10, 8: 6, 15: 6, 11: 4, 12: 6, 10: 3}.items():
            pol.type_head.bias[t] += b
    torch.save({"model": pol.state_dict(), "config": {"n_heads": 8}}, path)


COMMON = ["--threads", "2", "--torch-threads", "2", "--device", "cpu"]


def results(run: Path) -> dict:
    out = {}
    for d in so.load_results(run):
        key = (d["r"], d["c"], d["w"])
        assert key not in out, f"job {key} recorded twice"
        out[key] = (d["won"], d["ante"], d["blinds"], d["steps"], d["trunc"])
    return out


def test_shop_oracle_smoke(tmp_path, capsys):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ck = tmp_path / "tiny.pt"
    tiny_ckpt(ck)
    pol = evalkit.load_policy(str(ck), torch.device("cpu"))
    assert pol.obs_v4 and pol.d_model == 64

    run = tmp_path / "run"
    so.main(["--run-dir", str(run), "--ckpt", str(ck), "--collect", "--roots", "6", "--max-cand", "4",
             "--chunk", "32", "--max-games", "256", *COMMON])
    roots = so.load_roots(run)
    assert len(roots) == 6
    for r in roots:
        assert r["ante"] >= 2 and 1 <= len(r["candidates"]) <= 4
        assert sum(c["is_net"] for c in r["candidates"]) == 1
        assert r["candidates"][0]["is_net"]
        assert 0 < r["net_prob"] <= 1
        kinds = [c["kind"] for c in r["candidates"]]
        assert len({tuple(c["enc"]) for c in r["candidates"]}) == len(kinds)
    n_jobs = sum(len(r["candidates"]) for r in roots) * 8

    # interrupted rollouts, then resume
    roll = ["--run-dir", str(run), "--rollouts", "--worlds", "8", "--lanes", "32", "--flush-jobs", "16", *COMMON]
    so.main(roll + ["--max-jobs", "50"])
    part = results(run)
    assert 0 < len(part) <= 50
    so.main(roll)
    full = results(run)
    assert len(full) == n_jobs
    assert all(full[k] == v for k, v in part.items())
    so.main(roll)                               # nothing left: a no-op
    assert results(run) == full

    # the same jobs in one uninterrupted run (other lane packing) give the same outcomes
    run2 = tmp_path / "run2"
    run2.mkdir()
    for f in ("config.json", "roots.jsonl"):
        shutil.copy(run / f, run2 / f)
    so.main(["--run-dir", str(run2), "--rollouts", "--worlds", "8", "--lanes", "17", *COMMON])
    assert results(run2) == full

    # a setting that differs from the run dir's is refused
    with pytest.raises(SystemExit):
        so.main(["--run-dir", str(run), "--rollouts", "--max-cand", "5", "--worlds", "8", *COMMON])

    capsys.readouterr()
    rep = so.main(["--run-dir", str(run), "--analyse", "--boot", "200"])
    assert rep == 0
    text = capsys.readouterr().out
    assert text.index("(i) POWER") < text.index("(ii) REPLICATED GAIN") < text.index("(vi)")
    assert "WHAT THIS SHOWS AND WHAT IT DOES NOT" in text
    a = json.loads((run / "analysis.json").read_text())
    assert a["n_roots"] == 6 and a["n_jobs"] == n_jobs
    for m in so.METRICS:
        assert m in a["power"] and m in a["replicated_gain"] and m in a["variance_components"]
    assert len(a["top"]) == 6
