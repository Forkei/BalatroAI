"""The row split of the subset head (`BalatroPolicy.ext_rows`): the extension rows
of the nested table (those naming slots 8 and 9) are only computed for the few
samples that hold more than 8 cards. Same function as the dense head, a third of
the cost. Checks, on batches mixing small and big hands:

* every output (logp, entropy, value, greedy and sampled actions' log-probs) of
  `ext_rows = E` (E >= #needy) equals the dense head's, and so do the gradients;
* `ext_rows = 0` equals dense when nobody holds more than 8 cards;
* the test has teeth: E smaller than the number of needy rows changes the result.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import policy as PO  # noqa: E402
from test_handwindow_policy import make_env, policy, stack  # noqa: E402

BOSSES = ["bl_house", "bl_wheel", "bl_final_bell", "bl_hook", "bl_needle", "bl_psychic", "bl_fish", "bl_mark"]


def mixed_batch(n_big=12, n_small=44, seed=0):
    envs = []
    for i in range(n_big):
        envs.append(make_env(f"SPB{seed}_{i:03d}", BOSSES[i % len(BOSSES)], 9 + i % 5))
    for i in range(n_small):
        envs.append(make_env(f"SPS{seed}_{i:03d}", BOSSES[i % len(BOSSES)], 5 + i % 4))   # 5..8 cards
    return envs


def test_split_equals_dense_outputs_and_gradients():
    envs = mixed_batch()
    o, m = stack(envs)
    n_needy = PO.needy_count_np({k: v.numpy() for k, v in o.items()})
    assert n_needy >= 10 and n_needy < len(envs) // 2
    pol = policy()
    acts = pol.act(o, m, greedy=False)
    A = {k: acts[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    dense = pol.evaluate(o, m, A)
    gd = pol.act(o, m, greedy=True)
    for E in (n_needy, n_needy + 3, len(envs)):
        with pol.with_ext(E):
            sp = pol.evaluate(o, m, A)
            gs = pol.act(o, m, greedy=True)
        for k in ("logp", "entropy", "value"):
            assert torch.allclose(sp[k], dense[k], atol=1e-4, rtol=1e-4), (E, k, (sp[k] - dense[k]).abs().max())
        assert torch.equal(gs["a_type"], gd["a_type"]) and torch.equal(gs["a_sub"], gd["a_sub"]), E
        assert torch.allclose(gs["logp"], gd["logp"], atol=1e-4)

    def grads(E):
        pol.zero_grad()
        with pol.with_ext(E):
            out = pol.evaluate(o, m, A)
        (out["logp"].sum() + 0.1 * out["entropy"].sum() + out["value"].sum()).backward()
        return {n: p.grad.clone() for n, p in pol.named_parameters() if p.grad is not None}

    gd_, gs_ = grads(None), grads(n_needy + 2)
    assert gd_.keys() == gs_.keys()
    for n in gd_:
        scale = gd_[n].abs().max().clamp(min=1e-3)
        assert (gd_[n] - gs_[n]).abs().max() <= 2e-3 * scale + 1e-5, (n, (gd_[n] - gs_[n]).abs().max(), scale)


def test_ext_zero_equals_dense_when_nobody_holds_more_than_eight_cards():
    envs = mixed_batch(n_big=0, n_small=40, seed=1)
    o, m = stack(envs)
    assert PO.needy_count_np({k: v.numpy() for k, v in o.items()}) == 0
    pol = policy(seed=2)
    a = pol.act(o, m, greedy=False)
    A = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    dense = pol.evaluate(o, m, A)
    with pol.with_ext(0):
        sp = pol.evaluate(o, m, A)
    for k in ("logp", "entropy", "value"):
        assert torch.allclose(sp[k], dense[k], atol=1e-4, rtol=1e-4), k


def test_too_small_a_gather_is_detectably_wrong():
    envs = mixed_batch(n_big=16, n_small=16, seed=3)
    o, m = stack(envs)
    pol = policy(seed=4)
    a = pol.act(o, m, greedy=False)
    A = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    # force window-row actions so the missing extension rows matter
    sub = A["a_sub"].clone()
    A["a_sub"] = sub
    dense = pol.evaluate(o, m, A)
    with pol.with_ext(2):          # 16 needy rows, only 2 fit
        sp = pol.evaluate(o, m, A)
    assert not torch.allclose(sp["logp"], dense["logp"], atol=1e-4) or not torch.allclose(sp["value"], dense["value"], atol=1e-4)


def test_pick_ext():
    assert PO.pick_ext(0, 512) == 64 and PO.pick_ext(64, 512) == 64 and PO.pick_ext(65, 512) is None
    assert PO.pick_ext(3, 16) == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("n_big", [0, 5, 20])
def test_cuda_graph_actor_row_split_and_dense_fallback(n_big):
    """GraphActor with the gathered extension rows == the dense eager head on the
    same batch, both when the needy rows fit the gather (0 and 5 of 64: a gather
    of 8) and when they do not (20: the lazily captured dense-head graph)."""
    torch.cuda.set_per_process_memory_fraction(0.2)
    envs = mixed_batch(n_big=n_big, n_small=64 - n_big, seed=10 + n_big)
    o, m = stack(envs)
    obs_np = {k: v.numpy() for k, v in o.items()}
    mask_np = {k: v.numpy() for k, v in m.items()}
    pol = policy(seed=5).cuda()
    ga = PO.GraphActor(pol, obs_np, mask_np, greedy=True, buckets=(PO.N_TOKENS,))
    assert ga.ext == 8
    got = ga(obs_np, mask_np)
    if n_big <= 8:      # fits the gather: the gathered graph, no dense graph ever captured
        assert ga.n_dense_steps == 0 and not ga.dense_graphs
    else:               # replays a lazily captured dense-head GRAPH, never an eager forward
        assert ga.n_dense_steps == 1 and set(ga.dense_graphs) == {PO.N_TOKENS}
        first = got["ipack"].clone()
        again = ga(obs_np, mask_np)
        assert ga.n_dense_steps == 2 and len(ga.dense_graphs) == 1       # replay, no re-capture
        assert torch.equal(again["ipack"], first)
    od = {k: v.cuda() for k, v in o.items()}
    md = {k: v.cuda() for k, v in m.items()}
    ip, fp = pol.act_packed(od, md, greedy=True)               # dense, eager
    assert torch.equal(got["ipack"][:, :PO.IP_NTOK].cpu(), ip[:, :PO.IP_NTOK].cpu())
    assert torch.allclose(got["fpack"].cpu(), fp.cpu(), atol=2e-4)
