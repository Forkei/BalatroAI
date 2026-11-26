"""Correctness gates for the CUDA-graph PPO update (graph_update.py, train_v3 --graph-update).

Two setups run every GPU gate:
  small  a random-init d64/2L net on real v4 states from a random-policy rollout
         (no checkpoint needed, ~10 s, a few hundred MB of VRAM);
  real   the d256/4L run6c checkpoint ($BALATRO_CKPT, v3 weights loaded into
         BalatroPolicy(obs_v4=True) with strict=False) on a ~20k-row rollout
         collected through the v4 env with auto_order (cached next to the traces;
         delete tests/_traces/graph_update_*.npz after any engine behaviour change).

Gates (the numbering of the task):
  1/2  gradients and loss statistics of one full effective batch: graphed
       ("manual" and "callable") vs the original loop (`legacy_accumulate`).
       fp32 (TF32 off): <= 1e-4 relative. bf16: <= the noise floor measured
       eager-vs-eager (original loop vs the new eager loop and vs the original
       loop at half the micro-batch), times a small safety factor.
  3    a zero-weight-padded chunk leaves the gradients unchanged in fp32.
  4    30 optimizer steps eager vs graphed from the same weights and data order.
  5    a short REAL training smoke (tests/test_graph_update.py::test_train_smoke,
       opt-in: BALATRO_GRAPH_SMOKE=1).
Plus: plan_chunks == the original chunking, fallbacks (grad_checkpoint, forced
capture failure), micro-batch change (OOM back-off) re-capture, p.grad reset.

"relative" below = max|a-b| / max(max|ref|, 1e-3 * max over ALL parameters of
max|ref|) per parameter tensor: tensors whose true gradient is analytically 0
(play_out/discard_out bias, pointer-key biases: softmax is shift-invariant) carry
fp32 rounding noise ~1e-9 and would otherwise report noise/noise.
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
PYDIR = HERE.parent
sys.path.insert(0, str(PYDIR))

import graph_update as G  # noqa: E402
from policy import K_BUCKETS, BalatroPolicy, pick_k  # noqa: E402

CUDA = torch.cuda.is_available()
if CUDA:    # shared machine: this module never takes more than a quarter of the VRAM
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("BALATRO_TEST_VRAM_FRACTION", "0.25")))
gpu = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
CKPT = os.environ.get("BALATRO_CKPT", "")
TRACES = HERE / "_traces"
HP = G.Hparams()
BF16_SAME_CHUNK_TOL = 1e-2   # measured graph-vs-eager (same chunks): 5e-4 small, 2.4e-3 real


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def rel_err(a: list[torch.Tensor], b: list[torch.Tensor]) -> tuple[float, int]:
    """max per-tensor relative error of a vs reference b, and the worst index."""
    scale = max(float(y.abs().max()) for y in b)
    tau = 1e-3 * scale
    worst, wi = 0.0, -1
    for i, (x, y) in enumerate(zip(a, b)):
        d = float((x - y).abs().max()) / max(float(y.abs().max()), tau, 1e-30)
        if d > worst:
            worst, wi = d, i
    return worst, wi


def grads(pol) -> list[torch.Tensor]:
    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            for p in pol.parameters()]


def stat_rel(a, b) -> float:
    return max(abs(x - y) / max(abs(y), 1e-6) for x, y in zip(a, b))


def make_small(device) -> BalatroPolicy:
    torch.manual_seed(0)
    pol = BalatroPolicy(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_trunk=128,
                        obs_v4=True).to(device)
    perturb_v4(pol)
    return pol


def perturb_v4(pol, std=0.02):
    """v4 branches are zero-initialised (a v3 net computes the same function):
    give them weight so the gates exercise every parameter."""
    g = torch.Generator(device="cpu").manual_seed(1)
    with torch.no_grad():
        for n, p in pol.named_parameters():
            if "v4_" in n or "pv_" in n:
                p.add_(torch.randn(p.shape, generator=g).to(p) * std)


def load_real(device) -> BalatroPolicy:
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    d = sd["out_norm.bias"].shape[0]
    pol = BalatroPolicy(d_model=d, d_ff=sd["encoder.layers.0.linear1.weight"].shape[0],
                        d_trunk=sd["trunk.0.weight"].shape[0],
                        n_layers=len([k for k in sd if k.endswith(".self_attn.in_proj_weight")]),
                        n_heads=8 if d % 6 else 6, obs_v4=True).to(device)
    pol.load_state_dict(sd, strict=False)
    perturb_v4(pol)
    return pol


class Setup:
    def __init__(self, name, pol, data, micro, batch):
        self.name, self.pol, self.data, self.micro, self.batch = name, pol, data, micro, batch
        self.init_sd = copy.deepcopy(pol.state_dict())

    def reset(self):
        self.pol.load_state_dict(self.init_sd)
        for p in self.pol.parameters():
            p.grad = None

    def eff(self, seed=0, n=None):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(self.data.total)[: n or self.batch]
        return perm[np.argsort(self.data.ntok_cpu[perm], kind="stable")]


_SETUPS: dict[str, Setup] = {}


def get_setup(name: str) -> Setup:
    if name in _SETUPS:
        return _SETUPS[name]
    dev = torch.device("cuda")
    if name == "small":
        pol = make_small(dev)
        data = G.collect_rollout(pol, dev, None, n_envs=64, steps=48, warmup=150, seed=3, threads=2)
        s = Setup("small", pol, data, micro=256, batch=1024)
    else:
        if not CKPT:
            pytest.skip("set BALATRO_CKPT to run the real-checkpoint gates")
        pol = load_real(dev)
        TRACES.mkdir(exist_ok=True)
        f = TRACES / f"graph_update_{Path(CKPT).stem}.npz"
        if f.exists():
            data = G.UpdateData.load(f, dev)
        else:
            data = G.collect_rollout(pol, dev, torch.bfloat16, n_envs=256, steps=80,
                                     warmup=1200, seed=0)
            data.save(f)
        s = Setup("real", pol, data, micro=256, batch=2048)
    _SETUPS[name] = s
    return s


@pytest.fixture(params=["small", "real"])
def setup(request) -> Setup:
    if not CUDA:
        pytest.skip("needs a CUDA GPU")
    return get_setup(request.param)


@pytest.fixture(autouse=True)
def _free_gpu_between_tests():
    yield
    import gc
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


@pytest.fixture
def fp32_exact():
    """TF32 off so fp32 comparisons are IEEE fp32 (the trainer enables TF32)."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def updater(setup: Setup, mode, amp, **kw) -> G.PPOUpdater:
    # dense subset head unless a test asks for the row split (ext="auto"): the
    # graph / padding / grad-buffer gates below are about the graphs, and their
    # tiny micro-batches hold too many >8-card rows for a small gather
    kw.setdefault("ext", None)
    return G.PPOUpdater(setup.pol, HP, amp, torch.device("cuda"), graph=mode,
                        log=lambda m: None, **kw)


def run_updater(setup, up, eff, micro=None):
    acc = up.accumulate(setup.data, eff, micro or setup.micro)
    torch.cuda.synchronize()
    return grads(setup.pol), acc.tolist()


def run_legacy(setup, eff, amp, micro=None):
    st = G.legacy_accumulate(setup.pol, setup.data, eff, micro or setup.micro, HP, amp,
                             torch.device("cuda"))
    torch.cuda.synchronize()
    return grads(setup.pol), st


# --------------------------------------------------------------------------
# CPU: chunk planning, padding algebra
# --------------------------------------------------------------------------

def _legacy_plan(ntok, micro):
    out, m0 = [], 0
    while m0 < len(ntok):
        mi = ntok[m0:m0 + micro]
        kk = pick_k(int(mi.max()))
        cap = max(256, micro * K_BUCKETS[0] // kk)
        if len(mi) > cap:
            mi = mi[:cap]
            kk = pick_k(int(mi.max()))
        out.append((m0, m0 + len(mi), kk))
        m0 += len(mi)
    return out


def test_plan_chunks_equals_original_loop():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 9000))
        probs = rng.dirichlet(np.ones(4) * rng.choice([0.05, 0.5, 5]))
        ntok = np.sort(rng.choice([12, 16, 20, 24, 30, 32, 40, 45], size=n,
                                  p=np.r_[probs[:1], probs[1:2] / 2, probs[1:2] / 2, probs[2:3] / 2,
                                          probs[2:3] / 4, probs[2:3] / 4, probs[3:] / 2, probs[3:] / 2]))
        micro = int(rng.choice([256, 512, 1000, 2048, 4096]))
        assert G.plan_chunks(ntok, micro) == _legacy_plan(ntok, micro)


def test_rung_sizes_cover_every_chunk():
    up = G.PPOUpdater(torch.nn.Linear(1, 1), HP, None, torch.device("cpu"), graph=None)
    up.rungs = 4
    for micro in (256, 1000, 2048):
        for k in K_BUCKETS:
            sizes = up.rung_sizes(micro, k)
            assert sizes[-1] == G.row_cap(micro, k)
            assert all(a < b for a, b in zip(sizes, sizes[1:]))
            assert max(b - a for a, b in zip([0] + sizes, sizes)) <= -(-G.row_cap(micro, k) // up.rungs_for(k)) + 8


def _net_loss(pol, k, data, rows, pad, amp=None):
    """UpdateNet on `rows` real rows + `pad` zero-weight rows (copies of row 0)."""
    dev = data.obs_f.device
    idx = torch.as_tensor(np.r_[rows, np.full(pad, rows[0])], device=dev)
    r = torch.cat([torch.ones(len(rows)), torch.zeros(pad)]).to(dev)
    net = G.UpdateNet(pol, k, HP, amp)
    pol.zero_grad(set_to_none=True)
    loss, st = net(*[getattr(data, n).index_select(0, idx) for n in G.DATA_KEYS], r,
                   torch.tensor([0.5], device=dev))
    loss.backward()
    return loss.detach(), st, [p.grad.clone() for p in pol.parameters()]


def test_padding_is_exact_noop_cpu():
    """CPU fp32: padding rows change nothing (gradient bit-identity is not
    expected across different GEMM shapes: the summation order differs, which
    is ~1e-6 relative on this machine, so: <= 1e-5 relative)."""
    pol = make_small(torch.device("cpu"))
    data = G.collect_rollout(pol, torch.device("cpu"), None, n_envs=32, steps=24, warmup=100,
                             seed=5, threads=2)
    rows = np.arange(0, 200)
    l0, s0, g0 = _net_loss(pol, 16, data, rows, 0)
    l1, s1, g1 = _net_loss(pol, 16, data, rows, 57)
    assert abs(float(l0 - l1)) <= 1e-6 * abs(float(l0)) + 1e-9
    assert torch.allclose(s0, s1, rtol=1e-5, atol=1e-8)
    assert rel_err(g1, g0)[0] <= 1e-5


# --------------------------------------------------------------------------
# GPU gates
# --------------------------------------------------------------------------

def _gate12_fp32(setup, mode):
    eff = setup.eff()
    setup.reset()
    g_ref, s_ref = run_legacy(setup, eff, None)
    up = updater(setup, mode, None, rungs=4, buckets=(16, 24) if mode == "callable" else K_BUCKETS)
    g, s = run_updater(setup, up, eff)
    assert up.active, up.disabled_reason
    e, wi = rel_err(g, g_ref)
    assert e <= 1e-4, f"{mode}: grad rel err {e:.2e} at param #{wi}"
    assert stat_rel(s, s_ref) <= 1e-4, (s, s_ref)
    assert up.stats["graph_chunks"] > 0
    # second call (replay path, grads zeroed in place) agrees too
    g2, s2 = run_updater(setup, up, eff)
    assert rel_err(g2, g_ref)[0] <= 1e-4 and stat_rel(s2, s_ref) <= 1e-4
    up.release()


def _gate12_bf16(setup, mode):
    amp = torch.bfloat16
    eff = setup.eff()
    setup.reset()
    g_ref, s_ref = run_legacy(setup, eff, amp)
    # eager-vs-eager noise floor: same step computed in a different but equally
    # valid way (new eager loop; original loop at half the micro-batch)
    ue = updater(setup, None, amp)
    g_e, s_e = run_updater(setup, ue, eff)
    g_h, s_h = run_legacy(setup, eff, amp, micro=setup.micro // 2)
    floor = max(rel_err(g_e, g_ref)[0], rel_err(g_h, g_ref)[0])
    sfloor = max(stat_rel(s_e, s_ref), stat_rel(s_h, s_ref))
    up = updater(setup, mode, amp, rungs=4, buckets=(16, 24) if mode == "callable" else K_BUCKETS)
    g, s = run_updater(setup, up, eff)
    assert up.active, up.disabled_reason
    e, wi = rel_err(g, g_ref)
    print(f"\n[{setup.name} {mode}] bf16 grad rel err {e:.2e} (eager-vs-eager floor {floor:.2e}); "
          f"stats {stat_rel(s, s_ref):.2e} (floor {sfloor:.2e})")
    assert e <= max(2.0 * floor, 5e-3), f"grad rel err {e:.2e} > floor {floor:.2e} (param #{wi})"
    # the stats are means over thousands of rows: only borderline clip decisions move them
    assert stat_rel(s, s_ref) <= max(3.0 * sfloor, 5e-2), (s, s_ref)
    up.release()


@gpu
def test_gate12_fp32_matches_original_loop(setup, fp32_exact):
    _gate12_fp32(setup, "manual")


@gpu
def test_gate12_bf16_within_eager_noise_floor(setup):
    _gate12_bf16(setup, "manual")


@gpu
def test_bf16_graph_vs_eager_same_chunking_tight(setup):
    """The loose bf16 gates above compare against the original loop and its
    chunking noise floor (~5e-2). Here the reference is the SAME chunks computed
    eagerly (the new eager loop, no padding): the graph replay differs only by
    padding rows / GEMM shapes, so it must agree ~100x tighter."""
    amp = torch.bfloat16
    eff = setup.eff()
    setup.reset()
    g_e, s_e = run_updater(setup, updater(setup, None, amp), eff)
    up = updater(setup, "manual", amp, rungs=4)
    g, s = run_updater(setup, up, eff)
    assert up.active, up.disabled_reason
    e = rel_err(g, g_e)[0]
    print(f"\n[{setup.name}] bf16 graph vs eager, same chunking: grad rel {e:.2e}, "
          f"stats {stat_rel(s, s_e):.2e}")
    assert e <= BF16_SAME_CHUNK_TOL
    assert stat_rel(s, s_e) <= BF16_SAME_CHUNK_TOL
    up.release()


@gpu
def test_gate3_padded_chunk_gradients_fp32(setup, fp32_exact):
    """A chunk padded with zero-weight rows: same gradients/loss as unpadded."""
    dev = torch.device("cuda")
    rows = setup.eff()[:200]
    k = pick_k(int(setup.data.ntok_cpu[rows].max()))
    setup.reset()
    l0, s0, g0 = _net_loss(setup.pol, k, setup.data, rows, 0)
    l1, s1, g1 = _net_loss(setup.pol, k, setup.data, rows, 56)
    # repeat the unpadded run: GPU reductions (atomics in embedding/gather
    # backward) are not bit-deterministic, so that is the bit-level reference
    l2, s2, g2 = _net_loss(setup.pol, k, setup.data, rows, 0)
    e_pad, e_rep = rel_err(g1, g0)[0], rel_err(g2, g0)[0]
    n_equal = sum(bool(torch.equal(a, b)) for a, b in zip(g0, g1))
    print(f"\n[{setup.name}] padded vs unpadded: max rel {e_pad:.2e} ({n_equal}/{len(g0)} tensors bit-equal); "
          f"unpadded repeat: {e_rep:.2e}")
    assert e_pad <= 1e-4        # the residual is fp32 rounding: see the module docstring / docs
    assert abs(float(l0 - l1)) <= 1e-6 * abs(float(l0)) + 1e-9
    assert torch.allclose(s0, s1, rtol=1e-5, atol=1e-9)
    del dev


@gpu
def test_graph_padding_matches_eager_chunking(setup, fp32_exact):
    """Rungs=1 (every chunk padded up to the full graph) == rungs=8 == eager."""
    eff = setup.eff(seed=7, n=setup.batch - setup.micro // 2 - 5)     # ragged tail
    setup.reset()
    ref = run_updater(setup, updater(setup, None, None), eff)
    for rungs in (1, 8):
        up = updater(setup, "manual", None, rungs=rungs)
        g, s = run_updater(setup, up, eff)
        assert up.active
        assert rel_err(g, ref[0])[0] <= 1e-4, rungs
        assert stat_rel(s, ref[1]) <= 1e-4
        if rungs == 1:
            assert up.stats["pad_rows"] > 0          # the test really pads
        up.release()


@gpu
def test_all_buckets_exact_with_forced_plan(setup, fp32_exact):
    """Every K graph computes the same gradient on rows that fit (K is only an
    upper bound on the token count): K=16 rows through graphs 24/32/45."""
    eff = setup.eff(seed=11, n=512)
    rows16 = eff[setup.data.ntok_cpu[eff] <= 16]
    assert len(rows16) > 100
    eff = rows16
    setup.reset()
    g_ref, s_ref = run_updater(setup, updater(setup, None, None), eff, micro=256)
    up = updater(setup, "manual", None, rungs=2)
    for k in K_BUCKETS:
        n = len(eff)
        g, s = run_updater_plan(setup, up, eff, [(0, n // 2, k), (n // 2, n, k)])
        assert rel_err(g, g_ref)[0] <= 1e-4, k
        assert stat_rel(s, s_ref) <= 1e-4, k
    up.release()


def run_updater_plan(setup, up, eff, plan):
    acc = up.accumulate(setup.data, eff, setup.micro, plan=plan)
    torch.cuda.synchronize()
    return grads(setup.pol), acc.tolist()


def init_params(setup):
    return [setup.init_sd[n].clone() for n, _ in setup.pol.named_parameters()]


def move_err(a, b, init) -> float:
    """max over all parameters of |a-b|, relative to the largest parameter
    movement of the reference run (|b - init|). Per-tensor relative movement is
    meaningless for noise-driven tensors (Adam normalises their tiny gradients)."""
    mv = max(float((y - i).abs().max()) for y, i in zip(b, init))
    return max(float((x - y).abs().max()) for x, y in zip(a, b)) / max(mv, 1e-30)


def _train(setup, mode, amp, steps, micro, seed=0, rungs=4):
    """steps optimizer steps from the initial weights on a fixed data order."""
    setup.reset()
    pol = setup.pol
    optim = torch.optim.Adam(pol.parameters(), lr=3e-4, eps=1e-5, fused=True)
    up = updater(setup, mode, amp, rungs=rungs) if mode != "legacy" else None
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(steps):
        perm = rng.permutation(setup.data.total)[:setup.batch]
        eff = perm[np.argsort(setup.data.ntok_cpu[perm], kind="stable")]
        if up is None:
            st = G.legacy_accumulate(pol, setup.data, eff, micro, HP, amp, torch.device("cuda"))
        else:
            st = up.accumulate(setup.data, eff, micro).tolist()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
        optim.step()
        stats.append(st)
    if up is not None:
        assert (mode is None) or up.active, up.disabled_reason
        up.release()
    return [p.detach().clone() for p in pol.parameters()], np.array(stats)


@gpu
def test_gate4_30_steps_fp32(setup, fp32_exact):
    ref, st_ref = _train(setup, "legacy", None, 30, setup.micro)
    out, st = _train(setup, "manual", None, 30, setup.micro)
    e = move_err(out, ref, init_params(setup))
    print(f"\n[{setup.name}] 30 steps fp32: max |theta_graph - theta_eager| / largest movement = {e:.2e}")
    assert e <= 1e-3
    assert np.allclose(st, st_ref, rtol=2e-3, atol=1e-5), np.abs(st - st_ref).max()


@gpu
def test_gate4_30_steps_bf16(setup):
    amp = torch.bfloat16
    init = init_params(setup)
    ref, st_ref = _train(setup, "legacy", amp, 30, setup.micro)
    ref2, st_ref2 = _train(setup, None, amp, 30, setup.micro // 2)     # eager-vs-eager floor
    out, st = _train(setup, "manual", amp, 30, setup.micro)
    floor, e = move_err(ref2, ref, init), move_err(out, ref, init)
    print(f"\n[{setup.name}] 30 steps bf16: graph-vs-eager {e:.2e}, eager-vs-eager floor {floor:.2e}")
    assert e <= max(2.0 * floor, 0.05)
    # the logged statistics follow the same trajectory
    assert np.allclose(st.mean(0), st_ref.mean(0), rtol=0.15, atol=2e-3), (st.mean(0), st_ref.mean(0))


# --------------------------------------------------------------------------
# fallbacks and robustness
# --------------------------------------------------------------------------

@gpu
def test_grad_checkpoint_disables_graphs(setup):
    setup.pol.grad_checkpoint = True
    msgs = []
    try:
        up = G.PPOUpdater(setup.pol, HP, None, torch.device("cuda"), graph="manual", log=msgs.append, ext=None)
        assert not up.active and "grad_checkpoint" in up.disabled_reason
        assert any("DISABLED" in m for m in msgs)
        up.accumulate(setup.data, setup.eff(), setup.micro)          # eager still works
    finally:
        setup.pol.grad_checkpoint = False


@gpu
def test_capture_failure_falls_back_to_eager(setup, fp32_exact, monkeypatch):
    msgs = []
    up = G.PPOUpdater(setup.pol, HP, None, torch.device("cuda"), graph="manual", log=msgs.append, ext=None)

    def boom(self, s, warmup=3):
        raise RuntimeError("injected capture failure")
    monkeypatch.setattr(G.PPOUpdater, "_capture_manual", boom)
    eff = setup.eff()
    setup.reset()
    g_ref, s_ref = run_updater(setup, updater(setup, None, None), eff)
    g, s = run_updater(setup, up, eff)
    assert not up.active and "injected" in up.disabled_reason
    assert any("DISABLED -> eager" in m and "injected" in m for m in msgs), msgs
    assert rel_err(g, g_ref)[0] <= 1e-5 and stat_rel(s, s_ref) <= 1e-5


@gpu
def test_replay_failure_falls_back_mid_batch(setup, fp32_exact):
    msgs = []
    up = G.PPOUpdater(setup.pol, HP, None, torch.device("cuda"), graph="manual", log=msgs.append, ext=None)
    eff = setup.eff()
    setup.reset()
    g_ref, s_ref = run_updater(setup, updater(setup, None, None), eff)
    run_updater(setup, up, eff)                                      # captures
    assert up.active
    s0 = next(iter(up.slots.values()))
    s0.graph = None                                                  # replay will raise
    for s in up.slots.values():
        s.graph = None
    g, s = run_updater(setup, up, eff)
    assert not up.active and any("replay failed" in m for m in msgs)
    assert rel_err(g, g_ref)[0] <= 1e-5 and stat_rel(s, s_ref) <= 1e-5


@gpu
def test_micro_change_recaptures_and_grads_reset(setup, fp32_exact):
    """OOM back-off halves `micro`: the graphs are rebuilt for the new size.
    Also: someone setting p.grad=None between batches must not corrupt a replay."""
    eff = setup.eff(seed=4)
    setup.reset()
    g_ref, s_ref = run_updater(setup, updater(setup, None, None), eff, micro=setup.micro)
    up = updater(setup, "manual", None, rungs=1, buckets=(16, 24))   # small: a recapture leaves ~1 GB behind
    micro0 = 2 * setup.micro                                         # caps differ from micro/2's
    g, s = run_updater(setup, up, eff, micro=micro0)
    assert rel_err(g, g_ref)[0] <= 1e-3                              # other chunking: same step
    for p in setup.pol.parameters():
        p.grad = None                                                # e.g. optimizer.zero_grad()
    g, s = run_updater(setup, up, eff, micro=micro0)
    assert rel_err(g, g_ref)[0] <= 1e-3 and stat_rel(s, s_ref) <= 1e-3
    sizes0 = set(up.slots)
    g, s = run_updater(setup, up, eff, micro=setup.micro)            # back-off
    assert set(up.slots) != sizes0 and up._micro == setup.micro
    assert rel_err(g, g_ref)[0] <= 1e-4 and stat_rel(s, s_ref) <= 1e-4
    up.release()


@gpu
def test_recapture_does_not_leak_memory(fp32_exact):
    """Regression (review finding): every capture left a ~37 MB cuBLAS workspace
    per graph pinned in the old pool, so each OOM back-off / restore cycle of
    train_v3 grew the reserved VRAM by hundreds of MB. After the fix the memory
    after the Nth capture of the same micro-batch size equals the first's."""
    setup = get_setup("small")
    eff = setup.eff(seed=4)
    setup.reset()
    up = updater(setup, "manual", None, rungs=2, buckets=(16, 24))
    seen = []
    for micro in (256, 128, 256, 128, 256, 128, 256):
        run_updater(setup, up, eff, micro=micro)
        assert up.active, up.disabled_reason
        seen.append((micro, torch.cuda.memory_reserved(), torch.cuda.memory_allocated()))
    for micro in (256, 128):
        rs = [r for m, r, a in seen if m == micro]
        al = [a for m, r, a in seen if m == micro]
        # Steady state: no growth from the 2nd capture of this size on. The 1st
        # may sit lower when earlier tests left the allocator warm (observed
        # 368 -> 410 -> 410 MB in a full-suite run); the leak this guards
        # against grew ~330 MB per capture, so both bounds still catch it.
        assert rs[-1] <= rs[1] + 8 * 2**20, (micro, [x / 2**20 for x in rs])
        assert rs[-1] <= rs[0] + 96 * 2**20, (micro, [x / 2**20 for x in rs])
        assert al[-1] <= al[1] + 2 * 2**20, (micro, [x / 2**20 for x in al])
        assert al[-1] <= al[0] + 64 * 2**20, (micro, [x / 2**20 for x in al])
    up.release()


@gpu
def test_release_leaves_foreign_graphs_valid():
    """release() drops the cuBLAS workspaces: a graph captured elsewhere (the
    acting graphs of train_v3) must keep replaying correctly, also while the
    allocator is busy."""
    dev = torch.device("cuda")
    lin = torch.nn.Linear(256, 256).to(dev)
    x = torch.randn(512, 256, device=dev)
    out = torch.empty(512, 256, device=dev)
    pool = torch.cuda.graph_pool_handle()

    def f():
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out.copy_(lin(x).float())

    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        f()
    g.replay()
    torch.cuda.synchronize()
    ref = out.clone()
    setup = get_setup("small")
    up = updater(setup, "manual", None, rungs=1, buckets=(16,))
    run_updater(setup, up, setup.eff(seed=4), micro=256)
    up.release()
    junk = [torch.randn(1 << 20, device=dev) for _ in range(8)]
    _ = [j @ j for j in junk]
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


@gpu
def test_micro_below_256_stays_graphed(fp32_exact):
    """Regression (review finding): row_cap's floor of 256 sized graphs beyond
    the static buffers for micro < 256: replay failed and the updater fell back
    to eager. Now a chunk of at most `micro` rows, graph sized to match."""
    setup = get_setup("small")
    eff = setup.eff(seed=4, n=600)
    setup.reset()
    g_ref, s_ref = run_updater(setup, updater(setup, None, None), eff, micro=128)
    msgs = []
    up = G.PPOUpdater(setup.pol, HP, None, torch.device("cuda"), graph="manual",
                      buckets=(16, 24), rungs=2, log=msgs.append, ext=None)
    g, s = run_updater(setup, up, eff, micro=128)
    assert up.active and not any("DISABLED" in m for m in msgs), msgs
    assert up.stats["graph_chunks"] > 0 and max(r for (_, r) in up.slots) <= 128
    # fp32 summation-order noise over the many 128-row chunks: 1.1e-4 observed
    assert rel_err(g, g_ref)[0] <= 5e-4 and stat_rel(s, s_ref) <= 5e-4
    up.release()


# callable mode LAST: make_graphed_callables returns no handle to free its graph
# memory, so every callable capture stays resident for the rest of the process.

@gpu
def test_zz_callable_fp32_matches_original_loop(setup, fp32_exact):
    _gate12_fp32(setup, "callable")


@gpu
def test_zz_callable_bf16_within_eager_noise_floor(setup):
    _gate12_bf16(setup, "callable")


@gpu
def test_zz_callable_grads_survive_set_to_none_and_replay(setup, fp32_exact):
    """callable mode: grads are accumulated INTO existing buffers, never stolen
    from the graph's static grad outputs."""
    eff = setup.eff(seed=9)
    setup.reset()
    g_ref, _ = run_updater(setup, updater(setup, None, None), eff)
    up = updater(setup, "callable", None, buckets=(16, 24))
    run_updater(setup, up, eff)
    first = grads(setup.pol)
    for p in setup.pol.parameters():
        p.grad = None
    run_updater(setup, up, eff)             # a replay must not overwrite what we cloned
    assert rel_err(first, g_ref)[0] <= 1e-4
    assert rel_err(grads(setup.pol), g_ref)[0] <= 1e-4


@gpu
def test_zz_callable_micro_change_falls_back_to_eager(setup, fp32_exact):
    msgs = []
    up = G.PPOUpdater(setup.pol, HP, None, torch.device("cuda"), graph="callable",
                      buckets=(16,), log=msgs.append, ext=None)
    eff = setup.eff(seed=4)
    setup.reset()
    run_updater(setup, up, eff, micro=setup.micro)
    assert up.active
    g_ref, s_ref = run_updater(setup, updater(setup, None, None), eff, micro=setup.micro // 2)
    g, s = run_updater(setup, up, eff, micro=setup.micro // 2)
    assert not up.active and any("cannot re-capture" in m for m in msgs)
    assert rel_err(g, g_ref)[0] <= 1e-5 and stat_rel(s, s_ref) <= 1e-5


# --------------------------------------------------------------------------
# gate 5: a real training smoke (opt-in)
# --------------------------------------------------------------------------

@pytest.mark.skipif(not (CUDA and CKPT and os.environ.get("BALATRO_GRAPH_SMOKE")),
                    reason="opt-in: BALATRO_GRAPH_SMOKE=1 BALATRO_CKPT=... (about 3 minutes of GPU)")
def test_train_smoke(tmp_path):
    def run(extra, name):
        d = tmp_path / name
        cmd = [sys.executable, str(PYDIR / "train_v3.py"), "--run-dir", str(d), "--init-model", CKPT,
               "--obs-version", "4", "--n-envs", "128", "--rollout-len", "64", "--threads", "4",
               "--env-json", '{"auto_order": true}', "--total-steps", "400000", "--eval-every",
               "999999999", "--snap-every", "999999999", "--vram-fraction", "0.3",
               "--micro-batch", "1024", "--batch", "4096", "--lr-warmup-steps", "0", "--seed", "1",
               "--ckpt-minutes", "999", "--eval-n", "64"] + extra
        subprocess.run(cmd, check=True, timeout=900)
        import csv
        rows = list(csv.DictReader(open(d / "progress.csv")))
        return rows, (d / "train.log").read_text()
    eager, _ = run([], "eager")
    graph, log = run(["--graph-update"], "graph")
    assert "update: CUDA graphs (manual)" in log and "DISABLED" not in log
    for k in ("loss_pi", "loss_v", "entropy", "approx_kl", "clipfrac"):
        a = np.mean([float(r[k]) for r in eager])
        b = np.mean([float(r[k]) for r in graph])
        assert abs(a - b) <= 0.25 * max(abs(a), 1e-2) + 0.02, (k, a, b)


# --------------------------------------------------------------------------
# the row split of the subset head inside the updater
# --------------------------------------------------------------------------

@gpu
@pytest.mark.parametrize("graph", [None, "manual"])
def test_row_split_updater_matches_the_dense_updater(fp32_exact, graph):
    """ext="auto" (extension rows gathered for the >8-card rows of each chunk, dense
    eager fallback for a chunk with more of them than its gather holds) gives the
    same gradient and statistics as the dense head, graphed or eager."""
    setup = get_setup("small")
    eff = setup.eff(seed=7)
    setup.reset()
    ref = run_updater(setup, updater(setup, None, None), eff)
    setup.reset()
    up = updater(setup, graph, None, rungs=2, ext="auto")
    out = run_updater(setup, up, eff)
    assert rel_err(out[0], ref[0])[0] <= 2e-4, rel_err(out[0], ref[0])
    assert stat_rel(out[1], ref[1]) <= 2e-4
    if graph:
        assert up.active, up.disabled_reason
        print(f"row split: {up.stats['graph_chunks']} graph chunks, {up.dense_chunks} dense fallbacks, "
              f"needy rows {int(setup.data.needy_cpu.sum())} of {setup.data.total}")


@gpu
def test_row_split_updater_painted_mix_uses_dense_graphs_not_eager(fp32_exact):
    """A Painted Deck rollout holds far more than N // 8 rows with > 8 cards, the
    case the gathered extension rows cannot cover. The updater must (1) not run
    those chunks eagerly (dense_chunks counts eager fallbacks), (2) capture
    dense-head graphs for them lazily, (3) leave the plain chunks on the gathered
    graphs, and (4) give the dense updater's gradient and statistics."""
    dev = torch.device("cuda")
    pol = make_small(dev)
    data = G.collect_rollout(pol, dev, None, n_envs=64, steps=48, warmup=120, seed=5, threads=2,
                             env_cfg={"deck": "painted"})
    frac = float(data.needy_cpu.mean())
    assert frac > 0.15, frac           # the premise: over a gather's N // 8
    setup = Setup("painted", pol, data, micro=256, batch=1024)
    eff = setup.eff(seed=9)
    setup.reset()
    ref = run_updater(setup, updater(setup, None, None), eff)
    setup.reset()
    up = updater(setup, "manual", None, rungs=2, ext="auto")
    out = run_updater(setup, up, eff)
    assert up.active, up.disabled_reason
    assert up.dense_chunks == 0, up.dense_chunks
    dense_slots = [s_ for s_ in up.slots.values() if s_.dense]
    plain = [s_ for s_ in up.slots.values() if not s_.dense]
    assert dense_slots and plain
    assert up.stats["eager_chunks"] == 0 and up.dense_graph_chunks > 0, up.stats
    assert rel_err(out[0], ref[0])[0] <= 2e-4, rel_err(out[0], ref[0])
    assert stat_rel(out[1], ref[1]) <= 2e-4
    # a second batch replays what exists (no new capture) and still matches
    n_before = len(up.slots)
    setup.reset()
    ref2 = run_updater(setup, updater(setup, None, None), setup.eff(seed=10))
    setup.reset()
    out2 = run_updater(setup, up, setup.eff(seed=10))
    assert len(up.slots) >= n_before and up.dense_chunks == 0
    assert rel_err(out2[0], ref2[0])[0] <= 2e-4
    print(f"painted: needy {frac:.2f}, {len(dense_slots)} dense graphs, {len(plain)} plain, "
          f"{up.stats['graph_chunks']} graph chunks")
