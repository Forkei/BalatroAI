"""Buffer binding / input validation / lifetime / determinism of the array API."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import balatro_env as be  # noqa: E402
import packed  # noqa: E402
from randpol import random_actions  # noqa: E402

P = be.env_spec()["PACKED"]
N = 16


def make(n=N, **kw):
    return be.BalatroVecEnv(n, {"unlock_mode": "random"}, **kw)


def noop_actions(n, t=0):
    z = np.zeros(n, np.int64)
    return (np.full(n, t, np.int64), z - 1, z - 1, np.full((n, 3), -1, np.int64), z.copy())


def test_default_buffers_match_spec():
    v = make()
    b = v.buffers()
    assert b["obs_f"].shape == (N, P["OBS_F"]) and b["obs_f"].dtype == np.float32
    assert b["obs_i"].shape == (N, P["OBS_I"]) and b["obs_i"].dtype == np.int64
    assert b["mask_b"].shape == (N, P["MASK_B"]) and b["mask_b"].dtype == np.uint8
    assert b["mask_i"].shape == (N, P["MASK_I"]) and b["mask_i"].dtype == np.int32
    for k in P["per_env"]:
        assert b[k].shape == (N,) and str(b[k].dtype) == P["dtypes"][k], k
    # every field's offsets tile the row exactly
    for fam in ("obs_f", "obs_i", "mask_b", "mask_i"):
        end = 0
        for name, fs in P[fam].items():
            assert fs["offset"] == end and fs["len"] == int(np.prod(fs["shape"]))
            end += fs["len"]
        assert end == P[fam.upper()]


def test_unpacked_views_have_policy_shapes():
    v = make()
    v.reset_arrays(list(range(N)))
    obs, masks = packed.unpack(v.buffers())
    ref_obs, ref_mask, _ = make().reset(list(range(N)))
    assert set(obs) == set(ref_obs) and set(masks) == set(ref_mask)
    for k in obs:
        assert obs[k].shape == np.asarray(ref_obs[k]).shape and obs[k].dtype == ref_obs[k].dtype, k
        assert np.array_equal(obs[k], ref_obs[k]), k
    for k in masks:
        assert masks[k].shape == np.asarray(ref_mask[k]).shape, k
        assert np.array_equal(masks[k], ref_mask[k]), k
    # views, not copies (obs + bool masks)
    assert np.shares_memory(obs["hand"], v.buffers()["obs_f"])
    assert np.shares_memory(masks["card_mask"], v.buffers()["mask_b"])


def test_bind_validation():
    v = make()
    good = {k: a.copy() for k, a in v.buffers().items()}
    v.bind_buffers(good)                       # accepted
    assert v.buffers()["reward"] is good["reward"] or \
        np.shares_memory(v.buffers()["reward"], good["reward"])
    bad_cases = {
        "dtype": ({"obs_f": np.zeros((N, P["OBS_F"]), np.float64)}, TypeError),
        "shape": ({"obs_f": np.zeros((N, P["OBS_F"] - 1), np.float32)}, ValueError),
        "rows": ({"reward": np.zeros(N + 1, np.float32)}, ValueError),
        "not-an-array": ({"reward": [0.0] * N}, TypeError),
        "unknown-key": ({"bogus": np.zeros(N)}, KeyError),
    }
    for name, (d, exc) in bad_cases.items():
        with pytest.raises(exc):
            v.bind_buffers(d)
    # non-contiguous (every other row)
    big = np.zeros((2 * N, P["OBS_F"]), np.float32)
    with pytest.raises(ValueError):
        v.bind_buffers({"obs_f": big[::2]})
    # read-only
    ro = np.zeros((N, P["OBS_F"]), np.float32)
    ro.setflags(write=False)
    with pytest.raises(ValueError):
        v.bind_buffers({"obs_f": ro})
    # overlap: two buffers sharing bytes
    raw = np.zeros(4 * N, np.uint8)
    with pytest.raises(ValueError, match="overlap"):
        v.bind_buffers({"terminated": raw[:N], "truncated": raw[N // 2:N // 2 + N]})
    same = np.zeros(N, np.uint8)
    with pytest.raises(ValueError, match="overlap"):
        v.bind_buffers({"terminated": same, "truncated": same})
    # a failed bind leaves the previous binding intact and usable
    v.reset_arrays(list(range(N)))
    v.step_arrays(*noop_actions(N))


def test_bound_buffers_are_written_in_place_and_kept_alive():
    v = make()
    mine = {k: np.full_like(a, 7) for k, a in v.buffers().items()}
    v.bind_buffers(mine)
    v.reset_arrays(list(range(N)))
    assert (mine["obs_f"] != 7).any() and (mine["reward"] == 0).all()
    ref = mine["obs_f"].copy()
    # the env holds its own references: dropping ours must not free the memory
    addr = mine["obs_f"].ctypes.data
    mine_buffers = v.buffers()
    del mine
    gc.collect()
    assert mine_buffers["obs_f"].ctypes.data == addr
    assert np.array_equal(v.buffers()["obs_f"], ref)
    n_fin = v.step_arrays(*noop_actions(N))
    assert n_fin == 0 and (v.buffers()["mask_b"][:, 0] == 0).all()  # no select_blind legal now


def test_pinned_torch_buffers_roundtrip():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    tensors, arrays = packed.alloc_buffers(N, pin_memory=True)
    assert tensors["obs_f"].is_pinned()
    v = make()
    v.bind_buffers(arrays)
    v.reset_arrays(list(range(N)))
    ref, _, _ = make().reset(list(range(N)))
    obs, masks = packed.unpack(tensors)
    assert torch.equal(obs["hand"], torch.from_numpy(np.asarray(ref["hand"])))
    # async H2D of the packed buffer, then unpack ON THE GPU
    dev = tensors["obs_f"].to("cuda", non_blocking=True)
    dev_i = tensors["obs_i"].to("cuda", non_blocking=True)
    dmask = tensors["mask_b"].to("cuda", non_blocking=True)
    dmi = tensors["mask_i"].to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    gobs, gmasks = packed.unpack({"obs_f": dev, "obs_i": dev_i, "mask_b": dmask, "mask_i": dmi})
    assert gobs["global"].is_cuda and gmasks["card_mask"].dtype == torch.bool
    assert torch.equal(gobs["hand"].cpu(), obs["hand"])
    assert gmasks["select_bounds"].dtype == torch.int64
    del tensors, arrays
    gc.collect()
    v.step_arrays(*noop_actions(N))  # still valid: the env keeps the storage alive


def test_action_input_validation():
    v = make()
    v.reset_arrays(list(range(N)))
    ok = noop_actions(N)
    with pytest.raises(TypeError):
        v.step_arrays(ok[0].astype(np.int32), *ok[1:])
    with pytest.raises(ValueError):
        v.step_arrays(ok[0][:-1].copy(), *[a[:-1].copy() if a.ndim == 1 else a[:-1] for a in ok[1:]])
    t = noop_actions(N)
    tgt_nc = np.full((N, 6), -1, np.int64)[:, ::2]        # non-contiguous [N,3]
    with pytest.raises(ValueError):
        v.step_arrays(t[0], t[1], t[2], tgt_nc, t[4])
    # reserved type 16 -> IllegalActionError; unknown type -> ValueError
    with pytest.raises(be.IllegalActionError):
        v.step_arrays(*noop_actions(N, 16))
    with pytest.raises(ValueError):
        v.step_arrays(*noop_actions(N, 99))
    # engine-illegal action (play in BlindSelect) names the env
    a = noop_actions(N, 2)
    a[1][:] = 0
    with pytest.raises(be.IllegalActionError, match="env 0"):
        v.step_arrays(*a)
    # an action array aliasing an output buffer is refused
    big = v.buffers()["obs_i"].reshape(-1)          # contiguous int64 view of an output
    alias = big[:N]
    z = np.zeros(N, np.int64)
    with pytest.raises(ValueError, match="overlaps"):
        v.step_arrays(alias, z - 1, z - 1, np.full((N, 3), -1, np.int64), z)
    # the env is still usable afterwards
    v.reset_arrays(list(range(N)))
    v.step_arrays(*noop_actions(N))


def test_threads_do_not_change_results():
    """Dedicated pools of any size produce bit-identical batches."""
    runs = []
    for threads in (None, 1, 3, 8):
        v = make(threads=threads)
        v.reset_arrays(list(range(N)))
        rng = np.random.default_rng(5)
        digest = []
        for _ in range(60):
            m = packed.mask_dict(v.buffers()["mask_b"], v.buffers()["mask_i"])
            v.step_arrays(*random_actions(m, rng))
            b = v.buffers()
            digest.append((b["obs_f"].tobytes(), b["mask_b"].tobytes(), b["reward"].tobytes(),
                           b["terminated"].tobytes()))
        runs.append(digest)
    for r in runs[1:]:
        assert r == runs[0]


def test_take_finished_reports_only_finished_envs():
    v = make(n=32, threads=2)
    v.set_curriculum(["HARDHARD"], 1.0)
    v.reset_arrays(list(range(32)))
    seen = 0
    rng = np.random.default_rng(1)
    prev_seeds = v.current_seeds()
    for _ in range(80):
        m = packed.mask_dict(v.buffers()["mask_b"], v.buffers()["mask_i"])
        n = v.step_arrays(*random_actions(m, rng))
        fin = v.take_finished()
        assert len(fin) == n
        done = (v.buffers()["terminated"] | v.buffers()["truncated"]).astype(bool)
        assert sorted(i for i, _, _ in fin) == np.flatnonzero(done).tolist()
        for i, played, reset_to in fin:
            assert played == prev_seeds[i]
            assert reset_to == "HARDHARD"       # curriculum prob 1.0 over a 1-seed pool
        assert v.take_finished() == []
        prev_seeds = v.current_seeds()
        seen += n
    assert seen > 0


def test_dict_api_unchanged_and_mixable():
    """The dict API still works on the same env object (MCTS scripts)."""
    v = make()
    obs, masks, infos = v.reset(list(range(N)))
    assert infos[0]["seed"] and obs["hand"].shape == (N, 16, 26)
    dicts = [{"type": 0}] * N
    obs, rew, term, trunc, masks, infos = v.step(dicts)
    assert obs["hand"].shape == (N, 16, 26) and np.asarray(rew).shape == (N,)
    v.reset_arrays(list(range(N)))
    v.step_arrays(*noop_actions(N))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
