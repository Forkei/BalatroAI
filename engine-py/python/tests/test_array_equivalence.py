"""EQUIVALENCE GATE: the lean array API must be byte-identical to the dict API.

1. RECORD  a realistic action trace: the real policy (checkpoint, GPU,
   greedy=False, bf16 autocast like the trainer) drives a ``BalatroVecEnv``
   through the OLD dict API (``actions_to_dicts`` + ``fill_fallbacks``) for
   ~300 vec steps at N=256 with ``unlock_mode=random``; the action arrays
   (including the -1 fallback rows) and the env schedule (hard-seed curriculum
   switched on mid-run, reverse-curriculum rung switched on later) are saved.
2. REPLAY  the identical trace through TWO fresh envs with the same seeds in
   lockstep -- the dict API (re-deriving dicts from the arrays exactly as the
   trainer does) and ``step_arrays`` -- and assert at EVERY step: byte-equal obs
   (all 15 fields), masks (all 13), rewards (f64->f32), terminated/truncated,
   blind_cleared, fallback flags, and for finished envs final_ante / final_won /
   final_rung / played seed / reset seed, across auto-resets, with the
   curriculum set. Also exercised once with caller-bound pinned torch buffers.

Run (from the repo):
    engine-py/.venv-wt/Scripts/python.exe engine-py/python/tests/test_array_equivalence.py \
        --ckpt <stakemix3_best_g359.pt> [--trace-dir DIR] [--steps 300] [--n 256]
or ``pytest`` (the checkpoint comes from $BALATRO_CKPT; skipped if absent).
Configs: red stake 1, red stake 8, and the blue / plasma / erratic / anaglyph /
magic decks at stake 1 (set ``--quick`` for red+gold+blue only).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "6")  # shared machine: stay polite

import numpy as np

HERE = Path(__file__).resolve().parent
PYDIR = HERE.parent
sys.path.insert(0, str(PYDIR))
sys.path.insert(0, str(PYDIR.parent.parent / "mcts"))

import balatro_env as be  # noqa: E402
import packed  # noqa: E402
from policy import actions_to_dicts  # noqa: E402

CONFIGS = {
    "red_s1": {"unlock_mode": "random", "stake": 1},
    "red_s8": {"unlock_mode": "random", "stake": 8},
    "blue_s1": {"unlock_mode": "random", "stake": 1, "deck": "blue"},
    "plasma_s1": {"unlock_mode": "random", "stake": 1, "deck": "plasma"},
    "erratic_s1": {"unlock_mode": "random", "stake": 1, "deck": "erratic"},
    "anaglyph_s1": {"unlock_mode": "random", "stake": 1, "deck": "anaglyph"},
    "magic_s3": {"unlock_mode": "random", "stake": 3, "deck": "magic"},
    # obs_version 4: the new fields (sub_play, g_pv, shop_x, pack_x, jokers_x, g_x)
    # are part of OBS_ARR_KEYS, so dict API == array API is asserted for them too.
    "red_s1_v4": {"unlock_mode": "random", "stake": 1, "obs_version": 4},
    "red_s8_v4": {"unlock_mode": "random", "stake": 8, "obs_version": 4},
    "blue_s1_v4_nopv": {"unlock_mode": "random", "stake": 1, "deck": "blue", "obs_version": 4,
                        "preview": False},
    "plasma_s3_v4": {"unlock_mode": "random", "stake": 3, "deck": "plasma", "obs_version": 4,
                     "move_budget": 1},
}
QUICK = ("red_s1", "red_s8", "blue_s1", "red_s1_v4", "blue_s1_v4_nopv")

CURR_AT = 100       # step at which the hard-seed curriculum is switched on
RUNG_AT = 180       # step at which a reverse-curriculum rung is switched on
CURR_SEEDS = [f"HARD{i:04d}" for i in range(40)]
CURR_PROB = 0.35
RUNGS = [
    {"kind": "start", "jokers": ["j_joker", "j_greedy_joker"], "ante": 3,
     "win_ante": 8, "dollars": 30.0},
    {"kind": "hand", "jokers": ["j_blueprint", "j_baron"], "ante": 4},
]
RUNG_PROBS = [0.10, 0.05]


def fill_fallbacks(dicts, vec):
    for i, d in enumerate(dicts):
        if d is None:
            legal = vec.legal_actions(i)
            assert legal, f"env {i}: no legal action for fallback"
            dicts[i] = legal[0]


def apply_schedule(vec, step):
    if step == CURR_AT:
        vec.set_curriculum(CURR_SEEDS, CURR_PROB)
    if step == RUNG_AT:
        vec.set_rung_curriculum(RUNGS, RUNG_PROBS)


# --------------------------------------------------------------------------
# 1. record
# --------------------------------------------------------------------------

def record_trace(ckpt, cfg: dict, n: int, steps: int, seed0: int, path: Path,
                 schedule: bool = True, fallback_p: float = 0.02):
    """ckpt=None records with the mask-driven random policy (CPU only)."""
    use_net = ckpt is not None
    if use_net:
        import torch
        from common import load_policy, OBS_SPECS, MASK_SPECS, to_torch

        dev = torch.device("cuda")
        pol = load_policy(ckpt, dev)
        torch.manual_seed(seed0)
    else:
        from randpol import random_actions
        prng = np.random.default_rng(seed0)
    vec = be.BalatroVecEnv(n, cfg)
    seeds = [seed0 + i for i in range(n)]
    obs_np, mask_np, _ = vec.reset(seeds)
    if use_net:
        obs_t = to_torch(obs_np, OBS_SPECS, dev)
        mask_t = to_torch(mask_np, MASK_SPECS, dev)
    A = {k: [] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
    frng = np.random.default_rng(seed0)
    n_fb = 0
    n_done = 0
    for step in range(steps):
        if schedule:
            apply_schedule(vec, step)
        if use_net:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = pol.act(obs_t, mask_t)
            arr = list(packed.actions_to_arrays(out))
        else:
            arr = list(random_actions(mask_np, prng))
        # Exercise the fallback rule (a_type<0 -> env's first legal action)
        # on ~2% of rows in addition to whatever the policy flags itself.
        arr[0] = np.where(frng.random(n) < fallback_p, -1, arr[0]).astype(np.int64)
        for k, a in zip(A, arr):
            A[k].append(a)
        dicts = actions_to_dicts(*arr, np.asarray(obs_np["consumables_id"]),
                                 np.asarray(obs_np["pack_id"]))
        n_fb += sum(d is None for d in dicts)
        fill_fallbacks(dicts, vec)
        obs_np, rew, term, trunc, mask_np, infos = vec.step(dicts)
        n_done += int(np.sum(np.asarray(term) | np.asarray(trunc)))
        if use_net:
            obs_t = to_torch(obs_np, OBS_SPECS, dev)
            mask_t = to_torch(mask_np, MASK_SPECS, dev)
    np.savez_compressed(path, seeds=np.array(seeds), schedule=np.array(schedule), **{k: np.stack(v) for k, v in A.items()})
    hist = np.bincount(np.stack(A["a_type"]).ravel() + 1, minlength=18)
    print("  action-type histogram (fallback,", ", ".join(be.env_spec()["ACTION_TYPES"][:16]),
          "):", hist[:17].tolist(), flush=True)
    print(f"  recorded {steps} steps x {n} envs -> {path.name} "
          f"({n_fb} fallback rows, {n_done} episodes ended)", flush=True)


# --------------------------------------------------------------------------
# 2. replay + compare
# --------------------------------------------------------------------------

OBS_ARR_KEYS = list(packed.PACKED["obs_f"]) + list(packed.PACKED["obs_i"])
MASK_ARR_KEYS = list(packed.PACKED["mask_b"]) + list(packed.PACKED["mask_i"])


def _bits_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        return np.array_equal(a.view(np.uint32 if a.itemsize == 4 else np.uint64),
                              b.view(np.uint32 if b.itemsize == 4 else np.uint64))
    return np.array_equal(a, b)


def _to_np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def compare_obs_masks(step, obs_old, mask_old, bufs):
    obs_new, mask_new = packed.unpack(bufs, int_dtype=None)  # int32 views, compared as such
    for k in OBS_ARR_KEYS:
        o, nw = np.asarray(obs_old[k]), _to_np(obs_new[k])
        assert _bits_equal(o, nw), f"step {step}: obs[{k}] differs ({o.dtype} vs {nw.dtype})"
    for k in MASK_ARR_KEYS:
        o, nw = np.asarray(mask_old[k]), _to_np(mask_new[k])
        assert o.dtype == nw.dtype and o.shape == nw.shape, \
            f"step {step}: mask[{k}] dtype/shape {o.dtype}{o.shape} vs {nw.dtype}{nw.shape}"
        assert np.array_equal(o, nw), f"step {step}: mask[{k}] differs"
    # And the int64 conversion the trainer path uses:
    _, mask64 = packed.unpack(bufs, int_dtype="int64")
    for k in ("select_bounds", "use_target_bounds"):
        assert np.array_equal(np.asarray(mask_old[k]).astype(np.int64), _to_np(mask64[k]))


def replay_trace(path: Path, cfg: dict, label: str, use_pinned: bool = False,
                 threads: int = 4) -> dict:
    t = np.load(path)
    S, n = t["a_type"].shape
    seeds = [int(x) for x in t["seeds"]]
    schedule = bool(t["schedule"]) if "schedule" in t.files else True
    old = be.BalatroVecEnv(n, cfg)
    new = be.BalatroVecEnv(n, cfg, threads=threads)
    keep = None
    if use_pinned:
        keep, arrs = packed.alloc_buffers(n, pin_memory=True)
        new.bind_buffers(arrs)
    bufs = new.buffers()
    if use_pinned:
        assert bufs["obs_f"].ctypes.data == keep["obs_f"].data_ptr()
        bufs = keep  # compare through the torch tensors (exercises the torch path)

    obs_old, mask_old, infos0 = old.reset(seeds)
    new.reset_arrays(seeds)
    compare_obs_masks(-1, obs_old, mask_old, bufs)
    cur_seed = [str(i["seed"]) for i in infos0]
    assert cur_seed == new.current_seeds(), "initial seeds differ"

    stats = dict(done=0, fallback=0, finished_curr=0, rung_eps=0, ante_max=0)
    t0_old = t0_new = 0.0
    for step in range(S):
        if schedule:
            apply_schedule(old, step)
            apply_schedule(new, step)
        arr = [t[k][step] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")]
        dicts = actions_to_dicts(*arr, np.asarray(obs_old["consumables_id"]),
                                 np.asarray(obs_old["pack_id"]))
        fill_fallbacks(dicts, old)
        a0 = time.perf_counter()
        obs_old, rew, term, trunc, mask_old, infos = old.step(dicts)
        a1 = time.perf_counter()
        n_done = new.step_arrays(*[np.ascontiguousarray(a) for a in arr])
        a2 = time.perf_counter()
        t0_old += a1 - a0
        t0_new += a2 - a1

        compare_obs_masks(step, obs_old, mask_old, bufs)
        rew, term, trunc = np.asarray(rew), np.asarray(term), np.asarray(trunc)
        b = {k: _to_np(v) for k, v in bufs.items()}
        assert np.array_equal(rew.astype(np.float32).view(np.uint32),
                              b["reward"].view(np.uint32)), f"step {step}: reward bits"
        assert np.array_equal(term, b["terminated"].astype(bool)), f"step {step}: terminated"
        assert np.array_equal(trunc, b["truncated"].astype(bool)), f"step {step}: truncated"
        bc = np.array([bool(i.get("blind_cleared", False)) for i in infos])
        assert np.array_equal(bc, b["blind_cleared"].astype(bool)), f"step {step}: blind_cleared"
        fb = arr[0] < 0
        assert np.array_equal(fb, b["fallback"].astype(bool)), f"step {step}: fallback flags"
        done = term | trunc
        assert n_done == int(done.sum()), f"step {step}: n_finished"
        fin = {i: (p, r) for i, p, r in new.take_finished()}
        assert set(fin) == set(np.flatnonzero(done).tolist()), f"step {step}: finished set"
        for i in np.flatnonzero(done):
            inf = infos[i]
            assert int(inf["final_ante"]) == int(b["final_ante"][i]), f"step {step} env {i}: final_ante"
            assert bool(inf["final_won"]) == bool(b["final_won"][i]), f"step {step} env {i}: final_won"
            assert int(inf["final_rung"]) == int(b["final_rung"][i]), f"step {step} env {i}: final_rung"
            assert fin[i][0] == cur_seed[i], f"step {step} env {i}: played seed"
            assert fin[i][1] == str(inf["reset_seed"]), f"step {step} env {i}: reset seed"
            cur_seed[i] = str(inf["reset_seed"])
            stats["finished_curr"] += cur_seed[i].startswith("HARD")
            stats["rung_eps"] += int(inf["rung"]) >= 0
            stats["ante_max"] = max(stats["ante_max"], int(inf["final_ante"]))
        stats["done"] += int(done.sum())
        stats["fallback"] += int(fb.sum())
        if step % 50 == 0:
            assert cur_seed == new.current_seeds(), f"step {step}: current seeds differ"
    assert cur_seed == new.current_seeds()
    stats["old_ms_per_step"] = 1e3 * t0_old / S
    stats["new_ms_per_step"] = 1e3 * t0_new / S
    print(f"  [{label}] {S} steps x {n} envs OK: episodes ended {stats['done']}, "
          f"fallback rows {stats['fallback']}, ended->curriculum seeds {stats['finished_curr']}, "
          f"rung episodes {stats['rung_eps']}, max ante {stats['ante_max']} | "
          f"env ms/step old {stats['old_ms_per_step']:.2f} vs new {stats['new_ms_per_step']:.2f}",
          flush=True)
    return stats


def run(ckpt, trace_dir: Path, names, steps, n, pinned_label="blue_s1", tag=""):
    trace_dir.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        have_cuda = torch.cuda.is_available()
    except Exception:
        have_cuda = False
    for j, name in enumerate(names):
        cfg = CONFIGS[name]
        path = trace_dir / f"trace_{tag}{name}_n{n}_s{steps}.npz"
        if not path.exists():
            assert ckpt or tag == "rand_", f"no trace at {path}: pass --ckpt to record one"
            print(f"[{name}] recording ...", flush=True)
            record_trace(ckpt, cfg, n, steps, 10_000 * (j + 1), path)
        print(f"[{name}] replaying ...", flush=True)
        replay_trace(path, cfg, name)
        if name == pinned_label and have_cuda:
            replay_trace(path, cfg, name + "+pinned-torch-buffers", use_pinned=True)


def test_array_equivalence():  # pytest entry
    import pytest
    ckpt = os.environ.get("BALATRO_CKPT")
    tdir = Path(os.environ.get("BALATRO_TRACE_DIR", HERE / "_traces"))
    if not ckpt:
        pytest.skip("set BALATRO_CKPT to the policy checkpoint (GPU) for the real-policy trace")
    run(ckpt, tdir, QUICK, 300, 256)


def test_array_equivalence_random_policy(tmp_path):
    """Checkpoint-free version of the gate (mask-driven random policy, CPU)."""
    run(None, tmp_path, ("red_s1", "red_s8", "magic_s3", "red_s1_v4", "red_s8_v4",
                         "blue_s1_v4_nopv", "plasma_s3_v4"), 150, 64, tag="rand_")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("BALATRO_CKPT"))
    ap.add_argument("--trace-dir", default=str(HERE / "_traces"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--random-policy", action="store_true",
                    help="record with the mask-driven random policy (no GPU/ckpt)")
    ap.add_argument("--configs", default="")
    a = ap.parse_args()
    names = list(QUICK) if a.quick else (a.configs.split(",") if a.configs else list(CONFIGS))
    if a.random_policy:
        run(None, Path(a.trace_dir), names, a.steps, a.n, tag="rand_")
    else:
        run(a.ckpt, Path(a.trace_dir), names, a.steps, a.n)
    print("ALL EQUIVALENT")
