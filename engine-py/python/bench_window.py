"""Cost of the play / discard hand window (obs `sub_play` rows, subset head).

One build of `balatro_env` + the matching python dir per run (the window size is
a compile-time constant of the engine, `preview::SUBSET_SLOTS`). Compare builds
by running the same command on each (PYTHONPATH selects the build):

  record  play the net on N envs for S steps and save the action trace
          (run it once, on any build: replays are valid on every build because
          hands of <= 8 cards behave identically)
  env     replay the trace through `step_arrays` (+ the H2D copy of the packed
          observation rows the trainer pays): ms per step, env steps / s
  act     the CUDA-graph actor on a real batch: ms per acting step, peak VRAM
  sizes   packed row widths and the rollout buffer for N x T

    python bench_window.py record --ckpt CK --out trace.npz
    python bench_window.py env --trace trace.npz --threads 4
    python bench_window.py act --ckpt CK --trace trace.npz
    python bench_window.py sizes

The GPU is shared: `act` caps itself at --vram-fraction (default 0.2).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CFG = {"obs_version": 4, "auto_order": True, "unlock_mode": "random"}


def make_vec(n, threads):
    import balatro_env as be
    import packed as P
    vec = be.BalatroVecEnv(n, CFG, threads=threads)
    host, arrays = P.alloc_buffers(n)
    vec.bind_buffers(arrays)
    return vec, host, arrays


def cmd_record(a):
    import torch
    import packed as P
    import policy as PO
    from evalkit import load_policy
    torch.cuda.set_per_process_memory_fraction(a.vram_fraction)
    dev = torch.device("cuda")
    pol = load_policy(a.ckpt, dev).eval()
    vec, host, arrays = make_vec(a.n, a.threads)
    seeds = [f"WB{i:05d}" for i in range(a.n)]
    vec.reset_arrays(seeds)
    acts = []
    obs_keep = {}
    with torch.no_grad():
        for t in range(a.steps):
            d = {k: host[k].to(dev) for k in ("obs_f", "obs_i", "mask_b", "mask_i")}
            o = P.obs_dict(d["obs_f"], d["obs_i"])
            m = P.mask_dict(d["mask_b"], d["mask_i"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ip, _ = pol.act_packed(o, m, greedy=False)
            ip = ip.cpu().numpy()
            acts.append(ip[:, [PO.IP_TYPE, PO.IP_SUB, PO.IP_PTR, PO.IP_NTGT, PO.IP_TGT, PO.IP_TGT + 1, PO.IP_TGT + 2]].copy())
            vec.step_arrays(*[np.ascontiguousarray(x) for x in (
                ip[:, PO.IP_TYPE], ip[:, PO.IP_SUB], ip[:, PO.IP_PTR],
                ip[:, PO.IP_TGT:PO.IP_TGT + PO.MAX_TGT], ip[:, PO.IP_NTGT])])
    np.savez_compressed(a.out, actions=np.stack(acts), seeds=np.array(seeds))
    print("saved", a.out, np.stack(acts).shape)


def cmd_env(a):
    import torch
    z = np.load(a.trace)
    acts, seeds = z["actions"], [str(s) for s in z["seeds"]]
    n = len(seeds)
    dev_ok = torch.cuda.is_available() and not a.no_h2d
    res = {"step": [], "h2d": []}
    dev = None
    for rep in range(a.reps):
        # a fresh env per repetition: the auto-reset seed counter must restart so
        # the recorded trace stays legal after the first episodes end
        vec, host, arrays = make_vec(n, a.threads)
        vec.reset_arrays(seeds)
        t_step = t_h2d = 0.0
        if dev_ok and dev is None:
            torch.cuda.set_per_process_memory_fraction(a.vram_fraction)
            dev = {k: torch.empty_like(host[k], device="cuda") for k in ("obs_f", "obs_i", "mask_b", "mask_i")}
        for t in range(acts.shape[0]):
            r = acts[t]
            args = [np.ascontiguousarray(x) for x in (r[:, 0], r[:, 1], r[:, 2], r[:, 4:7], r[:, 3])]
            t0 = time.perf_counter()
            vec.step_arrays(*args)
            t1 = time.perf_counter()
            if dev_ok:
                for k in dev:
                    dev[k].copy_(host[k], non_blocking=True)
                torch.cuda.synchronize()
            t_step += t1 - t0
            t_h2d += time.perf_counter() - t1
        res["step"].append(t_step / acts.shape[0])
        res["h2d"].append(t_h2d / acts.shape[0])
    s = st.median(res["step"])
    h = st.median(res["h2d"])
    out = {"n": n, "threads": a.threads, "steps": int(acts.shape[0]), "reps": a.reps,
           "step_ms": s * 1e3, "h2d_ms": h * 1e3, "env_steps_per_s": n / s,
           "step_ms_all": [round(x * 1e3, 2) for x in res["step"]]}
    print("ENV " + json.dumps(out))


def cmd_act(a):
    import torch
    import packed as P
    import policy as PO
    from evalkit import load_policy
    torch.cuda.set_per_process_memory_fraction(a.vram_fraction)
    dev = torch.device("cuda")
    z = np.load(a.trace)
    acts, seeds = z["actions"], [str(s) for s in z["seeds"]]
    n = len(seeds)
    pol = load_policy(a.ckpt, dev).eval()
    vec, host, arrays = make_vec(n, a.threads)
    vec.reset_arrays(seeds)
    for t in range(a.at):                       # a mid-game batch: realistic token counts
        r = acts[t]
        vec.step_arrays(*[np.ascontiguousarray(x) for x in (r[:, 0], r[:, 1], r[:, 2], r[:, 4:7], r[:, 3])])
    obs_np = {k: np.array(v) for k, v in P.obs_dict(arrays["obs_f"], arrays["obs_i"]).items()}
    msk_np = {k: np.array(v) for k, v in P.mask_dict(arrays["mask_b"], arrays["mask_i"]).items()}
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ga = PO.GraphActor(pol, obs_np, msk_np, amp_dtype=torch.bfloat16, greedy=False)
    torch.cuda.synchronize()
    peak_build = torch.cuda.max_memory_allocated()
    k = PO.pick_k(int(PO.token_counts_np(obs_np).max()))
    k = next(b for b in ga.buckets if b >= k)
    ts_load, ts_rep = [], []
    for i in range(a.reps):
        t0 = time.perf_counter()
        ga.batch.load(obs_np, msk_np)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ga.replay(k)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        ts_load.append(t1 - t0)
        ts_rep.append(t2 - t1)
    out = {"n": n, "k": k, "ext": getattr(ga, "ext", None),
           "needy": PO.needy_count_np(obs_np) if hasattr(PO, "needy_count_np") else None, "load_ms": st.median(ts_load[3:]) * 1e3, "replay_ms": st.median(ts_rep[3:]) * 1e3,
           "act_ms": (st.median(ts_load[3:]) + st.median(ts_rep[3:])) * 1e3,
           "static_batch_mb": ga.batch.nbytes / 2 ** 20,
           "graph_vram_mb": (peak_build - base) / 2 ** 20,
           "peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
    print("ACT " + json.dumps(out))


def cmd_sizes(a):
    import balatro_env as be
    import packed as P
    spec = be.env_spec()
    n, t = a.n, a.t
    row = P.OBS_F * 4 + P.OBS_I * 8 + P.MASK_B + P.MASK_I * 4
    out = {"hand_window": spec.get("HAND_WINDOW", 8), "n_sub": spec["N_SUB"], "OBS_F": P.OBS_F,
           "obs_f_row_kb": P.OBS_F * 4 / 1024, "packed_row_kb": row / 1024,
           "rollout_obs_f_gb": n * t * P.OBS_F * 4 / 2 ** 30,
           "rollout_all_packed_gb": n * t * row / 2 ** 30, "n": n, "t": t}
    print("SIZES " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("record", cmd_record), ("env", cmd_env), ("act", cmd_act), ("sizes", cmd_sizes)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--ckpt", default="")
        p.add_argument("--trace", default="")
        p.add_argument("--out", default="")
        p.add_argument("--n", type=int, default=512)
        p.add_argument("--t", type=int, default=128)
        p.add_argument("--steps", type=int, default=300)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--reps", type=int, default=5)
        p.add_argument("--at", type=int, default=120)
        p.add_argument("--no-h2d", action="store_true")
        p.add_argument("--vram-fraction", type=float, default=0.2)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
