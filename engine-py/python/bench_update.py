"""Benchmark of the PPO update: eager vs CUDA-graph replay (graph_update.py).

One timed unit = one effective batch exactly as train_v3 does it: build the
K-homogeneous micro-batches, forward+backward each, clip_grad_norm_, fused Adam
step (lr ~ 0 so the weights, and therefore the work, stay identical across
modes). samples/s = effective batch / seconds.

Modes (interleaved A/B within every repetition, medians reported - the GPU is
shared, so absolute numbers are contended; ratios are the point):
  legacy    the pre-graph loop (train_v3 before --graph-update)
  eager     the new loop, no graphs (async statistics, one H2D per batch)
  manual    one CUDA graph per (K bucket, size) holding forward+backward+accumulation
  callable  torch.cuda.make_graphed_callables

  python bench_update.py --ckpt X.pt --micro 1024,2048 --reps 5
  python bench_update.py --ckpt X.pt --probe manual --micro 2048   # VRAM of one mode (own process)

Needs a rollout: collected once with the checkpoint (v4 env) and cached in
--data (npz).
"""

from __future__ import annotations

import argparse
import json
import statistics as stats
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_update as G  # noqa: E402
from policy import BalatroPolicy, K_BUCKETS  # noqa: E402
from resguard import commit_free_gb, process_commit_gb, ram_free_gb  # noqa: E402

GB = 2 ** 30


def load_policy(ckpt: str, device) -> BalatroPolicy:
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    d_model = sd["out_norm.bias"].shape[0]
    pol = BalatroPolicy(
        d_model=d_model, d_ff=sd["encoder.layers.0.linear1.weight"].shape[0],
        d_trunk=sd["trunk.0.weight"].shape[0],
        n_layers=len([k for k in sd if k.endswith(".self_attn.in_proj_weight")]),
        n_heads=8 if d_model % 6 else 6, obs_v4=True).to(device)
    pol.load_state_dict(sd, strict=False)       # v3 net -> v4 branches at zero init
    return pol


def get_data(args, pol, device) -> G.UpdateData:
    p = Path(args.data)
    if p.exists():
        return G.UpdateData.load(p, device)
    print(f"collecting a rollout ({args.collect_envs} envs x {args.collect_steps} steps after "
          f"{args.collect_warmup} warm-up) -> {p}", flush=True)
    d = G.collect_rollout(pol, device, torch.bfloat16, n_envs=args.collect_envs,
                          steps=args.collect_steps, warmup=args.collect_warmup)
    p.parent.mkdir(parents=True, exist_ok=True)
    d.save(p)
    return d


def make_runner(mode: str, pol, hp, amp, device, args, micro):
    """-> (callable(eff) -> acc tensor/list, updater or None)."""
    if mode == "legacy":
        return (lambda data, eff: G.legacy_accumulate(pol, data, eff, micro, hp, amp, device)), None
    graph = None if mode == "eager" else mode
    bk = tuple(int(x) for x in args.buckets.split(","))
    if mode == "callable" and args.buckets == "16,24,32,45":
        bk = (16, 24)          # callable graphs cannot share memory between buckets
    up = G.PPOUpdater(pol, hp, amp, device, graph=graph, buckets=bk, rungs=args.rungs)
    return (lambda data, eff: up.accumulate(data, eff, micro)), up


def one_batch(run, data, eff, pol, optim, clip=0.5):
    acc = run(data, eff)
    torch.nn.utils.clip_grad_norm_(pol.parameters(), clip)
    optim.step()
    return acc


def timed(run, data, eff, pol, optim) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    acc = one_batch(run, data, eff, pol, optim)
    if isinstance(acc, torch.Tensor):
        acc.tolist()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def eff_batches(data, batch, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        perm = rng.permutation(data.total)[:batch]
        out.append(perm[np.argsort(data.ntok_cpu[perm], kind="stable")])
    return out


def phase_breakdown(up, data, batches, pol, optim, micro):
    up.prof = {}
    tc = tp = 0.0
    for b in batches:
        up.accumulate(data, b, micro)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        optim.step()
        torch.cuda.synchronize()
        tc += t1 - t0
        tp += time.perf_counter() - t1
    n = len(batches)
    pr = {k: v / n * 1000 for k, v in up.prof.items()}
    pr["clip_grad_norm"], pr["adam step"] = tc / n * 1000, tp / n * 1000
    up.prof = None
    return pr


def bench(args, pol, data, device, amp):
    hp = G.Hparams()
    optim = torch.optim.Adam(pol.parameters(), lr=1e-9, eps=1e-5, fused=True)
    modes = args.modes.split(",")
    res = {}
    for micro in [int(x) for x in args.micro.split(",")]:
        batches = eff_batches(data, args.batch, args.reps + 4)
        t = {m: [] for m in modes}
        warm_s, pads, bd = {}, {}, {}
        runners, ups = {}, {}

        def build(m):
            t0 = time.perf_counter()
            runners[m], ups[m] = make_runner(m, pol, hp, amp, device, args, micro)
            timed(runners[m], data, batches[0], pol, optim)      # capture + first replay
            warm_s[m] = time.perf_counter() - t0

        def drop(m):
            if ups.get(m) is not None:
                pads[m] = ups[m].stats["pad_rows"] / max(ups[m].stats["rows"], 1)
                ups[m].release()
            runners.pop(m, None)
            ups.pop(m, None)
            torch.cuda.empty_cache()

        try:
            if not args.per_visit:                      # all modes resident, interleaved per batch
                for m in modes:
                    try:
                        build(m)
                        timed(runners[m], data, batches[1], pol, optim)
                    except torch.OutOfMemoryError as e:
                        print(f"  [{m} micro={micro}] OOM: {str(e).splitlines()[0][:120]}", flush=True)
                        drop(m)
                for rep in range(args.reps):
                    for m in list(runners):
                        t[m].append(timed(runners[m], data, batches[2 + rep], pol, optim))
                if args.breakdown:
                    for m in runners:
                        if ups[m] is not None:
                            bd[m] = phase_breakdown(ups[m], data, batches[2:5], pol, optim, micro)
                for m in list(runners):
                    drop(m)
            else:                                       # one runner alive at a time (low VRAM)
                for rep in range(args.reps):
                    for m in modes:
                        try:
                            build(m)
                            ts = [timed(runners[m], data, batches[1 + i], pol, optim) for i in range(2)]
                            t[m].append(stats.median(ts))
                            if args.breakdown and rep == args.reps - 1 and ups[m] is not None:
                                bd[m] = phase_breakdown(ups[m], data, batches[2:5], pol, optim, micro)
                        except torch.OutOfMemoryError as e:
                            print(f"  [{m} micro={micro}] OOM: {str(e).splitlines()[0][:120]}", flush=True)
                        finally:
                            drop(m)
        finally:
            for m in list(runners):
                drop(m)
        t = {m: v for m, v in t.items() if v}
        base = stats.median(t["legacy"]) if "legacy" in t else None
        for m in t:
            med = stats.median(t[m])
            row = {"micro": micro, "mode": m, "median_s": med, "min_s": min(t[m]), "max_s": max(t[m]),
                   "samples_per_s": args.batch / med, "warmup_s": warm_s[m], "n": len(t[m])}
            if base:
                row["speedup_vs_legacy"] = base / med
            if "eager" in t:
                row["speedup_vs_eager"] = stats.median(t["eager"]) / med
            if m in pads:
                row["pad_frac"] = pads[m]
            if m in bd:
                row["breakdown_ms"] = bd[m]
            res[(micro, m)] = row
            print(f"micro {micro:5d} {m:9s} {med * 1000:8.1f} ms/eff-batch  {args.batch / med:8,.0f} samples/s"
                  + (f"  x{row['speedup_vs_legacy']:.2f} vs legacy" if base else "")
                  + (f"  x{row['speedup_vs_eager']:.2f} vs eager" if "eager" in t else "")
                  + (f"  pad {row['pad_frac']:.1%}" if "pad_frac" in row else "")
                  + f"  (min {min(t[m]) * 1000:.0f} max {max(t[m]) * 1000:.0f} n={len(t[m])}; warmup {warm_s[m]:.1f}s)",
                  flush=True)
            if m in bd:
                print(f"  breakdown {m} (ms per eff batch, phases synchronised): "
                      + ", ".join(f"{k} {v:.1f}" for k, v in bd[m].items()), flush=True)
    return res


def probe(args, pol, data, device, amp):
    """VRAM / commit of ONE mode at ONE micro-batch size (run in its own process)."""
    hp = G.Hparams()
    optim = torch.optim.Adam(pol.parameters(), lr=1e-9, eps=1e-5, fused=True)
    micro = int(args.micro)
    base_alloc = torch.cuda.memory_allocated() / GB
    torch.cuda.reset_peak_memory_stats()
    run, up = make_runner(args.probe, pol, hp, amp, device, args, micro)
    batches = eff_batches(data, args.batch, 1 + args.probe_batches)
    t0 = time.perf_counter()
    out = {"mode": args.probe, "micro": micro, "rungs": args.rungs, "buckets": args.buckets,
           "base_alloc_gb": base_alloc}
    try:
        timed(run, data, batches[0], pol, optim)
        out["capture_and_first_batch_s"] = time.perf_counter() - t0
        out["peak_after_capture_alloc_gb"] = torch.cuda.max_memory_allocated() / GB
        out["peak_after_capture_reserved_gb"] = torch.cuda.max_memory_reserved() / GB
        ts = [timed(run, data, b, pol, optim) for b in batches[1:]]
        out["ms_per_batch"] = 1000 * stats.median(ts)
        out["ms_all"] = [round(1000 * t, 1) for t in ts]
        out["steady_alloc_gb"] = torch.cuda.memory_allocated() / GB
        out["steady_reserved_gb"] = torch.cuda.memory_reserved() / GB
        out["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / GB
        out["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / GB
        out["process_commit_gb"] = process_commit_gb()
        if up is not None:
            out["graphs"] = len(up.slots)
            out["active"] = up.active
    except torch.OutOfMemoryError as e:
        out["oom"] = str(e).splitlines()[0][:160]
    print("PROBE " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "tests" / "_traces" / "update_rollout_v4.npz"))
    ap.add_argument("--collect-envs", type=int, default=256)
    ap.add_argument("--collect-steps", type=int, default=80)
    ap.add_argument("--collect-warmup", type=int, default=1200)
    ap.add_argument("--micro", default="1024,2048")
    ap.add_argument("--modes", default="legacy,eager,manual,callable")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--rungs", type=int, default=4)
    ap.add_argument("--buckets", default="16,24,32,45")
    ap.add_argument("--amp", default="bf16", choices=["off", "bf16"])
    ap.add_argument("--vram-fraction", type=float, default=0.25)
    ap.add_argument("--breakdown", action="store_true")
    ap.add_argument("--probe-batches", type=int, default=3, help="timed effective batches per --probe run")
    ap.add_argument("--per-visit", action="store_true",
                    help="build (and capture) each mode's runner anew on every repetition and free it "
                         "after: only one resident at a time (low VRAM), still interleaved")
    ap.add_argument("--rows", type=int, default=0, help="use only the first N rollout rows (less VRAM)")
    ap.add_argument("--probe", default="", help="mode: measure VRAM of this mode at --micro (single size)")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    print(f"commit_free {commit_free_gb():.1f} GB, ram_free {ram_free_gb():.1f} GB", flush=True)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.backends.cuda.matmul.allow_tf32 = True      # as train_v3
    torch.backends.cudnn.allow_tf32 = True
    amp = torch.bfloat16 if args.amp == "bf16" else None
    pol = load_policy(args.ckpt, device)
    data = get_data(args, pol, device)
    if args.rows:
        keep = slice(0, args.rows)
        data = G.UpdateData(*(getattr(data, n)[keep].clone() for n in G.DATA_KEYS), data.ntok_cpu[keep])
        torch.cuda.empty_cache()
    ntok = data.ntok_cpu
    print("rows", data.total, "bucket fractions", {k: round(float(((ntok > lo) & (ntok <= k)).mean()), 4)
          for lo, k in zip((0,) + K_BUCKETS[:-1], K_BUCKETS)}, flush=True)
    if args.probe:
        probe(args, pol, data, device, amp)
        return
    res = bench(args, pol, data, device, amp)
    if args.json:
        Path(args.json).write_text(json.dumps([v for v in res.values()], indent=1))


if __name__ == "__main__":
    main()
