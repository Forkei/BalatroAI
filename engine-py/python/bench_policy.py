"""Benchmarks for the static / sync-free BalatroPolicy path.

    python bench_policy.py --ckpt X.pt --section act      # act() ms, N=512/1024/2048
    python bench_policy.py --ckpt X.pt --section eval     # evaluate fwd+bwd samples/s + peak VRAM
    python bench_policy.py --ckpt X.pt --section rollout  # full trainer rollout-step breakdown
    python bench_policy.py --ckpt X.pt --section all

Variants are INTERLEAVED round-robin (the GPU is shared with other jobs, so
absolute numbers are noisy; medians over rounds are reported). Real env states
are collected once (same collector as tests/test_policy_static.py) or loaded
from --states. GPU memory is capped (--vram-cap-gb, default 3.5) so a bench can
never grab the other job's headroom.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

PYDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PYDIR))
sys.path.insert(0, str(PYDIR / "tests"))
sys.path.insert(0, str(PYDIR.parent.parent))

import balatro_env as be  # noqa: E402
import policy as P  # noqa: E402
from policy import (GraphActor, StaticBatch, actions_to_dicts, pick_k,  # noqa: E402
                    token_counts_np)
from train_v2 import OBS_SPECS, MASK_SPECS, to_torch, fill_fallbacks  # noqa: E402

assert be.env_spec()["GLOBAL_LEN"] == 359, "wrong balatro_env"


def sync():
    torch.cuda.synchronize()


def timeit_interleaved(fns: dict, rounds: int, calls: int, warm: int = 2):
    """fns: name -> zero-arg callable. Returns name -> list of ms/call (one per
    round). Each round runs every variant `calls` times back-to-back."""
    for f in fns.values():
        for _ in range(warm):
            f()
    sync()
    out = {k: [] for k in fns}
    for _ in range(rounds):
        for k, f in fns.items():
            sync()
            t0 = time.perf_counter()
            for _ in range(calls):
                f()
            sync()
            out[k].append((time.perf_counter() - t0) * 1e3 / calls)
    return out


def fmt(ms: list[float]) -> str:
    return f"{statistics.median(ms):7.2f} ms (min {min(ms):6.2f}, max {max(ms):6.2f})"


def get_states(args, pol, device):
    from test_policy_static import collect_states, build_targeted_states
    if args.states and Path(args.states).exists():
        obs_c, mask_c = torch.load(args.states)
        print(f"loaded states {args.states}: {obs_c['hand'].shape[0]} rows")
        return obs_c, mask_c
    torch.manual_seed(0)
    rand_pol = P.BalatroPolicy().to(device).eval()
    obs_c, mask_c = collect_states(pol, rand_pol, 8192, device)
    print(f"collected {obs_c['hand'].shape[0]} states")
    return obs_c, mask_c


def slice_dev(d, lo, hi, device):
    return {k: v[lo:hi].to(device) for k, v in d.items()}


def amp_ctx(device, amp):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=(amp == "bf16"))


# --------------------------------------------------------------------------

def bench_act(args, pol, obs_c, mask_c, device):
    print("\n##### act(): ms per call, medians over interleaved rounds")
    print("  mode 'ctx/call' = a fresh torch.autocast context per call (what train_v2 does today: weight")
    print("  casts redone every call). mode 'ctx/rollout' = ONE autocast context kept open across calls")
    print("  (autocast weight-cast cache stays warm). Graph replay is independent of both.")
    for amp in args.amps:
        for persist in ([False, True] if amp == "bf16" else [False]):
            tag = f"amp={amp}" + (" ctx/rollout" if persist else " ctx/call" if amp == "bf16" else "")
            outer = amp_ctx(device, amp) if persist else None
            if outer is not None:
                outer.__enter__()
            try:
                def ctx():
                    return contextlib.nullcontext() if persist else amp_ctx(device, amp)
                for d2h in (False, True):
                    print(f"\n-- {tag}{' | act + D2H of the action struct (what a rollout step pays)' if d2h else ' | act only (device resident)'}")
                    for N in args.sizes:
                        o = slice_dev(obs_c, 0, N, device)
                        m = slice_dev(mask_c, 0, N, device)
                        onp = {k: v[:N].numpy() for k, v in obs_c.items()}
                        mnp = {k: v[:N].numpy() for k, v in mask_c.items()}
                        ga = GraphActor(pol, onp, mnp, amp_dtype=torch.bfloat16 if amp == "bf16" else None)
                        ga.batch.load(onp, mnp)

                        def legacy():
                            with ctx():
                                out = pol.act_legacy(o, m)
                            if d2h:
                                return [out[k].cpu().numpy() for k in
                                        ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")]

                        def static():
                            with torch.no_grad(), ctx():
                                out = pol.act(o, m)
                            if d2h:
                                return out["ipack"].cpu().numpy()

                        kb = pick_k(int(token_counts_np(onp).max()))

                        def graph():
                            out = ga.replay(45)
                            if d2h:
                                return out["ipack"].cpu().numpy()

                        def graph_k():
                            out = ga.replay(kb)
                            if d2h:
                                return out["ipack"].cpu().numpy()

                        res = timeit_interleaved(
                            {"legacy": legacy, "static": static, "static+graph": graph,
                             "graph+K": graph_k},
                            rounds=args.rounds, calls=max(2, args.calls * 512 // N))
                        med = {k: statistics.median(v) for k, v in res.items()}
                        print(f"  N={N:5d}  legacy {fmt(res['legacy'])} | static {fmt(res['static'])} "
                              f"| static+graph {fmt(res['static+graph'])} | graph+K={kb} {fmt(res['graph+K'])}  "
                              f"-> x{med['legacy']/med['static']:.2f} / x{med['legacy']/med['static+graph']:.2f} / "
                              f"x{med['legacy']/med['graph+K']:.2f} vs legacy")
                        del ga, graph, graph_k, static, legacy, o, m
                        gc.collect()
                        torch.cuda.empty_cache()
            finally:
                if outer is not None:
                    outer.__exit__(None, None, None)


def bench_eval(args, pol, obs_c, mask_c, device):
    print("\n##### evaluate() forward+backward (PPO update unit): samples/s and peak VRAM")
    base_params = sum(p.numel() for p in pol.parameters())
    for amp in args.amps:
        for mb in args.mbs:
            o = slice_dev(obs_c, 0, mb, device)
            m = slice_dev(mask_c, 0, mb, device)
            with torch.no_grad():
                a = pol.act_legacy(o, m)
            acts = {k: a[k] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")}
            w = a["valid"].float()

            def step_fn(ev_fn):
                def f():
                    with amp_ctx(device, amp):
                        ev = ev_fn(o, m, acts)
                    loss = ((ev["logp"].float() * w).sum() / mb
                            + 0.01 * (ev["entropy"].float() * w).sum() / mb
                            + 0.5 * (ev["value"].float() ** 2).mean())
                    pol.zero_grad(set_to_none=True)
                    loss.backward()
                return f

            kb = pick_k(int(token_counts_np({k: v[:mb].numpy() for k, v in obs_c.items()}).max()))
            variants = {"legacy": step_fn(pol.evaluate_legacy), "static": step_fn(pol.evaluate),
                        f"static+K{kb}": step_fn(lambda o_, m_, a_: pol.evaluate(o_, m_, a_, k_tokens=kb))}
            if args.grad_ckpt:
                def ev_ckpt(o_, m_, a_):
                    pol.grad_checkpoint = True
                    try:
                        return pol.evaluate(o_, m_, a_)
                    finally:
                        pol.grad_checkpoint = False
                # NB: checkpoint recomputation happens inside backward(), so the
                # flag must stay on until after loss.backward(); wrap the whole step.
                def f_ckpt():
                    pol.grad_checkpoint = True
                    try:
                        step_fn(pol.evaluate)()
                    finally:
                        pol.grad_checkpoint = False
                def f_ckpt_k():
                    pol.grad_checkpoint = True
                    try:
                        step_fn(lambda o_, m_, a_: pol.evaluate(o_, m_, a_, k_tokens=kb))()
                    finally:
                        pol.grad_checkpoint = False
                variants = {"static": variants["static"], f"static+K{kb}": variants[f"static+K{kb}"],
                            "static+ckpt": f_ckpt, f"static+K{kb}+ckpt": f_ckpt_k}
            peaks = {}
            for name, f in list(variants.items()):
                try:
                    sync()
                    torch.cuda.empty_cache()
                    pol.zero_grad(set_to_none=True)
                    b0 = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    f()
                    sync()
                    peaks[name] = (torch.cuda.max_memory_allocated() - b0) / 2**20
                except torch.OutOfMemoryError:
                    print(f"  [{amp}] mb={mb} {name}: OOM at the {args.vram_cap_gb} GB cap")
                    del variants[name]
                    pol.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
            if not variants:
                continue
            try:
                res = timeit_interleaved(variants, rounds=args.rounds, calls=3)
            except torch.OutOfMemoryError:
                print(f"  [{amp}] mb={mb}: OOM during timing at the {args.vram_cap_gb} GB cap (peaks: "
                      + ", ".join(f"{k} +{v:.0f} MiB" for k, v in peaks.items()) + ")")
                pol.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            out = []
            for name in variants:
                med = statistics.median(res[name])
                out.append(f"{name}: {med:7.1f} ms = {mb/med*1e3:9.0f} samples/s, peak +{peaks[name]:6.0f} MiB "
                           f"({peaks[name]/mb*1024:5.0f} KiB/sample)")
            ks = list(variants)
            med0 = statistics.median(res[ks[0]])
            print(f"  [{amp}] mb={mb} (K={kb}):")
            for line in out:
                print("      " + line)
            print("      speed vs " + ks[0] + ": " + ", ".join(
                f"{k} x{med0 / statistics.median(res[k]):.2f}" for k in ks[1:]))
            del o, m, a, acts
            pol.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()


def bench_rollout(args, pol, device):
    """Real trainer rollout step: to_torch -> act -> D2H -> actions_to_dicts ->
    vec.step -> store. Component times use sync fences (so they slightly overstate
    the pipelined total); 'total' is measured separately without fences."""
    N = args.n_envs
    print(f"\n##### rollout step breakdown, N={N} envs, amp={args.rollout_amp}, rayon={os.environ.get('RAYON_NUM_THREADS')}")
    amp = args.rollout_amp
    amp_dt = torch.bfloat16 if amp == "bf16" else None
    T = 8
    import random
    rng = random.Random(0)
    variants = args.variants
    results = {}
    for var in variants:
        pol.train()
        vec = be.BalatroVecEnv(N, {"unlock_mode": "random", "stake": 1})
        obs_np, mask_np, _ = vec.reset([rng.getrandbits(31) for _ in range(N)])
        ga = None
        if var in ("static+graph", "graph+K"):
            ga = GraphActor(pol, obs_np, mask_np, amp_dtype=amp_dt)
        st_obs = {k: torch.zeros((T, N, *np.asarray(obs_np[k]).shape[1:]),
                                 dtype=OBS_SPECS[k], device=device) for k in OBS_SPECS}
        st_mask = {k: torch.zeros((T, N, *np.asarray(mask_np[k]).shape[1:]),
                                  dtype=MASK_SPECS[k], device=device) for k in MASK_SPECS}
        st_i = torch.zeros((T, N, P.IP_COLS), dtype=torch.long, device=device)
        st_f = torch.zeros((T, N, 3), device=device)
        comp = {"to_torch/load": [], "act": [], "D2H+dicts": [], "vec.step": [], "store": []}
        tot = []
        nfb = [0]

        def one_step(t, fences: bool):
            nonlocal obs_np, mask_np
            def tic():
                if fences:
                    sync()
                return time.perf_counter()
            t0 = tic()
            if ga is None:
                obs_t = to_torch(obs_np, OBS_SPECS, device)
                mask_t = to_torch(mask_np, MASK_SPECS, device)
            else:
                kk = 45 if var == "static+graph" else pick_k(int(token_counts_np(obs_np).max()))
                ga.batch.load(obs_np, mask_np)
                obs_t, mask_t = ga.batch.obs, ga.batch.masks
            t1 = tic()
            if var == "legacy":
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dt, enabled=amp_dt is not None):
                    out = pol.act_legacy(obs_t, mask_t)
            elif var == "static":
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dt, enabled=amp_dt is not None):
                    out = pol.act(obs_t, mask_t)
            else:
                out = ga.replay(kk)
            t2 = tic()
            if var == "legacy":
                at, asub, aptr, atgt, antgt = (out[k].cpu().numpy() for k in
                                               ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt"))
            else:
                ip = out["ipack"].cpu().numpy()
                at, asub, aptr, atgt, antgt = P.unpack_ipack_np(ip)
            dicts = actions_to_dicts(at, asub, aptr, atgt, antgt,
                                     np.asarray(obs_np["consumables_id"]),
                                     np.asarray(obs_np["pack_id"]))
            fill_fallbacks(dicts, vec, nfb)
            t3 = tic()
            obs_np, _r, _te, _tr, mask_np, _inf = vec.step(dicts)
            t4 = tic()
            for k in OBS_SPECS:
                st_obs[k][t % T] = obs_t[k]
            for k in MASK_SPECS:
                st_mask[k][t % T] = mask_t[k]
            if var == "legacy":
                st_i[t % T, :, 0] = out["a_type"]
                st_f[t % T, :, 0] = out["logp"].float()
            else:
                st_i[t % T] = out["ipack"]
                st_f[t % T] = out["fpack"]
            t5 = tic()
            return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0)

        for t in range(4):
            one_step(t, False)
        for t in range(args.rollout_steps):
            r = one_step(t, True)
            for k, v in zip(comp, r[:5]):
                comp[k].append(v * 1e3)
        sync()
        t0 = time.perf_counter()
        for t in range(args.rollout_steps):
            one_step(t, False)
        sync()
        total = (time.perf_counter() - t0) * 1e3 / args.rollout_steps
        results[var] = (comp, total)
        del ga, vec
        torch.cuda.empty_cache()
    print(f"  {'component':14s}" + "".join(f"{v:>16s}" for v in variants))
    for k in ["to_torch/load", "act", "D2H+dicts", "vec.step", "store"]:
        print(f"  {k:14s}" + "".join(f"{statistics.median(results[v][0][k]):13.2f} ms" for v in variants))
    print(f"  {'sum(fenced)':14s}" + "".join(
        f"{sum(statistics.median(results[v][0][k]) for k in results[v][0]):13.2f} ms" for v in variants))
    print(f"  {'total/step':14s}" + "".join(f"{results[v][1]:13.2f} ms" for v in variants) + "   (no fences)")
    print(f"  {'env-steps/s':14s}" + "".join(f"{N / results[v][1] * 1e3:13.0f}   " for v in variants))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("BALATRO_CKPT", ""))
    ap.add_argument("--section", default="all", choices=["act", "eval", "rollout", "all"])
    ap.add_argument("--states", default="", help="cached states .pt from the test script")
    ap.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[512, 1024, 2048])
    ap.add_argument("--mbs", type=lambda s: [int(x) for x in s.split(",")], default=[2048, 4096])
    ap.add_argument("--amps", type=lambda s: s.split(","), default=["bf16", "off"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--n-envs", type=int, default=512)
    ap.add_argument("--rollout-steps", type=int, default=30)
    ap.add_argument("--rollout-amp", default="bf16")
    ap.add_argument("--variants", type=lambda s: s.split(","), default=["legacy", "static", "static+graph", "graph+K"],
                    help="rollout variants, in run order (reverse it to check order effects)")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="eval section: compare static vs static+activation-checkpointed encoder blocks")
    ap.add_argument("--vram-cap-gb", type=float, default=3.5)
    args = ap.parse_args()
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(0.95, args.vram_cap_gb / total))
    torch.backends.cuda.matmul.allow_tf32 = True   # trainer setting (train_v2.main)
    torch.backends.cudnn.allow_tf32 = True
    from mcts.common import load_policy
    pol = load_policy(args.ckpt, device)
    pol.train()                                   # trainer mode
    for p in pol.parameters():
        p.requires_grad_(True)
    print(f"torch {torch.__version__}, params {P.count_params(pol):,}, vram cap {args.vram_cap_gb} GB, "
          f"rayon={os.environ.get('RAYON_NUM_THREADS')}")
    need_states = args.section in ("act", "eval", "all")
    obs_c = mask_c = None
    if need_states:
        obs_c, mask_c = get_states(args, pol, device)
        # collection order is time-major (the head is all fresh-run states):
        # shuffle so every batch is a realistic mix of phases
        perm = torch.randperm(obs_c["hand"].shape[0], generator=torch.Generator().manual_seed(0))
        obs_c = {k: v[perm] for k, v in obs_c.items()}
        mask_c = {k: v[perm] for k, v in mask_c.items()}
        need = max(args.sizes + args.mbs)
        if obs_c["hand"].shape[0] < need:
            reps = -(-need // obs_c["hand"].shape[0])
            obs_c = {k: v.repeat(reps, *([1] * (v.dim() - 1))) for k, v in obs_c.items()}
            mask_c = {k: v.repeat(reps, *([1] * (v.dim() - 1))) for k, v in mask_c.items()}
    if args.section in ("act", "all"):
        bench_act(args, pol, obs_c, mask_c, device)
    if args.section in ("eval", "all"):
        bench_eval(args, pol, obs_c, mask_c, device)
    if args.section in ("rollout", "all"):
        bench_rollout(args, pol, device)
    print(f"peak VRAM allocated this process: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
