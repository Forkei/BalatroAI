"""Acting cost on a deck mix (Red-like random unlock vs Painted), build-agnostic.

One timed unit = the real acting step of the trainer (GraphActor: host counts,
H2D, graph replay, D2H) + the env step, on N envs from a fresh reset. Prints
`MIX {json}`: needy rows (> 8 hand cards) per step, how many steps exceeded the
gather (-> dense-head graph), act / env / total ms per step, extra VRAM. With OUT_NPZ
also writes a rollout (256 envs x 64 steps) for bench_update.py --data.

  python bench_mix.py PYDIR DECK OUT_NPZ|- [N] [STEPS]   (DECK: random | painted | ...)
  PYDIR = the engine-py/python dir of the build to use (compare builds with it +
  PYTHONPATH for the matching balatro_env). The checkpoint comes from the BALATRO_CKPT environment variable.
"""
import json, statistics as st, sys, time
import numpy as np, torch
pydir, deck, out = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 512
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 150
sys.path.insert(0, pydir)
torch.cuda.set_per_process_memory_fraction(0.2)
import balatro_env as be
import packed as P
import policy as PO
from evalkit import load_policy
import os
CK = os.environ["BALATRO_CKPT"]
dev = torch.device("cuda")
pol = load_policy(CK, dev).eval()
cfg = {"obs_version": 4, "auto_order": True, "unlock_mode": "random", "stake": 1}
if deck != "random":
    cfg["deck"] = deck
vec = be.BalatroVecEnv(N, cfg, threads=4)
host, arrays = P.alloc_buffers(N)
vec.bind_buffers(arrays)
vec.reset_arrays([f"MX{deck}{i:05d}" for i in range(N)])
oh = P.obs_dict(arrays["obs_f"], arrays["obs_i"])
mh = P.mask_dict(arrays["mask_b"], arrays["mask_i"])
obs_np = {k: np.array(v) for k, v in oh.items()}
msk_np = {k: np.array(v) for k, v in mh.items()}
base = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
ga = PO.GraphActor(pol, obs_np, msk_np, amp_dtype=torch.bfloat16, greedy=False)
has_need = hasattr(PO, "needy_count_np")
t_act, t_env, need = [], [], []
for step in range(STEPS):
    obs_np = {k: np.array(v) for k, v in oh.items()}
    msk_np = {k: np.array(v) for k, v in mh.items()}
    if has_need:
        need.append(PO.needy_count_np(obs_np))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = ga(obs_np, msk_np)
    ip = res["ipack"].cpu().numpy()
    t1 = time.perf_counter()
    vec.step_arrays(np.ascontiguousarray(ip[:, PO.IP_TYPE]), np.ascontiguousarray(ip[:, PO.IP_SUB]),
                    np.ascontiguousarray(ip[:, PO.IP_PTR]), np.ascontiguousarray(ip[:, PO.IP_TGT:PO.IP_TGT + PO.MAX_TGT]),
                    np.ascontiguousarray(ip[:, PO.IP_NTGT]))
    t2 = time.perf_counter()
    if step >= 10:
        t_act.append(t1 - t0); t_env.append(t2 - t1)
r = {"deck": deck, "N": N, "pydir": pydir, "needy_mean": float(np.mean(need[10:])) if need else None,
     "needy_frac_over_cap": float(np.mean([n > N // 8 for n in need[10:]])) if need else None,
     "act_ms_median": st.median(t_act) * 1e3, "act_ms_mean": st.mean(t_act) * 1e3,
     "env_ms_median": st.median(t_env) * 1e3,
     "step_ms_total_mean": (st.mean(t_act) + st.mean(t_env)) * 1e3,
     "dense_steps": getattr(ga, "n_dense_steps", None),
     "peak_alloc_mb": (torch.cuda.max_memory_allocated() - base) / 2 ** 20}
print("MIX " + json.dumps(r), flush=True)
del ga
import gc; gc.collect(); torch.cuda.empty_cache()
if out != "-":
    import graph_update as G
    d = G.collect_rollout(pol, dev, torch.bfloat16, n_envs=256, steps=64, warmup=300, seed=1,
                          env_cfg={k: v for k, v in cfg.items() if k in ("deck",)}, threads=4)
    d.save(out)
    print("DATA", out, d.total, "needy frac", float(getattr(d, "needy_cpu", np.zeros(1)).mean()), flush=True)
