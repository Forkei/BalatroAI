"""Act-vs-evaluate consistency on REAL rollouts, through the trainer's own path.

PPO needs log pi(a|s) recomputed in the update to equal the log-prob recorded
when acting (before any weight change). This script reproduces train_v3's
rollout (pinned packed buffers, CUDA-graph actor, token buckets, bf16) and its
update-side evaluate() (K-homogeneous micro-batches) with FROZEN weights and
reports every row whose two log-probs disagree.

    python check_act_eval_consistency.py --ckpt X.pt [--obs-version 4] [--auto-order]
                                         [--pv-prior 64] [--steps 96] [--n-envs 512]

Exit code 1 if any row differs by more than --tol (default 0.05 nats).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import evalkit  # noqa: E402
from policy import (  # noqa: E402
    BalatroPolicy, FP_LOGP, FP_VALUE, IP_COLS, IP_NTGT, IP_NTOK, IP_PTR, IP_SUB, IP_TGT,
    IP_TYPE, IP_VALID, K_BUCKETS, MAX_TGT, N_TOKENS, pick_k, token_counts_np,
)
from train_v3 import PACKED_KEYS, PackedActor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--obs-version", type=int, default=4)
ap.add_argument("--auto-order", action="store_true")
ap.add_argument("--pv-prior", type=float, default=0.0)
ap.add_argument("--n-envs", type=int, default=512)
ap.add_argument("--steps", type=int, default=96)
ap.add_argument("--warm", type=int, default=120, help="env steps before recording (spread over phases)")
ap.add_argument("--micro", type=int, default=2048)
ap.add_argument("--amp", default="bf16", choices=["bf16", "off"])
ap.add_argument("--no-graph", action="store_true")
ap.add_argument("--stake", type=int, default=1)
ap.add_argument("--tol", type=float, default=0.05)
ap.add_argument("--vram-fraction", type=float, default=0.3)
args = ap.parse_args()

dev = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
amp = torch.bfloat16 if args.amp == "bf16" else None

ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
sd = ck["model"] if "model" in ck else ck
arch = dict(d_model=sd["out_norm.bias"].shape[0], d_ff=sd["encoder.layers.0.linear1.weight"].shape[0],
            d_trunk=sd["trunk.0.weight"].shape[0],
            n_layers=len([k for k in sd if k.endswith(".self_attn.in_proj_weight")]), n_heads=8)
v4 = args.obs_version == 4
pol = BalatroPolicy(obs_v4=v4, pv_prior=args.pv_prior, **arch).to(dev)
missing, unexpected = pol.load_state_dict(sd, strict=False)
assert not unexpected and all(k.startswith(("v4_", "pv_")) for k in missing), (missing, unexpected)
if args.pv_prior and any(k.startswith("pv_play_skip") for k in sd):
    print("note: checkpoint carries its own preview skip weights; --pv-prior ignored")

cfg = {"unlock_mode": "random", "stake": args.stake}
if v4:
    cfg["obs_version"] = 4
if args.auto_order:
    cfg["auto_order"] = True
N, T = args.n_envs, args.steps
vec = be.BalatroVecEnv(N, cfg, threads=6)
host, arrays = P.alloc_buffers(N)
vec.bind_buffers(arrays)
vec.reset_arrays(list(range(31_000, 31_000 + N)))
obs_host = P.obs_dict(arrays["obs_f"], arrays["obs_i"])
actor = PackedActor(pol, host, dev, amp, greedy=False, use_graph=not args.no_graph)
st = {k: torch.zeros((T,) + tuple(host[k].shape), dtype=host[k].dtype, device=dev) for k in PACKED_KEYS}
st_ip = torch.zeros((T, N, IP_COLS), dtype=torch.int64, device=dev)
st_fp = torch.zeros((T, N, 3), dtype=torch.float32, device=dev)
st_k = np.zeros(T, dtype=np.int64)


def step(t=None):
    mt = int(token_counts_np(obs_host).max())
    actor.load()
    ip, fp = actor.act(mt)
    if t is not None:
        for k in PACKED_KEYS:
            st[k][t].copy_(actor.dev[k])
        st_ip[t].copy_(ip)
        st_fp[t].copy_(fp)
        st_k[t] = pick_k(mt)
    a = ip.cpu().numpy()
    vec.step_arrays(*[np.ascontiguousarray(x) for x in (
        a[:, IP_TYPE], a[:, IP_SUB], a[:, IP_PTR], a[:, IP_TGT:IP_TGT + MAX_TGT], a[:, IP_NTGT])])


for _ in range(args.warm):
    step()
for t in range(T):
    step(t)
torch.cuda.synchronize()

b = {k: v.flatten(0, 1) for k, v in st.items()}
b_ip = st_ip.flatten(0, 1)
old_logp = st_fp[:, :, FP_LOGP].flatten()
old_val = st_fp[:, :, FP_VALUE].flatten()
ntok = b_ip[:, IP_NTOK].cpu().numpy()
total = N * T
new_logp = torch.zeros(total, device=dev)
new_val = torch.zeros(total, device=dev)
order = np.argsort(ntok, kind="stable")
m0 = 0
with torch.no_grad():
    while m0 < total:
        mi = order[m0:m0 + args.micro]
        kk = pick_k(int(ntok[mi].max()))
        cap = max(256, args.micro * K_BUCKETS[0] // kk)
        if len(mi) > cap:
            mi = mi[:cap]
            kk = pick_k(int(ntok[mi].max()))
        idx = torch.as_tensor(mi, device=dev)
        mo = P.obs_dict(b["obs_f"][idx], b["obs_i"][idx])
        mm = P.mask_dict(b["mask_b"][idx], b["mask_i"][idx])
        mip = b_ip[idx]
        ma = {"a_type": mip[:, IP_TYPE], "a_sub": mip[:, IP_SUB], "a_ptr": mip[:, IP_PTR],
              "a_ntgt": mip[:, IP_NTGT], "a_tgt": mip[:, IP_TGT:IP_TGT + MAX_TGT]}
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            e = pol.evaluate(mo, mm, ma, k_tokens=None if kk >= N_TOKENS else kk)
        new_logp[idx] = e["logp"].float()
        new_val[idx] = e["value"].float()
        m0 += len(mi)

valid = (b_ip[:, IP_VALID] > 0)
d = (new_logp - old_logp).abs()
dv = (new_val - old_val).abs()
a_type = b_ip[:, IP_TYPE]
names = list(be.env_spec()["ACTION_TYPES"])
print(f"rows {total:,} (valid {int(valid.sum()):,}); |dlogp|: mean {d[valid].mean():.2e} p99 "
      f"{d[valid].quantile(0.99):.2e} max {d[valid].max():.3e}; |dvalue| max {dv.max():.3e}")
bad = (d > args.tol) & valid
print(f"rows with |dlogp| > {args.tol}: {int(bad.sum())}")
print("per action type (count, max |dlogp|):")
for t in range(17):
    m = valid & (a_type == t)
    if m.any():
        print(f"  {names[t]:16s} {int(m.sum()):7d}  max {d[m].max():.3e}  n>tol {int((bad & m).sum())}")
if bad.any():
    rows = bad.nonzero().flatten()[:12].tolist()
    for r in rows:
        ipr = b_ip[r].tolist()
        tstep = r // N
        print(f"  row {r} (t={tstep}, act-K={st_k[tstep]}, n_tok={ntok[r]}): type={names[ipr[IP_TYPE]]} sub={ipr[IP_SUB]} "
              f"ptr={ipr[IP_PTR]} ntgt={ipr[IP_NTGT]} tgt={ipr[IP_TGT:IP_TGT + MAX_TGT]} old_logp={old_logp[r]:.4f} "
              f"new_logp={new_logp[r]:.4f}")
    sys.exit(1)
print("OK: act and evaluate agree")
