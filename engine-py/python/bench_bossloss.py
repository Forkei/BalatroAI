"""Boss-round clear rate of a checkpoint with `precise_facedown` on vs off.

Paired by seed: the same N fresh-ante-1 boss rounds (BalatroEnv.debug_boss_round,
HANDSIZE cards) played greedily by the net, once per observation mode. Shows the
covariate shift of the precise face-down rule on a net trained without it.

  BALATRO_CKPT=model.pt python bench_bossloss.py N HANDSIZE bl_house,bl_wheel,...
"""
import json, sys
import numpy as np, torch
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.cuda.set_per_process_memory_fraction(0.2)
import balatro_env as be
import policy as PO
from evalkit import load_policy
N, HS, bosses = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(",")
CK = os.environ["BALATRO_CKPT"]
dev = torch.device("cuda")
pol = load_policy(CK, dev).eval()


def stack(obs, msk):
    o = {k: torch.from_numpy(np.stack([np.asarray(d[k]) for d in obs])) for k in obs[0]}
    m = {}
    for k in msk[0]:
        a = np.stack([np.asarray(d[k]) for d in msk])
        m[k] = torch.from_numpy(a.astype(np.int64) if a.dtype == np.int32 else a)
    return o, m


def play(boss, precise):
    cfg = {"obs_version": 4, "unlock_mode": "fresh", "auto_order": True, "precise_facedown": precise}
    envs, obs, msk = [], [], []
    for i in range(N):
        e = be.BalatroEnv(dict(cfg))
        e.reset(f"BL{boss}{i:04d}")
        e.debug_boss_round(boss, HS)
        envs.append(e)
        obs.append(e.obs()); msk.append(e.masks())
    live = list(range(N))
    res = {}
    torch.manual_seed(0)
    for step in range(200):
        if not live:
            break
        o, m = stack([obs[i] for i in live], [msk[i] for i in live])
        with torch.no_grad():
            ipack, _ = pol.act_packed({k: v.to(dev) for k, v in o.items()}, {k: v.to(dev) for k, v in m.items()}, greedy=True)
        ip = ipack.cpu().numpy()
        dicts = PO.actions_to_dicts(*PO.unpack_ipack_np(ip), np.asarray(o["consumables_id"]), np.asarray(o["pack_id"]))
        nl = []
        for j, i in enumerate(live):
            ob, r, term, trunc, mk, info = envs[i].step(dicts[j])
            obs[i], msk[i] = ob, mk
            if info.get("blind_cleared"):
                res[i] = 1
            elif term or trunc:
                res[i] = 0
            else:
                nl.append(i)
        live = nl
    return np.array([res.get(i, 0) for i in range(N)])


out = {}
for b in bosses:
    on, off = play(b, True), play(b, False)
    out[b] = {"clear_on": float(on.mean()), "clear_off": float(off.mean()), "n": N,
              "paired_diff": float((on - off).mean()), "flips_up": int(((on == 1) & (off == 0)).sum()),
              "flips_down": int(((on == 0) & (off == 1)).sum()),
              "se_diff": float((on - off).std(ddof=1) / np.sqrt(N))}
    print(b, out[b], flush=True)
print("BOSSLOSS " + json.dumps(out))
