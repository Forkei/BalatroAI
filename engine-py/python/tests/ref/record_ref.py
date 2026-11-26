"""Record the D2 reference from the PRE-CHANGE build (run it against that build
BEFORE the hand window grows; do not re-run it against a newer build).

    PYTHONPATH=<old build dir>:<old python dir> python record_ref.py \
        --ckpt training/local/v4a/checkpoints/model_300M.pt --out handwindow_ref_v4a.npz

What is recorded (see refkit.py / test_handwindow_equiv.py):
  * REPLAY: per group of envs (plain + forced bosses that flip / force cards) the
    seeds, the action arrays of every step (sampled from the net) and, per step
    and env, a digest of every obs / mask field plus (hand cards, any face-down).
  * STATES: ~hundreds of exact obs / mask rows with hand <= 8 and the net's
    outputs on them (greedy act, sampled act, evaluate of the sampled action).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refkit  # noqa: E402

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import policy as PO  # noqa: E402
from evalkit import load_policy  # noqa: E402

BASE_CFG = {"obs_version": 4, "auto_order": True, "unlock_mode": "random", "stake": 1}
GROUPS = [  # (name, extra config, n envs)
    ("plain", {}, 64),
    ("house", {"force_boss": "bl_house"}, 48),
    ("bell", {"force_boss": "bl_final_bell"}, 48),
    ("wheel", {"force_boss": "bl_wheel"}, 48),
    ("fish", {"force_boss": "bl_fish"}, 32),
    ("mark", {"force_boss": "bl_mark"}, 32),
    ("hook", {"force_boss": "bl_hook"}, 32),
    ("psychic", {"force_boss": "bl_psychic"}, 32),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--p-state", type=float, default=0.012)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    pol = load_policy(args.ckpt, torch.device("cpu")).eval()
    rng = np.random.default_rng(12345)
    out: dict[str, np.ndarray] = {}
    meta = {"groups": [], "base_cfg": BASE_CFG, "steps": args.steps, "keys": list(refkit.ALL_KEYS)}
    st = {k: [] for k in ("obs_f", "obs_i", "mask_b", "mask_i", "g_ip", "g_fp", "s_ip", "s_fp", "hand_n", "fd", "group")}
    for gi, (name, extra, n) in enumerate(GROUPS):
        cfg = {**BASE_CFG, **extra}
        seeds = [f"HW{gi}_{i:03d}" for i in range(n)]
        vec = be.BalatroVecEnv(n, cfg, threads=args.threads)
        bufs = vec.buffers()
        vec.reset_arrays(seeds)
        acts, digs, hns, fds = [], [], [], []
        for t in range(args.steps):
            obs = P.obs_dict(bufs["obs_f"], bufs["obs_i"])
            msk = P.mask_dict(bufs["mask_b"], bufs["mask_i"])
            digs.append(refkit.field_digests({k: np.asarray(v) for k, v in obs.items()},
                                             {k: np.asarray(v) for k, v in msk.items()}))
            hn, fd = refkit.hand_stats(obs)
            hns.append(hn.astype(np.int16))
            fds.append(fd)
            to = P.obs_dict(torch.from_numpy(bufs["obs_f"].copy()), torch.from_numpy(bufs["obs_i"].copy()))
            tm = P.mask_dict(torch.from_numpy(bufs["mask_b"].copy()), torch.from_numpy(bufs["mask_i"].copy()))
            with torch.no_grad():
                gip, gfp = pol.act_packed(to, tm, greedy=True)
                sip, sfp = pol.act_packed(to, tm, greedy=False)
                ev = pol.evaluate(to, tm, PO.unpack_act(sip, sfp))
            sfp_eval = torch.stack([ev["logp"], ev["entropy"], ev["value"]], -1)
            # exact states: hand <= 8 only (the equivalence claim)
            pick = (hn <= 8) & (rng.random(n) < args.p_state * np.where(obs["hand"][..., 20].sum(-1) > 0, 2.0, 1.0))
            for i in np.flatnonzero(pick):
                st["obs_f"].append(bufs["obs_f"][i].copy())
                st["obs_i"].append(bufs["obs_i"][i].copy())
                st["mask_b"].append(bufs["mask_b"][i].copy())
                st["mask_i"].append(bufs["mask_i"][i].copy())
                st["g_ip"].append(gip[i].numpy().copy())
                st["g_fp"].append(gfp[i].numpy().copy())
                st["s_ip"].append(sip[i].numpy().copy())
                st["s_fp"].append(sfp_eval[i].numpy().copy())
                st["hand_n"].append(int(hn[i]))
                st["fd"].append(bool(fd[i]))
                st["group"].append(gi)
            a = sip.numpy()
            row = np.stack([a[:, PO.IP_TYPE], a[:, PO.IP_SUB], a[:, PO.IP_PTR], a[:, PO.IP_NTGT],
                            a[:, PO.IP_TGT], a[:, PO.IP_TGT + 1], a[:, PO.IP_TGT + 2]], 1).astype(np.int64)
            acts.append(row)
            vec.step_arrays(np.ascontiguousarray(a[:, PO.IP_TYPE]), np.ascontiguousarray(a[:, PO.IP_SUB]),
                            np.ascontiguousarray(a[:, PO.IP_PTR]),
                            np.ascontiguousarray(a[:, PO.IP_TGT:PO.IP_TGT + PO.MAX_TGT]),
                            np.ascontiguousarray(a[:, PO.IP_NTGT]))
        out[f"g{gi}_actions"] = np.stack(acts)
        out[f"g{gi}_digests"] = np.stack(digs)
        out[f"g{gi}_hand_n"] = np.stack(hns)
        out[f"g{gi}_fd"] = np.stack(fds)
        meta["groups"].append({"name": name, "cfg": cfg, "seeds": seeds})
        print(f"group {name}: {n} envs x {args.steps} steps; states so far {len(st['hand_n'])}", flush=True)
    for k, v in st.items():
        out[f"st_{k}"] = np.stack(v) if k not in ("hand_n", "fd", "group") else np.asarray(v)
    out["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(args.out, **out)
    print("saved", args.out, {k: v.shape for k, v in out.items() if k.startswith("st_")})


if __name__ == "__main__":
    main()
