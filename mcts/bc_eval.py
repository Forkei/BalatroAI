"""Expert-iteration Step 3: eval the BC net vs the run9_gold baseline.

Batched greedy + sampled rollouts on a seed set at a given stake. Reports win
rate and mean ante. Used to measure distillation lift on HELD-OUT Gold seeds
(generalization) and, optionally, on the TRAIN seeds (memorization check).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "engine-py", "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import balatro_env as be  # noqa: E402
from common import load_policy, to_torch, OBS_SPECS, MASK_SPECS, actions_to_dicts  # noqa: E402


@torch.no_grad()
def eval_net(pol, dev, seeds, stake, greedy, amp_dtype, unlock="fresh"):
    n = len(seeds)
    vec = be.BalatroVecEnv(n, {"unlock_mode": unlock, "stake": stake})
    obs_np, mask_np, _ = vec.reset(list(seeds))
    active = np.ones(n, dtype=bool)
    antes = [0] * n
    wins = [False] * n
    it = 0
    while active.any() and it < 20000:
        ot = to_torch(obs_np, OBS_SPECS, dev)
        mt = to_torch(mask_np, MASK_SPECS, dev)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            out = pol.act(ot, mt, greedy=greedy)
        dicts = actions_to_dicts(
            out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
            out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
            out["a_ntgt"].cpu().numpy(),
            np.asarray(obs_np["consumables_id"]), np.asarray(obs_np["pack_id"]))
        for i in range(n):
            if dicts[i] is None:
                legal = vec.legal_actions(i)
                dicts[i] = legal[0] if legal else {"type": 0}
        obs_np, _r, term, trunc, mask_np, infos = vec.step(dicts)
        done = np.asarray(term) | np.asarray(trunc)
        for i in range(n):
            if active[i] and done[i]:
                antes[i] = infos[i].get("final_ante", infos[i].get("ante", 0))
                wins[i] = bool(infos[i].get("final_won", False))
                active[i] = False
        it += 1
    return np.array(antes, dtype=float), np.array(wins, dtype=bool)


def run_ckpt(ckpt, dev, seeds, stake, amp_dtype, samples):
    pol = load_policy(ckpt, dev)
    g_ante, g_win = eval_net(pol, dev, seeds, stake, True, amp_dtype)
    s_antes, s_wins = [], []
    for _ in range(samples):
        a, w = eval_net(pol, dev, seeds, stake, False, amp_dtype)
        s_antes.append(a); s_wins.append(w)
    s_ante = np.mean(s_antes); s_win = np.mean(s_wins)
    return dict(greedy_ante=g_ante.mean(), greedy_win=g_win.mean(),
                samp_ante=s_ante, samp_win=s_win,
                greedy_antes=g_ante, greedy_wins=g_win)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="training/priors/run9_gold_latest.pt")
    ap.add_argument("--bc", default="scratchpad/bc_net.pt",
                    help="comma-separated list of checkpoints to compare vs base")
    ap.add_argument("--prefix", default="SOLVE")
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--end", type=int, default=160)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--samples", type=int, default=4,
                    help="stochastic rollouts/seed to average the sampled metric")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", default="bf16", choices=["off", "bf16", "fp16"])
    ap.add_argument("--label", default="held-out")
    a = ap.parse_args()

    dev = torch.device(a.device)
    amp_dtype = {"off": None, "bf16": torch.bfloat16,
                 "fp16": torch.float16}[a.amp]
    seeds = [f"{a.prefix}{i:0{a.pad}d}" for i in range(a.start, a.end)]
    print(f"[{a.label}] {len(seeds)} seeds {seeds[0]}..{seeds[-1]} stake={a.stake} "
          f"samples={a.samples}", flush=True)

    base = run_ckpt(a.base, dev, seeds, a.stake, amp_dtype, a.samples)
    bcs = [(os.path.basename(p), run_ckpt(p, dev, seeds, a.stake, amp_dtype, a.samples))
           for p in a.bc.split(",")]

    print(f"\n=== EVAL LIFT ({a.label}, {len(seeds)} Gold seeds) ===", flush=True)
    hdr = f"{'net':<18} {'greedy_win':>11} {'greedy_ante':>12} {'samp_win':>9} {'samp_ante':>10}"
    print(hdr, flush=True)
    print(f"{'run9_gold':<18} {base['greedy_win']:>11.4f} {base['greedy_ante']:>12.3f} "
          f"{base['samp_win']:>9.4f} {base['samp_ante']:>10.3f}", flush=True)
    for name, r in bcs:
        print(f"{name:<18} {r['greedy_win']:>11.4f} {r['greedy_ante']:>12.3f} "
              f"{r['samp_win']:>9.4f} {r['samp_ante']:>10.3f}  "
              f"| d_gwin={r['greedy_win']-base['greedy_win']:+.4f} "
              f"d_swin={r['samp_win']-base['samp_win']:+.4f} "
              f"d_sante={r['samp_ante']-base['samp_ante']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
