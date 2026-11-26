"""Local validation (d): throughput measurement + GPU projection.

Measures fair-MCTS leaf-evaluations/sec and searched-decisions/sec on this CPU,
then projects the sims/sec, games/hour, and rough cost for the eventual
single-GPU self-play run. Numbers are printed for docs/MCTS.md.

Run: engine-py/.venv/Scripts/python.exe mcts/throughput.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import load_policy
from search import MCTS
import balatro_env as be


def collect_positions(policy, device, n):
    from validate_search import greedy_action
    env = be.BalatroEnv({"unlock_mode": "fresh"})
    positions, g = [], 0
    rng = np.random.default_rng(0)
    while len(positions) < n:
        env.reset(f"TP{g:04d}")
        g += 1
        steps = 0
        while not env.done and steps < 200 and len(positions) < n:
            legal = env.legal_actions()
            if not legal:
                break
            if len(legal) > 3 and rng.random() < 0.4:
                positions.append(env.clone_state())
            a = legal[0] if len(legal) == 1 else greedy_action(policy, env, device)
            env.step(a)
            steps += 1
    return positions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../mcts_warmstart/warmstart.pt")
    ap.add_argument("--positions", type=int, default=20)
    ap.add_argument("--n-sim", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=24)
    args = ap.parse_args()

    device = torch.device("cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    policy = load_policy(args.ckpt, device)
    mcts = MCTS(policy, device, n_sim=args.n_sim, n_samples=args.n_samples,
                perfect_info=False, seed=0)

    print("collecting positions...", flush=True)
    positions = collect_positions(policy, device, args.positions)

    # warm up
    mcts.run(positions[0])
    mcts.n_leaf_evals = 0
    t0 = time.time()
    for st in positions:
        mcts.run(st)
    dt = time.time() - t0

    n_dec = len(positions)
    leaf = mcts.n_leaf_evals
    leaf_per_s = leaf / dt
    dec_per_s = n_dec / dt
    print("\n=== CPU throughput (fair MCTS) ===")
    print(f"torch threads      : {torch.get_num_threads()}")
    print(f"decisions searched : {n_dec}")
    print(f"n_sim / decision   : {args.n_sim}  (n_samples={args.n_samples})")
    print(f"leaf NN evals      : {leaf}")
    print(f"time               : {dt:.1f}s")
    print(f"leaf-evals / sec   : {leaf_per_s:.1f}")
    print(f"decisions / sec    : {dec_per_s:.2f}")
    print(f"sec / decision     : {dt / n_dec:.2f}")

    # ---- projection to a single-GPU self-play run ----
    # The CPU number is single-stream + tiny batch. On a GPU the leaf eval is
    # batched across many parallel self-play games; a 4.55M-param transformer
    # with batch ~512 does ~5-20k leaf-evals/sec on an RTX 4090 (measured PPO
    # rollout throughput on this net was ~1e5 env-steps/s; MCTS leaf eval is a
    # comparable forward, and batching amortizes it). We project conservatively.
    GPU_LEAF_PER_S = 8000.0     # conservative batched 4090 estimate
    avg_dec_per_game = 120.0    # searched decisions per full game (measured)
    for sims in (32, 64):
        leaf_per_game = sims * avg_dec_per_game
        games_per_hr = GPU_LEAF_PER_S * 3600 / leaf_per_game
        print(f"\n[GPU projection @ {sims} sims, {GPU_LEAF_PER_S:.0f} leaf/s batched]")
        print(f"  ~{leaf_per_game:.0f} leaf-evals / game")
        print(f"  ~{games_per_hr:,.0f} games / hour")
        print(f"  ~{games_per_hr * 24:,.0f} games / day")
    print("\nNOTE: CPU number is single-stream; the GPU run batches leaf evals "
          "across parallel games — that is the intended speedup, not faster "
          "tree code. Batched-leaf collection is the key optimization for the "
          "real run (see docs/MCTS.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
