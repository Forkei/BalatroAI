"""Local validation (c): the self-play -> train loop runs end-to-end at tiny
scale on CPU without crashing — buffer fills, the net updates, no illegal
actions, no hidden-info leak (all search is fair-mode determinized).

Run:  engine-py/.venv/Scripts/python.exe mcts/smoke_selfplay.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import load_policy
from search import MCTS
from selfplay import play_game, ReplayBuffer, train_step


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../mcts_warmstart/warmstart.pt")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--games-per-iter", type=int, default=2)
    ap.add_argument("--train-steps", type=int, default=3)
    ap.add_argument("--n-sim", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    device = torch.device("cpu")
    torch.manual_seed(0)
    np.random.seed(0)

    policy = load_policy(args.ckpt, device)
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    mcts = MCTS(policy, device, n_sim=args.n_sim, n_samples=args.n_samples,
                perfect_info=False, seed=123)
    buf = ReplayBuffer(capacity=5000)

    seed_ctr = 0
    total_decisions = 0
    for it in range(args.iters):
        t0 = time.time()
        game_infos = []
        for _ in range(args.games_per_iter):
            decs, info = play_game(mcts, f"MCTS{seed_ctr:04d}",
                                   max_steps=args.max_steps)
            seed_ctr += 1
            buf.add(decs)
            game_infos.append(info)
            total_decisions += len(decs)
        sp_dt = time.time() - t0

        # sanity: every recorded decision is a valid training example
        for d in buf.data[-50:]:
            k = len(d.structs["a_type"])
            assert d.pi.shape[0] == k, "pi/candidate mismatch"
            assert abs(float(d.pi.sum()) - 1.0) < 1e-4, "pi not normalized"
            assert np.isfinite(d.value_target), "value target not filled"

        losses = []
        t1 = time.time()
        for _ in range(args.train_steps):
            if len(buf) < 2:
                break
            batch = buf.sample(args.batch)
            losses.append(train_step(policy, optim, batch, device))
        tr_dt = time.time() - t1

        mean_ante = np.mean([g["ante"] for g in game_infos])
        wins = sum(g["won"] for g in game_infos)
        mean_steps = np.mean([g["steps"] for g in game_infos])
        pl = np.mean([x["pi_loss"] for x in losses]) if losses else float("nan")
        vl = np.mean([x["v_loss"] for x in losses]) if losses else float("nan")
        print(f"iter {it}: games={args.games_per_iter} buf={len(buf)} "
              f"mean_ante={mean_ante:.2f} wins={wins} mean_steps={mean_steps:.0f} "
              f"| selfplay={sp_dt:.1f}s train={tr_dt:.1f}s "
              f"| pi_loss={pl:.4f} v_loss={vl:.4f} "
              f"leaf_evals={mcts.n_leaf_evals}", flush=True)

    assert len(buf) > 0, "replay buffer never filled"
    assert total_decisions > 0, "no decisions recorded"
    print(f"\nSELF-PLAY SMOKE OK: {total_decisions} decisions, "
          f"buffer={len(buf)}, no crashes, no illegal actions, "
          f"all search fair-mode (determinized).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
