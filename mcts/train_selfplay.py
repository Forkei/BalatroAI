"""Self-play <-> train driver (the real entry point).

Runs the full loop: warm-start the net, then repeatedly play fair Gumbel-MCTS
self-play games, fill the replay buffer, take AlphaZero policy+value gradient
steps, checkpoint, and periodically eval greedily on the fixed SOLVE seeds
(fair mode) to track progress vs the PPO baseline.

Single-stream leaf evaluation, so it runs locally on CPU for correctness and on
a GPU box via `--device cuda` for scale. The one optimization to add for a big
GPU run is batching leaf evals across many in-flight games (see docs/MCTS.md
§3/§8); the search, determinization, buffer and train step are unchanged.

Local smoke:
  engine-py/.venv/Scripts/python.exe mcts/train_selfplay.py \
      --iters 2 --games-per-iter 2 --train-steps 4 --n-sim 12 --eval-every 0

GPU run (only with budget sign-off; do NOT touch the running PPO box):
  python mcts/train_selfplay.py --device cuda \
      --ckpt training/run2/checkpoints/best.pt \
      --iters 2000 --games-per-iter 512 --train-steps 256 \
      --n-sim 32 --n-samples 24 --batch 256 --buffer 200000 \
      --run-dir training/mcts_run1 --eval-every 20
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from common import OBS_SPECS, MASK_SPECS, to_torch, load_policy, actions_to_dicts
from search import MCTS
from selfplay import play_game, ReplayBuffer, train_step
import balatro_env as be

EVAL_SEEDS = [f"SOLVE{i:04d}" for i in range(50)]


@torch.no_grad()
def greedy_eval(policy, device, seeds, max_steps=400):
    """Greedy full games (fair; no search) — cheap progress metric."""
    env = be.BalatroEnv({"unlock_mode": "fresh"})
    antes, wins = [], []
    for sd in seeds:
        env.reset(sd)
        steps = 0
        info = env.info()
        while not env.done and steps < max_steps:
            legal = env.legal_actions()
            if not legal:
                break
            if len(legal) == 1:
                _, _r, _t, _tr, _m, info = env.step(legal[0])
                steps += 1
                continue
            obs, mask = env.obs(), env.masks()
            ot = to_torch({k: np.asarray(v)[None] for k, v in obs.items()}, OBS_SPECS, device)
            mt = to_torch({k: np.asarray(v)[None] for k, v in mask.items()}, MASK_SPECS, device)
            out = policy.act(ot, mt, greedy=True)
            d = actions_to_dicts(
                out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
                out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
                out["a_ntgt"].cpu().numpy(),
                np.asarray(obs["consumables_id"])[None],
                np.asarray(obs["pack_id"])[None])[0]
            if d is None:
                d = legal[0]
            _, _r, _t, _tr, _m, info = env.step(d)
            steps += 1
        f = env.info()
        antes.append(f.get("final_ante", f.get("ante", 0)))
        wins.append(bool(f.get("final_won", f.get("won", False))))
    return float(np.mean(antes)), float(np.mean(wins))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../mcts_warmstart/warmstart.pt")
    ap.add_argument("--run-dir", default="../training/mcts_run_local")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--games-per-iter", type=int, default=8)
    ap.add_argument("--train-steps", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--buffer", type=int, default=50000)
    ap.add_argument("--n-sim", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=10, help="iters; 0=off")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--unlock-mode", default="fresh")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run = Path(args.run_dir).resolve()
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = run / "progress.csv"
    if not log.exists():
        with open(log, "w", newline="") as f:
            csv.writer(f).writerow(
                ["iter", "games", "buffer", "sp_ante", "sp_win", "sp_sec",
                 "pi_loss", "v_loss", "eval_ante", "eval_win", "leaf_evals"])

    policy = load_policy(args.ckpt, device)
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    mcts = MCTS(policy, device, n_sim=args.n_sim, n_samples=args.n_samples,
                perfect_info=False, seed=args.seed,
                env_config={"unlock_mode": args.unlock_mode})
    buf = ReplayBuffer(capacity=args.buffer)
    seed_ctr = 0

    for it in range(args.iters):
        t0 = time.time()
        antes, wins = [], []
        for _ in range(args.games_per_iter):
            decs, info = play_game(mcts, f"SP{seed_ctr:06d}", max_steps=args.max_steps)
            seed_ctr += 1
            buf.add(decs)
            antes.append(info["ante"])
            wins.append(info["won"])
        sp_sec = time.time() - t0

        losses = []
        for _ in range(args.train_steps):
            if len(buf) < 2:
                break
            losses.append(train_step(policy, optim, buf.sample(args.batch),
                                     device, vf_coef=args.vf_coef))
        pi_l = float(np.mean([x["pi_loss"] for x in losses])) if losses else float("nan")
        v_l = float(np.mean([x["v_loss"] for x in losses])) if losses else float("nan")

        ev_ante = ev_win = float("nan")
        if args.eval_every and (it + 1) % args.eval_every == 0:
            ev_ante, ev_win = greedy_eval(policy, device, EVAL_SEEDS, args.max_steps)

        print(f"iter {it:4d} | games {args.games_per_iter} buf {len(buf):6d} "
              f"| sp_ante {np.mean(antes):.2f} sp_win {np.mean(wins):.2f} "
              f"({sp_sec:.0f}s) | pi {pi_l:.4f} v {v_l:.4f} "
              f"| eval_ante {ev_ante:.2f} eval_win {ev_win:.3f} "
              f"| leaf {mcts.n_leaf_evals}", flush=True)
        with open(log, "a", newline="") as f:
            csv.writer(f).writerow(
                [it, args.games_per_iter, len(buf), f"{np.mean(antes):.3f}",
                 f"{np.mean(wins):.3f}", f"{sp_sec:.1f}", f"{pi_l:.5f}",
                 f"{v_l:.5f}", f"{ev_ante:.3f}", f"{ev_win:.4f}",
                 mcts.n_leaf_evals])

        if args.ckpt_every and (it + 1) % args.ckpt_every == 0:
            torch.save({"model": policy.state_dict(), "optim": optim.state_dict(),
                        "iter": it, "config": vars(args)},
                       run / "checkpoints" / "latest.pt")

    torch.save({"model": policy.state_dict(), "optim": optim.state_dict(),
                "iter": args.iters, "config": vars(args)},
               run / "checkpoints" / "final.pt")
    print("SELF-PLAY TRAINING DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
