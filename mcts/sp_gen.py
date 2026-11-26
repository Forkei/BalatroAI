"""Self-play GENERATOR shard (actor). Plays N fair-MCTS self-play games with the
current net and pickles the collected training decisions (obs/mask/candidate
structs/MCTS-improved-pi/value-target) for the trainer to consume. Single-stream
by design; parallelism is OS-level (run many of these at once). CPU only."""
from __future__ import annotations
import argparse, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine-py", "python"))
import torch
from common import load_policy
from search import MCTS
from selfplay import play_game


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--prefix", default="SP")
    ap.add_argument("--n-sim", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--unlock-mode", default="fresh")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--target-temp", type=float, default=1.0,
                    help="distill-target sharpness: 1=soft Gumbel, <=0=hard one-hot")
    a = ap.parse_args()
    dev = torch.device("cpu")
    torch.set_num_threads(1)
    pol = load_policy(a.ckpt, dev)
    mcts = MCTS(pol, dev, n_sim=a.n_sim, n_samples=a.n_samples, perfect_info=False,
                target_temp=a.target_temp, seed=a.seed_base,
                env_config={"unlock_mode": a.unlock_mode})
    decisions, wins, antes = [], 0, 0
    t0 = time.time()
    for i in range(a.games):
        seed = f"{a.prefix}{a.seed_base + i:06d}"
        decs, info = play_game(mcts, seed, max_steps=a.max_steps)
        decisions.extend(decs)
        wins += int(bool(info["won"])); antes += info["ante"]
    with open(a.out, "wb") as f:
        pickle.dump(decisions, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"GEN {os.path.basename(a.out)}: {len(decisions)} decisions / {a.games} games "
          f"win {wins/max(a.games,1):.2f} ante {antes/max(a.games,1):.1f} "
          f"[{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
