"""One shard of the god-mode CEILING eval: perfect-information MCTS (CHEATS —
sees true future draws + face-down identities) per seed, records win/ante. This
is a benchmark ONLY; god-mode output must never be a training target."""
from __future__ import annotations
import argparse, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine-py", "python"))
import torch
from common import load_policy
from search import MCTS
from god_mode import play_god


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--ckpt", default="../training/run3/checkpoints/best.pt")
    ap.add_argument("--n-sim", type=int, default=64)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--out", default="/workspace/god_out")
    ap.add_argument("--prefix", default="GOD")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    pol = load_policy(a.ckpt, dev)
    god = MCTS(pol, dev, n_sim=a.n_sim, n_samples=a.n_samples, perfect_info=True, seed=0)
    csv = os.path.join(a.out, f"god_{a.start}_{a.end}.csv")
    with open(csv, "w") as f:
        for i in range(a.start, a.end):
            seed = f"{a.prefix}{i:05d}"
            try:
                t0 = time.time()
                r = play_god(god, seed)
                f.write(f"{seed},{int(bool(r['won']))},{r['ante']}\n"); f.flush()
                print(f"{seed}: won={int(bool(r['won']))} ante={r['ante']} "
                      f"[{time.time()-t0:.0f}s]", flush=True)
            except Exception:
                print(f"{seed}: ERROR\n{traceback.format_exc()}", flush=True)
    print(f"SHARD {a.start}-{a.end} DONE", flush=True)


if __name__ == "__main__":
    main()
