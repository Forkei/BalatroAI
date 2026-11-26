"""One shard of the clean fair-vs-raw gate. For seeds [start,end): play the raw
greedy policy AND fair Gumbel-MCTS (determinization ON — no cheating) on the
IDENTICAL seed, append a CSV row. Aggregate all shards afterwards.

Single-process, CPU, thread-capped -> safe under OS-level sharding (no mp.Pool
fork deadlock). Launch many shards with `&`.

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python gate_shard.py --start 0 --end 5 \
     --ckpt ../training/run2/checkpoints/best.pt --n-sim 32 --out /workspace/gate_out
"""
from __future__ import annotations
import argparse, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine-py", "python"))
import torch
from common import load_policy
from search import MCTS
from headtohead import play_raw, play_mcts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--ckpt", default="../training/run2/checkpoints/best.pt")
    ap.add_argument("--n-sim", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--out", default="/workspace/gate_out")
    ap.add_argument("--prefix", default="GATE")
    ap.add_argument("--unlock-mode", default="fresh")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    pol = load_policy(a.ckpt, dev)
    cfg = {"unlock_mode": a.unlock_mode}
    fair = MCTS(pol, dev, n_sim=a.n_sim, n_samples=a.n_samples,
                perfect_info=False, seed=0)
    csv = os.path.join(a.out, f"gate_{a.start}_{a.end}.csv")
    with open(csv, "w") as f:
        for i in range(a.start, a.end):
            seed = f"{a.prefix}{i:05d}"
            try:
                t0 = time.time()
                r = play_raw(pol, cfg, dev, seed)
                m = play_mcts(fair, seed)
                f.write(f"{seed},{int(bool(r['won']))},{r['ante']},"
                        f"{int(bool(m['won']))},{m['ante']}\n")
                f.flush()
                print(f"{seed}: raw(won={int(bool(r['won']))},a{r['ante']}) "
                      f"mcts(won={int(bool(m['won']))},a{m['ante']}) "
                      f"[{time.time()-t0:.0f}s]", flush=True)
            except Exception:
                print(f"{seed}: ERROR\n{traceback.format_exc()}", flush=True)
    print(f"SHARD {a.start}-{a.end} DONE", flush=True)


if __name__ == "__main__":
    main()
