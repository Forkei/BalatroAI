"""In-process GPU AlphaZero self-play with BATCHED-leaf MCTS (the funded run).

Replaces sp_train's CPU subprocess shards with a single-process generator that
keeps G games in flight and pools their leaf evals into big GPU forwards
(batched_selfplay.batched_generate). Adds the anti-forgetting hygiene diagnosed
this session (docs/BATCHED_MCTS.md §4): a FROZEN reference net (the warm-start
checkpoint) + a KL trust region in train_step, a large replay buffer across many
net versions, and moderate updates per round.

Each round:
  1. batched_generate G-in-flight self-play with the CURRENT net -> decisions,
  2. add to the (large) replay buffer,
  3. T KL-regularized AlphaZero grad steps on the GPU,
  4. eval greedily (fair, no search) on 200 SOLVE seeds every few rounds,
  5. checkpoint best/latest.

Run (on the box, GPU free):
  python sp_train_batched.py --ckpt ../training/run3/checkpoints/run3_best.pt \
     --run-dir ../training/mcts_az1 --device cuda --rounds 2000 \
     --gen-games 256 --pool 128 --train-steps 150 --batch 256 \
     --n-sim 32 --n-samples 24 --kl-coef 0.5 --buffer 500000 --eval-every 10
"""
from __future__ import annotations
import argparse, copy, csv, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine-py", "python"))
import numpy as np
import torch
from common import load_policy
from search import MCTS
from selfplay import ReplayBuffer, train_step
from batched_selfplay import batched_generate
from train_selfplay import greedy_eval

EVAL_SEEDS = [f"SOLVE{i:04d}" for i in range(200)]


def _freeze(policy):
    ref = copy.deepcopy(policy)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="warm-start + frozen KL reference")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--gen-games", type=int, default=256, help="games generated per round")
    ap.add_argument("--pool", type=int, default=128, help="G: games in flight (GPU batch width)")
    ap.add_argument("--train-steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=500000)
    ap.add_argument("--n-sim", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--target-temp", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--kl-coef", type=float, default=0.5,
                    help="anti-forgetting KL to the frozen warm-start net (0=off)")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--unlock-mode", default="fresh")
    a = ap.parse_args()

    run = Path(a.run_dir).resolve()
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)

    ck0 = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck0.get("config", {})
    pol = load_policy(a.ckpt, device)
    ref = _freeze(load_policy(a.ckpt, device)) if a.kl_coef > 0 else None
    optim = torch.optim.Adam(pol.parameters(), lr=a.lr, eps=1e-5)
    buf = ReplayBuffer(capacity=a.buffer)
    mcts = MCTS(pol, device, n_sim=a.n_sim, n_samples=a.n_samples,
                perfect_info=False, target_temp=a.target_temp, seed=0,
                env_config={"unlock_mode": a.unlock_mode})

    def save(path):
        torch.save({"model": pol.state_dict(), "config": cfg}, path)

    log = run / "progress.csv"
    if not log.exists():
        with open(log, "w", newline="") as f:
            csv.writer(f).writerow(["round", "games", "buffer", "gen_win", "gen_ante",
                                    "pi_loss", "v_loss", "kl_loss", "eval_win",
                                    "eval_ante", "gen_sec", "train_sec"])
    best_eval = 0.0
    for r in range(a.rounds):
        # ---- 1. batched GPU self-play with the current net ----
        seeds = [f"SP{r}_{i:05d}" for i in range(a.gen_games)]
        t0 = time.time()
        pol.eval()
        decs, infos = batched_generate(mcts, seeds, G=a.pool,
                                       gamma=0.999)
        gen_sec = time.time() - t0
        buf.add(decs)
        gen_win = float(np.mean([f["won"] for f in infos])) if infos else 0.0
        gen_ante = float(np.mean([f["ante"] for f in infos])) if infos else 0.0

        # ---- 2. KL-regularized training ----
        t1 = time.time()
        pil, vl, kll = [], [], []
        if len(buf) >= a.batch:
            for _ in range(a.train_steps):
                st = train_step(pol, optim, buf.sample(a.batch), device,
                                vf_coef=a.vf_coef, ref_policy=ref, kl_coef=a.kl_coef)
                pil.append(st["pi_loss"]); vl.append(st["v_loss"]); kll.append(st["kl_loss"])
        train_sec = time.time() - t1

        # ---- 3. eval ----
        ev_win = ev_ante = -1.0
        if a.eval_every and r % a.eval_every == 0:
            pol.eval()
            ev_ante, ev_win = greedy_eval(pol, device, EVAL_SEEDS)
            if ev_win > best_eval:
                best_eval = ev_win; save(run / "checkpoints" / "best.pt")
        save(run / "checkpoints" / "latest.pt")

        with open(log, "a", newline="") as f:
            csv.writer(f).writerow([
                r, len(infos), len(buf),
                f"{gen_win:.4f}", f"{gen_ante:.2f}",
                f"{np.mean(pil):.4f}" if pil else "",
                f"{np.mean(vl):.4f}" if vl else "",
                f"{np.mean(kll):.4f}" if kll else "",
                f"{ev_win:.4f}" if ev_win >= 0 else "",
                f"{ev_ante:.2f}" if ev_ante >= 0 else "",
                f"{gen_sec:.0f}", f"{train_sec:.0f}"])
        msg = (f"round {r}: {len(infos)} games (gen_win {gen_win:.3f} ante {gen_ante:.2f}) "
               f"buf={len(buf)} gen {gen_sec:.0f}s train {train_sec:.0f}s")
        if kll:
            msg += f" kl {np.mean(kll):.3f}"
        if ev_win >= 0:
            msg += f"  EVAL win {ev_win:.3f} ante {ev_ante:.2f} (best {best_eval:.3f})"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
