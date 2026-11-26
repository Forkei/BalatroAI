"""Synchronous actor-learner self-play distillation (single-box).

Each round:
  1. spawn N CPU generator shards (sp_gen.py) that play fair-MCTS self-play with
     the CURRENT net and pickle their training decisions,
  2. collect the decisions into the replay buffer,
  3. take T AlphaZero policy+value gradient steps (train_step) on the GPU,
  4. save the improved net (the next round's generators pick it up),
  5. eval greedily (fair, no search) on SOLVE seeds every few rounds to track
     progress toward the target (>=0.95 * god ceiling, >0.80 win).

Generators are subprocesses (fresh interpreters -> no torch fork deadlock),
CPU-only (search is CPU single-stream); the trainer holds the net on the GPU.

Run (on the box, after god-mode frees the cores):
  python sp_train.py --ckpt ../training/run3/checkpoints/best.pt \
     --run-dir ../training/mcts_sp1 --device cuda \
     --rounds 400 --gen-procs 30 --games-per-proc 2 --train-steps 200 \
     --batch 256 --n-sim 32 --eval-every 5
"""
from __future__ import annotations
import argparse, csv, glob, os, pickle, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine-py", "python"))
import numpy as np
import torch
from common import load_policy
from selfplay import ReplayBuffer, train_step
from train_selfplay import greedy_eval

HERE = os.path.dirname(os.path.abspath(__file__))
# 200-seed eval: the 50-seed default is too noisy (+/-0.07) to read small lifts.
EVAL_SEEDS = [f"SOLVE{i:04d}" for i in range(200)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="warm-start checkpoint")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--gen-procs", type=int, default=30)
    ap.add_argument("--games-per-proc", type=int, default=2)
    ap.add_argument("--train-steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=200000)
    ap.add_argument("--n-sim", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--target-temp", type=float, default=1.0,
                    help="distill-target sharpness passed to generators "
                         "(1=soft Gumbel, <=0=hard one-hot on the chosen action)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--unlock-mode", default="fresh")
    a = ap.parse_args()

    run = Path(a.run_dir).resolve()
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    gen_dir = run / "gen"; gen_dir.mkdir(exist_ok=True)
    device = torch.device(a.device)

    # carry the net config so generator subprocesses rebuild the right dims.
    ck0 = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck0.get("config", {})
    pol = load_policy(a.ckpt, device)
    optim = torch.optim.Adam(pol.parameters(), lr=a.lr, eps=1e-5)
    buf = ReplayBuffer(capacity=a.buffer)

    cur = run / "cur.pt"  # generators read this each round
    def save(path):
        torch.save({"model": pol.state_dict(), "config": cfg}, path)
    save(cur)

    log = run / "progress.csv"
    if not log.exists():
        with open(log, "w", newline="") as f:
            csv.writer(f).writerow(["round", "games", "buffer", "gen_win",
                                    "pi_loss", "v_loss", "eval_win", "eval_ante",
                                    "gen_sec", "train_sec"])
    genv = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1")
    best_eval = 0.0
    for r in range(a.rounds):
        # ---- 1. parallel generation with the current net ----
        for f in glob.glob(str(gen_dir / "*.pkl")):
            os.remove(f)
        t0 = time.time()
        procs = []
        for k in range(a.gen_procs):
            out = gen_dir / f"dec_{k}.pkl"
            sb = r * a.gen_procs * a.games_per_proc + k * a.games_per_proc
            procs.append(subprocess.Popen(
                [sys.executable, os.path.join(HERE, "sp_gen.py"),
                 "--ckpt", str(cur), "--out", str(out),
                 "--games", str(a.games_per_proc), "--seed-base", str(sb),
                 "--prefix", f"SP{r}_", "--n-sim", str(a.n_sim),
                 "--n-samples", str(a.n_samples), "--unlock-mode", a.unlock_mode,
                 "--target-temp", str(a.target_temp)],
                cwd=os.path.join(HERE), env=genv,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for p in procs:
            p.wait()
        gen_sec = time.time() - t0

        # ---- 2. collect ----
        n_games = 0; got = 0
        for f in glob.glob(str(gen_dir / "*.pkl")):
            try:
                decs = pickle.load(open(f, "rb"))
                buf.add(decs); got += len(decs); n_games += a.games_per_proc
            except Exception:
                pass

        # ---- 3. train ----
        t1 = time.time()
        pil, vl = [], []
        if len(buf) >= a.batch:
            for _ in range(a.train_steps):
                st = train_step(pol, optim, buf.sample(a.batch), device,
                                vf_coef=a.vf_coef)
                pil.append(st["pi_loss"]); vl.append(st["v_loss"])
        train_sec = time.time() - t1
        save(cur)

        # ---- 4. eval ----
        ev_win = ev_ante = -1.0
        if a.eval_every and r % a.eval_every == 0:
            pol.eval()
            ev_ante, ev_win = greedy_eval(pol, device, EVAL_SEEDS)
            if ev_win > best_eval:
                best_eval = ev_win; save(run / "checkpoints" / "best.pt")
        save(run / "checkpoints" / "latest.pt")

        with open(log, "a", newline="") as f:
            csv.writer(f).writerow([
                r, n_games, len(buf), "",
                f"{np.mean(pil):.4f}" if pil else "",
                f"{np.mean(vl):.4f}" if vl else "",
                f"{ev_win:.4f}" if ev_win >= 0 else "",
                f"{ev_ante:.2f}" if ev_ante >= 0 else "",
                f"{gen_sec:.0f}", f"{train_sec:.0f}"])
        msg = (f"round {r}: +{got} rows ({n_games} games) buf={len(buf)} "
               f"gen {gen_sec:.0f}s train {train_sec:.0f}s")
        if ev_win >= 0:
            msg += f"  EVAL win {ev_win:.3f} ante {ev_ante:.2f} (best {best_eval:.3f})"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
