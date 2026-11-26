"""Perfect-information "god-mode" benchmark — the theoretical ceiling.

This is the SAME Gumbel-MCTS as fair self-play, but with determinization
DISABLED (`perfect_info=True`): it searches the true seeded state, so it sees
the true future draws and the true identity of every face-down card, and can
spend a deeper budget because there is no hidden-information / chance branching
to average over. It CHEATS BY DESIGN.

It exists only to measure how good play can get with perfect information — the
gap our FAIR agent has to climb. Its decisions encode secret knowledge the
deployed agent never has, so **its output must NEVER be recorded as a training
target.** This script therefore discards every Decision the search returns.

Run: engine-py/.venv/Scripts/python.exe mcts/god_mode.py --seeds 5
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import load_policy
from search import MCTS
import balatro_env as be


def play_god(mcts: MCTS, seed, max_steps=500):
    """Play a full game at perfect information. Returns final stats. We do NOT
    keep the Decision objects — god-mode search cheats and must not train."""
    assert mcts.perfect_info, "god_mode requires perfect_info=True"
    env = be.BalatroEnv(mcts.env_config)
    env.reset(seed)
    steps = 0
    best_chips = 0.0
    info = env.info()
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        a = legal[0] if len(legal) == 1 else mcts.run(env.clone_state())[0]
        _, _r, _t, _tr, _m, info = env.step(a)
        best_chips = max(best_chips, float(info.get("chips", 0.0) or 0.0))
        steps += 1
    final = env.info()
    return {
        "ante": final.get("final_ante", final.get("ante", 0)),
        "won": bool(final.get("final_won", final.get("won", False))),
        "steps": steps,
        "best_chips": best_chips,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../mcts_warmstart/warmstart.pt")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-sim", type=int, default=64)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=500)
    args = ap.parse_args()

    device = torch.device("cpu")
    torch.manual_seed(0)
    policy = load_policy(args.ckpt, device)
    # perfect_info=True -> god-mode. Deeper budget: no chance to average over.
    mcts = MCTS(policy, device, n_sim=args.n_sim, n_samples=args.n_samples,
                perfect_info=True, seed=0)

    print("=== GOD-MODE (perfect information -- CHEATS, benchmark only) ===")
    print(f"n_sim={args.n_sim} n_samples={args.n_samples}  "
          f"(determinization DISABLED)\n", flush=True)
    antes, wins, chips = [], [], []
    t0 = time.time()
    for i in range(args.seeds):
        r = play_god(mcts, f"GOD{i:04d}", args.max_steps)
        antes.append(r["ante"])
        wins.append(r["won"])
        chips.append(r["best_chips"])
        print(f"  seed GOD{i:04d}: ante={r['ante']} won={r['won']} "
              f"best_chips={r['best_chips']:.0f} steps={r['steps']}", flush=True)
    dt = time.time() - t0
    print(f"\nperfect-info CEILING over {args.seeds} seeds:")
    print(f"  win rate  = {np.mean(wins):.2f}")
    print(f"  mean ante = {np.mean(antes):.2f}  (max {int(np.max(antes))})")
    print(f"  max score = {np.max(chips):.0f} chips")
    print(f"  elapsed {dt:.1f}s ({dt/args.seeds:.1f}s/game)")
    print("\nNOTE: this is the cheating upper bound; the fair agent's job is to "
          "approach it WITHOUT determinization disabled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
