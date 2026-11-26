"""Head-to-head: fair MCTS vs the raw policy on the SAME seeds.

This is the pilot's decision gate (docs/MCTS.md §8.1, Gate 2). Both agents play
the identical set of seeds from the identical warm/trained checkpoint; the only
difference is whether each multi-action decision is taken by the raw greedy
policy or by fair Gumbel-MCTS (information-set determinization ON — no cheating).
A useful search must lift win-rate / mean ante over the raw policy on the same
seeds. `god_mode.py` gives the perfect-info ceiling above both.

Run: engine-py/.venv/Scripts/python.exe mcts/headtohead.py \
        --ckpt ../training/run2/checkpoints/best.pt --seeds 500 --n-sim 32
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import load_policy
from search import MCTS
from validate_search import greedy_action
import balatro_env as be


def _finish(env, steps):
    final = env.info()
    return {
        "ante": final.get("final_ante", final.get("ante", 0)),
        "won": bool(final.get("final_won", final.get("won", False))),
        "steps": steps,
    }


def play_raw(policy, env_config, device, seed, max_steps=500):
    """Full game, raw greedy policy at every decision."""
    env = be.BalatroEnv(env_config)
    env.reset(seed)
    steps = 0
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        a = legal[0] if len(legal) == 1 else greedy_action(policy, env, device)
        env.step(a)
        steps += 1
    return _finish(env, steps)


def play_mcts(mcts, seed, max_steps=500):
    """Full game, MCTS at every multi-action decision. Works for the fair agent
    (perfect_info=False) and the god-mode ceiling (perfect_info=True); the
    caller decides which by how it constructed `mcts`."""
    env = be.BalatroEnv(mcts.env_config)
    env.reset(seed)
    steps = 0
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        a = legal[0] if len(legal) == 1 else mcts.run(env.clone_state())[0]
        env.step(a)
        steps += 1
    return _finish(env, steps)


def _summary(tag, rows):
    wins = np.mean([r["won"] for r in rows])
    ante = np.mean([r["ante"] for r in rows])
    print(f"  {tag:5s}: win={wins:.3f}  mean_ante={ante:.2f}  "
          f"max_ante={int(np.max([r['ante'] for r in rows]))}", flush=True)
    return wins, ante


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../training/run2/checkpoints/best.pt")
    ap.add_argument("--seeds", type=int, default=500)
    ap.add_argument("--n-sim", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--unlock-mode", default="fresh")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prefix", default="H2H", help="seed-string prefix")
    ap.add_argument("--with-god", action="store_true",
                    help="also play the perfect-info god-mode ceiling on the "
                         "SAME seeds+net (CHEATS; slow). Isolates the lift from "
                         "search vs from cheating, controlling for net strength.")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)
    policy = load_policy(args.ckpt, device)
    env_config = {"unlock_mode": args.unlock_mode}
    mcts = MCTS(policy, device, n_sim=args.n_sim, n_samples=args.n_samples,
                perfect_info=False, seed=0)
    assert mcts.env_config == env_config or mcts.env_config.get(
        "unlock_mode", "fresh") == args.unlock_mode, \
        "MCTS env_config must match the raw side's unlock mode"
    god = MCTS(policy, device, n_sim=args.n_sim, n_samples=args.n_samples,
               perfect_info=True, seed=0) if args.with_god else None

    print(f"=== HEAD-TO-HEAD  ckpt={args.ckpt}  seeds={args.seeds}  "
          f"n_sim={args.n_sim}  unlock={args.unlock_mode}"
          f"{'  +GOD' if god else ''} ===", flush=True)
    raw_rows, mcts_rows, god_rows = [], [], []
    t0 = time.time()
    for i in range(args.seeds):
        s = f"{args.prefix}{i:04d}"
        # SAME seed string -> identical run (deck, shop, bosses) for every agent.
        raw_rows.append(play_raw(policy, env_config, device, s, args.max_steps))
        mcts_rows.append(play_mcts(mcts, s, args.max_steps))
        if god is not None:
            god_rows.append(play_mcts(god, s, args.max_steps))
        if (i + 1) % 25 == 0:
            print(f"  ...{i + 1}/{args.seeds} seeds "
                  f"({(time.time() - t0) / (i + 1):.1f}s/set)", flush=True)

    print(f"\nresults over {args.seeds} shared seeds:")
    rw, ra = _summary("RAW", raw_rows)
    mw, ma = _summary("MCTS", mcts_rows)
    print(f"\n  delta win  = {mw - rw:+.3f}   delta mean_ante = {ma - ra:+.2f}")
    if god is not None:
        gw, ga = _summary("GOD", god_rows)
        print(f"  god vs fair: win {gw - mw:+.3f}   mean_ante {ga - ma:+.2f}  "
              f"(perfect-info headroom = cheating lift over fair search)")
    if mw > rw:
        verdict = "PASS (search lifts win-rate)"
    elif abs(mw - rw) < 1e-9 and ma > ra + 0.05:
        verdict = "MARGINAL (win-rate tied but mean-ante lifts) -- inspect before scaling"
    else:
        verdict = "FAIL (no win-rate lift -- do NOT scale to the full run)"
    print(f"  VERDICT: {verdict}")
    print(f"  elapsed {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
