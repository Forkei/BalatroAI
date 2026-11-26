"""Plays per episode and the share of each scored hand type of a net, at a stake mix (CPU is fine).

Sizes the bonus of the env key `reward_type_play` (the development log section 30): an all-Flush
episode should earn about as much as a win, so the bonus is 1 / (plays per episode). The net plays the
training environment (endless, auto joker / card order, the deck mix of the cloud arms), one stake at a
time, and the stakes are weighted with the arm's `stake_mix`. Plays are the scored plays of the
counters (a play the boss rejected counts as a play, as in `finished_type_plays`).

    python type_play_measure.py --ckpt SP_320M.pt --n 100 --threads 4 --device cpu --sample
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as E  # noqa: E402

STAKE_MIX = [0.15, 0.05, 0.1, 0.15, 0.1, 0.1, 0.1, 0.25]
DECK_MIX = {"red": 0.3, "blue": 0.05, "yellow": 0.05, "green": 0.05, "black": 0.05, "magic": 0.05, "nebula": 0.05,
            "ghost": 0.05, "abandoned": 0.05, "checkered": 0.05, "zodiac": 0.05, "painted": 0.05, "anaglyph": 0.05,
            "plasma": 0.05, "erratic": 0.05}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=100, help="episodes per stake")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--stakes", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sample", action="store_true", help="sample the actions, as the trainer does (default greedy)")
    ap.add_argument("--no-endless", action="store_true")
    ap.add_argument("--no-deck-mix", action="store_true", help="the Red deck only")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    pol = E.load_policy(args.ckpt, device, 5)
    stakes = [int(s) for s in args.stakes.split(",")]
    res = {}
    for s in stakes:
        extra = {"obs_version": 5, "auto_order": True, "auto_card_order": True, "ordered_targets": True,
                 "endless": not args.no_endless, "max_steps": 10000, "reward_type_play": {"high_card": 0.0}}
        if not args.no_deck_mix:
            extra["deck_mix"] = DECK_MIX
        rows, st = E.run_panel(pol, E.panel_seeds("SOLVE", args.n, args.first), device=device, stake=s,
                               greedy=not args.sample, guard_moves=-1, threads=args.threads, chunk=args.n,
                               amp_dtype=None, env_extra=extra, step_cap=10000)
        tp = np.array([st["type_plays"][k] for k in E.BUILD_NAMES[1:]], dtype=np.float64)
        n = len(rows)
        plays = float(np.sum([r["plays"] for r in rows]))
        res[s] = dict(n=n, win=float(np.mean([r["won"] for r in rows])),
                      ante=float(np.mean([r["final_ante"] for r in rows])), plays_per_ep=plays / n,
                      types_per_ep=(tp / n).tolist(), truncated=int(sum(r["truncated"] for r in rows)))
        print(f"stake {s}: n {n} win {res[s]['win']:.3f} ante {res[s]['ante']:.2f} plays/episode {plays / n:.1f} "
              f"flush/episode {tp[E.BUILD_NAMES.index('flush') - 1] / n:.2f} pair/episode "
              f"{tp[E.BUILD_NAMES.index('pair') - 1] / n:.2f} truncated {res[s]['truncated']}", flush=True)
    w = np.array([STAKE_MIX[s - 1] for s in stakes], dtype=np.float64)
    w /= w.sum()
    ppe = float(sum(wi * res[s]["plays_per_ep"] for wi, s in zip(w, stakes)))
    tpe = sum(wi * np.array(res[s]["types_per_ep"]) for wi, s in zip(w, stakes))
    ante = float(sum(wi * res[s]["ante"] for wi, s in zip(w, stakes)))
    win = float(sum(wi * res[s]["win"] for wi, s in zip(w, stakes)))
    print(f"at the stake mix {dict(zip(stakes, np.round(w, 3)))}: win {win:.3f} ante {ante:.2f} "
          f"plays/episode {ppe:.1f} plays per ante {ppe / max(ante, 1e-9):.2f}")
    print("plays per episode by type: " + " ".join(
        f"{E.BUILD_NAMES[k + 1]} {v:.2f} ({v / max(tpe.sum(), 1e-9):.3f})" for k, v in enumerate(tpe) if v > 0))
    flush = float(tpe[E.BUILD_NAMES.index("flush") - 1])
    print(f"flush: {flush:.2f} plays per episode; bonus 1 / plays per episode = {1 / ppe:.4f}; "
          f"that bonus pays {flush / ppe:.3f} for an average episode of this net")
    if args.out:
        Path(args.out).write_text(json.dumps(dict(by_stake=res, stake_mix=STAKE_MIX, plays_per_episode=ppe,
                                                  type_plays_per_episode=tpe.tolist()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
