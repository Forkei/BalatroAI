"""Zero-shot table of build goals (docs/BUILD_GOALS.md): a checkpoint played greedily on one panel under
each build goal, at White and at Gold, with the share of plays of the goal's type.

  python build_goals_measure.py --ckpt ../../training/local/v6a/checkpoints/model_200M.pt --n 300 \\
      --out C:/.../zero_shot.json --device cpu

Every configuration plays the same seeds (paired against the goal none). The goal none runs with the
key {"build_goal": "none"} so that its plays are counted too; it plays exactly as without the key.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evalkit  # noqa: E402

WHITE = ("none", "high_card", "pair", "two_pair", "three_of_a_kind", "straight", "flush", "full_house",
         "four_of_a_kind")
GOLD = ("none", "flush", "high_card", "two_pair")


def summarize(rows: list[dict], goal: str, st: dict, base: list[dict] | None) -> dict:
    s = evalkit.summarize(rows)
    plays = sum(r["plays"] for r in rows)
    out = dict(goal=goal, n=s["n"], win=s["win"], win_ci95=s["win_ci95"], mean_ante=s["mean_ante"],
               truncated=s["truncated"], plays=plays,
               goal_share=(sum(r["build_plays"] for r in rows) / max(plays, 1)) if goal != "none" else None,
               type_shares={k: v / max(plays, 1) for k, v in st["type_plays"].items()},
               env_steps=st["env_steps"], wall_s=st["wall_s"])
    if base is not None and goal != "none":
        c = evalkit.paired(base, rows)
        out.update(d_win=c["d_win"], d_win_ci95=c["d_win_ci95"], d_ante=c["d_ante"], d_ante_ci95=c["d_ante_ci95"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--panel", default="SOLVE")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--white", default=",".join(WHITE))
    ap.add_argument("--gold", default=",".join(GOLD))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=3, help="env threads")
    ap.add_argument("--torch-threads", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--out", required=True, help="JSON summary; per-run rows go beside it")
    args = ap.parse_args()
    from resguard import lower_priority
    lower_priority()
    torch.set_num_threads(args.torch_threads)
    dev = torch.device(args.device)
    pol = evalkit.load_policy(args.ckpt, dev, None)
    extra = evalkit.eval_env_extra("", pol)
    seeds = evalkit.panel_seeds(args.panel, args.n)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res = {"ckpt": args.ckpt, "panel": args.panel, "n": args.n, "env_extra": extra, "runs": []}
    t_all = time.time()
    for stake, goals in ((1, args.white), (8, args.gold)):
        base = None
        for g in [x for x in goals.split(",") if x]:
            rows, st = evalkit.run_panel(pol, seeds, device=dev, stake=stake, greedy=True, guard_moves=-1,
                                         amp_dtype=None if dev.type == "cpu" else torch.bfloat16,
                                         threads=args.threads, chunk=args.chunk, env_extra=extra, build_goal=g)
            evalkit.write_rows(rows, out_p.with_name(f"{out_p.stem}_s{stake}_{g}.csv"))
            if g == "none":
                base = rows
            r = summarize(rows, g, st, base)
            r["stake"] = stake
            res["runs"].append(r)
            res["wall_s"] = time.time() - t_all
            out_p.write_text(json.dumps(res, indent=1))
            print(f"stake {stake} {g:16s} win {r['win']:.3f} +/- {r['win_ci95']:.3f} ante {r['mean_ante']:.2f} "
                  f"goal plays {r['goal_share'] if r['goal_share'] is not None else float('nan'):.3f} "
                  + (f"d_win {r['d_win']:+.3f} +/- {r['d_win_ci95']:.3f} " if 'd_win' in r else "")
                  + f"top {max(r['type_shares'], key=r['type_shares'].get)} "
                  f"{max(r['type_shares'].values()):.3f} ({r['wall_s']:.0f}s, {r['env_steps']:,} steps)", flush=True)
    print(f"total {time.time() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
