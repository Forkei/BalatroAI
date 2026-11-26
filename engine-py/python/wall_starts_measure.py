"""Wall starts, measured (docs/WALL_STARTS.md): where the collected rows come from, with and without.

Plays the training env (revision 5, the screen-1 recipe: win then depth, endless, the usual stake mix)
with a checkpoint's SAMPLED actions, as the trainer collects them, on CPU, and reports:
  * the share of rows (states acted in) at Gold antes 5 to 8, at stakes 6-8 antes 5-8, inside restarts;
  * episode ends: full games (win rate per stake, the stake mix they realise) and restarts (share,
    win rate by stake and by start ante);
  * env time per step (and the vec env's own phase timers), the ring, the process commit.
`--policy random` swaps the net for the mask-driven random policy of the tests (maxplay tactician on, so
games advance): a crash / NaN / illegal-action check without a checkpoint.

  python wall_starts_measure.py --ckpt ../../training/local/v6a/checkpoints/model_200M.pt \
      --n-envs 256 --steps 2000 --wall-json '{"prob": 0.3, "stakes": [6, 7, 8], "antes": [4, 7], "take": 0.25}'
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402

RECIPE = {"obs_version": 5, "auto_order": True, "auto_card_order": True, "ordered_targets": True,
          "stake_mix": [0.15, 0.05, 0.1, 0.15, 0.1, 0.1, 0.1, 0.25], "reward_blind_base": 0.0,
          "reward_boss_extra": 0.0, "reward_loss_frac_scale": 0.0, "reward_win_bonus": 1.0,
          "reward_post_goal_ante": 0.25, "endless": True, "unlock_mode": "random"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--policy", default="net", choices=["net", "random"])
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=0, help="steps not counted in the row shares")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--torch-threads", type=int, default=6)
    ap.add_argument("--wall-json", default="", help="the wall_starts value; empty = off")
    ap.add_argument("--env-json", default="", help="overrides of the recipe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    from resguard import lower_priority, process_commit_gb
    lower_priority()
    cfg = dict(RECIPE)
    if args.env_json:
        cfg.update(json.loads(args.env_json))
    if args.policy == "random":
        cfg["tactician"] = "maxplay"
    if args.wall_json:
        cfg["wall_starts"] = json.loads(args.wall_json)
    n = args.n_envs
    commit0 = process_commit_gb()
    vec = be.BalatroVecEnv(n, cfg, threads=args.threads)
    host, arrays = P.alloc_buffers(n, pin_memory=False)
    vec.bind_buffers(arrays)
    vec.reset_arrays([f"WSM{args.seed}_{i}" for i in range(n)])
    vec.profile(True)

    if args.policy == "net":
        import torch
        import evalkit
        from policy import IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE, MAX_TGT, needy_count_np, pick_ext, pick_k, token_counts_np
        torch.set_num_threads(args.torch_threads)
        torch.manual_seed(args.seed)
        pol = evalkit.load_policy(args.ckpt, torch.device("cpu"), 5)
        pol.eval()
        obs_host = P.obs_dict(arrays["obs_f"], arrays["obs_i"])

        def act():
            k = pick_k(int(token_counts_np(obs_host).max()), pol.k_buckets)
            t = {key: torch.from_numpy(arrays[key]) for key in ("obs_f", "obs_i", "mask_b", "mask_i")}
            with torch.no_grad(), pol.with_ext(pick_ext(needy_count_np(obs_host), n)):
                ip, _ = pol.act_packed(P.obs_dict(t["obs_f"], t["obs_i"]), P.mask_dict(t["mask_b"], t["mask_i"]),
                                       False, k_tokens=k)
            ip = ip.numpy()
            return (np.ascontiguousarray(ip[:, IP_TYPE]), np.ascontiguousarray(ip[:, IP_SUB]),
                    np.ascontiguousarray(ip[:, IP_PTR]), np.ascontiguousarray(ip[:, IP_TGT:IP_TGT + MAX_TGT]),
                    np.ascontiguousarray(ip[:, IP_NTGT]))
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
        from randpol import random_actions
        rng = np.random.default_rng(args.seed)

        def act():
            return tuple(np.ascontiguousarray(a) for a in
                         random_actions(P.mask_dict(arrays["mask_b"], arrays["mask_i"]), rng))

    rows = defaultdict(int)
    full = defaultdict(list)          # stake -> [won]
    rest = []                          # (stake, start ante, won, final ante)
    t_act = t_env = 0.0
    t0 = time.time()
    illegal = 0
    ring_curve = []
    for step in range(args.steps):
        if step >= args.warmup:
            lp = vec.lane_progress()
            late = (lp["ante"] >= 5) & (lp["ante"] <= 8)
            rows["all"] += n
            rows["gold_5_8"] += int((late & (lp["stake"] == 8)).sum())
            rows["hard_5_8"] += int((late & (lp["stake"] >= 6)).sum())
            rows["restart"] += int((lp["restart"] > 0).sum())
            rows["gold"] += int((lp["stake"] == 8).sum())
        ta = time.perf_counter()
        a = act()
        te = time.perf_counter()
        try:
            vec.step_arrays(*a)
        except be.IllegalActionError as e:          # never expected
            illegal += 1
            print("illegal action:", e, flush=True)
        t_env += time.perf_counter() - te
        t_act += te - ta
        if not (np.isfinite(arrays["obs_f"]).all() and np.isfinite(arrays["reward"]).all()):
            raise SystemExit(f"non-finite observation or reward at step {step}")
        for i, played, _next in vec.take_finished():
            r0, s = int(arrays["final_restart"][i]), int(arrays["final_stake"][i])
            won = int(arrays["final_goal_reached"][i])
            if r0 > 0:
                rest.append((s, r0, won, int(arrays["final_ante"][i])))
            else:
                full[s].append(won)
        if (step + 1) % 250 == 0:
            ws = vec.wall_stats()
            ring_curve.append((step + 1, ws["size"] if ws else 0, round(process_commit_gb() - commit0, 3)))
            print(f"step {step + 1}: {time.time() - t0:.0f}s, rows gold 5-8 {rows['gold_5_8'] / max(rows['all'], 1):.4f}, "
                  f"restart rows {rows['restart'] / max(rows['all'], 1):.3f}, ring {ring_curve[-1][1]}, "
                  f"commit +{ring_curve[-1][2]:.3f} GB", flush=True)
    prof = vec.profile_stats()
    ws = vec.wall_stats()
    n_full = sum(len(v) for v in full.values())
    res = {
        "config": cfg, "policy": args.policy, "ckpt": args.ckpt, "n_envs": n, "steps": args.steps,
        "warmup": args.warmup, "illegal": illegal,
        "rows": dict(rows),
        "share_gold_ante5_8": rows["gold_5_8"] / max(rows["all"], 1),
        "share_hard_ante5_8": rows["hard_5_8"] / max(rows["all"], 1),
        "share_rows_in_restarts": rows["restart"] / max(rows["all"], 1),
        "share_rows_gold": rows["gold"] / max(rows["all"], 1),
        "episodes_full": n_full, "episodes_restart": len(rest),
        "restart_share_of_ends": len(rest) / max(n_full + len(rest), 1),
        "full_by_stake": {s: {"n": len(v), "win": float(np.mean(v))} for s, v in sorted(full.items())},
        "full_stake_mix": {s: len(v) / max(n_full, 1) for s, v in sorted(full.items())},
        "restart_by_stake": {s: {"n": len(v), "win": float(np.mean([x[2] for x in v]))}
                             for s in sorted({x[0] for x in rest}) for v in [[x for x in rest if x[0] == s]]},
        "restart_by_ante": {a: {"n": len(v), "win": float(np.mean([x[2] for x in v])),
                                "final_ante": float(np.mean([x[3] for x in v]))}
                            for a in sorted({x[1] for x in rest}) for v in [[x for x in rest if x[1] == a]]},
        "wall": ws, "ring_curve": ring_curve,
        "ms_per_step_env": 1000 * t_env / args.steps, "ms_per_step_policy": 1000 * t_act / args.steps,
        "us_per_env_step": {k: prof[k] / 1000 / max(prof["env_steps"], 1)
                            for k in ("decode_ns", "step_ns", "reset_ns", "write_ns")},
        "plan_ms_per_step": prof["plan_ns"] / 1e6 / args.steps,
        "commit_delta_gb": process_commit_gb() - commit0,
        "wall_s": time.time() - t0,
    }
    print(json.dumps(res, indent=1, default=str))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
