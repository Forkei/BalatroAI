"""BalatroAI training stack v2: cleanrl-style PPO over BalatroVecEnv (rayon).

Bypasses SB3 entirely (run0 showed the SubprocVecEnv IPC plumbing was the
throughput ceiling): one Rust-side vectorized env batches obs/masks natively,
one BalatroPolicy (entity-token transformer, policy.py) samples factored
actions, one flat PPO loop does GAE + clipped surrogate + per-head entropy.

- TRAIN seeds: initial reset uses os.urandom ints; auto-resets use the vec
  env's internal counter (distinct seeds forever, no cross-env duplication).
- EVAL: greedy argmax on the fixed SOLVE0000..SOLVE0199 protocol seeds
  (docs/PHASE0_BASELINE.md) every --eval-every steps; win rate / mean ante /
  mean blinds to eval_log.csv; checkpoints at every eval + best + latest.
- Reward: env v1 objective-progress (ENV_SPEC), no shaping.

Usage (training box):
  python train_v2.py --run-dir /workspace/balatro/training/run1 \
      --n-envs 512 --total-steps 300000000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balatro_env as be  # noqa: E402
from policy import (  # noqa: E402
    BalatroPolicy, MAX_TGT, actions_to_dicts, count_params, unpack_ipack_np,
)

EVAL_SEEDS = [f"SOLVE{i:04d}" for i in range(200)]

OBS_SPECS = {  # key -> torch dtype (shapes come from the first batch)
    "hand": torch.float32, "jokers_id": torch.int64, "jokers": torch.float32,
    "consumables_id": torch.int64, "consumables": torch.float32,
    "shop_id": torch.int64, "shop": torch.float32,
    "pack_id": torch.int64, "pack": torch.float32,
    "pack_effect": torch.float32,  # obs v3: F_CE block per pack card (5,6)
    "deck_remaining": torch.float32, "deck_aux": torch.float32,
    "deck_mods": torch.float32,
    "global": torch.float32, "global_ids": torch.int64,
}
MASK_SPECS = {
    "action_type_mask": torch.bool, "card_mask": torch.bool,
    "card_forced_mask": torch.bool, "joker_mask": torch.bool,
    "consumable_sell_mask": torch.bool, "consumable_use_mask": torch.bool,
    "shop_mask": torch.bool, "shop_buy_and_use_mask": torch.bool,
    "pack_open_mask": torch.bool, "pack_mask": torch.bool,
    "joker_move_mask": torch.bool,  # obs v3: which joker slots are movable
    "select_bounds": torch.int64, "use_target_bounds": torch.int64,
}


def to_torch(batch: dict, specs: dict, device) -> dict:
    return {k: torch.as_tensor(np.asarray(batch[k])).to(
        device=device, dtype=dt, non_blocking=True)
        for k, dt in specs.items()}


class EpisodeTracker:
    """Per-env accumulators -> rolling episode stats (vec auto-reset infos)."""

    def __init__(self, n: int, maxlen: int = 1000):
        self.blinds = np.zeros(n, dtype=np.int64)
        self.rets = np.zeros(n, dtype=np.float64)
        self.lens = np.zeros(n, dtype=np.int64)
        self.ep_ante = deque(maxlen=maxlen)
        self.ep_win = deque(maxlen=maxlen)
        self.ep_blinds = deque(maxlen=maxlen)
        self.ep_len = deque(maxlen=maxlen)
        self.ep_ret = deque(maxlen=maxlen)
        self.n_episodes = 0

    def update(self, rewards, dones, infos):
        self.rets += rewards
        self.lens += 1
        for i, info in enumerate(infos):
            if info.get("blind_cleared", False):
                self.blinds[i] += 1
            if dones[i]:
                self.n_episodes += 1
                self.ep_ante.append(info.get("final_ante", info.get("ante", 0)))
                self.ep_win.append(bool(info.get("final_won",
                                                 info.get("won", False))))
                self.ep_blinds.append(int(self.blinds[i]))
                self.ep_len.append(int(self.lens[i]))
                self.ep_ret.append(float(self.rets[i]))
                self.blinds[i] = 0
                self.rets[i] = 0.0
                self.lens[i] = 0

    def means(self):
        if not self.ep_ante:
            return dict(ante=0.0, win=0.0, blinds=0.0, len=0.0, ret=0.0)
        return dict(
            ante=float(np.mean(self.ep_ante)),
            win=float(np.mean(self.ep_win)),
            blinds=float(np.mean(self.ep_blinds)),
            len=float(np.mean(self.ep_len)),
            ret=float(np.mean(self.ep_ret)),
        )


def fill_fallbacks(dicts, vec, n_fallback_log: list) -> None:
    """Replace None entries with the env's first legal action."""
    for i, d in enumerate(dicts):
        if d is None:
            legal = vec.legal_actions(i)
            assert legal, f"env {i}: no legal action for fallback"
            dicts[i] = legal[0]
            n_fallback_log[0] += 1


@torch.no_grad()
def run_eval(policy, device, n_envs: int, amp_dtype, unlock_mode: str = "fresh",
             stake: int = 1) -> dict:
    """Greedy on the 200 SOLVE seeds; returns aggregate metrics.

    Eval runs at the same ``stake`` as training so the metric reflects the
    difficulty the agent is actually being trained for.
    """
    policy.eval()
    vec = be.BalatroVecEnv(n_envs, {"unlock_mode": unlock_mode, "stake": stake})
    antes, wins, blinds_all = [], [], []
    n_chunks = (len(EVAL_SEEDS) + n_envs - 1) // n_envs
    t0 = time.perf_counter()
    for c in range(n_chunks):
        seeds = EVAL_SEEDS[c * n_envs:(c + 1) * n_envs]
        pad = n_envs - len(seeds)
        obs_np, mask_np, _ = vec.reset(seeds + [0] * pad)
        active = np.zeros(n_envs, dtype=bool)
        active[:len(seeds)] = True
        blinds = np.zeros(n_envs, dtype=np.int64)
        nfb = [0]
        it = 0
        while active.any() and it < 20_000:
            obs_t = to_torch(obs_np, OBS_SPECS, device)
            mask_t = to_torch(mask_np, MASK_SPECS, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype is not None):
                out = policy.act(obs_t, mask_t, greedy=True)
            # one packed D2H transfer instead of five
            dicts = actions_to_dicts(
                *unpack_ipack_np(out["ipack"].cpu().numpy()),
                np.asarray(obs_np["consumables_id"]),
                np.asarray(obs_np["pack_id"]))
            fill_fallbacks(dicts, vec, nfb)
            obs_np, _r, term, trunc, mask_np, infos = vec.step(dicts)
            done = np.asarray(term) | np.asarray(trunc)
            for i in range(n_envs):
                if not active[i]:
                    continue
                if infos[i].get("blind_cleared", False):
                    blinds[i] += 1
                if done[i]:
                    antes.append(infos[i].get("final_ante",
                                              infos[i].get("ante", 0)))
                    wins.append(bool(infos[i].get("final_won", False)))
                    blinds_all.append(int(blinds[i]))
                    active[i] = False
            it += 1
        if active.any():
            print(f"[eval] WARNING chunk {c} hit step cap with "
                  f"{active.sum()} unfinished", flush=True)
    policy.train()
    return dict(
        mean_ante=float(np.mean(antes)) if antes else 0.0,
        win_rate=float(np.mean(wins)) if wins else 0.0,
        mean_blinds=float(np.mean(blinds_all)) if blinds_all else 0.0,
        n_episodes=len(antes),
        eval_sec=time.perf_counter() - t0,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default="training/run1")
    ap.add_argument("--n-envs", type=int, default=512)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--total-steps", type=int, default=300_000_000)
    ap.add_argument("--minibatch-size", type=int, default=16384)
    ap.add_argument("--n-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-final-frac", type=float, default=0.1,
                    help="linear anneal to lr*frac at total-steps")
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=500_000)
    ap.add_argument("--eval-envs", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=5_000_000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--amp", type=str, default="bf16",
                    choices=["off", "bf16", "fp16"])
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--d-trunk", type=int, default=1024)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--seed", type=int, default=0)
    # Unlock-set domain randomization (ENV_SPEC / README "unlock_mode"). Run 2
    # trains on "random" (fresh<->full and everything between) so the policy
    # generalizes across unlock profiles; eval stays on "fresh" for a stable
    # SOLVE benchmark unless overridden.
    ap.add_argument("--unlock-mode", type=str, default="random",
                    choices=["fresh", "full", "random"])
    ap.add_argument("--eval-unlock-mode", type=str, default="fresh",
                    choices=["fresh", "full", "random"])
    ap.add_argument("--stake", type=int, default=1,
                    help="stake 1-8 (1=White … 8=Gold). Train + eval env both "
                         "run at this stake.")
    # Auto-advancing stake curriculum. Gold Stake (8) is CUMULATIVE — training a
    # White-competent net directly at stake 8 stalls because every handicap
    # ($0 small blind, bigger scaling, eternal jokers, -1 discard, perishables,
    # $3 rentals) lands at once. Instead ramp: start low, and once the net is
    # competent at the current stake, advance one step so each new handicap is
    # learned on top of a net already good at the stake below. Lock on the final
    # stake for the specialization phase. When --stake-curriculum is OFF the code
    # path is byte-equivalent to before (fixed --stake).
    ap.add_argument("--stake-curriculum", action="store_true",
                    help="auto-advance stake as the net becomes competent "
                         "(off=fixed --stake, unchanged behaviour).")
    ap.add_argument("--stake-curr-start", type=int, default=1,
                    help="stake to begin the curriculum at.")
    ap.add_argument("--stake-curr-end", type=int, default=8,
                    help="final stake to reach and lock on (specialization).")
    ap.add_argument("--stake-curr-thresh", type=float, default=0.4,
                    help="advance to the next stake once the latest eval "
                         "win_rate at the current stake >= this.")
    ap.add_argument("--stake-curr-cap", type=int, default=250_000_000,
                    help="safety valve: also advance if this many env-steps were "
                         "spent at the current stake without hitting the "
                         "threshold (so a hard mid-stake can't stall the ramp).")
    ap.add_argument("--endless", action="store_true",
                    help="train in endless mode: continue past the ante-8 win "
                         "so reward keeps accruing for going deeper (obj: max "
                         "ante depth).")
    ap.add_argument("--curr-prob", type=float, default=0.0,
                    help="hard-seed curriculum: fraction of auto-resets drawn "
                         "from the pool of recently-LOST training seeds (0=off). "
                         "Concentrates gradient on the failure tail to break the "
                         "plateau. Eval seeds are never added, so eval stays fair.")
    ap.add_argument("--curr-buffer", type=int, default=4000,
                    help="rolling capacity of the lost-seed pool")
    ap.add_argument("--curr-ante-thresh", type=int, default=8,
                    help="a terminated episode counts as HARD if it lost with "
                         "final_ante < this (default 8 = any non-win)")
    ap.add_argument("--curr-refresh", type=int, default=20,
                    help="refresh the curriculum pool every N updates")
    ap.add_argument("--progress-coef", type=float, default=0.0,
                    help="progress reward: on episode end, add "
                         "progress_coef * max(0, final_ante - best_ante_so_far) "
                         "to the terminal-step reward for that seed, rewarding "
                         "the agent for beating its own record on a given seed "
                         "(0=off, byte-identical to before when off). Works "
                         "independently of --curr-prob.")
    ap.add_argument("--score-coef", type=float, default=0.0,
                    help="engine reward shaping: on blind clear, add "
                         "score_coef * ln(1 + round_chips) so OVER-scoring is "
                         "rewarded (not just clearing). 0=off. Wired into the "
                         "train env config.")
    ap.add_argument("--money-coef", type=float, default=0.0,
                    help="engine reward shaping: add money_coef * dollars-gained "
                         "each step (gold farming). 0=off.")
    ap.add_argument("--step-penalty", type=float, default=0.0,
                    help="per-step living cost (reward -= step_penalty each step) "
                         "to kill no-op stall loops like move-joker spam. 0=off.")
    ap.add_argument("--deck-quality-coef", type=float, default=0.0,
                    help="engine reward shaping (obs v3 env config key "
                         "deck_quality_coef): reward deck-quality improvements. "
                         "0=off. Wired into the train env config.")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the policy (reduce-overhead / CUDA graphs) "
                         "to cut dispatch overhead for the tiny model. Speed only, "
                         "math unchanged.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    print(f"run dir: {run_dir}")
    print(f"config: {vars(args)}", flush=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    amp_dtype = {"off": None, "bf16": torch.bfloat16,
                 "fp16": torch.float16}[args.amp]

    N, T = args.n_envs, args.rollout_len
    batch_size = N * T
    assert batch_size % args.minibatch_size == 0

    policy = BalatroPolicy(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        d_ff=args.d_ff, d_trunk=args.d_trunk).to(device)
    print(f"policy parameters: {count_params(policy):,}", flush=True)
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    global_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        global_step = ck.get("global_step", 0)
        print(f"resumed from {args.resume} @ {global_step:,}", flush=True)

    if args.compile:
        # Tiny model on a big GPU is dispatch-bound; reduce-overhead uses CUDA
        # graphs to collapse per-op Python/launch overhead. Compile AFTER any
        # state_dict load so keys stay clean. Pure speed; math unchanged.
        policy = torch.compile(policy, mode="reduce-overhead")
        print("policy compiled (mode=reduce-overhead)", flush=True)

    # Stake-curriculum state. current_stake is the stake the TRAIN + EVAL envs
    # actually run at; it equals args.stake when the curriculum is off (so the
    # whole path below is byte-equivalent to before). steps_at_current_stake
    # counts env-steps spent at the current stake for the cap safety valve.
    current_stake = args.stake_curr_start if args.stake_curriculum else args.stake
    steps_at_current_stake = 0

    def make_vec(stake: int):
        """Build the vec env pool at a given stake. Reused when the curriculum
        advances (no Rust knob changes stake in place, so we recreate the pool —
        rare, a handful of times per run). Config is otherwise identical."""
        return be.BalatroVecEnv(N, {"unlock_mode": args.unlock_mode,
                                    "endless": args.endless, "stake": stake,
                                    "score_coef": args.score_coef,
                                    "money_coef": args.money_coef,
                                    "deck_quality_coef": args.deck_quality_coef,
                                    "step_penalty": args.step_penalty})

    vec = make_vec(current_stake)
    rng = random.Random(int.from_bytes(os.urandom(8), "little"))
    obs_np, mask_np, init_infos = vec.reset([rng.getrandbits(31) for _ in range(N)])
    obs_t = to_torch(obs_np, OBS_SPECS, device)
    mask_t = to_torch(mask_np, MASK_SPECS, device)

    # Hard-seed curriculum state: track each env's CURRENT seed so that when it
    # terminates we know which seed it just played (the info only carries the
    # NEXT reset_seed). Lost seeds go into a rolling pool that periodically
    # becomes the curriculum. Eval seeds (SOLVE*) never enter the pool.
    cur_seed = [str(inf.get("seed", "")) for inf in init_infos]
    hard_seeds = deque(maxlen=args.curr_buffer)
    # Progress reward: best final_ante ever reached on each seed. Used to reward
    # the agent for getting FURTHER on a seed than it has before ("beat your own
    # record"). Only populated/consulted when --progress-coef > 0.
    best_ante_by_seed: dict[str, int] = {}

    # rollout storage (GPU)
    st_obs = {k: torch.zeros((T, *obs_t[k].shape), dtype=obs_t[k].dtype,
                             device=device) for k in OBS_SPECS}
    st_mask = {k: torch.zeros((T, *mask_t[k].shape), dtype=mask_t[k].dtype,
                              device=device) for k in MASK_SPECS}
    st_atype = torch.zeros((T, N), dtype=torch.long, device=device)
    st_asub = torch.zeros((T, N), dtype=torch.long, device=device)
    st_aptr = torch.zeros((T, N), dtype=torch.long, device=device)
    st_atgt = torch.zeros((T, N, MAX_TGT), dtype=torch.long, device=device)
    st_antgt = torch.zeros((T, N), dtype=torch.long, device=device)
    st_valid = torch.zeros((T, N), device=device)
    st_logp = torch.zeros((T, N), device=device)
    st_val = torch.zeros((T, N), device=device)
    st_rew = torch.zeros((T, N), device=device)
    st_done = torch.zeros((T, N), device=device)

    tracker = EpisodeTracker(N)
    n_fallback = [0]
    n_illegal = 0
    eval_csv = run_dir / "eval_log.csv"
    if not eval_csv.exists():
        with open(eval_csv, "w", newline="") as f:
            csv.writer(f).writerow(
                ["timesteps", "wall_min", "mean_ante", "win_rate",
                 "mean_blinds", "n_episodes", "eval_sec"])
    prog_csv = run_dir / "progress.csv"
    if not prog_csv.exists():
        with open(prog_csv, "w", newline="") as f:
            csv.writer(f).writerow(
                ["update", "global_step", "sps_rollout", "sps_total",
                 "loss_pi", "loss_v", "entropy", "approx_kl", "clipfrac",
                 "ep_ante", "ep_win", "ep_blinds", "ep_len", "ep_ret",
                 "n_fallback", "lr"])

    best_ante = -1.0
    last_eval = global_step
    last_ckpt = global_step
    t_start = time.time()
    n_updates = (args.total_steps - global_step) // batch_size
    update = 0

    def save_ckpt(name: str):
        torch.save({"model": policy.state_dict(),
                    "optim": optim.state_dict(),
                    "global_step": global_step,
                    "config": vars(args)},
                   run_dir / "checkpoints" / name)

    def do_eval():
        nonlocal best_ante
        # Eval at current_stake so the win_rate reflects the stake we're actually
        # training (and gates curriculum advancement). Off => current_stake ==
        # args.stake, identical to before.
        m = run_eval(policy, device, args.eval_envs, amp_dtype,
                     args.eval_unlock_mode, stake=current_stake)
        wall_min = (time.time() - t_start) / 60
        print(f"[eval @{global_step:,}] mean_ante={m['mean_ante']:.3f} "
              f"win_rate={m['win_rate']:.4f} "
              f"mean_blinds={m['mean_blinds']:.2f} "
              f"({m['n_episodes']} eps, {m['eval_sec']:.0f}s)", flush=True)
        with open(eval_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [global_step, f"{wall_min:.1f}", f"{m['mean_ante']:.4f}",
                 f"{m['win_rate']:.4f}", f"{m['mean_blinds']:.3f}",
                 m["n_episodes"], f"{m['eval_sec']:.1f}"])
        save_ckpt(f"model_{global_step}.pt")
        save_ckpt("latest.pt")
        if m["mean_ante"] > best_ante:
            best_ante = m["mean_ante"]
            save_ckpt("best.pt")
        return m

    while global_step < args.total_steps:
        update += 1
        t_roll0 = time.perf_counter()
        frac = min(1.0, global_step / max(args.total_steps, 1))
        lr_now = args.lr * (1.0 - (1.0 - args.lr_final_frac) * frac)
        for g in optim.param_groups:
            g["lr"] = lr_now

        # Refresh the hard-seed curriculum pool periodically.
        if (args.curr_prob > 0.0 and update % args.curr_refresh == 0
                and len(hard_seeds) >= 50):
            vec.set_curriculum(list(hard_seeds), args.curr_prob)
            if update % (args.curr_refresh * 10) == 0:
                print(f"[curriculum @{global_step:,}] pool={len(hard_seeds)} "
                      f"prob={args.curr_prob}", flush=True)

        # Progress-reward observability: how many seeds tracked + mean record.
        if args.progress_coef > 0.0 and update % 20 == 0:
            mba = (sum(best_ante_by_seed.values()) / len(best_ante_by_seed)
                   if best_ante_by_seed else 0.0)
            print(f"[progress @{global_step:,}] seeds={len(best_ante_by_seed)} "
                  f"mean_best_ante={mba:.2f} coef={args.progress_coef}",
                  flush=True)

        # ---------------- rollout ----------------
        for t in range(T):
            for k in OBS_SPECS:
                st_obs[k][t] = obs_t[k]
            for k in MASK_SPECS:
                st_mask[k][t] = mask_t[k]
            with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=amp_dtype,
                    enabled=amp_dtype is not None):
                out = policy.act(obs_t, mask_t)
            st_atype[t] = out["a_type"]
            st_asub[t] = out["a_sub"]
            st_aptr[t] = out["a_ptr"]
            st_atgt[t] = out["a_tgt"]
            st_antgt[t] = out["a_ntgt"]
            st_valid[t] = out["valid"].float()
            st_logp[t] = out["logp"].float()
            st_val[t] = out["value"].float()

            dicts = actions_to_dicts(
                *unpack_ipack_np(out["ipack"].cpu().numpy()),
                np.asarray(obs_np["consumables_id"]),
                np.asarray(obs_np["pack_id"]))
            fill_fallbacks(dicts, vec, n_fallback)
            try:
                obs_np, rew, term, trunc, mask_np, infos = vec.step(dicts)
                rew = np.asarray(rew)
                done = np.asarray(term) | np.asarray(trunc)
                tracker.update(rew, done, infos)
                # Curriculum + progress bookkeeping: a done env just finished
                # cur_seed[i] (the seed it PLAYED). Read s BEFORE advancing
                # cur_seed[i] to the next reset_seed. Curriculum banks low-ante
                # losses; progress reward pays out for beating this seed's record
                # and lands on THIS terminal step's reward (rew[i]).
                if args.curr_prob > 0.0 or args.progress_coef > 0.0:
                    if (args.progress_coef > 0.0
                            and not np.issubdtype(rew.dtype, np.floating)):
                        rew = rew.astype(np.float64)
                    for i in range(N):
                        if done[i]:
                            inf = infos[i]
                            s = cur_seed[i]  # seed just played (pre-reset)
                            if args.progress_coef > 0.0:
                                fa = int(inf.get("final_ante", 0))
                                prev = best_ante_by_seed.get(s, 0)
                                bonus = args.progress_coef * max(0, fa - prev)
                                if bonus:
                                    rew[i] = rew[i] + bonus
                                best_ante_by_seed[s] = max(prev, fa)
                            if (args.curr_prob > 0.0
                                    and not inf.get("final_won", False)
                                    and int(inf.get("final_ante", 99))
                                    < args.curr_ante_thresh):
                                hard_seeds.append(s)
                            cur_seed[i] = str(inf.get("reset_seed", cur_seed[i]))
            except be.IllegalActionError as e:
                n_illegal += 1
                with open(run_dir / "illegal.log", "a") as f:
                    f.write(f"step {global_step}: {e}\nactions={dicts}\n")
                print(f"[WARN] IllegalActionError #{n_illegal}: {e}",
                      flush=True)
                if n_illegal > 5:
                    raise
                obs_np, mask_np, _ = vec.reset()
                rew = np.zeros(N)
                done = np.ones(N, dtype=bool)
                tracker.blinds[:] = 0
                tracker.rets[:] = 0
                tracker.lens[:] = 0
            st_rew[t] = torch.as_tensor(rew, dtype=torch.float32,
                                        device=device)
            st_done[t] = torch.as_tensor(done, dtype=torch.float32,
                                         device=device)
            obs_t = to_torch(obs_np, OBS_SPECS, device)
            mask_t = to_torch(mask_np, MASK_SPECS, device)
            global_step += N
            steps_at_current_stake += N  # cap safety-valve accounting
        t_roll = time.perf_counter() - t_roll0

        # ---------------- GAE ----------------
        with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=amp_dtype,
                enabled=amp_dtype is not None):
            next_val = policy.act(obs_t, mask_t)["value"].float()
        adv = torch.zeros_like(st_rew)
        lastgae = torch.zeros(N, device=device)
        for t in reversed(range(T)):
            nextnonterm = 1.0 - st_done[t]
            nv = next_val if t == T - 1 else st_val[t + 1]
            delta = st_rew[t] + args.gamma * nv * nextnonterm - st_val[t]
            lastgae = (delta
                       + args.gamma * args.gae_lambda * nextnonterm * lastgae)
            adv[t] = lastgae
        ret = adv + st_val

        # ---------------- update ----------------
        b_obs = {k: v.flatten(0, 1) for k, v in st_obs.items()}
        b_mask = {k: v.flatten(0, 1) for k, v in st_mask.items()}
        b_act = {"a_type": st_atype.flatten(), "a_sub": st_asub.flatten(),
                 "a_ptr": st_aptr.flatten(),
                 "a_tgt": st_atgt.flatten(0, 1),
                 "a_ntgt": st_antgt.flatten()}
        b_valid = st_valid.flatten()
        b_logp = st_logp.flatten()
        b_adv = adv.flatten()
        b_ret = ret.flatten()
        b_val = st_val.flatten()

        idx = torch.randperm(batch_size, device=device)
        pi_losses, v_losses, ents, kls, clipfracs = [], [], [], [], []
        for _ep in range(args.n_epochs):
            for mb0 in range(0, batch_size, args.minibatch_size):
                mb = idx[mb0:mb0 + args.minibatch_size]
                mo = {k: v[mb] for k, v in b_obs.items()}
                mm = {k: v[mb] for k, v in b_mask.items()}
                ma = {k: v[mb] for k, v in b_act.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=amp_dtype is not None):
                    ev = policy.evaluate(mo, mm, ma)
                new_logp = ev["logp"].float()
                entropy = ev["entropy"].float()
                new_val = ev["value"].float()
                w = b_valid[mb]
                logratio = new_logp - b_logp[mb]
                ratio = logratio.exp()
                madv = b_adv[mb]
                madv = (madv - madv.mean()) / (madv.std() + 1e-8)
                pg1 = -madv * ratio
                pg2 = -madv * torch.clamp(ratio, 1 - args.clip_coef,
                                          1 + args.clip_coef)
                n_w = w.sum().clamp(min=1.0)
                pg_loss = (torch.max(pg1, pg2) * w).sum() / n_w
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                ent_loss = (entropy * w).sum() / n_w
                loss = (pg_loss - args.ent_coef * ent_loss
                        + args.vf_coef * v_loss)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),
                                               args.max_grad_norm)
                optim.step()
                with torch.no_grad():
                    kls.append((((ratio - 1) - logratio) * w).sum().item()
                               / n_w.item())
                    clipfracs.append(
                        ((ratio - 1).abs() > args.clip_coef)
                        .float().mean().item())
                pi_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ents.append(ent_loss.item())

        t_total = time.perf_counter() - t_roll0
        m = tracker.means()
        sps_roll = batch_size / t_roll
        sps_total = batch_size / t_total
        print(f"upd {update:5d} | step {global_step:>12,} | "
              f"sps {sps_total:7,.0f} (roll {sps_roll:7,.0f}) | "
              f"ante {m['ante']:.2f} win {m['win']:.3f} "
              f"blinds {m['blinds']:.2f} len {m['len']:.0f} "
              f"ret {m['ret']:.2f} | "
              f"pi {np.mean(pi_losses):+.4f} v {np.mean(v_losses):.4f} "
              f"ent {np.mean(ents):.3f} kl {np.mean(kls):.4f} "
              f"clip {np.mean(clipfracs):.3f} | "
              f"fb {n_fallback[0]} lr {lr_now:.2e}", flush=True)
        with open(prog_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [update, global_step, f"{sps_roll:.0f}", f"{sps_total:.0f}",
                 f"{np.mean(pi_losses):.5f}", f"{np.mean(v_losses):.5f}",
                 f"{np.mean(ents):.4f}", f"{np.mean(kls):.5f}",
                 f"{np.mean(clipfracs):.4f}", f"{m['ante']:.4f}",
                 f"{m['win']:.4f}", f"{m['blinds']:.3f}", f"{m['len']:.1f}",
                 f"{m['ret']:.3f}", n_fallback[0], f"{lr_now:.6f}"])

        if global_step - last_eval >= args.eval_every:
            last_eval = global_step
            m_eval = do_eval()
            # ---- stake-curriculum advancement (only when enabled) ----
            # Advance one stake once the net is competent at current_stake
            # (eval win >= thresh) OR the cap safety valve trips (too many steps
            # spent here without hitting thresh). Never advance past the end
            # stake; once there we stay for the specialization phase. This runs
            # at an update boundary (rollout + PPO update + GAE bootstrap already
            # done), so recreating the pool is clean — only in-flight episodes
            # are dropped. Composes with all existing reward/seed curricula.
            if (args.stake_curriculum
                    and current_stake < args.stake_curr_end):
                w = m_eval["win_rate"]
                hit_thresh = w >= args.stake_curr_thresh
                hit_cap = steps_at_current_stake >= args.stake_curr_cap
                if hit_thresh or hit_cap:
                    reason = "thresh" if hit_thresh else "cap"
                    old_stake = current_stake
                    current_stake += 1
                    steps_at_current_stake = 0
                    # Recreate the train pool at the new stake and re-seed a
                    # fresh batch. Model / optimizer / global_step / rollout
                    # buffers are untouched (obs shapes are stake-independent).
                    vec = make_vec(current_stake)
                    obs_np, mask_np, init_infos = vec.reset(
                        [rng.getrandbits(31) for _ in range(N)])
                    obs_t = to_torch(obs_np, OBS_SPECS, device)
                    mask_t = to_torch(mask_np, MASK_SPECS, device)
                    cur_seed = [str(inf.get("seed", "")) for inf in init_infos]
                    # Re-apply the hard-seed curriculum to the fresh pool (the
                    # new vec starts with none) so there is no gap.
                    if args.curr_prob > 0.0 and len(hard_seeds) >= 50:
                        vec.set_curriculum(list(hard_seeds), args.curr_prob)
                    # Drop the aborted episodes' mid-episode accumulators.
                    tracker.blinds[:] = 0
                    tracker.rets[:] = 0
                    tracker.lens[:] = 0
                    print(f">>> STAKE CURRICULUM: advancing stake "
                          f"{old_stake}->{current_stake} (win={w:.3f}, "
                          f"reason={reason}) @step {global_step:,}", flush=True)
        if global_step - last_ckpt >= args.ckpt_every:
            last_ckpt = global_step
            save_ckpt("latest.pt")

    do_eval()
    save_ckpt("final.pt")
    print("TRAINING DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
