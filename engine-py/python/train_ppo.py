"""PPO training smoke for BalatroAI (v1: MaskablePPO on the flat wrapper).

sb3-contrib MaskablePPO + SubprocVecEnv over BalatroGymEnv (static
Discrete(1320) with action_masks(), per balatro_gym.py / ENV_SPEC.md).

Design decisions (docs/ENV_SPEC.md, docs/research/03-rl-design.md SS5):
- TRAINING on random seeds. balatro_env's reset(seed=None) uses a
  deterministic auto_seed counter (identical in every forked worker!), so
  TrainEnv draws seeds from a per-process os.urandom-seeded RNG.
- EVAL on a FIXED seed set (SOLVE0000..SOLVE0199 by default -- the first
  200 seeds of the Phase-0 baseline list, docs/PHASE0_BASELINE.md), played
  greedily (deterministic masked argmax). Metrics: win rate, mean ante,
  mean blinds beaten (info["round"]).
- Reward stays the env's v1 objective-progress reward. No synergy shaping.
- Policy: SB3 MultiInputPolicy (flatten+concat extractor) with a wider MLP.
  The entity-token transformer is v2; this is the throughput/learning-signal
  smoke.

Usage (on the training box):
  python train_ppo.py --run-dir /workspace/balatro/training/run0 \
      --n-envs 48 --total-steps 10000000
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from balatro_gym import BalatroGymEnv  # noqa: E402

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor  # noqa: E402

EVAL_SEEDS = [f"SOLVE{i:04d}" for i in range(200)]


# ---------------------------------------------------------------------------
# Envs
# ---------------------------------------------------------------------------

class TrainEnv(BalatroGymEnv):
    """Random-seed training env (per-process entropy, never auto_seed)."""

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self._rng = random.Random(int.from_bytes(os.urandom(8), "little"))

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self._rng.getrandbits(31)
        return super().reset(seed=seed, options=options)


class SeedCycleEnv(BalatroGymEnv):
    """Eval env: cycles a fixed seed list; ignores externally passed seeds."""

    def __init__(self, seeds: list[str], config: dict | None = None):
        super().__init__(config)
        self._seeds = seeds
        self._ptr = 0

    def restart_cycle(self):
        self._ptr = 0
        return True

    def reset(self, *, seed=None, options=None):
        s = self._seeds[self._ptr % len(self._seeds)]
        self._ptr += 1
        return super().reset(seed=s, options=options)


def make_train_env(_rank: int):
    def _f():
        return TrainEnv()
    return _f


def make_eval_env(seeds: list[str]):
    def _f():
        return SeedCycleEnv(seeds)
    return _f


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class TrainStatsCallback(BaseCallback):
    """Rolling train-episode ante/win/blinds + rollout-vs-learn timing."""

    def __init__(self):
        super().__init__()
        self.antes: deque = deque(maxlen=500)
        self.wins: deque = deque(maxlen=500)
        self.rounds: deque = deque(maxlen=500)
        self._t_roll_start = None
        self._t_train_start = None
        self._roll_sec = None

    def _on_rollout_start(self) -> None:
        now = time.perf_counter()
        if self._t_train_start is not None:
            self.logger.record("time/learn_sec", now - self._t_train_start)
        self._t_roll_start = now

    def _on_rollout_end(self) -> None:
        now = time.perf_counter()
        self._roll_sec = now - self._t_roll_start
        n = self.model.n_steps * self.training_env.num_envs
        self.logger.record("time/rollout_sec", self._roll_sec)
        self.logger.record("time/collect_fps", n / max(self._roll_sec, 1e-9))
        if self.antes:
            self.logger.record("train/mean_ante", float(np.mean(self.antes)))
            self.logger.record("train/win_rate", float(np.mean(self.wins)))
            self.logger.record("train/mean_blinds", float(np.mean(self.rounds)))
        self._t_train_start = now

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.antes.append(info.get("ante", 0))
                self.wins.append(bool(info.get("won", False)))
                self.rounds.append(info.get("round", 0))
        return True


class FixedSeedEval(BaseCallback):
    """Every `every` steps: play the fixed seed set greedily, log + save."""

    def __init__(self, eval_vec, n_seeds: int, every: int, run_dir: Path):
        super().__init__()
        self.eval_vec = eval_vec
        self.n_seeds = n_seeds
        self.every = every
        self.run_dir = run_dir
        self.last_eval = 0
        self.best_ante = -1.0
        self.csv_path = run_dir / "eval_log.csv"
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timesteps", "wall_min", "mean_ante", "win_rate",
                     "mean_blinds", "n_episodes", "eval_sec"])
        self.t0 = time.time()

    def _run_eval(self) -> None:
        t0 = time.perf_counter()
        n_envs = self.eval_vec.num_envs
        quota = np.array(
            [len(range(i, self.n_seeds, n_envs)) for i in range(n_envs)])
        self.eval_vec.env_method("restart_cycle")
        obs = self.eval_vec.reset()
        counts = np.zeros(n_envs, dtype=int)
        antes, wins, rounds = [], [], []
        hard_cap = 40_000  # vec steps; way beyond any legitimate episode set
        it = 0
        while (counts < quota).any() and it < hard_cap:
            masks = np.stack(self.eval_vec.env_method("action_masks"))
            actions, _ = self.model.predict(
                obs, deterministic=True, action_masks=masks)
            obs, _rew, dones, infos = self.eval_vec.step(actions)
            for i in range(n_envs):
                if dones[i] and counts[i] < quota[i]:
                    counts[i] += 1
                    antes.append(infos[i].get("ante", 0))
                    wins.append(bool(infos[i].get("won", False)))
                    rounds.append(infos[i].get("round", 0))
            it += 1
        eval_sec = time.perf_counter() - t0
        if it >= hard_cap:
            print(f"[eval] WARNING hit hard cap ({counts.sum()} episodes)")
        mean_ante = float(np.mean(antes)) if antes else 0.0
        win_rate = float(np.mean(wins)) if wins else 0.0
        mean_blinds = float(np.mean(rounds)) if rounds else 0.0
        wall_min = (time.time() - self.t0) / 60
        print(f"[eval @{self.num_timesteps:,}] mean_ante={mean_ante:.3f} "
              f"win_rate={win_rate:.4f} mean_blinds={mean_blinds:.2f} "
              f"({len(antes)} eps, {eval_sec:.0f}s)", flush=True)
        self.logger.record("eval/mean_ante", mean_ante)
        self.logger.record("eval/win_rate", win_rate)
        self.logger.record("eval/mean_blinds", mean_blinds)
        self.logger.dump(self.num_timesteps)
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [self.num_timesteps, f"{wall_min:.1f}", f"{mean_ante:.4f}",
                 f"{win_rate:.4f}", f"{mean_blinds:.3f}", len(antes),
                 f"{eval_sec:.1f}"])
        ckpt_dir = self.run_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        self.model.save(ckpt_dir / f"model_{self.num_timesteps}")
        if mean_ante > self.best_ante:
            self.best_ante = mean_ante
            self.model.save(ckpt_dir / "best_model")

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.every:
            self.last_eval = self.num_timesteps
            self._run_eval()
        return True

    def _on_training_end(self) -> None:
        self._run_eval()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default="training/run0")
    ap.add_argument("--n-envs", type=int, default=48)
    ap.add_argument("--n-eval-envs", type=int, default=20)
    ap.add_argument("--total-steps", type=int, default=10_000_000)
    ap.add_argument("--n-steps", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=6144)
    ap.add_argument("--n-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--eval-seeds", type=int, default=200)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run dir: {run_dir}")
    print(f"config: {vars(args)}", flush=True)

    venv = SubprocVecEnv([make_train_env(i) for i in range(args.n_envs)])
    venv = VecMonitor(venv)
    eval_seeds = EVAL_SEEDS[: args.eval_seeds]
    eval_vec = SubprocVecEnv(
        [make_eval_env(eval_seeds[i::args.n_eval_envs])
         for i in range(args.n_eval_envs)])

    policy_kwargs = dict(net_arch=dict(pi=[1024, 1024], vf=[1024, 1024]))
    model = MaskablePPO(
        "MultiInputPolicy",
        venv,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device=args.device,
        tensorboard_log=str(run_dir / "tb"),
    )
    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"policy parameters: {n_params:,}", flush=True)

    logger = configure(str(run_dir / "logs"), ["stdout", "csv", "tensorboard"])
    model.set_logger(logger)

    callbacks = [
        TrainStatsCallback(),
        FixedSeedEval(eval_vec, len(eval_seeds), args.eval_every, run_dir),
    ]
    try:
        model.learn(total_timesteps=args.total_steps, callback=callbacks,
                    progress_bar=False)
    finally:
        model.save(run_dir / "checkpoints" / "final_model")
        venv.close()
        eval_vec.close()
    print("TRAINING DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
