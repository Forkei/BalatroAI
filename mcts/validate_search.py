"""Local validation (b): search improves on the raw policy.

On sampled decision positions, compare the fair-MCTS action against the raw
policy's greedy action by their Monte-Carlo action value, estimated with fair
determinized greedy rollouts (bootstrapped by the value head at the horizon).
A correct search picks better-or-equal actions, so mean Q(MCTS) >= mean Q(raw).

Run: engine-py/.venv/Scripts/python.exe mcts/validate_search.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import OBS_SPECS, MASK_SPECS, to_torch, load_policy, actions_to_dicts
from search import MCTS
import balatro_env as be


@torch.no_grad()
def greedy_action(policy, env, device):
    obs, mask = env.obs(), env.masks()
    obs_t = to_torch({k: np.asarray(v)[None] for k, v in obs.items()}, OBS_SPECS, device)
    mask_t = to_torch({k: np.asarray(v)[None] for k, v in mask.items()}, MASK_SPECS, device)
    out = policy.act(obs_t, mask_t, greedy=True)
    dicts = actions_to_dicts(
        out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
        out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
        out["a_ntgt"].cpu().numpy(),
        np.asarray(obs["consumables_id"])[None], np.asarray(obs["pack_id"])[None])
    if dicts[0] is None:
        return env.legal_actions()[0]
    return dicts[0]


@torch.no_grad()
def value_of(policy, env, device):
    obs, mask = env.obs(), env.masks()
    obs_t = to_torch({k: np.asarray(v)[None] for k, v in obs.items()}, OBS_SPECS, device)
    mask_t = to_torch({k: np.asarray(v)[None] for k, v in mask.items()}, MASK_SPECS, device)
    return float(policy.act(obs_t, mask_t, greedy=True)["value"][0].item())


def rollout_after(policy, state, action, device, seed, *, gamma=0.999,
                  max_len=50, det=True):
    """Fair estimate of one Q sample: determinize with the GIVEN seed, apply
    `action`, then greedy-play to the horizon; discounted reward + bootstrapped
    tail value. Deterministic in `seed` so it supports common-random-numbers
    (paired) comparison between two actions."""
    env = be.BalatroEnv({"unlock_mode": "fresh"})
    env.restore_state(state)
    if det:
        env.determinize(seed)
    try:
        _, r, term, trunc, _, _ = env.step(action)
    except be.IllegalActionError:
        return value_of(policy, env, device)
    total, disc = r, gamma
    for _ in range(max_len):
        if term or trunc or env.done:
            return total
        legal = env.legal_actions()
        if not legal:
            break
        a = legal[0] if len(legal) == 1 else greedy_action(policy, env, device)
        _, r, term, trunc, _, _ = env.step(a)
        total += disc * r
        disc *= gamma
    # bootstrap the tail with the value head
    if not (term or trunc or env.done):
        total += disc * value_of(policy, env, device)
    return total


def q_estimate(policy, state, action, device, seeds, **kw):
    """Mean Q over a FIXED list of determinization seeds (common random
    numbers): identical (action, seeds) -> identical estimate."""
    return float(np.mean([
        rollout_after(policy, state, action, device, s, **kw) for s in seeds]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../mcts_warmstart/warmstart.pt")
    ap.add_argument("--positions", type=int, default=12)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--n-sim", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    policy = load_policy(args.ckpt, device)
    mcts = MCTS(policy, device, n_sim=args.n_sim, n_samples=args.n_samples,
                perfect_info=False, seed=args.seed)

    # Collect multi-action positions by greedy self-play.
    positions = []
    env = be.BalatroEnv({"unlock_mode": "fresh"})
    g = 0
    while len(positions) < args.positions:
        env.reset(f"POS{g:04d}")
        g += 1
        steps = 0
        while not env.done and steps < 300 and len(positions) < args.positions:
            legal = env.legal_actions()
            if not legal:
                break
            if len(legal) > 3 and rng.random() < 0.3:
                positions.append(env.clone_state())
            a = legal[0] if len(legal) == 1 else greedy_action(policy, env, device)
            env.step(a)
            steps += 1

    print(f"collected {len(positions)} multi-action positions", flush=True)
    q_mcts, q_raw, wins, ties, losses, diff_actions = [], [], 0, 0, 0, 0
    t0 = time.time()
    for i, st in enumerate(positions):
        a_raw = greedy_action(policy, _restore(st), device)
        a_mcts, _dec, _v = mcts.run(st)
        if a_mcts != a_raw:
            diff_actions += 1
        # Common random numbers: SAME determinization seeds for both actions,
        # so identical actions score identically and the paired difference has
        # low variance.
        seeds = [int(rng.integers(1, 1 << 62)) for _ in range(args.rollouts)]
        qm = q_estimate(policy, st, a_mcts, device, seeds)
        qr = q_estimate(policy, st, a_raw, device, seeds)
        q_mcts.append(qm)
        q_raw.append(qr)
        if qm > qr + 1e-6:
            wins += 1
        elif qm < qr - 1e-6:
            losses += 1
        else:
            ties += 1
        print(f"  pos {i:2d}: Q_mcts={qm:+.4f} Q_raw={qr:+.4f} "
              f"{'diff' if a_mcts != a_raw else 'same'}", flush=True)

    dt = time.time() - t0
    print(f"\n=== search-vs-policy ({len(positions)} positions, "
          f"{args.rollouts} rollouts, {args.n_sim} sims) ===")
    print(f"mean Q(MCTS) = {np.mean(q_mcts):+.4f}")
    print(f"mean Q(raw)  = {np.mean(q_raw):+.4f}")
    print(f"delta        = {np.mean(q_mcts) - np.mean(q_raw):+.4f}")
    print(f"MCTS better/tie/worse = {wins}/{ties}/{losses}  "
          f"(different action in {diff_actions}/{len(positions)})")
    print(f"elapsed {dt:.1f}s")
    ok = np.mean(q_mcts) >= np.mean(q_raw) - 1e-3 and losses <= wins
    print("RESULT:", "PASS — search >= policy" if ok else "CHECK — see numbers")
    return 0 if ok else 1


def _restore(state):
    env = be.BalatroEnv({"unlock_mode": "fresh"})
    env.restore_state(state)
    return env


if __name__ == "__main__":
    raise SystemExit(main())
