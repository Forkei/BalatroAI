"""Smoke test for balatro_env: random-legal-action episodes.

Runs N random episodes, checks basic invariants, measures throughput,
verifies seed reproducibility and exercises BalatroVecEnv.

Usage:  python python/smoke.py [--episodes 100] [--vec-steps 2000]
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import time

import numpy as np

import balatro_env as be

SPEC = be.env_spec()


def obs_digest(obs: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(obs.keys()):
        h.update(k.encode())
        h.update(np.ascontiguousarray(obs[k]).tobytes())
    return h.hexdigest()


def assert_action_consistent(action: dict, mask: dict) -> None:
    t = action["type"]
    assert mask["action_type_mask"][t], f"legal_actions returned masked type {t}"
    if t in (2, 3):  # play / discard
        row = 0 if t == 2 else 1
        lo, hi = mask["select_bounds"][row]
        n = len(action["cards"])
        assert lo <= n <= hi, f"subset size {n} outside bounds [{lo},{hi}]"
        for c in action["cards"]:
            assert mask["card_mask"][c], f"card {c} not selectable"
        forced = np.flatnonzero(mask["card_forced_mask"])
        for f in forced:
            assert f in action["cards"], "forced card missing from subset"


def run_random_episodes(n_episodes: int, seed0: int = 1000) -> None:
    env = be.BalatroEnv()
    rng = random.Random(12345)
    total_steps = 0
    step_time = 0.0
    enum_time = 0.0
    n_won = 0
    n_lost = 0
    n_trunc = 0
    antes: list[int] = []
    t_start = time.perf_counter()

    for ep in range(n_episodes):
        obs, mask, info = env.reset(seed0 + ep)
        terminated = truncated = False
        while not (terminated or truncated):
            t0 = time.perf_counter()
            actions = env.legal_actions()
            enum_time += time.perf_counter() - t0
            assert actions, f"no legal actions in non-terminal state ({info['state']})"
            assert mask["action_type_mask"].any(), "empty action_type_mask mid-episode"
            action = rng.choice(actions)
            assert_action_consistent(action, mask)
            t0 = time.perf_counter()
            obs, reward, terminated, truncated, mask, info = env.step(action)
            step_time += time.perf_counter() - t0
            total_steps += 1
        assert terminated or truncated, "episode must end via terminated/truncated"
        if terminated and info["won"]:
            n_won += 1
        elif terminated:
            n_lost += 1
        else:
            n_trunc += 1
        antes.append(info["ante"])
        # Terminal masks must be empty.
        assert not mask["action_type_mask"].any(), "terminal state has legal actions"

    wall = time.perf_counter() - t_start
    print(f"episodes:            {n_episodes}")
    print(f"total steps:         {total_steps}")
    print(f"won/lost/truncated:  {n_won}/{n_lost}/{n_trunc}")
    print(f"mean ante reached:   {np.mean(antes):.3f}  (max {max(antes)})")
    print(f"wall time:           {wall:.2f}s")
    print(f"throughput (all-in): {total_steps / wall:,.0f} steps/s "
          f"(incl. legal_actions enumeration + numpy obs)")
    print(f"  env.step time:     {total_steps / step_time:,.0f} steps/s")
    print(f"  enumeration time:  {enum_time:.2f}s")
    assert n_lost + n_won > 0, "no episode ever terminated"


def check_reproducibility() -> None:
    def rollout(game_seed, policy_seed):
        env = be.BalatroEnv()
        rng = random.Random(policy_seed)
        obs, mask, info = env.reset(game_seed)
        trace = [obs_digest(obs)]
        rewards = []
        for _ in range(400):
            actions = env.legal_actions()
            if not actions:
                break
            obs, r, term, trunc, mask, info = env.step(rng.choice(actions))
            trace.append(obs_digest(obs))
            rewards.append(r)
            if term or trunc:
                break
        return trace, rewards, info["ante"], info["seed"]

    t1, r1, a1, s1 = rollout("REPRO123", 7)
    t2, r2, a2, s2 = rollout("REPRO123", 7)
    assert t1 == t2 and r1 == r2 and a1 == a2, "same seed must reproduce exactly"
    assert s1 == s2 == "REPRO123"
    t3, _, _, _ = rollout("DIFFSEED", 7)
    assert t1 != t3, "different seeds must diverge"
    # Int seeds resolve deterministically.
    e1, e2 = be.BalatroEnv(), be.BalatroEnv()
    _, _, i1 = e1.reset(42)
    _, _, i2 = e2.reset(42)
    assert i1["seed"] == i2["seed"] and len(i1["seed"]) == 8
    print("reproducibility:     OK (str + int seeds)")


def check_unlock_modes() -> None:
    """fresh/full/random unlock pools differ, are observable, reproducible."""
    unlockable = be.unlockable_keys()
    n = len(unlockable)
    assert n == SPEC["N_UNLOCKABLE"] == 45, f"expected 45 unlockables, got {n}"
    m0 = SPEC["G_UNLOCK_MASK"]
    frac_i = SPEC["G_UNLOCK_FRACTION"]

    def bits(env, seed):
        obs, _, info = env.reset(seed)
        g = np.asarray(obs["global"])
        return g[m0 : m0 + n], g[frac_i], info

    fb, ff, fi = bits(be.BalatroEnv({"unlock_mode": "fresh"}), "UNLKSEED")
    ub, uf, ui = bits(be.BalatroEnv({"unlock_mode": "full"}), "UNLKSEED")
    assert fb.sum() == 0 and ff == 0.0 and fi["unlock_count"] == 0, "fresh unlocks nothing"
    assert ub.sum() == n and uf == 1.0 and ui["unlock_count"] == n, "full unlocks all 45"

    # random: observable bitmask matches the injected key set exactly.
    rb, rf, ri = bits(be.BalatroEnv({"unlock_mode": "random"}), "UNLKSEED")
    injected = set(ri["unlock_keys"])
    for i, k in enumerate(unlockable):
        assert (rb[i] == 1.0) == (k in injected), f"bit/key mismatch {k}"
    assert ri["unlock_count"] == len(injected) == int(rb.sum())
    assert abs(rf - rb.sum() / n) < 1e-6, "unlock_fraction matches the bitmask"

    # reproducible per (seed, mode).
    rb2, _, _ = bits(be.BalatroEnv({"unlock_mode": "random"}), "UNLKSEED")
    assert np.array_equal(rb, rb2), "random unlock must reproduce per (seed, mode)"

    # random spans the middle: over many seeds we should see sizes other than
    # 0 and 45 (not stuck at an extreme), and the pools must actually differ.
    sizes = set()
    for s in range(400):
        b, _, _ = bits(be.BalatroEnv({"unlock_mode": "random"}), f"RND{s:05d}")
        sizes.add(int(b.sum()))
    assert any(0 < x < n for x in sizes), f"random never hit the middle: {sorted(sizes)}"
    assert len(sizes) > 5, f"random unlock sizes not diverse: {sorted(sizes)}"
    print(f"unlock modes:        OK (fresh=0 full={n} random spans "
          f"{min(sizes)}..{max(sizes)}, observable + reproducible)")


def check_face_down_fold() -> None:
    """Face-down cards fold into the reported draw distribution (fairness).

    Python cannot flip a card face-down or force a face-down boss, so the
    exact fold is proven by the rust test `face_down_folds_into_deck_distribution`.
    Here we check the observable invariants: (1) with no face-down card the
    fold is a no-op and a fresh 52-card deck sums exactly to the draw-pile
    size, and (2) across random rollouts every face-down token has zeroed
    identity and deck_remaining never over/under-counts it.
    """
    fd_col = SPEC["C_FACE_DOWN"]
    env = be.BalatroEnv()
    obs, _, _ = env.reset("FACEDOWN1")
    dr = np.asarray(obs["deck_remaining"])
    aux = np.asarray(obs["deck_aux"])
    hand = np.asarray(obs["hand"])
    assert int((hand[:, fd_col] == 1.0).sum()) == 0, "fresh run has no face-down cards"
    assert dr.sum() == aux[0] == 52.0, "fresh 52-card deck sums to draw-pile size"

    rng = random.Random(4242)
    seen_face_down = 0
    for ep in range(60):
        obs, mask, info = env.reset(2000 + ep)
        term = trunc = False
        steps = 0
        while not (term or trunc) and steps < 400:
            actions = env.legal_actions()
            if not actions:
                break
            obs, _r, term, trunc, mask, info = env.step(rng.choice(actions))
            steps += 1
            hand = np.asarray(obs["hand"])
            dr = np.asarray(obs["deck_remaining"])
            aux = np.asarray(obs["deck_aux"])
            fd = hand[:, fd_col] == 1.0
            n_fd = int(fd.sum())
            if n_fd:
                seen_face_down += n_fd
                # Identity of every face-down token must be zeroed.
                idr = hand[fd, SPEC["C_RANK"]:SPEC["C_RANK"] + 13].sum()
                assert idr == 0.0, "face-down rank must be hidden"
                # deck_remaining folds at most one rank/suit bucket per
                # face-down card (rankless Stone cards fold none), and never
                # exceeds draw-pile ranked cards + face-down cards.
                assert dr.sum() <= aux[0] + n_fd + 1e-6, "fold over-counts"
    print(f"face-down fold:      OK (no-op on fresh deck; {seen_face_down} "
          f"face-down tokens hidden + bounded across rollouts)")


def check_clone_restore() -> None:
    env = be.BalatroEnv()
    env.reset("CLONESEED")
    env.step({"type": 0})  # select blind
    snap = env.clone_state()
    a = {"type": 2, "cards": [0, 1, 2]}
    obs_a, *_ = env.step(a)
    env.restore_state(snap)
    obs_b, *_ = env.step(a)
    assert obs_digest(obs_a) == obs_digest(obs_b), "clone/restore must replay identically"
    print("clone/restore:       OK")


def check_illegal_action_raises() -> None:
    env = be.BalatroEnv()
    env.reset("ILLEGAL1")
    try:
        env.step({"type": 2, "cards": [0]})  # play before selecting a blind
    except be.IllegalActionError:
        print("illegal action:      OK (raises IllegalActionError)")
        return
    raise AssertionError("illegal action did not raise")


def run_vec_env(n_envs: int, total_steps: int) -> None:
    vec = be.BalatroVecEnv(n_envs)
    rng = random.Random(99)
    obs, masks, infos = vec.reset(list(range(n_envs)))
    assert obs["hand"].shape == (n_envs, SPEC["MAX_HAND"], SPEC["F_CARD"])
    assert masks["action_type_mask"].shape == (n_envs, SPEC["N_ACTION_TYPES"])
    steps = 0
    t0 = time.perf_counter()
    while steps < total_steps:
        actions = []
        for i in range(n_envs):
            legal = vec.legal_actions(i)
            assert legal, f"vec env {i} has no legal actions"
            actions.append(rng.choice(legal))
        obs, rewards, term, trunc, masks, infos = vec.step(actions)
        assert rewards.shape == (n_envs,)
        steps += n_envs
    wall = time.perf_counter() - t0
    print(f"vec env ({n_envs} envs):    {steps / wall:,.0f} steps/s "
          f"(incl. per-env legal_actions from Python)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--vec-envs", type=int, default=8)
    ap.add_argument("--vec-steps", type=int, default=2000)
    args = ap.parse_args()

    print(f"balatro_env spec: catalog={SPEC['CATALOG_SIZE']}, "
          f"global={SPEC['GLOBAL_LEN']}, action_types={SPEC['N_ACTION_TYPES']}")
    check_reproducibility()
    check_unlock_modes()
    check_face_down_fold()
    check_clone_restore()
    check_illegal_action_raises()
    run_random_episodes(args.episodes)
    run_vec_env(args.vec_envs, args.vec_steps)
    print("ALL SMOKE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
