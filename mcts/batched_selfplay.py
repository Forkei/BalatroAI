"""Batched self-play GENERATION (docs/BATCHED_MCTS.md §3-4). Plays G games
concurrently with batched-leaf MCTS, producing training Decisions (obs + MCTS pi
+ MC value-target). Drop-in replacement for sp_gen's single-stream generation —
the GPU throughput unlock. One `batched_search` call advances all in-flight games
by one decision (pooling their leaf evals into single forwards)."""
from __future__ import annotations
import numpy as np
import torch
from batched_search import batched_search
import balatro_env as be


def _finalize(slot, env, gamma, out_decisions, out_infos):
    rewards = slot["rewards"]
    G = np.zeros(len(rewards) + 1)
    for t in reversed(range(len(rewards))):
        G[t] = rewards[t] + gamma * G[t + 1]
    for dec, idx in zip(slot["decisions"], slot["dec_step"]):
        dec.value_target = float(G[idx])
    out_decisions.extend(slot["decisions"])
    f = env.info()
    out_infos.append({
        "ante": f.get("final_ante", f.get("ante", 0)),
        "won": bool(f.get("final_won", f.get("won", False))),
        "n_decisions": len(slot["decisions"]),
    })


@torch.no_grad()
def batched_generate(mcts, seeds, *, G=64, max_steps=400, gamma=0.999, on_finish=None):
    """Play through `seeds` (each a game) keeping G in flight. Returns
    (all_decisions, game_infos). `on_finish(info)` is called as each game ends."""
    cfg = mcts.env_config
    envs = [be.BalatroEnv(cfg) for _ in range(G)]
    seed_it = iter(seeds)
    slot = [None] * G

    def start(i):
        try:
            sd = next(seed_it)
        except StopIteration:
            return False
        envs[i].reset(sd)
        slot[i] = {"decisions": [], "dec_step": [], "rewards": [], "steps": 0}
        return True

    for i in range(G):
        if not start(i):
            slot[i] = None

    all_decisions, game_infos = [], []
    while any(s is not None for s in slot):
        states, smap = [], []
        for i in range(G):
            s = slot[i]
            if s is None:
                continue
            env = envs[i]
            # advance past forced single-action states (collect their rewards)
            while not env.done and s["steps"] < max_steps:
                legal = env.legal_actions()
                if not legal:
                    break
                if len(legal) == 1:
                    _, r, _, _, _, _ = env.step(legal[0])
                    s["rewards"].append(r); s["steps"] += 1
                    continue
                break
            if env.done or s["steps"] >= max_steps or not env.legal_actions():
                _finalize(s, env, gamma, all_decisions, game_infos)
                if on_finish is not None:
                    on_finish(game_infos[-1])
                if not start(i):
                    slot[i] = None
                continue
            states.append(env.clone_state()); smap.append(i)

        if not states:
            continue
        results = batched_search(mcts, states, [envs[i] for i in smap])
        for k, i in enumerate(smap):
            action, dec, _v = results[k]
            env = envs[i]; s = slot[i]
            # search mutated env (restore_state/determinize/step); restore the
            # clean decision state before applying the chosen action.
            env.restore_state(states[k])
            _, r, _, _, _, _ = env.step(action)
            s["rewards"].append(r); s["steps"] += 1
            if dec is not None:
                s["decisions"].append(dec)
                s["dec_step"].append(len(s["rewards"]) - 1)
    return all_decisions, game_infos
