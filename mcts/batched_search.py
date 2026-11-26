"""Batched cross-game leaf-eval driver for fair MCTS (docs/BATCHED_MCTS.md §3).

Runs many `run_gen` coroutines concurrently: each yields a leaf (obs, mask); the
driver pools ALL pending leaves into ONE `policy.act` forward (G * n_samples rows)
and resumes each coroutine with its slice. This turns the single-stream ~1 forward
-per-leaf into ~1 forward per (leaf x G), saturating the GPU — the throughput
unlock for self-play generation and deep-search eval.
"""
from __future__ import annotations
import numpy as np
import torch
from common import OBS_SPECS, MASK_SPECS, to_torch


@torch.no_grad()
def batched_search(mcts, states, envs):
    """Run ONE MCTS decision for each (state, env) pair CONCURRENTLY with batched
    leaf eval. len(states)==len(envs). Returns [(action, decision, value), ...]
    aligned with the inputs. Each game uses its own env (searches don't clobber
    each other's state)."""
    policy = mcts.evaluator.policy
    device = mcts.evaluator.device
    n = mcts.evaluator.n_samples
    G = len(states)
    gens = [mcts.run_gen(states[i], envs[i]) for i in range(G)]
    pending = [None] * G
    results = [None] * G
    active = []
    for i, g in enumerate(gens):
        try:
            pending[i] = next(g)                 # first leaf request (obs, mask)
            active.append(i)
        except StopIteration as e:               # m==1 fast path, no search
            results[i] = e.value

    def _cat(dicts, specs):
        out = {}
        for k in specs:
            out[k] = np.concatenate(
                [np.repeat(np.asarray(d[k])[None], n, axis=0) for d in dicts], axis=0)
        return out

    while active:
        obs_b = to_torch(_cat([pending[i][0] for i in active], OBS_SPECS), OBS_SPECS, device)
        mask_b = to_torch(_cat([pending[i][1] for i in active], MASK_SPECS), MASK_SPECS, device)
        out = policy.act(obs_b, mask_b, greedy=False)     # ONE batched forward
        arrs = {k: out[k].cpu().numpy()
                for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt", "logp")}
        values = out["value"].cpu().numpy()
        new_active = []
        for j, i in enumerate(active):
            sl = slice(j * n, (j + 1) * n)
            arr_slice = {k: arrs[k][sl] for k in arrs}
            value = float(values[j * n])
            try:
                pending[i] = gens[i].send((arr_slice, value))
                new_active.append(i)
            except StopIteration as e:
                results[i] = e.value
        active = new_active
    return results
